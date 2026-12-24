use std::{
    fmt::{self, Display, Formatter},
    ops::{Add, AddAssign, ControlFlow, Index, IndexMut, Mul, Range},
};

use crate::time::Instant;

use crate::{
    CellProbability, EntropySource,
    bitset::{BitIndex, BitSet, BitWord, IndexBox, define_u8_idx},
    cell::{Cell, CellIdx, CellValue, IndexedNeighbors},
    options::{SolveBudget, SolverError},
    partition::MineCountTallies::{U64, U128},
    priority_queue::{IndexedSolutionCount, SolutionCountQueue},
    utils::choose,
};

define_u8_idx! {
    pub(crate) struct UnsolvedIdx;
    struct GroupIdx;
    pub(crate) struct UnknownIdx;
}

/// Abstract work units charged per DFS recursion/pop step in [`BitSetPartitionSolver`].
///
/// Calibrated so `1` work unit corresponds to roughly `2.5–3 ns` (~10–20 CPU cycles) in optimized
/// release builds, equalizing a ~40 ns DFS step (`16` units) with
/// [`DifficultyLevel::Basic`](super::DifficultyLevel::Basic) checks (`1` unit) and neighbor
/// inferences (`2` units).
pub(crate) const WORK_PER_DFS_STEP: u64 = 16;

/// Number of DFS pops batched before checking an optional wall-clock deadline (~`160 µs` on fast
/// desktops and <`1 ms` on ~3–4× slower machines in release builds).
pub(crate) const DFS_CLOCK_CHECK_INTERVAL: u64 = 4096;

#[derive(Debug, Default, Clone)]
pub(crate) struct Partition {
    opened_members: Box<[CellIdx]>,
    unknown_members: Box<[CellIdx]>,
    stats: Option<PartitionStatsByMineCount>,
    forced_cells: Option<Box<[(CellIdx, CellValue)]>>,
    probabilities: Option<Box<[(CellIdx, CellProbability)]>>,
}

impl Partition {
    pub(crate) fn new(
        opened_members: impl Into<Box<[CellIdx]>>,
        unknown_members: impl Into<Box<[CellIdx]>>,
    ) -> Partition {
        Partition {
            opened_members: opened_members.into(),
            unknown_members: unknown_members.into(),
            stats: None,
            forced_cells: None,
            probabilities: None,
        }
    }

    pub(crate) fn set_probabilities(&mut self, mut probs: Vec<(CellIdx, CellProbability)>) {
        probs.sort_unstable_by_key(|&(idx, _)| idx);
        self.probabilities = Some(probs.into_boxed_slice());
    }

    pub(crate) fn clear_probabilities(&mut self) {
        self.probabilities = None;
    }

    pub(crate) fn probability_for(&self, idx: CellIdx) -> Option<CellProbability> {
        let slice = self.probabilities.as_ref()?;
        let pos = slice.binary_search_by_key(&idx, |&(i, _)| i).ok()?;
        Some(slice[pos].1)
    }

    pub(crate) fn cached_probabilities(&self) -> Option<&[(CellIdx, CellProbability)]> {
        self.probabilities.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn opened_members(&self) -> impl Iterator<Item = CellIdx> {
        self.opened_members.iter().copied()
    }

    pub(crate) fn unknown_members(&self) -> impl Iterator<Item = CellIdx> {
        self.unknown_members.iter().copied()
    }

    pub(crate) fn member_slices(&self) -> (&[CellIdx], &[CellIdx]) {
        (&self.opened_members, &self.unknown_members)
    }

    pub(crate) fn len(&self) -> u16 {
        let len = self.opened_members.len() + self.unknown_members.len();
        debug_assert!(len < u16::MAX as usize);
        len as u16
    }

    pub(crate) fn stats(&self) -> Option<&PartitionStatsByMineCount> {
        self.stats.as_ref()
    }

    pub(crate) fn has_cached_logical_solve(&self) -> bool {
        self.forced_cells.is_some() || self.stats.is_some()
    }

    pub(crate) fn has_pending_forced_cells(&self, cells: &[Cell]) -> bool {
        if let Some(forced) = &self.forced_cells {
            return forced
                .iter()
                .any(|&(idx, _)| cells[idx].value == CellValue::UNKNOWN);
        }
        if let Some(stats) = &self.stats {
            let mut has_pending = false;
            stats.visit_forced_cells(|idx, _| {
                if cells[idx].value == CellValue::UNKNOWN {
                    has_pending = true;
                }
            });
            return has_pending;
        }
        true
    }

    pub(crate) fn unknown_count(&self, cells: &[Cell]) -> usize {
        self.unknown_members
            .iter()
            .filter(|&&idx| cells[idx].value.is_unknown())
            .count()
    }

    /// Solves only locally forced `(CellIdx, CLEARED | INF_MINE)` deductions for this partition
    /// within `budget` using witness-pruned DFS (without allocating or enumerating full
    /// per-mine-count tallies), caching the forced result in `self.forced_cells`.
    pub(crate) fn solve_forced_with_budget(
        &mut self,
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
        budget: &mut SolveBudget,
    ) -> (PartitionForcedOutcome<'_>, u64) {
        if let Some(stats) = &self.stats {
            return (PartitionForcedOutcome::SolvedStats(stats), 0);
        }
        if self.forced_cells.is_some() {
            return (
                PartitionForcedOutcome::SolvedForced(self.forced_cells.as_deref().unwrap()),
                0,
            );
        }
        if self.opened_members.len() > 128 || self.unknown_members.len() > 128 {
            return (PartitionForcedOutcome::TooLarge, 0);
        }
        if budget.check_exhausted() {
            return (PartitionForcedOutcome::Interrupted, 0);
        }

        let is_limited = budget.is_limited();
        let work_limit = budget.remaining_work_limit();
        let step_limit = if work_limit == u64::MAX {
            u64::MAX
        } else {
            work_limit.div_ceil(WORK_PER_DFS_STEP)
        };
        let (forced_opt, steps_done, timed_out) =
            if self.opened_members.len() <= 64 && self.unknown_members.len() <= 64 {
                let mut solver = BitSetPartitionSolver::<u64>::new(
                    cells,
                    offsets,
                    width,
                    &mut self.opened_members,
                    &self.unknown_members,
                    &[],
                );
                if !is_limited {
                    solver.solve_forced::<false>(step_limit, budget.deadline)
                } else {
                    solver.solve_forced::<true>(step_limit, budget.deadline)
                }
            } else {
                let mut solver = BitSetPartitionSolver::<u128>::new(
                    cells,
                    offsets,
                    width,
                    &mut self.opened_members,
                    &self.unknown_members,
                    &[],
                );
                if !is_limited {
                    solver.solve_forced::<false>(step_limit, budget.deadline)
                } else {
                    solver.solve_forced::<true>(step_limit, budget.deadline)
                }
            };
        budget.consume_work_only(steps_done.saturating_mul(WORK_PER_DFS_STEP));
        if timed_out {
            budget.mark_timed_out();
        }
        match forced_opt {
            Some(forced) => {
                let slice = self.forced_cells.insert(forced.into_boxed_slice());
                (PartitionForcedOutcome::SolvedForced(slice), steps_done)
            }
            None => (PartitionForcedOutcome::Interrupted, steps_done),
        }
    }

    /// Solves this partition within `budget` (both deterministic work units and optional
    /// wall-clock deadline) using `cells`, `offsets`, and bordered `width`, caching the resulting
    /// stats and returning `(outcome, dfs_steps)`.
    ///
    /// Each DFS step charges [`WORK_PER_DFS_STEP`] (`16`) abstract work units against `budget`
    /// (~2.5–3 ns per unit, equalized with
    /// [`DifficultyLevel::Basic`](super::DifficultyLevel::Basic)).
    ///
    /// Preconditions:
    /// - Every opened member is unreduced (`0 < remaining < unknown_count`).
    ///
    /// Postconditions:
    /// - If already solved (`self.stats.is_some()`), returns `Solved` with `0` steps.
    /// - If `opened_members` or `unknown_members` exceeds `128`, returns `TooLarge` with `0` steps.
    /// - If `budget` is exhausted before or during DFS, returns `Interrupted`, deducts
    ///   `dfs_steps.saturating_mul(WORK_PER_DFS_STEP)` work units (and any timeout flag) from
    ///   `budget`, and discards incomplete search tallies (`self.stats` remains `None`).
    pub(crate) fn solve_with_budget(
        &mut self,
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
        budget: &mut SolveBudget,
    ) -> (PartitionSolveOutcome<'_>, u64) {
        if let Some(stats) = &self.stats {
            return (PartitionSolveOutcome::Solved(stats), 0);
        }
        if self.opened_members.len() > 128 || self.unknown_members.len() > 128 {
            return (PartitionSolveOutcome::TooLarge, 0);
        }
        if budget.check_exhausted() {
            return (PartitionSolveOutcome::Interrupted, 0);
        }

        let is_limited = budget.is_limited();
        let work_limit = budget.remaining_work_limit();
        let step_limit = if work_limit == u64::MAX {
            u64::MAX
        } else {
            // Round up so small non-zero budgets (1..WORK_PER_DFS_STEP) allow one DFS step and
            // saturate remaining_work to 0 cleanly rather than interrupting with residual work.
            work_limit.div_ceil(WORK_PER_DFS_STEP)
        };
        let prior_forced = self.forced_cells.as_deref().unwrap_or(&[]);
        let (stats_opt, steps_done, timed_out) =
            if self.opened_members.len() <= 64 && self.unknown_members.len() <= 64 {
                let mut solver = BitSetPartitionSolver::<u64>::new(
                    cells,
                    offsets,
                    width,
                    &mut self.opened_members,
                    &self.unknown_members,
                    prior_forced,
                );
                if !is_limited {
                    solver.solve_partition::<false>(step_limit, budget.deadline)
                } else {
                    solver.solve_partition::<true>(step_limit, budget.deadline)
                }
            } else {
                let mut solver = BitSetPartitionSolver::<u128>::new(
                    cells,
                    offsets,
                    width,
                    &mut self.opened_members,
                    &self.unknown_members,
                    prior_forced,
                );
                if !is_limited {
                    solver.solve_partition::<false>(step_limit, budget.deadline)
                } else {
                    solver.solve_partition::<true>(step_limit, budget.deadline)
                }
            };
        budget.consume_work_only(steps_done.saturating_mul(WORK_PER_DFS_STEP));
        if timed_out {
            budget.mark_timed_out();
        }
        let outcome = match stats_opt {
            Some(stats) => PartitionSolveOutcome::Solved(self.stats.insert(stats)),
            None => PartitionSolveOutcome::Interrupted,
        };
        (outcome, steps_done)
    }

    /// Samples a uniform random mine assignment for this partition conditioned on having exactly
    /// `target_mines` mines, using weighted reservoir sampling across DFS leaves within `budget`.
    pub(crate) fn sample_for_mine_count(
        &mut self,
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
        target_mines: u16,
        budget: &mut SolveBudget,
        entropy: &mut impl EntropySource,
    ) -> Result<Vec<CellIdx>, SolverError> {
        if self.opened_members.len() > 128 || self.unknown_members.len() > 128 {
            let pre_flagged = self
                .unknown_members
                .iter()
                .filter(|&&idx| cells[idx].value == CellValue::INF_MINE)
                .count();
            let rem_target = usize::from(target_mines)
                .checked_sub(pre_flagged)
                .ok_or(SolverError::Unsatisfiable)?;
            return self.sample_heuristic(
                cells, offsets, width, rem_target, rem_target, 0.5, budget, entropy,
            );
        }
        if budget.check_exhausted() {
            return Err(SolverError::BudgetExhausted);
        }

        let is_limited = budget.is_limited();
        let work_limit = budget.remaining_work_limit();
        let step_limit = if work_limit == u64::MAX {
            u64::MAX
        } else {
            work_limit.div_ceil(WORK_PER_DFS_STEP)
        };
        let effective_forced: Vec<(CellIdx, CellValue)> = self
            .unknown_members
            .iter()
            .copied()
            .filter_map(|idx| match cells[idx].value {
                v @ (CellValue::CLEARED | CellValue::INF_MINE) => Some((idx, v)),
                _ => None,
            })
            .collect();
        let (res, steps_done, timed_out) = if self.opened_members.len() <= 64
            && self.unknown_members.len() <= 64
        {
            let mut solver = BitSetPartitionSolver::<u64>::new(
                cells,
                offsets,
                width,
                &mut self.opened_members,
                &self.unknown_members,
                &effective_forced,
            );
            if !is_limited {
                solver.sample_partition::<false>(target_mines, step_limit, budget.deadline, entropy)
            } else {
                solver.sample_partition::<true>(target_mines, step_limit, budget.deadline, entropy)
            }
        } else {
            let mut solver = BitSetPartitionSolver::<u128>::new(
                cells,
                offsets,
                width,
                &mut self.opened_members,
                &self.unknown_members,
                &effective_forced,
            );
            if !is_limited {
                solver.sample_partition::<false>(target_mines, step_limit, budget.deadline, entropy)
            } else {
                solver.sample_partition::<true>(target_mines, step_limit, budget.deadline, entropy)
            }
        };
        budget.consume_work_only(steps_done.saturating_mul(WORK_PER_DFS_STEP));
        if timed_out {
            budget.mark_timed_out();
        }
        res
    }

    /// Fallback randomized backtracking + unit-propagation sampler supporting partitions of any
    /// size within `budget`, returning sampled mine cells among currently `UNKNOWN` members whose
    /// count lies in `min_new_mines..=max_new_mines`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample_heuristic(
        &self,
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
        min_new_mines: usize,
        max_new_mines: usize,
        mine_bias: f64,
        budget: &mut SolveBudget,
        entropy: &mut impl EntropySource,
    ) -> Result<Vec<CellIdx>, SolverError> {
        let _ = width;
        let mut active_unknowns: Vec<CellIdx> = self
            .unknown_members
            .iter()
            .copied()
            .filter(|&idx| cells[idx].value.is_unknown())
            .collect();
        active_unknowns.sort_unstable();

        let min_rem = min_new_mines;
        let max_rem = max_new_mines;
        if min_rem > max_rem || min_rem > active_unknowns.len() {
            return Err(SolverError::Unsatisfiable);
        }

        if active_unknowns.is_empty() {
            for &opened_idx in self.opened_members.iter() {
                if cells[opened_idx].remaining_mines() != 0 {
                    return Err(SolverError::Unsatisfiable);
                }
            }
            return Ok(Vec::new());
        }

        struct HeurClue {
            rem: i32,
            unk: i32,
            neighbors: [usize; 8],
            n_len: u8,
        }

        let mut clues = Vec::new();
        let mut adj_clues = vec![Vec::<usize>::new(); active_unknowns.len()];
        for &opened_idx in self.opened_members.iter() {
            let cell = cells[opened_idx];
            let rem = cell.remaining_mines();
            let unk_mask = cell.neighbors.unknown();
            if unk_mask.is_empty() {
                if rem != 0 {
                    return Err(SolverError::Unsatisfiable);
                }
                continue;
            }
            let mut neighbors = [0usize; 8];
            let mut n_len = 0u8;
            for unk_idx in opened_idx.neighbor_iter(offsets, unk_mask) {
                let local = active_unknowns
                    .binary_search(&unk_idx)
                    .expect("partition opened neighbor must be active unknown");
                neighbors[n_len as usize] = local;
                n_len += 1;
            }
            let unk = n_len as i32;
            let rem_i32 = i32::from(rem);
            if rem_i32 < 0 || rem_i32 > unk {
                return Err(SolverError::Unsatisfiable);
            }
            let clue_id = clues.len();
            for &local in &neighbors[..n_len as usize] {
                adj_clues[local].push(clue_id);
            }
            clues.push(HeurClue {
                rem: rem_i32,
                unk,
                neighbors,
                n_len,
            });
        }

        let mut assign: Vec<Option<bool>> = vec![None; active_unknowns.len()];
        let mut trail: Vec<usize> = Vec::with_capacity(active_unknowns.len());
        let mut mines_placed: usize = 0;
        let mut unassigned: usize = active_unknowns.len();
        let mut prop_q: Vec<(usize, bool)> = Vec::new();

        let assign_and_propagate = |seeds: &[(usize, bool)],
                                    clues: &mut [HeurClue],
                                    adj_clues: &[Vec<usize>],
                                    assign: &mut [Option<bool>],
                                    trail: &mut Vec<usize>,
                                    mines_placed: &mut usize,
                                    unassigned: &mut usize,
                                    prop_q: &mut Vec<(usize, bool)>|
         -> Result<(), ()> {
            prop_q.clear();
            prop_q.extend_from_slice(seeds);
            while let Some((u, val)) = prop_q.pop() {
                if let Some(prev) = assign[u] {
                    if prev != val {
                        return Err(());
                    }
                    continue;
                }
                assign[u] = Some(val);
                trail.push(u);
                *unassigned -= 1;
                if val {
                    *mines_placed += 1;
                }
                if *mines_placed > max_rem || *mines_placed + *unassigned < min_rem {
                    return Err(());
                }
                for &cid in &adj_clues[u] {
                    let clue = &mut clues[cid];
                    clue.unk -= 1;
                    if val {
                        clue.rem -= 1;
                    }
                    if clue.rem < 0 || clue.rem > clue.unk {
                        return Err(());
                    }
                    if clue.unk > 0 && (clue.rem == 0 || clue.rem == clue.unk) {
                        let forced_val = clue.rem == clue.unk;
                        for &nu in &clue.neighbors[..clue.n_len as usize] {
                            if assign[nu].is_none() {
                                prop_q.push((nu, forced_val));
                            }
                        }
                    }
                }
            }
            Ok(())
        };

        let undo_to = |mark: usize,
                       clues: &mut [HeurClue],
                       adj_clues: &[Vec<usize>],
                       assign: &mut [Option<bool>],
                       trail: &mut Vec<usize>,
                       mines_placed: &mut usize,
                       unassigned: &mut usize| {
            while trail.len() > mark {
                let u = trail.pop().unwrap();
                let val = assign[u].take().unwrap();
                *unassigned += 1;
                if val {
                    *mines_placed -= 1;
                }
                for &cid in &adj_clues[u] {
                    let clue = &mut clues[cid];
                    clue.unk += 1;
                    if val {
                        clue.rem += 1;
                    }
                }
            }
        };

        let mut initial_seeds = Vec::new();
        for clue in &clues {
            if clue.unk > 0 && (clue.rem == 0 || clue.rem == clue.unk) {
                let forced = clue.rem == clue.unk;
                for &nu in &clue.neighbors[..clue.n_len as usize] {
                    initial_seeds.push((nu, forced));
                }
            }
        }
        if assign_and_propagate(
            &initial_seeds,
            &mut clues,
            &adj_clues,
            &mut assign,
            &mut trail,
            &mut mines_placed,
            &mut unassigned,
            &mut prop_q,
        )
        .is_err()
        {
            return Err(SolverError::Unsatisfiable);
        }

        struct Frame {
            u: usize,
            second_val: bool,
            tried_second: bool,
            mark: usize,
        }

        let mut stack: Vec<Frame> = Vec::new();
        let mut steps = 0u64;

        loop {
            if unassigned == 0 {
                let ok = mines_placed >= min_rem
                    && mines_placed <= max_rem
                    && clues.iter().all(|c| c.rem == 0 && c.unk == 0);
                if ok {
                    let mut out = Vec::with_capacity(mines_placed);
                    for (idx, val) in assign.iter().enumerate() {
                        if *val == Some(true) {
                            out.push(active_unknowns[idx]);
                        }
                    }
                    return Ok(out);
                }
                // Fall through to backtrack.
            } else {
                if budget.check_exhausted() {
                    return Err(SolverError::BudgetExhausted);
                }
                steps += 1;
                if steps.is_multiple_of(64) {
                    budget.consume_work(64 * WORK_PER_DFS_STEP);
                    if budget.check_exhausted() {
                        return Err(SolverError::BudgetExhausted);
                    }
                }

                // MRV variable choice: pick an unassigned cell on the clue with smallest `unk > 0`.
                let mut best_clue: Option<&HeurClue> = None;
                for clue in &clues {
                    if clue.unk > 0 && best_clue.is_none_or(|bc| clue.unk < bc.unk) {
                        best_clue = Some(clue);
                    }
                }
                let (chosen_u, local_p) = if let Some(clue) = best_clue {
                    let mut cands = [0usize; 8];
                    let mut len = 0usize;
                    for &nu in &clue.neighbors[..clue.n_len as usize] {
                        if assign[nu].is_none() {
                            cands[len] = nu;
                            len += 1;
                        }
                    }
                    let pick = cands[crate::utils::next_usize_below(entropy, len)];
                    let p = (clue.rem as f64 / clue.unk as f64).clamp(0.05, 0.95);
                    (pick, p)
                } else {
                    let pick = assign
                        .iter()
                        .position(|a| a.is_none())
                        .expect("unassigned > 0 guarantees an unassigned cell");
                    (pick, mine_bias.clamp(0.05, 0.95))
                };

                let first_val = crate::utils::next_f64_unit(entropy) < local_p;
                let mark = trail.len();
                if assign_and_propagate(
                    &[(chosen_u, first_val)],
                    &mut clues,
                    &adj_clues,
                    &mut assign,
                    &mut trail,
                    &mut mines_placed,
                    &mut unassigned,
                    &mut prop_q,
                )
                .is_ok()
                {
                    stack.push(Frame {
                        u: chosen_u,
                        second_val: !first_val,
                        tried_second: false,
                        mark,
                    });
                    continue;
                }
                undo_to(
                    mark,
                    &mut clues,
                    &adj_clues,
                    &mut assign,
                    &mut trail,
                    &mut mines_placed,
                    &mut unassigned,
                );
                if assign_and_propagate(
                    &[(chosen_u, !first_val)],
                    &mut clues,
                    &adj_clues,
                    &mut assign,
                    &mut trail,
                    &mut mines_placed,
                    &mut unassigned,
                    &mut prop_q,
                )
                .is_ok()
                {
                    stack.push(Frame {
                        u: chosen_u,
                        second_val: !first_val,
                        tried_second: true,
                        mark,
                    });
                    continue;
                }
                undo_to(
                    mark,
                    &mut clues,
                    &adj_clues,
                    &mut assign,
                    &mut trail,
                    &mut mines_placed,
                    &mut unassigned,
                );
            }

            // Backtrack to the most recent frame with an untried second branch.
            let mut resumed = false;
            while let Some(mut frame) = stack.pop() {
                undo_to(
                    frame.mark,
                    &mut clues,
                    &adj_clues,
                    &mut assign,
                    &mut trail,
                    &mut mines_placed,
                    &mut unassigned,
                );
                if frame.tried_second {
                    continue;
                }
                frame.tried_second = true;
                if assign_and_propagate(
                    &[(frame.u, frame.second_val)],
                    &mut clues,
                    &adj_clues,
                    &mut assign,
                    &mut trail,
                    &mut mines_placed,
                    &mut unassigned,
                    &mut prop_q,
                )
                .is_ok()
                {
                    stack.push(frame);
                    resumed = true;
                    break;
                }
                undo_to(
                    frame.mark,
                    &mut clues,
                    &adj_clues,
                    &mut assign,
                    &mut trail,
                    &mut mines_placed,
                    &mut unassigned,
                );
            }
            if !resumed {
                return Err(SolverError::Unsatisfiable);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn solve(
        &mut self,
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
    ) -> &PartitionStatsByMineCount {
        let mut budget = SolveBudget::unlimited();
        match self.solve_with_budget(cells, offsets, width, &mut budget) {
            (PartitionSolveOutcome::Solved(stats), _) => stats,
            (PartitionSolveOutcome::Interrupted, _) => {
                unreachable!("unlimited budget cannot interrupt")
            }
            (PartitionSolveOutcome::TooLarge, _) => unimplemented!(),
        }
    }
}

pub(crate) enum PartitionSolveOutcome<'a> {
    Solved(&'a PartitionStatsByMineCount),
    Interrupted,
    TooLarge,
}

pub(crate) enum PartitionForcedOutcome<'a> {
    SolvedStats(&'a PartitionStatsByMineCount),
    SolvedForced(&'a [(CellIdx, CellValue)]),
    Interrupted,
    TooLarge,
}

impl Display for Partition {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Partition {{opened_members: [{}], unknown_members: [{}]}}",
            self.opened_members
                .iter()
                .map(|&i| i.val().to_string())
                .collect::<Vec<_>>()
                .join(","),
            self.unknown_members
                .iter()
                .map(|&i| i.val().to_string())
                .collect::<Vec<_>>()
                .join(","),
        )
    }
}

pub(crate) trait TallyCount:
    Copy
    + PartialEq
    + fmt::Debug
    + Display
    + From<u8>
    + Add<Output = Self>
    + AddAssign
    + Mul<Output = Self>
{
    fn div_assign_u8(&mut self, divisor: u8);
    fn into_f64(self) -> f64;
    fn into_u128(self) -> u128;
    fn into_mine_count_tallies(tallies: Vec<(u16, PartitionStats<Self>)>) -> MineCountTallies;
}

macro_rules! impl_tally_count {
    ($(($ty:ty, $variant:ident)),+ $(,)?) => {
        $(
            impl TallyCount for $ty {
                #[inline]
                fn div_assign_u8(&mut self, divisor: u8) {
                    *self /= divisor as $ty;
                }

                #[inline]
                fn into_f64(self) -> f64 {
                    self as f64
                }

                #[inline]
                fn into_u128(self) -> u128 {
                    self as u128
                }

                #[inline]
                fn into_mine_count_tallies(
                    tallies: Vec<(u16, PartitionStats<Self>)>,
                ) -> MineCountTallies {
                    MineCountTallies::$variant(tallies)
                }
            }
        )+
    };
}

impl_tally_count!((u64, U64), (u128, U128));

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PartitionStats<T> {
    pub(crate) n: T,
    pub(crate) cell_mine_tally: IndexBox<UnknownIdx, T>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum MineCountTallies {
    U64(Vec<(u16, PartitionStats<u64>)>),
    U128(Vec<(u16, PartitionStats<u128>)>),
}

impl MineCountTallies {
    /// Returns the `(min, max)` mine count across all entries with non-zero solution counts,
    /// or `None` if no valid solution exists.
    pub(crate) fn mine_count_range(&self) -> Option<(u16, u16)> {
        match self {
            Self::U64(v) => {
                let mut iter = v.iter().filter(|(_, s)| s.n > 0).map(|(mc, _)| *mc);
                let first = iter.next()?;
                let last = iter.next_back().unwrap_or(first);
                Some((first, last))
            }
            Self::U128(v) => {
                let mut iter = v.iter().filter(|(_, s)| s.n > 0).map(|(mc, _)| *mc);
                let first = iter.next()?;
                let last = iter.next_back().unwrap_or(first);
                Some((first, last))
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::U64(v) => v.is_empty(),
            Self::U128(v) => v.is_empty(),
        }
    }

    #[cfg(test)]
    pub(crate) fn as_exact_u128(&self) -> Vec<(u16, PartitionStats<u128>)> {
        match self {
            Self::U64(v) => v
                .iter()
                .map(|(mc, stats)| {
                    (
                        *mc,
                        PartitionStats {
                            n: u128::from(stats.n),
                            cell_mine_tally: IndexBox::from(
                                stats
                                    .cell_mine_tally
                                    .iter()
                                    .map(|&t| u128::from(t))
                                    .collect::<Vec<_>>(),
                            ),
                        },
                    )
                })
                .collect(),
            Self::U128(v) => v.clone(),
        }
    }

    #[cfg(test)]
    pub(crate) fn get_u128(&self, mine_count: u16) -> Option<PartitionStats<u128>> {
        let exact = self.as_exact_u128();
        let idx = exact
            .binary_search_by_key(&mine_count, |(mc, _)| *mc)
            .ok()?;
        Some(exact.into_iter().nth(idx).unwrap().1)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PartitionStatsByMineCount {
    pub(crate) unknown_members: IndexBox<UnknownIdx, CellIdx>,
    pub(crate) stats_by_mine_count: MineCountTallies,
}

impl PartitionStatsByMineCount {
    fn visit_forced_cells_helper<T: TallyCount>(
        unknown_members: &IndexBox<UnknownIdx, CellIdx>,
        tallies: &[(u16, PartitionStats<T>)],
        mut visit: impl FnMut(CellIdx, CellValue),
    ) {
        if tallies.is_empty() {
            return;
        }

        'unknown: for (unknown_idx, &cell_idx) in unknown_members.enumerate_idx() {
            let mut is_cleared = true;
            let mut is_flagged = true;
            for (_, stats) in tallies {
                let tally = stats.cell_mine_tally[unknown_idx];
                is_cleared &= tally == T::from(0);
                is_flagged &= tally == stats.n;
                if !is_cleared && !is_flagged {
                    continue 'unknown;
                }
            }
            visit(
                cell_idx,
                if is_cleared {
                    CellValue::CLEARED
                } else {
                    CellValue::INF_MINE
                },
            );
        }
    }

    pub(crate) fn visit_forced_cells(&self, visit: impl FnMut(CellIdx, CellValue)) {
        match &self.stats_by_mine_count {
            U64(tallies) => Self::visit_forced_cells_helper(&self.unknown_members, tallies, visit),
            U128(tallies) => Self::visit_forced_cells_helper(&self.unknown_members, tallies, visit),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ForcedFlow {
    NoLeaf,
    FoundLeaf,
    Interrupted,
}

struct BitSetPartitionSolver<T: BitWord> {
    unsolved_buf: T::WordArray<UnsolvedCell<T>>,
    unsolved_len: u8,
    unknown_buf: T::WordArray<CellIdx>,
    unknown_len: u8,
    groups_locked: BitSet<T, GroupIdx>,
    opened_locked: BitSet<T, UnsolvedIdx>,
    unknown_groups_buf: T::WordArray<UnknownGroup>,
    group_count: u8,
    ordered_by_solutions: SolutionCountQueue<T>,
    solution_tallies: Vec<(u16, PartitionStats<T>)>,
    possible_safe_first: BitSet<T, UnknownIdx>,
    possible_mine_last: BitSet<T, UnknownIdx>,
    has_solution: bool,
    step_limit: u64,
    deadline: Option<Instant>,
    steps_done: u64,
    chunk_size: u64,
    budget_until_check: u64,
    timed_out: bool,
}

impl<T: BitWord + TallyCount> BitSetPartitionSolver<T> {
    #[inline]
    fn unsolved(&self, id: UnsolvedIdx) -> UnsolvedCell<T> {
        self.unsolved_buf.as_ref()[id.index()]
    }

    #[inline]
    fn unsolved_mut(&mut self, id: UnsolvedIdx) -> &mut UnsolvedCell<T> {
        &mut self.unsolved_buf.as_mut()[id.index()]
    }

    #[inline]
    fn group(&self, id: GroupIdx) -> UnknownGroup {
        self.unknown_groups_buf.as_ref()[id.index()]
    }

    #[inline]
    fn unknown_slice(&self) -> &[CellIdx] {
        &self.unknown_buf.as_ref()[..self.unknown_len as usize]
    }

    #[inline]
    fn groups_slice(&self) -> &[UnknownGroup] {
        &self.unknown_groups_buf.as_ref()[..self.group_count as usize]
    }

    #[inline]
    fn unsolved_slice(&self) -> &[UnsolvedCell<T>] {
        &self.unsolved_buf.as_ref()[..self.unsolved_len as usize]
    }

    /// Builds a stack-resident partition solver over `opened_members` (sorted in place for binary
    /// search lookup) and `unknown_members` (grouped by normalized opened-neighbor bitmask using
    /// `cells`, `offsets`, and bordered `width`).
    fn new(
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
        opened_members: &mut [CellIdx],
        unknown_members: &[CellIdx],
        prior_forced: &[(CellIdx, CellValue)],
    ) -> BitSetPartitionSolver<T> {
        debug_assert!(
            opened_members.len() <= T::BITS as usize && unknown_members.len() <= T::BITS as usize
        );

        // Sort opened_members in place so CellIdx -> UnsolvedIdx uses L1 binary search
        // without allocating a HashMap.
        opened_members.sort_unstable();

        // Sort unknown_members by normalized opened-neighbor signature on the stack so members
        // sharing the same opened neighbors become contiguous UnknownGroups with zero heap allocs.
        let mut unknown_with_id_buf = T::word_array((0u32, CellIdx::default()));
        let unknown_with_id = &mut unknown_with_id_buf.as_mut()[..unknown_members.len()];
        for (slot, &idx) in unknown_with_id.iter_mut().zip(unknown_members.iter()) {
            let opened_id = IndexedNeighbors {
                idx,
                neighbors: cells[idx].neighbors.opened(),
            }
            .normalized(width)
            .id();
            *slot = (opened_id, idx);
        }
        unknown_with_id.sort_unstable_by_key(|&(opened_id, _)| opened_id);

        let mut unknown_buf = T::word_array(CellIdx::default());
        let sorted_unknown = unknown_buf.as_mut();
        let mut unknown_groups_buf = T::word_array(UnknownGroup::default());
        let groups_slice = unknown_groups_buf.as_mut();
        let mut group_count = 0usize;
        let mut last_opened_id = 0u32;
        for (i, &(opened_id, idx)) in unknown_with_id.iter().enumerate() {
            sorted_unknown[i] = idx;
            if i == 0 || opened_id != last_opened_id {
                groups_slice[group_count] = UnknownGroup {
                    start: UnknownIdx::from_u8(i as u8),
                    len: 1,
                };
                group_count += 1;
                last_opened_id = opened_id;
            } else {
                groups_slice[group_count - 1].len += 1;
            }
        }

        let mut unsolved_buf = T::word_array(UnsolvedCell::default());
        let unsolved_slice = &mut unsolved_buf.as_mut()[..opened_members.len()];
        if prior_forced.is_empty() {
            for (slot, &opened_idx) in unsolved_slice.iter_mut().zip(opened_members.iter()) {
                let cell = cells[opened_idx];
                let remaining = cell.remaining_mines();
                let unknown_count = cell.neighbors.unknown().len();
                debug_assert!(
                    remaining > 0 && (remaining as u8) < unknown_count,
                    "partition opened cell must be unreduced and locally valid: remaining={remaining}, unknown_count={unknown_count}"
                );
                let remaining_mines = remaining as u8;
                let solution_count = choose(unknown_count, remaining_mines);

                *slot = UnsolvedCell {
                    idx: opened_idx,
                    unknown_groups: BitSet::ZERO,
                    opened_siblings: BitSet::ZERO,
                    remaining_mines,
                    solution_count,
                    unknown_count,
                };
            }
        } else {
            for (slot, &opened_idx) in unsolved_slice.iter_mut().zip(opened_members.iter()) {
                let cell = cells[opened_idx];
                *slot = UnsolvedCell {
                    idx: opened_idx,
                    unknown_groups: BitSet::ZERO,
                    opened_siblings: BitSet::ZERO,
                    remaining_mines: cell.remaining_mines() as u8,
                    solution_count: 0,
                    unknown_count: cell.neighbors.unknown().len(),
                };
            }
            for &(f_idx, f_val) in prior_forced {
                if cells[f_idx].value == f_val {
                    let add_mine = u8::from(f_val == CellValue::INF_MINE);
                    for opened_idx in f_idx.neighbor_iter(offsets, cells[f_idx].neighbors.opened())
                    {
                        let Ok(id) = opened_members.binary_search(&opened_idx) else {
                            continue;
                        };
                        unsolved_slice[id].unknown_count += 1;
                        unsolved_slice[id].remaining_mines += add_mine;
                    }
                }
            }
            for cell in unsolved_slice.iter_mut() {
                debug_assert!(
                    cell.remaining_mines > 0 && cell.remaining_mines < cell.unknown_count,
                    "partition opened cell must be unreduced and locally valid: remaining={}, unknown_count={}",
                    cell.remaining_mines,
                    cell.unknown_count,
                );
                cell.solution_count = choose(cell.unknown_count, cell.remaining_mines);
            }
        }

        // Populate unknown_groups and opened_siblings once per UnknownGroup representative instead
        // of repeating neighbor lookups for every unknown cell in the group.
        for (raw_g, group) in groups_slice[..group_count].iter().enumerate() {
            let group_idx = GroupIdx::from_u8(raw_g as u8);
            let rep_idx = sorted_unknown[group.start.index()];
            let mut group_opened = [UnsolvedIdx::default(); 8];
            let mut group_opened_len = 0usize;
            let mut group_opened_mask = BitSet::<T, UnsolvedIdx>::ZERO;

            for opened_idx in rep_idx.neighbor_iter(offsets, cells[rep_idx].neighbors.opened()) {
                let Ok(raw_id) = opened_members.binary_search(&opened_idx) else {
                    continue;
                };
                let id = UnsolvedIdx(raw_id as u8);
                group_opened[group_opened_len] = id;
                group_opened_len += 1;
                group_opened_mask.set_bit(id);
            }

            for &id in &group_opened[..group_opened_len] {
                unsolved_slice[id.index()].unknown_groups.set_bit(group_idx);
                unsolved_slice[id.index()].opened_siblings |= group_opened_mask;
            }
        }
        for (raw_id, cell) in unsolved_slice.iter_mut().enumerate() {
            cell.opened_siblings
                .clear_bit(UnsolvedIdx::from_u8(raw_id as u8));
        }

        let ordered_by_solutions = SolutionCountQueue::new(unsolved_slice);

        Self {
            groups_locked: BitSet::default(),
            opened_locked: BitSet::default(),
            unknown_buf,
            unknown_len: unknown_members.len() as u8,
            unsolved_buf,
            unsolved_len: opened_members.len() as u8,
            unknown_groups_buf,
            group_count: group_count as u8,
            solution_tallies: Vec::new(),
            possible_safe_first: BitSet::ZERO,
            possible_mine_last: BitSet::ZERO,
            has_solution: false,
            ordered_by_solutions,
            step_limit: u64::MAX,
            deadline: None,
            steps_done: 0,
            chunk_size: 0,
            budget_until_check: 0,
            timed_out: false,
        }
    }

    /// Refills the chunked hot-loop counter (`budget_until_check`) from `step_limit` and checks
    /// `deadline`. Returns `false` if steps or time are exhausted.
    #[cold]
    #[inline(never)]
    fn refill_budget(&mut self) -> bool {
        let elapsed_chunk = self.chunk_size - self.budget_until_check;
        self.steps_done += elapsed_chunk;
        self.step_limit -= elapsed_chunk;
        if self.step_limit == 0 {
            self.chunk_size = 0;
            self.budget_until_check = 0;
            return false;
        }
        if let Some(deadline) = self.deadline
            && Instant::now() >= deadline
        {
            self.chunk_size = 0;
            self.budget_until_check = 0;
            self.timed_out = true;
            return false;
        }
        let next_chunk = if self.deadline.is_some() {
            self.step_limit.min(DFS_CLOCK_CHECK_INTERVAL)
        } else {
            self.step_limit
        };
        self.chunk_size = next_chunk;
        self.budget_until_check = next_chunk;
        true
    }

    fn solve_partition<const LIMITED: bool>(
        &mut self,
        step_limit: u64,
        deadline: Option<Instant>,
    ) -> (Option<PartitionStatsByMineCount>, u64, bool) {
        self.step_limit = step_limit;
        self.deadline = deadline;
        self.steps_done = 0;
        self.chunk_size = 0;
        self.budget_until_check = 0;
        self.timed_out = false;
        let mut tallies = std::mem::take(&mut self.solution_tallies);
        tallies.reserve(5);
        #[cfg(feature = "debug")]
        {
            eprintln!("Solving partition:\n{self:#}");
        }
        let mut sink = TallySink {
            tallies: &mut tallies,
            unknown_len: self.unknown_len,
        };
        let complete = self
            .solve_helper::<LIMITED>(BitSet::ZERO, T::ONE, &mut sink)
            .is_continue();
        let steps_done = self.count_steps_done::<LIMITED>();
        self.solution_tallies = tallies;
        #[cfg(feature = "debug")]
        {
            eprintln!("Solved partition (complete={complete}, steps_done={steps_done}):\n{self:#}");
        }

        if !complete {
            self.solution_tallies.clear();
            return (None, steps_done, self.timed_out);
        }

        // distribute unknown_group mines
        let group_count = self.group_count as usize;
        for g_idx in 0..group_count {
            let group = self.unknown_groups_buf.as_ref()[g_idx];
            if group.len <= 1 {
                continue;
            }
            let range = group.range();
            for (
                _,
                PartitionStats {
                    cell_mine_tally, ..
                },
            ) in self.solution_tallies.iter_mut()
            {
                let mut tally = T::ZERO;
                for &mine_tally in &cell_mine_tally[range.clone()] {
                    tally += mine_tally;
                }
                tally.div_assign_u8(group.len);
                for mine_tally in &mut cell_mine_tally[range.clone()] {
                    *mine_tally = tally;
                }
            }
        }

        self.solution_tallies
            .sort_unstable_by_key(|(mine_count, _)| *mine_count);

        let unknown_members = IndexBox::<UnknownIdx, CellIdx>::from(self.unknown_slice());
        (
            Some(PartitionStatsByMineCount {
                unknown_members,
                stats_by_mine_count: T::into_mine_count_tallies(std::mem::take(
                    &mut self.solution_tallies,
                )),
            }),
            steps_done,
            self.timed_out,
        )
    }

    #[inline]
    fn count_steps_done<const LIMITED: bool>(&self) -> u64 {
        if LIMITED
            || cfg!(any(
                debug_assertions,
                test,
                feature = "debug",
                feature = "metrics"
            ))
        {
            self.steps_done + (self.chunk_size - self.budget_until_check)
        } else {
            0
        }
    }

    fn sample_partition<const LIMITED: bool>(
        &mut self,
        target_mines: u16,
        step_limit: u64,
        deadline: Option<Instant>,
        entropy: &mut impl EntropySource,
    ) -> (Result<Vec<CellIdx>, SolverError>, u64, bool) {
        self.step_limit = step_limit;
        self.deadline = deadline;
        self.steps_done = 0;
        self.chunk_size = 0;
        self.budget_until_check = 0;
        self.timed_out = false;
        let mut sink = SampleSink {
            target_mines: u32::from(target_mines),
            total_weight: 0,
            chosen: BitSet::ZERO,
            entropy,
        };
        let complete = self
            .solve_helper::<LIMITED>(BitSet::ZERO, T::ONE, &mut sink)
            .is_continue();
        let steps_done = self.count_steps_done::<LIMITED>();
        if sink.total_weight == 0 {
            let err = if complete {
                SolverError::Unsatisfiable
            } else {
                SolverError::BudgetExhausted
            };
            return (Err(err), steps_done, self.timed_out);
        }

        let chosen = sink.chosen;
        let mut mines = Vec::with_capacity(target_mines as usize);
        let unknown_slice = self.unknown_slice();
        let mut scratch = [CellIdx::from(0); 8];
        for raw_g in 0..self.group_count as usize {
            let group = self.unknown_groups_buf.as_ref()[raw_g];
            let k = (chosen & group.as_bitset()).len() as usize;
            if k == 0 {
                continue;
            }
            let start = group.start.index();
            let len = group.len as usize;
            scratch[..len].copy_from_slice(&unknown_slice[start..start + len]);
            let picked = crate::utils::sample_k_in_place(&mut scratch[..len], k, entropy);
            mines.extend_from_slice(picked);
        }
        (Ok(mines), steps_done, self.timed_out)
    }

    /// Runs witness-pruned DFS to identify all locally forced `CLEARED` / `INF_MINE` cells without
    /// enumerating redundant solutions once every unlocked group in a subtree is already decided.
    /// Returns `(Some(forced), steps_done, timed_out)` on completion, or `(None, steps_done,
    /// timed_out)` if interrupted by `step_limit` or `deadline`.
    fn solve_forced<const LIMITED: bool>(
        &mut self,
        step_limit: u64,
        deadline: Option<Instant>,
    ) -> (Option<Vec<(CellIdx, CellValue)>>, u64, bool) {
        self.step_limit = step_limit;
        self.deadline = deadline;
        self.steps_done = 0;
        self.chunk_size = 0;
        self.budget_until_check = 0;
        self.timed_out = false;
        self.has_solution = false;

        let mut possible_safe_first = BitSet::<T, UnknownIdx>::ZERO;
        let mut possible_mine_last = BitSet::<T, UnknownIdx>::ZERO;
        for group in self.groups_slice() {
            possible_safe_first.set_bit(group.start);
            possible_mine_last.set_bit(group.start.offset(group.len - 1));
        }
        self.possible_safe_first = possible_safe_first;
        self.possible_mine_last = possible_mine_last;

        let flow = self.solve_forced_helper::<LIMITED>(BitSet::ZERO, BitSet::ZERO);
        let steps_done = if LIMITED
            || cfg!(any(
                debug_assertions,
                test,
                feature = "debug",
                feature = "metrics"
            )) {
            self.steps_done + (self.chunk_size - self.budget_until_check)
        } else {
            0
        };
        if flow == ForcedFlow::Interrupted {
            return (None, steps_done, self.timed_out);
        }
        if !self.has_solution {
            return (Some(Vec::new()), steps_done, false);
        }

        let mut forced = Vec::new();
        if !(self.possible_safe_first | self.possible_mine_last).is_empty() {
            let unknown_slice = self.unknown_slice();
            for group in self.groups_slice() {
                let first = group.start;
                let last = group.start.offset(group.len - 1);
                if self.possible_safe_first.bit(first) {
                    for &cell_idx in &unknown_slice[first.index()..=last.index()] {
                        forced.push((cell_idx, CellValue::CLEARED));
                    }
                } else if self.possible_mine_last.bit(last) {
                    for &cell_idx in &unknown_slice[first.index()..=last.index()] {
                        forced.push((cell_idx, CellValue::INF_MINE));
                    }
                }
            }
        }
        (Some(forced), steps_done, false)
    }

    fn solve_forced_helper<const LIMITED: bool>(
        &mut self,
        mut mines: BitSet<T, UnknownIdx>,
        entry_locked_bits: BitSet<T, UnknownIdx>,
    ) -> ForcedFlow {
        let mut locked_empty = BitSet::<T, UnsolvedIdx>::ZERO;
        let (id, solution_count, unsolved, unknown_groups) = loop {
            if LIMITED {
                if self.budget_until_check == 0 && !self.refill_budget() {
                    for eid in locked_empty.iter() {
                        self.ordered_by_solutions.update(eid, 1);
                        self.opened_locked.clear_bit(eid);
                    }
                    return ForcedFlow::Interrupted;
                }
                self.budget_until_check -= 1;
            } else if cfg!(any(
                debug_assertions,
                test,
                feature = "debug",
                feature = "metrics"
            )) {
                self.steps_done += 1;
            }

            let Some(IndexedSolutionCount { id, solution_count }) =
                self.ordered_by_solutions.pop_min()
            else {
                self.has_solution = true;
                self.possible_safe_first &= !mines;
                self.possible_mine_last &= mines;
                for eid in locked_empty.iter() {
                    self.ordered_by_solutions.update(eid, 1);
                    self.opened_locked.clear_bit(eid);
                }
                return ForcedFlow::FoundLeaf;
            };

            self.opened_locked.set_bit(id);
            let unsolved = self.unsolved(id);
            let unknown_groups = unsolved.unknown_groups & !self.groups_locked;
            if unknown_groups.is_empty() {
                debug_assert_eq!(solution_count, 1);
                locked_empty.set_bit(id);
                continue;
            }
            break (id, solution_count, unsolved, unknown_groups);
        };

        self.groups_locked |= unknown_groups;
        let mut child_locked_bits = entry_locked_bits;
        for group_idx in unknown_groups.iter() {
            child_locked_bits |= self.group(group_idx).as_bitset();
        }

        let mut siblings_buf = [SiblingState::default(); 20];
        let sibling_count = self.snapshot_siblings(unsolved.opened_siblings, &mut siblings_buf);
        let siblings = &siblings_buf[..sibling_count];

        let remaining_mines = unsolved.remaining_mines;
        let flow = if solution_count == 1 {
            if remaining_mines != 0 {
                for group_idx in unknown_groups.iter() {
                    mines |= self.group(group_idx).as_bitset();
                }
            }
            self.process_unique_forced::<LIMITED>(
                siblings,
                unknown_groups,
                mines,
                child_locked_bits,
            )
        } else if unknown_groups.len() == 1 {
            let UnknownGroup { start, len } = self.group(unknown_groups.min_bit().unwrap());
            debug_assert!(remaining_mines < len);
            mines |= BitSet::range_mask(start, remaining_mines);
            self.process_unique_forced::<LIMITED>(
                siblings,
                unknown_groups,
                mines,
                child_locked_bits,
            )
        } else {
            let r = self.solve_multi_group_forced::<LIMITED>(
                siblings,
                unknown_groups,
                remaining_mines,
                mines,
                entry_locked_bits,
                child_locked_bits,
            );
            self.restore_siblings(siblings);
            r
        };

        self.groups_locked &= !unknown_groups;
        self.ordered_by_solutions.update(id, solution_count);
        self.opened_locked.clear_bit(id);
        for eid in locked_empty.iter() {
            self.ordered_by_solutions.update(eid, 1);
            self.opened_locked.clear_bit(eid);
        }
        flow
    }

    fn process_unique_forced<const LIMITED: bool>(
        &mut self,
        siblings: &[SiblingState],
        modified_groups: BitSet<T, GroupIdx>,
        mines: BitSet<T, UnknownIdx>,
        child_locked_bits: BitSet<T, UnknownIdx>,
    ) -> ForcedFlow {
        let mut applied = 0usize;
        for &s in siblings.iter() {
            let sibling_groups = self.unsolved(s.id).unknown_groups & modified_groups;
            let mut rem = s.remaining_mines;
            let mut unk = s.unknown_count;
            for unknown_group_idx in sibling_groups.iter() {
                let unknown_group = self.group(unknown_group_idx);
                let group_mine_count = (unknown_group.as_bitset() & mines).len();
                if group_mine_count > rem {
                    self.restore_siblings(&siblings[..applied]);
                    return ForcedFlow::NoLeaf;
                }
                rem -= group_mine_count;
                unk -= unknown_group.len;
            }
            if unk < rem {
                self.restore_siblings(&siblings[..applied]);
                return ForcedFlow::NoLeaf;
            }

            let new_solution_count = choose(unk, rem);
            let sibling = self.unsolved_mut(s.id);
            sibling.remaining_mines = rem;
            sibling.unknown_count = unk;
            sibling.solution_count = new_solution_count;
            if s.solution_count != new_solution_count {
                self.ordered_by_solutions.update(s.id, new_solution_count);
            }
            applied += 1;
        }
        let flow = self.solve_forced_helper::<LIMITED>(mines, child_locked_bits);
        self.restore_siblings(&siblings[..applied]);
        flow
    }

    fn solve_multi_group_forced<const LIMITED: bool>(
        &mut self,
        siblings: &[SiblingState],
        unknown_groups: BitSet<T, GroupIdx>,
        remaining_mines: u8,
        mines: BitSet<T, UnknownIdx>,
        entry_locked_bits: BitSet<T, UnknownIdx>,
        child_locked_bits: BitSet<T, UnknownIdx>,
    ) -> ForcedFlow {
        let mut groups = [UnknownGroup::default(); 9];
        let mut group_len = 0;
        for (i, group_idx) in unknown_groups.iter().enumerate() {
            group_len += 1;
            groups[i] = self.group(group_idx);
        }

        let mut suffix_caps = [0u8; 9];
        suffix_caps[group_len - 1] = 0;
        for i in (0..group_len - 1).rev() {
            suffix_caps[i] = suffix_caps[i + 1] + groups[i + 1].len;
        }

        let mut any_leaf = false;
        let res = Self::visit_group_assignments_forced(
            &groups[..group_len],
            &suffix_caps[..group_len],
            0,
            remaining_mines,
            mines,
            &mut |next_mines| match self.process_cell_forced::<LIMITED>(
                siblings,
                unknown_groups,
                next_mines,
                child_locked_bits,
            ) {
                ForcedFlow::Interrupted => ControlFlow::Break(ForcedFlow::Interrupted),
                ForcedFlow::NoLeaf => ControlFlow::Continue(()),
                ForcedFlow::FoundLeaf => {
                    any_leaf = true;
                    if ((self.possible_safe_first | self.possible_mine_last) & !entry_locked_bits)
                        .is_empty()
                    {
                        ControlFlow::Break(ForcedFlow::FoundLeaf)
                    } else {
                        ControlFlow::Continue(())
                    }
                }
            },
        );
        match res {
            ControlFlow::Break(flow) => flow,
            ControlFlow::Continue(()) => {
                if any_leaf {
                    ForcedFlow::FoundLeaf
                } else {
                    ForcedFlow::NoLeaf
                }
            }
        }
    }

    fn visit_group_assignments_forced(
        groups: &[UnknownGroup],
        suffix_cap: &[u8],
        j: usize,
        rem_mines: u8,
        cur_set: BitSet<T, UnknownIdx>,
        on_assignment: &mut impl FnMut(BitSet<T, UnknownIdx>) -> ControlFlow<ForcedFlow>,
    ) -> ControlFlow<ForcedFlow> {
        if j == groups.len() {
            return on_assignment(cur_set);
        }
        let UnknownGroup { start, len } = groups[j];
        let min_c = rem_mines.saturating_sub(suffix_cap[j]);
        let max_c = rem_mines.min(len);
        for c in min_c..=max_c {
            let next_set = cur_set | BitSet::range_mask(start, c);
            Self::visit_group_assignments_forced(
                groups,
                suffix_cap,
                j + 1,
                rem_mines - c,
                next_set,
                on_assignment,
            )?;
        }
        ControlFlow::Continue(())
    }

    fn process_cell_forced<const LIMITED: bool>(
        &mut self,
        siblings: &[SiblingState],
        modified_groups: BitSet<T, GroupIdx>,
        mines: BitSet<T, UnknownIdx>,
        child_locked_bits: BitSet<T, UnknownIdx>,
    ) -> ForcedFlow {
        for &s in siblings.iter() {
            let sibling_groups = self.unsolved(s.id).unknown_groups & modified_groups;
            let mut rem = s.remaining_mines;
            let mut unk = s.unknown_count;
            for unknown_group_idx in sibling_groups.iter() {
                let unknown_group = self.group(unknown_group_idx);
                let group_mine_count = (unknown_group.as_bitset() & mines).len();
                if group_mine_count > rem {
                    return ForcedFlow::NoLeaf;
                }
                rem -= group_mine_count;
                unk -= unknown_group.len;
            }
            if unk < rem {
                return ForcedFlow::NoLeaf;
            }

            let new_solution_count = choose(unk, rem);
            let sibling = self.unsolved_mut(s.id);
            let old_solution_count = sibling.solution_count;
            sibling.remaining_mines = rem;
            sibling.unknown_count = unk;
            sibling.solution_count = new_solution_count;
            if old_solution_count != new_solution_count {
                self.ordered_by_solutions.update(s.id, new_solution_count);
            }
        }
        self.solve_forced_helper::<LIMITED>(mines, child_locked_bits)
    }

    /// Recursive branch-and-bound DFS over `ordered_by_solutions`:
    /// - `mines`: bitset choosing canonical leading elements within each fixed `UnknownGroup`.
    /// - `multiplier`: product of `C(group_len, k)` ways indistinguishable choices map to `mines`.
    ///
    /// Returns `Break(())` if the budget (`step_limit` or `deadline`) expires (`LIMITED == true`).
    fn solve_helper<const LIMITED: bool>(
        &mut self,
        mut mines: BitSet<T, UnknownIdx>,
        multiplier: T,
        sink: &mut impl LeafSink<T>,
    ) -> ControlFlow<()> {
        if mines.len() as u32 > sink.max_mines() {
            return ControlFlow::Continue(());
        }
        let mut locked_empty = BitSet::<T, UnsolvedIdx>::ZERO;
        let (id, solution_count, unsolved, unknown_groups) = loop {
            if LIMITED {
                if self.budget_until_check == 0 && !self.refill_budget() {
                    for eid in locked_empty.iter() {
                        self.ordered_by_solutions.update(eid, 1);
                        self.opened_locked.clear_bit(eid);
                    }
                    return ControlFlow::Break(());
                }
                self.budget_until_check -= 1;
            } else if cfg!(any(
                debug_assertions,
                test,
                feature = "debug",
                feature = "metrics"
            )) {
                self.steps_done += 1;
            }

            let Some(IndexedSolutionCount { id, solution_count }) =
                self.ordered_by_solutions.pop_min()
            else {
                sink.record(multiplier, mines);
                for eid in locked_empty.iter() {
                    self.ordered_by_solutions.update(eid, 1);
                    self.opened_locked.clear_bit(eid);
                }
                return ControlFlow::Continue(());
            };

            #[cfg(feature = "debug")]
            {
                eprintln!(
                    "Solving - pop opened: id: {id}, multiplier: {multiplier}, mines: {mines}"
                );
            }
            self.opened_locked.set_bit(id);

            let unsolved = self.unsolved(id);
            let unknown_groups = unsolved.unknown_groups & !self.groups_locked;
            if unknown_groups.is_empty() {
                debug_assert_eq!(solution_count, 1);
                locked_empty.set_bit(id);
                continue;
            }
            break (id, solution_count, unsolved, unknown_groups);
        };

        self.groups_locked |= unknown_groups;

        let mut siblings_buf = [SiblingState::default(); 20];
        let sibling_count = self.snapshot_siblings(unsolved.opened_siblings, &mut siblings_buf);
        let siblings = &siblings_buf[..sibling_count];

        let remaining_mines = unsolved.remaining_mines;
        if solution_count == 1 {
            // fast path for solved cells: assign all remaining unknown_groups uniformly
            if remaining_mines != 0 {
                for group_idx in unknown_groups.iter() {
                    mines |= self.group(group_idx).as_bitset();
                }
            }
            self.process_unique_solution::<LIMITED>(
                siblings,
                unknown_groups,
                mines,
                multiplier,
                sink,
            )?;
        } else if unknown_groups.len() == 1 {
            // single group: directly place the remaining mines into the one group
            let UnknownGroup { start, len } = self.group(unknown_groups.min_bit().unwrap());
            debug_assert!(remaining_mines < len);
            mines |= BitSet::range_mask(start, remaining_mines);
            self.process_unique_solution::<LIMITED>(
                siblings,
                unknown_groups,
                mines,
                multiplier * T::from(solution_count),
                sink,
            )?;
        } else {
            self.solve_multi_group_cell::<LIMITED>(
                siblings,
                unknown_groups,
                remaining_mines,
                mines,
                multiplier,
                sink,
            )?;
            self.restore_siblings(siblings);
        }

        self.groups_locked &= !unknown_groups;
        self.ordered_by_solutions.update(id, solution_count);
        self.opened_locked.clear_bit(id);
        for eid in locked_empty.iter() {
            self.ordered_by_solutions.update(eid, 1);
            self.opened_locked.clear_bit(eid);
        }
        ControlFlow::Continue(())
    }

    /// Snapshots unlocked sibling states into `out` for fast restoration after backtracking.
    fn snapshot_siblings(
        &self,
        opened_siblings: BitSet<T, UnsolvedIdx>,
        out: &mut [SiblingState; 20],
    ) -> usize {
        let mut count = 0;
        for sibling_idx in (opened_siblings & !self.opened_locked).iter() {
            let sibling = self.unsolved(sibling_idx);
            out[count] = SiblingState {
                id: sibling_idx,
                remaining_mines: sibling.remaining_mines,
                unknown_count: sibling.unknown_count,
                solution_count: sibling.solution_count,
            };
            count += 1;
        }
        count
    }

    /// Restores sibling cell states and queue buckets from a prior snapshot.
    fn restore_siblings(&mut self, siblings: &[SiblingState]) {
        for &s in siblings {
            let sibling = self.unsolved_mut(s.id);
            let old_solution_count = sibling.solution_count;
            sibling.remaining_mines = s.remaining_mines;
            sibling.unknown_count = s.unknown_count;
            sibling.solution_count = s.solution_count;
            if s.solution_count != old_solution_count {
                self.ordered_by_solutions.update(s.id, s.solution_count);
            }
        }
    }

    /// Enumerates mine distributions across multiple unlocked groups for a cell, updating
    /// `siblings` on each valid branch (`LIMITED` toggles step-budget checks).
    fn solve_multi_group_cell<const LIMITED: bool>(
        &mut self,
        siblings: &[SiblingState],
        unknown_groups: BitSet<T, GroupIdx>,
        remaining_mines: u8,
        mines: BitSet<T, UnknownIdx>,
        multiplier: T,
        sink: &mut impl LeafSink<T>,
    ) -> ControlFlow<()> {
        let mut groups = [UnknownGroup::default(); 9];
        let mut group_len = 0;
        for (i, group_idx) in unknown_groups.iter().enumerate() {
            group_len += 1;
            groups[i] = self.group(group_idx);
        }

        // Precompute suffix capacities: how many mines fit in groups `i + 1..group_len`.
        let mut suffix_caps = [0u8; 9];
        suffix_caps[group_len - 1] = 0;
        for i in (0..group_len - 1).rev() {
            suffix_caps[i] = suffix_caps[i + 1] + groups[i + 1].len;
        }

        Self::visit_group_assignments(
            &groups[..group_len],
            &suffix_caps[..group_len],
            0,
            remaining_mines,
            mines,
            multiplier,
            &mut |mines, multiplier: T| {
                self.process_cell_solution::<LIMITED>(
                    siblings,
                    unknown_groups,
                    mines,
                    multiplier,
                    sink,
                )
            },
        )
    }

    /// Backtracks all valid distributions of `rem_mines` across `groups[j..]`:
    /// - `groups`: unlocked sibling groups `(start, len)` for the active opened cell (`len <= 8`).
    /// - `suffix_cap`: max mines capacity of `groups[k + 1..]` for suffix pruning.
    /// - `j`: current group index; when `j == groups.len()`, invokes `on_assignment(cur_set,
    ///   cur_mult)`.
    /// - `cur_set` / `cur_mult`: accumulated canonical mine bitset and combinatorial multiplicity.
    fn visit_group_assignments(
        groups: &[UnknownGroup],
        suffix_cap: &[u8],
        j: usize,
        rem_mines: u8,
        cur_set: BitSet<T, UnknownIdx>,
        cur_mult: T,
        on_assignment: &mut impl FnMut(BitSet<T, UnknownIdx>, T) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        #[cfg(feature = "debug")]
        {
            eprintln!("Visiting group assignments:");
            eprintln!(
                "  groups: [{}],",
                groups
                    .iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            eprintln!(
                "  suffix_caps: [{}],",
                suffix_cap
                    .iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            eprintln!("  j: {j},");
            eprintln!("  rem_mines: {rem_mines},");
            eprintln!("  cur_set: {cur_set},");
            eprintln!("  cur_mult: {cur_mult}");
        }
        if j == groups.len() {
            return on_assignment(cur_set, cur_mult);
        }
        let UnknownGroup { start, len } = groups[j];
        let min_c = rem_mines.saturating_sub(suffix_cap[j]);
        let max_c = rem_mines.min(len);
        for c in min_c..=max_c {
            // Set first `c` bits starting at `start` (for len <= 8; or read precomputed prefix[c])
            let next_set = cur_set | BitSet::range_mask(start, c);
            Self::visit_group_assignments(
                groups,
                suffix_cap,
                j + 1,
                rem_mines - c,
                next_set,
                cur_mult * T::from(choose(len, c)),
                on_assignment,
            )?;
        }
        ControlFlow::Continue(())
    }

    /// Applies a single fixed assignment to `siblings`, rolling back only the prefix actually
    /// mutated before returning (including on early contradiction).
    fn process_unique_solution<const LIMITED: bool>(
        &mut self,
        siblings: &[SiblingState],
        modified_groups: BitSet<T, GroupIdx>,
        mines: BitSet<T, UnknownIdx>,
        multiplier: T,
        sink: &mut impl LeafSink<T>,
    ) -> ControlFlow<()> {
        let mut applied = 0usize;
        for &s in siblings.iter() {
            let sibling_groups = self.unsolved(s.id).unknown_groups & modified_groups;
            let mut rem = s.remaining_mines;
            let mut unk = s.unknown_count;
            for unknown_group_idx in sibling_groups.iter() {
                let unknown_group = self.group(unknown_group_idx);
                let group_mine_count = (unknown_group.as_bitset() & mines).len();
                if group_mine_count > rem {
                    self.restore_siblings(&siblings[..applied]);
                    return ControlFlow::Continue(());
                }
                rem -= group_mine_count;
                unk -= unknown_group.len;
            }
            if unk < rem {
                self.restore_siblings(&siblings[..applied]);
                return ControlFlow::Continue(());
            }

            let new_solution_count = choose(unk, rem);
            let sibling = self.unsolved_mut(s.id);
            sibling.remaining_mines = rem;
            sibling.unknown_count = unk;
            sibling.solution_count = new_solution_count;
            if s.solution_count != new_solution_count {
                self.ordered_by_solutions.update(s.id, new_solution_count);
            }
            applied += 1;
        }
        let flow = self.solve_helper::<LIMITED>(mines, multiplier, sink);
        self.restore_siblings(&siblings[..applied]);
        flow
    }

    /// Applies `mines` over `modified_groups` to all `siblings` before recursing into
    /// `solve_helper`, returning immediately on contradiction (parent calls `restore_siblings`).
    fn process_cell_solution<const LIMITED: bool>(
        &mut self,
        siblings: &[SiblingState],
        modified_groups: BitSet<T, GroupIdx>,
        mines: BitSet<T, UnknownIdx>,
        multiplier: T,
        sink: &mut impl LeafSink<T>,
    ) -> ControlFlow<()> {
        for &s in siblings.iter() {
            let sibling_groups = self.unsolved(s.id).unknown_groups & modified_groups;
            let mut rem = s.remaining_mines;
            let mut unk = s.unknown_count;
            for unknown_group_idx in sibling_groups.iter() {
                let unknown_group = self.group(unknown_group_idx);
                let group_mine_count = (unknown_group.as_bitset() & mines).len();
                if group_mine_count > rem {
                    // too many mines - this is an invalid path
                    return ControlFlow::Continue(());
                }
                rem -= group_mine_count;
                unk -= unknown_group.len;
            }
            if unk < rem {
                // not enough spaces for remaining mines - invalid path
                return ControlFlow::Continue(());
            }

            let new_solution_count = choose(unk, rem);
            let sibling = self.unsolved_mut(s.id);
            let old_solution_count = sibling.solution_count;
            sibling.remaining_mines = rem;
            sibling.unknown_count = unk;
            sibling.solution_count = new_solution_count;
            if old_solution_count != new_solution_count {
                self.ordered_by_solutions.update(s.id, new_solution_count);
            }
        }
        self.solve_helper::<LIMITED>(mines, multiplier, sink)
    }
}

trait LeafSink<T: BitWord> {
    fn max_mines(&self) -> u32;
    fn record(&mut self, count: T, mines: BitSet<T, UnknownIdx>);
}

struct TallySink<'a, T: BitWord> {
    tallies: &'a mut Vec<(u16, PartitionStats<T>)>,
    unknown_len: u8,
}

impl<T: BitWord + TallyCount> LeafSink<T> for TallySink<'_, T> {
    #[inline]
    fn max_mines(&self) -> u32 {
        u32::MAX
    }

    fn record(&mut self, count: T, mines: BitSet<T, UnknownIdx>) {
        let mine_count = mines.len() as u16;
        #[cfg(feature = "debug")]
        {
            eprintln!(
                "Recording tally: count: {count}, mine_count: {mine_count}, mines: {}",
                mines
            );
        }

        let tallies = self
            .tallies
            .iter_mut()
            .find(|(mc, _)| *mc == mine_count)
            .map(|(_, tallies)| tallies);
        let tallies = if let Some(tallies) = tallies {
            tallies
        } else {
            self.tallies.push((
                mine_count,
                PartitionStats {
                    n: T::ZERO,
                    cell_mine_tally: IndexBox::filled(T::ZERO, self.unknown_len as usize),
                },
            ));
            &mut self.tallies.last_mut().unwrap().1
        };

        tallies.n += count;
        for i in mines.iter() {
            tallies.cell_mine_tally[i] += count;
        }
    }
}

struct SampleSink<'a, T: BitWord, E: EntropySource> {
    target_mines: u32,
    total_weight: u128,
    chosen: BitSet<T, UnknownIdx>,
    entropy: &'a mut E,
}

impl<T: BitWord + TallyCount, E: EntropySource> LeafSink<T> for SampleSink<'_, T, E> {
    #[inline]
    fn max_mines(&self) -> u32 {
        self.target_mines
    }

    fn record(&mut self, count: T, mines: BitSet<T, UnknownIdx>) {
        if mines.len() as u32 != self.target_mines {
            return;
        }
        let w = count.into_u128();
        self.total_weight = self.total_weight.saturating_add(w);
        if crate::utils::next_u128_below(self.entropy, self.total_weight) < w {
            self.chosen = mines;
        }
    }
}

impl<T: BitWord + TallyCount> Display for BitSetPartitionSolver<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let spacer = if f.alternate() { "\n    " } else { " " };
        let spacer2 = if f.alternate() { "\n      " } else { " " };
        let spacer3 = if f.alternate() { "\n        " } else { " " };
        write!(f, "BitSetPartitionSolver {{")?;
        write!(
            f,
            "{spacer}unknown_members: [{}],",
            self.unknown_slice()
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )?;
        write!(f, "{spacer}groups_locked: {},", self.groups_locked)?;
        write!(f, "{spacer}opened_locked: {},", self.opened_locked)?;
        write!(
            f,
            "{spacer}unknown_groups: [{}],",
            self.groups_slice()
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )?;
        write!(f, "{spacer}ordered_by_solutions: [")?;
        for IndexedSolutionCount { id, solution_count } in self.ordered_by_solutions.iter() {
            write!(f, "{spacer2}{id}: {solution_count},")?;
        }
        write!(f, "{spacer}],")?;
        write!(f, "{spacer}unsolved: [")?;
        for (i, unsolved) in self.unsolved_slice().iter().enumerate() {
            write!(f, "{spacer2}{i}: {unsolved},")?;
        }
        write!(f, "{spacer}],")?;
        write!(f, "{spacer}solution_tallies: [")?;
        for (mine_count, solver_partition_stats) in self.solution_tallies.iter() {
            write!(
                f,
                "{spacer2}mine_count: {mine_count} (total count: {}): [",
                solver_partition_stats.n
            )?;
            for (i, tally) in solver_partition_stats.cell_mine_tally.enumerate_idx() {
                write!(f, "{spacer3}{i}: {tally}")?;
            }
            write!(f, "{spacer2}],")?;
        }
        write!(f, "{spacer}],")?;
        if f.alternate() {
            writeln!(f)?;
        }
        write!(f, "}}")
    }
}

#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct UnsolvedCell<T> {
    idx: CellIdx,
    remaining_mines: u8,
    unknown_groups: BitSet<T, GroupIdx>,
    opened_siblings: BitSet<T, UnsolvedIdx>,
    solution_count: u8,
    unknown_count: u8,
}

impl<T: BitWord> UnsolvedCell<T> {
    pub(crate) fn solution_count(&self) -> u8 {
        self.solution_count
    }

    #[cfg(test)]
    pub(crate) fn with_solution_count(solution_count: u8) -> Self {
        Self {
            solution_count,
            ..Self::default()
        }
    }
}

impl<T: BitWord> Display for UnsolvedCell<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{{")?;
        write!(f, "idx: {}, ", self.idx)?;
        write!(f, "remaining_mines: {}, ", self.remaining_mines)?;
        write!(f, "unknown_count: {}, ", self.unknown_count)?;
        write!(f, "unknown_groups: {}, ", self.unknown_groups)?;
        write!(f, "opened_siblings: {}, ", self.opened_siblings)?;
        write!(f, "solution_count: {}", self.solution_count)?;
        write!(f, "}}")
    }
}

#[derive(Debug, Default, Copy, Clone)]
struct SiblingState {
    id: UnsolvedIdx,
    remaining_mines: u8,
    unknown_count: u8,
    solution_count: u8,
}

#[derive(Debug, Default, Clone, Copy)]
struct UnknownGroup {
    start: UnknownIdx,
    len: u8,
}

impl UnknownGroup {
    #[inline]
    fn as_bitset<T: BitWord>(&self) -> BitSet<T, UnknownIdx> {
        BitSet::range_mask(self.start, self.len)
    }

    #[inline]
    fn range(&self) -> Range<UnknownIdx> {
        self.start..self.start.offset(self.len)
    }
}

impl Display for UnknownGroup {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{{start: {}, len: {}}}", self.start, self.len)
    }
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct PartitionId(u16);

impl PartitionId {
    pub(crate) const ZERO: PartitionId = PartitionId(0);
    pub(crate) const ONE: PartitionId = PartitionId(1);
    #[cfg(test)]
    pub(crate) const MAX: PartitionId = PartitionId(u16::MAX);
    pub(crate) const COMPACT_THRESHOLD: PartitionId = PartitionId(u16::MAX >> 1);

    #[inline]
    #[must_use]
    pub(crate) fn inc(&self) -> PartitionId {
        PartitionId(
            self.0
                .checked_add(1)
                .expect("PartitionId overflow: too many partitions"),
        )
    }

    #[inline]
    #[must_use]
    pub(crate) fn val(&self) -> u16 {
        self.0
    }
}

impl Index<CellIdx> for [PartitionId] {
    type Output = PartitionId;

    #[inline]
    fn index(&self, index: CellIdx) -> &Self::Output {
        &self[index.val() as usize]
    }
}

impl IndexMut<CellIdx> for [PartitionId] {
    #[inline]
    fn index_mut(&mut self, index: CellIdx) -> &mut Self::Output {
        &mut self[index.val() as usize]
    }
}

/// Dense slot table of active [`Partition`]s keyed by [`PartitionId`], avoiding hashing and
/// bucket allocations in partition creation, desolving, and solving.
#[derive(Debug, Default, Clone)]
pub(crate) struct PartitionMap {
    slots: Vec<Option<Partition>>,
    len: usize,
}

impl PartitionMap {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn slots_len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        self.len = 0;
    }

    #[inline]
    pub(crate) fn get(&self, pid: &PartitionId) -> Option<&Partition> {
        self.slots.get(pid.0 as usize)?.as_ref()
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, pid: &PartitionId) -> Option<&mut Partition> {
        self.slots.get_mut(pid.0 as usize)?.as_mut()
    }

    #[inline]
    pub(crate) fn insert(&mut self, pid: PartitionId, partition: Partition) {
        let idx = pid.0 as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, || None);
        }
        if self.slots[idx].replace(partition).is_none() {
            self.len += 1;
        }
    }

    #[inline]
    pub(crate) fn remove(&mut self, pid: &PartitionId) -> Option<Partition> {
        let slot = self.slots.get_mut(pid.0 as usize)?;
        let removed = slot.take()?;
        self.len -= 1;
        Some(removed)
    }

    #[inline]
    pub(crate) fn values(&self) -> impl Iterator<Item = &Partition> {
        self.slots.iter().filter_map(Option::as_ref)
    }

    #[inline]
    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut Partition> {
        self.slots.iter_mut().filter_map(Option::as_mut)
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn keys(&self) -> impl Iterator<Item = PartitionId> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.as_ref().map(|_| PartitionId(i as u16)))
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (PartitionId, &Partition)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.as_ref().map(|p| (PartitionId(i as u16), p)))
    }

    #[inline]
    pub(crate) fn drain(&mut self) -> impl Iterator<Item = (PartitionId, Partition)> + '_ {
        self.len = 0;
        self.slots
            .drain(..)
            .enumerate()
            .filter_map(|(i, p)| p.map(|p| (PartitionId(i as u16), p)))
    }
}

impl Index<&PartitionId> for PartitionMap {
    type Output = Partition;

    #[inline]
    fn index(&self, pid: &PartitionId) -> &Self::Output {
        self.slots[pid.0 as usize]
            .as_ref()
            .expect("no Partition entry found for PartitionId")
    }
}

impl<'a> IntoIterator for &'a PartitionMap {
    type Item = (PartitionId, &'a Partition);
    type IntoIter = std::iter::FilterMap<
        std::iter::Enumerate<std::slice::Iter<'a, Option<Partition>>>,
        fn((usize, &'a Option<Partition>)) -> Option<(PartitionId, &'a Partition)>,
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.as_ref().map(|p| (PartitionId(i as u16), p)))
    }
}

impl Display for PartitionId {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        CellValue, MineField, Point, SolveDepth, SolveOptions,
        cell::{CellIdx, FlagMask, IndexedCell},
        options::SolveBudget,
        partition::PartitionId,
    };

    #[test]
    fn test_partition_id_ops() {
        let mut pid = PartitionId::ZERO;
        assert_eq!(pid.to_string(), "0");
        pid = pid.inc();
        assert_eq!(pid, PartitionId(1));
        pid.0 = PartitionId::COMPACT_THRESHOLD.0;
        assert_eq!(pid, PartitionId::COMPACT_THRESHOLD);
        assert_eq!(PartitionId::COMPACT_THRESHOLD.0, u16::MAX >> 1);

        let overflow = std::panic::catch_unwind(|| {
            let max_pid = PartitionId::MAX;
            _ = max_pid.inc();
        });
        assert!(overflow.is_err());
    }

    #[test]
    fn test_compact_partition_ids() {
        let spec = "1...1
                    .....
                    1...1";
        let mut field = MineField::from_spec(spec);
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert!(!field.partitions.is_empty());
        let orig_partition_count = field.partitions.len();

        // Artificially elevate next_partition_id to u16::MAX
        field.next_partition_id = PartitionId::MAX;
        // Inject an obsolete cell partition_id that is NOT in field.partitions
        field.set_partition_id(
            CellIdx::from(9),
            PartitionId(PartitionId::COMPACT_THRESHOLD.0 + 155),
        );

        field.compact_partition();

        assert_eq!(field.partitions.len(), orig_partition_count);
        assert_eq!(field.next_partition_id.0, orig_partition_count as u16 + 1);
        // Dangling partition ID on cell 9 was reset
        assert_eq!(field.partition_ids[9].0, 0);

        // All active partition members have IDs <= orig_partition_count
        for pid in field.partitions.keys() {
            assert!(pid.0 <= orig_partition_count as u16);
        }

        // Sparse slots exceeding the gap-ratio threshold also trigger compaction cleanly.
        field.partitions.insert(
            PartitionId(600),
            super::Partition::new([CellIdx::from(0)], []),
        );
        assert!(field.partitions.remove(&PartitionId(600)).is_some());
        assert!(field.partitions.slots_len() > 512);
        field.apply_updates();
        assert!(field.partitions.slots_len() <= orig_partition_count + 1);

        // Solving further when next_partition_id > COMPACT_THRESHOLD automatically triggers
        // compaction.
        field.next_partition_id = PartitionId(PartitionId::COMPACT_THRESHOLD.0 + 911);
        field
            .set_cell(crate::Cell {
                point: Point { x: 0, y: 1 },
                value: CellValue::Opened(2),
            })
            .unwrap();
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
        build_partitions_after_basic(&mut field);

        assert_eq!(field.next_partition_id.0, orig_partition_count as u16 + 2);
    }

    /// Exhaustive oracle over all `2^U` mine assignments for a partition, returning
    /// `(mine_count -> (n, cell_mine_tally))` keyed by `CellIdx`.
    fn oracle_solve_partition(
        field: &MineField,
        opened_members: &[CellIdx],
        unknown_members: &[CellIdx],
    ) -> std::collections::BTreeMap<u16, (u128, std::collections::HashMap<CellIdx, u128>)> {
        use std::collections::{BTreeMap, HashMap};

        let u = unknown_members.len();
        assert!(u <= 20, "oracle is only intended for small partitions");
        let unknown_pos: HashMap<_, _> = unknown_members
            .iter()
            .enumerate()
            .map(|(i, &idx)| (idx, i))
            .collect();

        let constraints: Vec<(u32, u8)> = opened_members
            .iter()
            .map(|&opened_idx| {
                let cell = field.cells[opened_idx];
                let missing = cell.remaining_mines() as u8;
                let mut mask = 0u32;
                for n_idx in
                    opened_idx.neighbor_iter(&field.neighbor_offsets, cell.neighbors.unknown())
                {
                    mask |= 1u32 << unknown_pos[&n_idx];
                }
                (mask, missing)
            })
            .collect();

        let mut expected: BTreeMap<u16, (u128, HashMap<CellIdx, u128>)> = BTreeMap::new();
        for assign in 0u32..(1u32 << u) {
            if constraints
                .iter()
                .all(|&(mask, target)| (assign & mask).count_ones() as u8 == target)
            {
                let mc = assign.count_ones() as u16;
                let entry = expected.entry(mc).or_insert_with(|| {
                    (0, unknown_members.iter().map(|&idx| (idx, 0u128)).collect())
                });
                entry.0 += 1;
                for (bit, &idx) in unknown_members.iter().enumerate() {
                    if (assign >> bit) & 1 != 0 {
                        *entry.1.get_mut(&idx).unwrap() += 1;
                    }
                }
            }
        }
        expected
    }

    /// Materializes `Basic`-reduced partitions without running `Pair` so `BitSetPartitionSolver`
    /// tests can exercise partition patterns that `Pair` would otherwise solve beforehand.
    fn build_partitions_after_basic(field: &mut MineField) {
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
        while let Some(IndexedCell { idx, cell }) = field.subset_queue.pop(&mut field.cells) {
            if cell.value.is_opened()
                && (!cell.neighbors.unknown().is_empty()
                    || cell.flags.is_marked_mask(FlagMask::IN_PARTITION.mask()))
            {
                field.partition_dirty_queue.push(&mut field.cells, idx);
            }
        }
        field.partition();
    }

    fn assert_partition_matches_oracle(field: &mut MineField) {
        use std::collections::{BTreeMap, HashSet};

        build_partitions_after_basic(field);
        let mut partitions = std::mem::take(&mut field.partitions);
        assert!(
            !partitions.is_empty(),
            "expected at least one unsolved partition on board:\n{field}"
        );

        for partition in partitions.values_mut() {
            let opened: Vec<_> = partition.opened_members().collect();
            let unknown: Vec<_> = partition.unknown_members().collect();
            let expected = oracle_solve_partition(field, &opened, &unknown);

            let mut forced_only_clone = partition.clone();
            let mut forced_budget = SolveBudget::unlimited();
            let (super::PartitionForcedOutcome::SolvedForced(forced_slice), _) = forced_only_clone
                .solve_forced_with_budget(
                    &field.cells,
                    &field.neighbor_offsets,
                    field.width_with_border,
                    &mut forced_budget,
                )
            else {
                panic!("expected SolvedForced outcome");
            };
            let mut actual_forced = forced_slice.to_vec();
            actual_forced.sort_unstable_by_key(|&(idx, _)| idx);

            let stats = partition.solve(
                &field.cells,
                &field.neighbor_offsets,
                field.width_with_border,
            );
            let mut expected_forced = Vec::new();
            stats.visit_forced_cells(|idx, v| expected_forced.push((idx, v)));
            expected_forced.sort_unstable_by_key(|&(idx, _)| idx);
            assert_eq!(
                actual_forced, expected_forced,
                "witness-pruned forced cells mismatch on board:\n{field}"
            );

            let solver_unknown_set: HashSet<_> = stats.unknown_members.iter().copied().collect();
            let part_unknown_set: HashSet<_> = unknown.iter().copied().collect();
            assert_eq!(stats.unknown_members.len(), unknown.len());
            assert_eq!(solver_unknown_set, part_unknown_set);

            let mut actual: BTreeMap<u16, (u128, std::collections::HashMap<_, u128>)> =
                BTreeMap::new();
            let mut prev_mc = None;
            for (mc, pstats) in stats.stats_by_mine_count.as_exact_u128() {
                if let Some(prev) = prev_mc {
                    assert!(prev < mc, "stats_by_mine_count must be strictly sorted");
                }
                prev_mc = Some(mc);
                assert!(
                    pstats.n > 0,
                    "zero-solution mine count bucket must not be recorded"
                );
                assert_eq!(pstats.cell_mine_tally.len(), stats.unknown_members.len());
                let tallies = stats
                    .unknown_members
                    .iter()
                    .copied()
                    .zip(pstats.cell_mine_tally.iter().copied())
                    .collect();
                actual.insert(mc, (pstats.n, tallies));
            }

            assert_eq!(actual, expected, "mismatch on board:\n{field}");
        }

        field.partitions = partitions;
    }

    #[test]
    fn test_bitset_partition_solver_matches_oracle_across_patterns() {
        let specs = [
            // Single opened cell touching a size-3 unknown group
            "1.
             ..",
            // Two coupled opened cells forming a size-2 group and a size-5 group
            "1..
             .2.
             ...",
            // Single shared pair + wing
            "11.
             ...",
            // 1-2-1 edge frontier (single unique solution at 2 mines, unforced per-cell)
            "121
             ...",
            // 1-2-2-1 edge frontier
            "1221
             ....",
            // Multiple valid mine counts & unknown equivalence groups (corners + interior)
            "1...1
             .....
             1...1",
            // Asymmetric multi-group L/pocket with multiple valid mine counts
            "12.
             1..
             ...",
            // Interior wall breaking symmetry + known pre-flagged mine
            "1@2.
             ..*.
             ....",
            // 3x3 ring around a center unknown, multiple mine counts (1, 2, 3, ...)
            ".1.
             1.1
             .1.",
            // Larger diamond frontier (12+ unknowns) with 1/2/3 constraints
            "..1..
             .121.
             12.21
             .121.
             ..1..",
        ];

        for spec in specs {
            let mut field = MineField::from_spec(spec);
            assert_partition_matches_oracle(&mut field);
        }
    }

    #[test]
    fn test_bitset_partition_solver_unsatisfiable_partition_has_no_solutions() {
        // Every opened cell is locally consistent (1<3, 1<3, 1<3, 2<3) so basic solving makes no
        // progress, yet N+S = 3 != W+E = 2 has zero valid global solutions.
        let mut field = MineField::from_spec(
            ".1.
             1.1
             .2.",
        );
        build_partitions_after_basic(&mut field);
        assert_eq!(field.partitions.len(), 1);
        assert_partition_matches_oracle(&mut field);
        let stats = field.partitions.values().next().unwrap().stats().unwrap();
        assert!(stats.stats_by_mine_count.is_empty());
        assert!(stats.stats_by_mine_count.get_u128(0).is_none());
    }

    #[test]
    fn test_bitset_partition_solver_n2_over_64_members() {
        // 71x2 board with row 0 all '1's and row 1 all unknown:
        // 71 % 3 == 2 gives 71 opened cells (>64) and 71 unknown cells (>64), forcing
        // BitSetPartitionSolver<u128>, with two valid 24-mine solutions: {i % 3 == 0} and {i % 3 ==
        // 1}.
        let width = 71usize;
        let spec = format!("{}\n{}", "1".repeat(width), ".".repeat(width));
        let mut field = MineField::from_spec(&spec);
        build_partitions_after_basic(&mut field);
        assert_eq!(field.partitions.len(), 1);

        let partition = field.partitions.values_mut().next().unwrap();
        assert_eq!(partition.opened_members.len(), width);
        assert_eq!(partition.unknown_members.len(), width);

        let stats = partition.solve(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
        );
        let super::MineCountTallies::U128(tallies) = &stats.stats_by_mine_count else {
            panic!("expected U128 tallies for >64 member partition");
        };
        assert_eq!(tallies.len(), 1);
        assert_eq!(tallies[0].0, 24);
        let pstats = &tallies[0].1;
        assert_eq!(pstats.n, 2);
        assert_eq!(pstats.cell_mine_tally.len(), width);

        for (i, &cell_idx) in stats.unknown_members.enumerate_idx() {
            let x = (cell_idx.val() % field.width_with_border - 1) as usize;
            let expected_tally = if x % 3 == 2 { 0 } else { 1 };
            assert_eq!(
                pstats.cell_mine_tally[i], expected_tally,
                "unexpected tally at col {x}"
            );
        }
    }

    #[test]
    fn test_bitset_partition_solver_deep_tree_and_max_siblings() {
        let deep_specs = [
            // Multi-level branching chain with overlapping constraints and backtracks
            "12221
             .....",
            // Coupled 4x3 frontier exercising multi-branch sibling restore + group_len == 0
            "12.1
             ....
             .12.",
            // 5x3 pocket with multiple mine counts and branching depth >= 3
            ".121.
             1...1
             .....",
            // Interlocking 4x3 loop of 1s and 2s
            "1.2.
             .2.1
             1.1.",
        ];

        for spec in deep_specs {
            let mut field = MineField::from_spec(spec);
            assert_partition_matches_oracle(&mut field);
        }

        // Center (3,3)=2 has 4 unknown corners (NW, NE, SW, SE) adjacent to 20 opened siblings
        // (the geometric maximum in 2D Minesweeper), all left unsolved by basic propagation.
        let mut max_sibling_field = MineField::from_spec(
            "*.*.*.*
             .42324.
             *2.1.2*
             .31213.
             *2.1.2*
             .42324.
             *.*.*.*",
        );
        build_partitions_after_basic(&mut max_sibling_field);
        assert_eq!(max_sibling_field.partitions.len(), 1);
        let center_idx = max_sibling_field.cell_idx(Point { x: 3, y: 3 });
        let partition = max_sibling_field.partitions.values_mut().next().unwrap();
        let solver = super::BitSetPartitionSolver::<u64>::new(
            &max_sibling_field.cells,
            &max_sibling_field.neighbor_offsets,
            max_sibling_field.width_with_border,
            &mut partition.opened_members,
            &partition.unknown_members,
            &[],
        );
        let center_unsolved = solver
            .unsolved_slice()
            .iter()
            .find(|u| u.idx == center_idx)
            .expect("center opened cell must be in partition");
        assert_eq!(center_unsolved.opened_siblings.len(), 20);
        assert_partition_matches_oracle(&mut max_sibling_field);
    }

    #[test]
    fn test_bitset_partition_solver_u128_exceeds_u64_max() {
        // 20 alternating 3-pockets (10 top, 10 bottom) connected by 19 '1' bridge cells:
        // 120 unknown cells and 39 opened cells (uses BitSetPartitionSolver<u128>),
        // with only 2 bridge states yielding 2 * 10^20 total solutions (> u64::MAX).
        let width = 41usize;
        let mut rows = vec![vec!['@'; width]; 7];
        for k in 0..20 {
            let c = 2 * k + 1;
            if k % 2 == 0 {
                for dx in [0isize, 1, 2] {
                    rows[0][(c as isize + dx - 1) as usize] = '.';
                }
                rows[1][c - 1] = '.';
                rows[1][c] = '3';
                rows[1][c + 1] = '.';
                rows[2][c] = '.';
            } else {
                rows[4][c] = '.';
                rows[5][c - 1] = '.';
                rows[5][c] = '3';
                rows[5][c + 1] = '.';
                for dx in [0isize, 1, 2] {
                    rows[6][(c as isize + dx - 1) as usize] = '.';
                }
            }
            if k < 19 {
                rows[3][c + 1] = '1';
            }
        }
        let spec: String = rows
            .into_iter()
            .map(|r| r.into_iter().collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");

        let mut field = MineField::from_spec(&spec);
        build_partitions_after_basic(&mut field);
        assert_eq!(field.partitions.len(), 1);
        let partition = field.partitions.values_mut().next().unwrap();
        assert_eq!(partition.opened_members.len(), 39);
        assert_eq!(partition.unknown_members.len(), 120);

        let mut forced_clone = partition.clone();
        let mut forced_budget = crate::options::SolveBudget::unlimited();
        let (super::PartitionForcedOutcome::SolvedForced(forced_120), forced_steps) = forced_clone
            .solve_forced_with_budget(
                &field.cells,
                &field.neighbor_offsets,
                field.width_with_border,
                &mut forced_budget,
            )
        else {
            panic!("expected SolvedForced on u128 bridge partition");
        };
        assert!(forced_120.is_empty());
        assert!(forced_steps <= 100);

        let stats = partition.solve(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
        );
        let super::MineCountTallies::U128(tallies) = &stats.stats_by_mine_count else {
            panic!("expected U128 tallies for 120-unknown partition");
        };
        assert_eq!(tallies.len(), 1);
        assert_eq!(tallies[0].0, 60);

        let expected_n: u128 = 2 * 10u128.pow(20);
        assert!(expected_n > u128::from(u64::MAX));
        assert_eq!(tallies[0].1.n, expected_n);
        for &tally in tallies[0].1.cell_mine_tally.iter() {
            assert_eq!(tally, expected_n / 2);
        }
    }

    #[test]
    fn test_partition_step_limit_forced_cells_and_map() {
        use super::{Partition, PartitionMap, PartitionSolveOutcome};
        use crate::{CellProbability, cell::CellIdx, options::SolveBudget};

        // Direct work limit 0 and partial-work rollback of `locked_empty`, plus
        // `visit_forced_cells`.
        let mut field = MineField::from_spec("121\n...");
        build_partitions_after_basic(&mut field);
        let part = field.partitions.values_mut().next().unwrap();
        let mut budget0 = SolveBudget::from_work(0);
        let (outcome0, steps0) = part.solve_with_budget(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
            &mut budget0,
        );
        assert!(matches!(outcome0, PartitionSolveOutcome::Interrupted));
        assert_eq!(steps0, 0);

        let mut budget1 = SolveBudget::from_work(1);
        let (outcome_limited, steps_limited) = part.solve_with_budget(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
            &mut budget1,
        );
        assert!(matches!(
            outcome_limited,
            PartitionSolveOutcome::Interrupted
        ));
        assert_eq!(steps_limited, 1);
        assert!(budget1.work_exhausted);
        assert_eq!(budget1.remaining_work_limit(), 0);
        assert!(part.stats().is_none());

        let mut budget_full = SolveBudget::unlimited();
        let (outcome_full, _) = part.solve_with_budget(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
            &mut budget_full,
        );
        let PartitionSolveOutcome::Solved(_) = outcome_full else {
            panic!("expected complete solve after interruption");
        };
        let stats = part
            .stats()
            .expect("expected cached stats after complete solve");
        let mut forced = Vec::new();
        stats.visit_forced_cells(|idx, v| forced.push((idx, v)));
        assert_eq!(forced.len(), 3);

        // Probability cache methods on Partition
        let cache_idx = part.unknown_members[0];
        part.set_probabilities(vec![(cache_idx, CellProbability::Exact(0.25))]);
        assert_eq!(
            part.probability_for(cache_idx),
            Some(CellProbability::Exact(0.25))
        );
        assert_eq!(part.cached_probabilities().unwrap().len(), 1);
        part.clear_probabilities();
        assert_eq!(part.probability_for(cache_idx), None);

        // Oversized (> 128) direct Partition::solve_with_budget returns TooLarge
        let mut big = Partition::new(
            [CellIdx::from(0)],
            (0..129).map(CellIdx::from).collect::<Vec<_>>(),
        );
        let mut big_budget = SolveBudget::from_work(100);
        let (big_outcome, big_steps) = big.solve_with_budget(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
            &mut big_budget,
        );
        assert!(matches!(big_outcome, PartitionSolveOutcome::TooLarge));
        assert_eq!(big_steps, 0);

        // PartitionMap operations: insert, overwrite, remove, values, values_mut, Index,
        // IntoIterator, drain
        let mut map = PartitionMap::with_capacity(4);
        assert!(map.is_empty());
        let p1 = Partition::new([CellIdx::from(0)], [CellIdx::from(1)]);
        let p2 = Partition::new([CellIdx::from(2)], [CellIdx::from(3)]);
        map.insert(PartitionId(1), p1);
        map.insert(PartitionId(1), p2.clone());
        assert_eq!(map.len(), 1);
        assert_eq!(
            map[&PartitionId(1)].unknown_members.as_ref(),
            &[CellIdx::from(3)]
        );
        assert_eq!((&map).into_iter().count(), 1);
        assert_eq!(map.values().count(), 1);
        assert_eq!(map.values_mut().count(), 1);
        assert!(map.remove(&PartitionId(1)).is_some());
        assert!(map.is_empty());
        map.insert(PartitionId(2), p2);
        assert_eq!(map.drain().count(), 1);
        assert!(map.is_empty());
    }
}
