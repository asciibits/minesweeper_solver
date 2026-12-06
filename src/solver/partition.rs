use std::{
    fmt::{self, Display, Formatter},
    ops::{Add, AddAssign, ControlFlow, Index, IndexMut, Mul, Range},
    time::Instant,
};

use crate::solver::{
    Cell, CellIdx, CellProbability, CellValue, SolveBudget,
    bitset::{BitIndex, BitSet, BitWord, IndexBox, define_u8_idx},
    cell::IndexedNeighbors,
    partition::MineCountTallies::{U64, U128},
    priority_queue::{IndexedSolutionCount, SolutionCountQueue},
    utils::choose,
};

define_u8_idx! {
    pub(super) struct UnsolvedIdx;
    struct GroupIdx;
    pub(super) struct UnknownIdx;
}

/// Abstract work units charged per DFS recursion/pop step in [`BitSetPartitionSolver`].
///
/// Calibrated so `1` work unit corresponds to roughly `2.5–3 ns` (~10–20 CPU cycles) in optimized
/// release builds, equalizing a ~40 ns DFS step (`16` units) with [`DifficultyLevel::Basic`](super::DifficultyLevel::Basic)
/// checks (`1` unit) and neighbor inferences (`2` units).
pub(super) const WORK_PER_DFS_STEP: u64 = 16;

/// Number of DFS pops batched before checking an optional wall-clock deadline (~`160 µs` on fast
/// desktops and <`1 ms` on ~3–4× slower machines in release builds).
pub(super) const DFS_CLOCK_CHECK_INTERVAL: u64 = 4096;

#[derive(Debug, Default, Clone)]
pub(super) struct Partition {
    opened_members: Box<[CellIdx]>,
    unknown_members: Box<[CellIdx]>,
    stats: Option<PartitionStatsByMineCount>,
    probabilities: Option<Box<[(CellIdx, CellProbability)]>>,
}

impl Partition {
    pub(super) fn new(
        opened_members: impl Into<Box<[CellIdx]>>,
        unknown_members: impl Into<Box<[CellIdx]>>,
    ) -> Partition {
        Partition {
            opened_members: opened_members.into(),
            unknown_members: unknown_members.into(),
            stats: None,
            probabilities: None,
        }
    }

    pub(super) fn set_probabilities(&mut self, mut probs: Vec<(CellIdx, CellProbability)>) {
        probs.sort_unstable_by_key(|&(idx, _)| idx);
        self.probabilities = Some(probs.into_boxed_slice());
    }

    pub(super) fn clear_probabilities(&mut self) {
        self.probabilities = None;
    }

    pub(super) fn probability_for(&self, idx: CellIdx) -> Option<CellProbability> {
        let slice = self.probabilities.as_ref()?;
        let pos = slice.binary_search_by_key(&idx, |&(i, _)| i).ok()?;
        Some(slice[pos].1)
    }

    pub(super) fn cached_probabilities(&self) -> Option<&[(CellIdx, CellProbability)]> {
        self.probabilities.as_deref()
    }

    #[cfg(test)]
    pub(super) fn opened_members(&self) -> impl Iterator<Item = CellIdx> {
        self.opened_members.iter().copied()
    }

    pub(super) fn unknown_members(&self) -> impl Iterator<Item = CellIdx> {
        self.unknown_members.iter().copied()
    }

    pub(super) fn member_slices(&self) -> (&[CellIdx], &[CellIdx]) {
        (&self.opened_members, &self.unknown_members)
    }

    pub(super) fn len(&self) -> u16 {
        let len = self.opened_members.len() + self.unknown_members.len();
        debug_assert!(len < u16::MAX as usize);
        len as u16
    }

    pub(super) fn stats(&self) -> Option<&PartitionStatsByMineCount> {
        self.stats.as_ref()
    }

    pub(super) fn unknown_count(&self, cells: &[Cell]) -> usize {
        self.unknown_members
            .iter()
            .filter(|&&idx| cells[idx].value.is_unknown())
            .count()
    }

    /// Solves this partition within `budget` (both deterministic work units and optional
    /// wall-clock deadline) using `cells`, `offsets`, and bordered `width`, caching the resulting
    /// stats and returning `(outcome, dfs_steps)`.
    ///
    /// Each DFS step charges [`WORK_PER_DFS_STEP`] (`16`) abstract work units against `budget`
    /// (~2.5–3 ns per unit, equalized with [`DifficultyLevel::Basic`](super::DifficultyLevel::Basic)).
    ///
    /// Preconditions:
    /// - Every opened member is unreduced (`0 < remaining < unknown_count`).
    ///
    /// Postconditions:
    /// - If already solved completely (`stats.is_complete()`), returns `Solved` with `0` steps.
    /// - If `opened_members` or `unknown_members` exceeds `128`, returns `TooLarge` with `0` steps.
    /// - If `budget` is exhausted before or during DFS, returns `Interrupted`, deducts
    ///   `dfs_steps.saturating_mul(WORK_PER_DFS_STEP)` work units (and any timeout flag) from
    ///   `budget`, and caches partial tallies if any search occurred.
    pub(super) fn solve_with_budget(
        &mut self,
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
        budget: &mut SolveBudget,
    ) -> (PartitionSolveOutcome<'_>, u64) {
        if self.stats.as_ref().is_some_and(|s| s.complete) {
            return (
                PartitionSolveOutcome::Solved(self.stats.as_ref().unwrap()),
                0,
            );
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
        let (stats, steps_done, timed_out) =
            if self.opened_members.len() <= 64 && self.unknown_members.len() <= 64 {
                let solver = BitSetPartitionSolver::<u64>::new(
                    cells,
                    offsets,
                    width,
                    &mut self.opened_members,
                    &self.unknown_members,
                );
                if !is_limited {
                    solver.solve_partition::<false>(step_limit, budget.deadline)
                } else {
                    solver.solve_partition::<true>(step_limit, budget.deadline)
                }
            } else {
                let solver = BitSetPartitionSolver::<u128>::new(
                    cells,
                    offsets,
                    width,
                    &mut self.opened_members,
                    &self.unknown_members,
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
        let is_complete = stats.complete;
        let stats_ref = self.stats.insert(stats);
        let outcome = if is_complete {
            PartitionSolveOutcome::Solved(stats_ref)
        } else {
            PartitionSolveOutcome::Interrupted
        };
        (outcome, steps_done)
    }

    #[cfg(test)]
    pub(super) fn solve(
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

pub(super) enum PartitionSolveOutcome<'a> {
    Solved(&'a PartitionStatsByMineCount),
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

pub(super) trait TallyCount:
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
pub(super) struct PartitionStats<T> {
    pub(super) n: T,
    pub(super) cell_mine_tally: IndexBox<UnknownIdx, T>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum MineCountTallies {
    U64(Vec<(u16, PartitionStats<u64>)>),
    U128(Vec<(u16, PartitionStats<u128>)>),
}

impl MineCountTallies {
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::U64(v) => v.is_empty(),
            Self::U128(v) => v.is_empty(),
        }
    }

    #[cfg(test)]
    pub(super) fn as_exact_u128(&self) -> Vec<(u16, PartitionStats<u128>)> {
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
    pub(super) fn get_u128(&self, mine_count: u16) -> Option<PartitionStats<u128>> {
        let exact = self.as_exact_u128();
        let idx = exact
            .binary_search_by_key(&mine_count, |(mc, _)| *mc)
            .ok()?;
        Some(exact.into_iter().nth(idx).unwrap().1)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct PartitionStatsByMineCount {
    pub(super) unknown_members: IndexBox<UnknownIdx, CellIdx>,
    pub(super) stats_by_mine_count: MineCountTallies,
    complete: bool,
}

impl PartitionStatsByMineCount {
    pub(super) fn is_complete(&self) -> bool {
        self.complete
    }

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

    pub(super) fn visit_forced_cells(&self, visit: impl FnMut(CellIdx, CellValue)) {
        if !self.complete {
            return;
        }
        match &self.stats_by_mine_count {
            U64(tallies) => Self::visit_forced_cells_helper(&self.unknown_members, tallies, visit),
            U128(tallies) => Self::visit_forced_cells_helper(&self.unknown_members, tallies, visit),
        }
    }
}

#[derive(Debug, Clone)]
struct BitSetPartitionSolver<T> {
    unsolved: IndexBox<UnsolvedIdx, UnsolvedCell<T>>,
    unknown_members: IndexBox<UnknownIdx, CellIdx>,
    groups_locked: BitSet<T, GroupIdx>,
    opened_locked: BitSet<T, UnsolvedIdx>,
    unknown_groups: IndexBox<GroupIdx, UnknownGroup>,
    ordered_by_solutions: SolutionCountQueue<T>,
    solution_tallies: Vec<(u16, PartitionStats<T>)>,
    step_limit: u64,
    deadline: Option<Instant>,
    steps_done: u64,
    chunk_size: u64,
    budget_until_check: u64,
    timed_out: bool,
}

trait FixedStackBuf {
    type Buf<V: Copy>: AsRef<[V]> + AsMut<[V]>;
    fn buf<V: Copy>(init: V) -> Self::Buf<V>;
}

macro_rules! impl_stack_buf {
    ($(($ty:ty, $len:expr)),+ $(,)?) => {
        $(
            impl FixedStackBuf for $ty {
                type Buf<V: Copy> = [V; $len];

                #[inline]
                fn buf<V: Copy>(init: V) -> Self::Buf<V> {
                    [init; $len]
                }
            }
        )+
    };
}

impl_stack_buf!((u64, 64), (u128, 128));

impl<T: BitWord + TallyCount + FixedStackBuf> BitSetPartitionSolver<T> {
    /// Builds a partition solver over `opened_members` (sorted in place for binary search lookup)
    /// and `unknown_members` (grouped by normalized opened-neighbor bitmask using `cells`,
    /// `offsets`, and bordered `width`).
    fn new(
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
        opened_members: &mut [CellIdx],
        unknown_members: &[CellIdx],
    ) -> BitSetPartitionSolver<T> {
        debug_assert!(
            opened_members.len() <= T::BITS as usize && unknown_members.len() <= T::BITS as usize
        );

        // Sort opened_members in place so CellIdx -> UnsolvedIdx uses L1 binary search
        // without allocating a HashMap or copying to a stack buffer.
        opened_members.sort_unstable();

        // Sort unknown_members by normalized opened-neighbor signature on the stack so members
        // sharing the same opened neighbors become contiguous UnknownGroups with zero HashMaps.
        let mut unknown_with_id_buf = T::buf((0u32, CellIdx::default()));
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

        let mut sorted_unknown_buf = T::buf(CellIdx::default());
        let sorted_unknown = sorted_unknown_buf.as_mut();
        let mut groups_buf = T::buf(UnknownGroup::default());
        let groups_buf = groups_buf.as_mut();
        let mut group_count = 0usize;
        let mut last_opened_id = 0u32;
        for (i, &(opened_id, idx)) in unknown_with_id.iter().enumerate() {
            sorted_unknown[i] = idx;
            if opened_id != last_opened_id {
                groups_buf[group_count] = UnknownGroup {
                    start: UnknownIdx::from_u8(i as u8),
                    len: 1,
                };
                group_count += 1;
                last_opened_id = opened_id;
            } else {
                groups_buf[group_count - 1].len += 1;
            }
        }
        let unknown_members =
            IndexBox::<UnknownIdx, CellIdx>::from(&sorted_unknown[..unknown_with_id.len()]);
        let unknown_groups = IndexBox::<GroupIdx, UnknownGroup>::from(&groups_buf[..group_count]);

        let mut unsolved_vec = Vec::with_capacity(opened_members.len());
        for &opened_idx in opened_members.iter() {
            let cell = cells[opened_idx];
            let remaining = cell.remaining_mines();
            let unknown_count = cell.neighbors.unknown().len();
            debug_assert!(
                remaining > 0 && (remaining as u8) < unknown_count,
                "partition opened cell must be unreduced and locally valid: remaining={remaining}, unknown_count={unknown_count}"
            );
            let remaining_mines = remaining as u8;
            let solution_count = choose(unknown_count, remaining_mines);

            unsolved_vec.push(UnsolvedCell {
                idx: opened_idx,
                unknown_groups: BitSet::ZERO,
                opened_siblings: BitSet::ZERO,
                remaining_mines,
                solution_count,
                unknown_count,
            });
        }
        let mut unsolved = IndexBox::<UnsolvedIdx, UnsolvedCell<T>>::from(unsolved_vec);

        // Populate unknown_groups and opened_siblings once per UnknownGroup representative instead
        // of repeating neighbor lookups for every unknown cell in the group.
        for (group_idx, group) in unknown_groups.enumerate_idx() {
            let rep_idx = unknown_members[group.start];
            let mut group_opened = [UnsolvedIdx::default(); 8];
            let mut group_opened_len = 0usize;
            let mut group_opened_mask = BitSet::<T, UnsolvedIdx>::ZERO;

            for opened_idx in rep_idx.neighbor_iter(offsets, cells[rep_idx].neighbors.opened()) {
                let id = UnsolvedIdx(
                    opened_members
                        .binary_search(&opened_idx)
                        .expect("partition opened neighbor must be in opened_members")
                        as u8,
                );
                group_opened[group_opened_len] = id;
                group_opened_len += 1;
                group_opened_mask.set_bit(id);
            }

            for &id in &group_opened[..group_opened_len] {
                unsolved[id].unknown_groups.set_bit(group_idx);
                unsolved[id].opened_siblings |= group_opened_mask;
            }
        }
        for (id, cell) in unsolved.enumerate_idx_mut() {
            cell.opened_siblings.clear_bit(id);
        }

        let ordered_by_solutions = SolutionCountQueue::new(&unsolved);

        Self {
            groups_locked: BitSet::default(),
            opened_locked: BitSet::default(),
            unknown_members,
            unsolved,
            unknown_groups,
            solution_tallies: Vec::with_capacity(5),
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
        mut self,
        step_limit: u64,
        deadline: Option<Instant>,
    ) -> (PartitionStatsByMineCount, u64, bool) {
        self.step_limit = step_limit;
        self.deadline = deadline;
        self.steps_done = 0;
        self.chunk_size = 0;
        self.budget_until_check = 0;
        self.timed_out = false;
        #[cfg(feature = "debug")]
        {
            eprintln!("Solving partition:\n{self:#}");
        }
        let complete = self
            .solve_helper::<LIMITED>(BitSet::ZERO, T::ONE)
            .is_continue();
        let steps_done = if LIMITED || cfg!(any(debug_assertions, test, feature = "debug")) {
            self.steps_done + (self.chunk_size - self.budget_until_check)
        } else {
            0
        };
        #[cfg(feature = "debug")]
        {
            eprintln!("Solved partition (complete={complete}, steps_done={steps_done}):\n{self:#}");
        }

        // distribute unknown_group mines
        for group in self.unknown_groups.iter().filter(|g| g.len > 1) {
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

        (
            PartitionStatsByMineCount {
                unknown_members: self.unknown_members,
                stats_by_mine_count: T::into_mine_count_tallies(self.solution_tallies),
                complete,
            },
            steps_done,
            self.timed_out,
        )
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
    ) -> ControlFlow<()> {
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
            } else if cfg!(any(debug_assertions, test, feature = "debug")) {
                self.steps_done += 1;
            }

            let Some(IndexedSolutionCount { id, solution_count }) =
                self.ordered_by_solutions.pop_min()
            else {
                self.record_tally(multiplier, mines);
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

            let unsolved = self.unsolved[id];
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
                    mines |= self.unknown_groups[group_idx].as_bitset();
                }
            }
            self.process_unique_solution::<LIMITED>(siblings, unknown_groups, mines, multiplier)?;
        } else if unknown_groups.len() == 1 {
            // single group: directly place the remaining mines into the one group
            let UnknownGroup { start, len } =
                self.unknown_groups[unknown_groups.min_bit().unwrap()];
            debug_assert!(remaining_mines < len);
            mines |= BitSet::range_mask(start, remaining_mines);
            self.process_unique_solution::<LIMITED>(
                siblings,
                unknown_groups,
                mines,
                multiplier * T::from(solution_count),
            )?;
        } else {
            self.solve_multi_group_cell::<LIMITED>(
                siblings,
                unknown_groups,
                remaining_mines,
                mines,
                multiplier,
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
            let sibling = self.unsolved[sibling_idx];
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
            let sibling = &mut self.unsolved[s.id];
            let old_solution_count = sibling.solution_count;
            sibling.remaining_mines = s.remaining_mines;
            sibling.unknown_count = s.unknown_count;
            sibling.solution_count = s.solution_count;
            if sibling.solution_count != old_solution_count {
                self.ordered_by_solutions
                    .update(s.id, sibling.solution_count);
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
    ) -> ControlFlow<()> {
        let mut groups = [UnknownGroup::default(); 9];
        let mut group_len = 0;
        for (i, group_idx) in unknown_groups.iter().enumerate() {
            group_len += 1;
            groups[i] = self.unknown_groups[group_idx];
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
                self.process_cell_solution::<LIMITED>(siblings, unknown_groups, mines, multiplier)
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
    ) -> ControlFlow<()> {
        let mut applied = 0usize;
        for &s in siblings.iter() {
            let sibling = &mut self.unsolved[s.id];
            let mut rem = s.remaining_mines;
            let mut unk = s.unknown_count;
            for unknown_group_idx in (sibling.unknown_groups & modified_groups).iter() {
                let unknown_group = self.unknown_groups[unknown_group_idx];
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

            sibling.remaining_mines = rem;
            sibling.unknown_count = unk;
            let new_solution_count = choose(unk, rem);
            sibling.solution_count = new_solution_count;
            if s.solution_count != new_solution_count {
                self.ordered_by_solutions.update(s.id, new_solution_count);
            }
            applied += 1;
        }
        let flow = self.solve_helper::<LIMITED>(mines, multiplier);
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
    ) -> ControlFlow<()> {
        for &s in siblings.iter() {
            let sibling = &mut self.unsolved[s.id];
            sibling.remaining_mines = s.remaining_mines;
            sibling.unknown_count = s.unknown_count;
            for unknown_group_idx in (sibling.unknown_groups & modified_groups).iter() {
                let unknown_group = self.unknown_groups[unknown_group_idx];
                let group_mine_count = (unknown_group.as_bitset() & mines).len();
                if group_mine_count > sibling.remaining_mines {
                    // too many mines - this is an invalid path
                    return ControlFlow::Continue(());
                }
                sibling.remaining_mines -= group_mine_count;
                sibling.unknown_count -= unknown_group.len;
            }
            if sibling.unknown_count < sibling.remaining_mines {
                // not enough spaces for remaining mines - invalid path
                return ControlFlow::Continue(());
            }

            let old_solution_count = sibling.solution_count;
            sibling.solution_count = choose(sibling.unknown_count, sibling.remaining_mines);
            if old_solution_count != sibling.solution_count {
                self.ordered_by_solutions
                    .update(s.id, sibling.solution_count);
            }
        }
        self.solve_helper::<LIMITED>(mines, multiplier)
    }

    /// Adds `count` valid assignments matching `mines` into the mine-count tally bucket for
    /// `mines.len()`.
    fn record_tally(&mut self, count: T, mines: BitSet<T, UnknownIdx>) {
        let mine_count = mines.len() as u16;
        #[cfg(feature = "debug")]
        {
            eprintln!(
                "Recording tally: count: {count}, mine_count: {mine_count}, mines: {}",
                mines
            );
        }

        let tallies = self
            .solution_tallies
            .iter_mut()
            .find(|(mc, _)| *mc == mine_count)
            .map(|(_, tallies)| tallies);
        let tallies = if let Some(tallies) = tallies {
            tallies
        } else {
            self.solution_tallies.push((
                mine_count,
                PartitionStats {
                    n: T::ZERO,
                    cell_mine_tally: IndexBox::filled(T::ZERO, self.unknown_members.len()),
                },
            ));
            &mut self.solution_tallies.last_mut().unwrap().1
        };

        tallies.n += count;
        for i in mines.iter() {
            tallies.cell_mine_tally[i] += count;
        }
    }
}

impl<T: BitWord + TallyCount> Display for BitSetPartitionSolver<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let spacer = if f.alternate() { "\n    " } else { " " };
        let spacer2 = if f.alternate() { "\n      " } else { " " };
        let spacer3 = if f.alternate() { "\n        " } else { " " };
        write!(f, "MaskedPartitionSolver {{")?;
        write!(
            f,
            "{spacer}unknown_members: [{}],",
            self.unknown_members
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
            self.unknown_groups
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
        for (i, unsolved) in self.unsolved.enumerate_idx() {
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
pub(super) struct UnsolvedCell<T> {
    idx: CellIdx,
    remaining_mines: u8,
    unknown_groups: BitSet<T, GroupIdx>,
    opened_siblings: BitSet<T, UnsolvedIdx>,
    solution_count: u8,
    unknown_count: u8,
}

impl<T: BitWord> UnsolvedCell<T> {
    pub(super) fn solution_count(&self) -> u8 {
        self.solution_count
    }

    #[cfg(test)]
    pub(super) fn with_solution_count(solution_count: u8) -> Self {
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
pub(super) struct PartitionId(u16);

impl PartitionId {
    pub(super) const ZERO: PartitionId = PartitionId(0);
    pub(super) const ONE: PartitionId = PartitionId(1);
    #[cfg(test)]
    pub(super) const MAX: PartitionId = PartitionId(u16::MAX);
    pub(super) const COMPACT_THRESHOLD: PartitionId = PartitionId(u16::MAX >> 1);

    #[inline]
    #[must_use]
    pub(super) fn inc(&self) -> PartitionId {
        PartitionId(
            self.0
                .checked_add(1)
                .expect("PartitionId overflow: too many partitions"),
        )
    }

    #[inline]
    #[must_use]
    pub(super) fn val(&self) -> u16 {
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
pub(super) struct PartitionMap {
    slots: Vec<Option<Partition>>,
    len: usize,
}

impl PartitionMap {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            len: 0,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) fn slots_len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.slots.clear();
        self.len = 0;
    }

    #[inline]
    pub(super) fn get(&self, pid: &PartitionId) -> Option<&Partition> {
        self.slots.get(pid.0 as usize)?.as_ref()
    }

    #[inline]
    pub(super) fn get_mut(&mut self, pid: &PartitionId) -> Option<&mut Partition> {
        self.slots.get_mut(pid.0 as usize)?.as_mut()
    }

    #[inline]
    pub(super) fn insert(&mut self, pid: PartitionId, partition: Partition) {
        let idx = pid.0 as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, || None);
        }
        if self.slots[idx].replace(partition).is_none() {
            self.len += 1;
        }
    }

    #[inline]
    pub(super) fn remove(&mut self, pid: &PartitionId) -> Option<Partition> {
        let slot = self.slots.get_mut(pid.0 as usize)?;
        let removed = slot.take()?;
        self.len -= 1;
        Some(removed)
    }

    #[inline]
    pub(super) fn values(&self) -> impl Iterator<Item = &Partition> {
        self.slots.iter().filter_map(Option::as_ref)
    }

    #[inline]
    pub(super) fn values_mut(&mut self) -> impl Iterator<Item = &mut Partition> {
        self.slots.iter_mut().filter_map(Option::as_mut)
    }

    #[inline]
    #[cfg(any(test, feature = "debug"))]
    pub(super) fn keys(&self) -> impl Iterator<Item = PartitionId> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.as_ref().map(|_| PartitionId(i as u16)))
    }

    #[inline]
    pub(super) fn iter(&self) -> impl Iterator<Item = (PartitionId, &Partition)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.as_ref().map(|p| (PartitionId(i as u16), p)))
    }

    #[inline]
    pub(super) fn drain(&mut self) -> impl Iterator<Item = (PartitionId, Partition)> + '_ {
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
    use crate::{MineField, Point, solver::partition::PartitionId};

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
        let mut field = MineField::create(spec);
        field.solve_with_options(
            crate::SolveOptions::new().with_solve_depth(crate::solver::SolveDepth::Pair),
        );
        field.partition();
        assert!(!field.partitions.is_empty());
        let orig_partition_count = field.partitions.len();

        // Artificially elevate next_partition_id to u16::MAX
        field.next_partition_id = PartitionId::MAX;
        // Inject an obsolete cell partition_id that is NOT in field.partitions
        field.set_partition_id(
            crate::solver::CellIdx::from(9),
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
            super::Partition::new([crate::solver::CellIdx::from(0)], []),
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
                value: crate::CellValue::Opened(2),
            })
            .unwrap();
        field.solve_with_options(
            crate::SolveOptions::new().with_solve_depth(crate::solver::SolveDepth::Basic),
        );
        build_partitions_after_basic(&mut field);

        assert_eq!(field.next_partition_id.0, orig_partition_count as u16 + 2);
    }

    /// Exhaustive oracle over all `2^U` mine assignments for a partition, returning
    /// `(mine_count -> (n, cell_mine_tally))` keyed by `CellIdx`.
    fn oracle_solve_partition(
        field: &MineField,
        opened_members: &[crate::solver::CellIdx],
        unknown_members: &[crate::solver::CellIdx],
    ) -> std::collections::BTreeMap<
        u16,
        (
            u128,
            std::collections::HashMap<crate::solver::CellIdx, u128>,
        ),
    > {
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

        let mut expected: BTreeMap<u16, (u128, HashMap<crate::solver::CellIdx, u128>)> =
            BTreeMap::new();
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
        field.solve_with_options(
            crate::SolveOptions::new().with_solve_depth(crate::solver::SolveDepth::Basic),
        );
        while let Some(crate::solver::cell::IndexedCell { idx, cell }) =
            field.subset_queue.pop(&mut field.cells)
        {
            if cell.value.is_opened()
                && (!cell.neighbors.unknown().is_empty()
                    || cell
                        .flags
                        .is_marked_mask(crate::solver::FlagMask::IN_PARTITION.mask()))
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

            let stats = partition.solve(
                &field.cells,
                &field.neighbor_offsets,
                field.width_with_border,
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
            let mut field = MineField::create(spec);
            assert_partition_matches_oracle(&mut field);
        }
    }

    #[test]
    fn test_bitset_partition_solver_unsatisfiable_partition_has_no_solutions() {
        // Every opened cell is locally consistent (1<3, 1<3, 1<3, 2<3) so basic solving makes no
        // progress, yet N+S = 3 != W+E = 2 has zero valid global solutions.
        let mut field = MineField::create(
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
        let mut field = MineField::create(&spec);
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
            let mut field = MineField::create(spec);
            assert_partition_matches_oracle(&mut field);
        }

        // Center (3,3)=2 has 4 unknown corners (NW, NE, SW, SE) adjacent to 20 opened siblings
        // (the geometric maximum in 2D Minesweeper), all left unsolved by basic propagation.
        let mut max_sibling_field = MineField::create(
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
        );
        let center_unsolved = solver
            .unsolved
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

        let mut field = MineField::create(&spec);
        build_partitions_after_basic(&mut field);
        assert_eq!(field.partitions.len(), 1);
        let partition = field.partitions.values_mut().next().unwrap();
        assert_eq!(partition.opened_members.len(), 39);
        assert_eq!(partition.unknown_members.len(), 120);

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
        use crate::{
            CellProbability,
            solver::{CellIdx, SolveBudget},
        };

        // Direct work limit 0 and partial-work rollback of `locked_empty`, plus
        // `visit_forced_cells`.
        let mut field = MineField::create("121\n...");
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
        assert!(!part.stats().unwrap().is_complete());
        let mut forced_when_incomplete = Vec::new();
        part.stats()
            .unwrap()
            .visit_forced_cells(|idx, v| forced_when_incomplete.push((idx, v)));
        assert!(forced_when_incomplete.is_empty());

        let mut budget_full = SolveBudget::unlimited();
        let (outcome_full, _) = part.solve_with_budget(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
            &mut budget_full,
        );
        let PartitionSolveOutcome::Solved(stats) = outcome_full else {
            panic!("expected complete solve after interruption");
        };
        assert!(stats.is_complete());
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
