use std::{
    fmt::{self, Display, Formatter},
    ops::{Add, AddAssign, ControlFlow, Mul, Range},
};

use crate::solver::{
    Cell, CellIdx, CellValue,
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

#[derive(Debug, Default, Clone)]
pub(super) struct Partition {
    opened_members: Box<[CellIdx]>,
    unknown_members: Box<[CellIdx]>,
    stats: Option<PartitionStatsByMineCount>,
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
        }
    }

    #[cfg(test)]
    pub(super) fn members(&self) -> impl Iterator<Item = CellIdx> {
        self.opened_members
            .iter()
            .copied()
            .chain(self.unknown_members.iter().copied())
    }

    #[cfg(test)]
    pub(super) fn opened_members(&self) -> impl Iterator<Item = CellIdx> {
        self.opened_members.iter().copied()
    }

    pub(super) fn unknown_members(&self) -> impl Iterator<Item = CellIdx> {
        self.unknown_members.iter().copied()
    }

    pub(super) fn len(&self) -> u16 {
        let len = self.opened_members.len() + self.unknown_members.len();
        debug_assert!(len < u16::MAX as usize);
        len as u16
    }

    pub(super) fn stats(&self) -> Option<&PartitionStatsByMineCount> {
        self.stats.as_ref()
    }

    pub(super) fn solve_with_step_limit(
        &mut self,
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
        max_steps: u64,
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
        if max_steps == 0 {
            return (PartitionSolveOutcome::Interrupted, 0);
        }

        let (stats, steps_used) =
            if self.opened_members.len() <= 64 && self.unknown_members.len() <= 64 {
                let solver = BitSetPartitionSolver::<u64>::new(
                    cells,
                    offsets,
                    width,
                    &mut self.opened_members,
                    &self.unknown_members,
                );
                if max_steps == u64::MAX {
                    solver.solve_partition::<false>(max_steps)
                } else {
                    solver.solve_partition::<true>(max_steps)
                }
            } else {
                let solver = BitSetPartitionSolver::<u128>::new(
                    cells,
                    offsets,
                    width,
                    &mut self.opened_members,
                    &self.unknown_members,
                );
                if max_steps == u64::MAX {
                    solver.solve_partition::<false>(max_steps)
                } else {
                    solver.solve_partition::<true>(max_steps)
                }
            };
        let is_complete = stats.complete;
        let stats_ref = self.stats.insert(stats);
        let outcome = if is_complete {
            PartitionSolveOutcome::Solved(stats_ref)
        } else {
            PartitionSolveOutcome::Interrupted
        };
        (outcome, steps_used)
    }

    #[cfg(test)]
    pub(super) fn solve(
        &mut self,
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
    ) -> &PartitionStatsByMineCount {
        match self.solve_with_step_limit(cells, offsets, width, u64::MAX) {
            (PartitionSolveOutcome::Solved(stats), _) => stats,
            (PartitionSolveOutcome::Interrupted, _) => {
                unreachable!("unlimited step budget cannot interrupt")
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

    pub(super) fn flagged_and_unknown_counts(&self, cells: &[Cell]) -> (u16, usize) {
        let mut flagged = 0u16;
        let mut unknown = 0usize;
        for &idx in self.unknown_members.iter() {
            if cells[idx].value.is_mine() {
                flagged += 1;
            } else if cells[idx].value.is_unknown() {
                unknown += 1;
            }
        }
        (flagged, unknown)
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
                    CellValue::FLAGGED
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

    fn tally_buckets_helper<T: TallyCount>(
        tallies: &[(u16, PartitionStats<T>)],
        flagged_count: u16,
    ) -> Option<Vec<(usize, f64)>> {
        let mut buckets = Vec::with_capacity(tallies.len());
        let mut has_positive = false;
        for (mc, stats) in tallies {
            let m = mc.checked_sub(flagged_count)? as usize;
            let n = stats.n.into_f64();
            has_positive |= n > 0.0;
            buckets.push((m, n));
        }
        has_positive.then_some(buckets)
    }

    fn tally_buckets(&self, flagged_count: u16) -> Option<Vec<(usize, f64)>> {
        match &self.stats_by_mine_count {
            U64(tallies) => Self::tally_buckets_helper(tallies, flagged_count),
            U128(tallies) => Self::tally_buckets_helper(tallies, flagged_count),
        }
    }

    fn visit_weighted_probabilities_helper<T: TallyCount>(
        unknown_members: &IndexBox<UnknownIdx, CellIdx>,
        tallies: &[(u16, PartitionStats<T>)],
        cells: &[Cell],
        bucket_weights: &[f64],
        is_exact: bool,
        mut visit: impl FnMut(CellIdx, f64, bool),
    ) {
        let total_w: f64 = bucket_weights.iter().sum();
        if total_w <= 0.0 || !total_w.is_finite() {
            return;
        }

        for (unknown_idx, &cell_idx) in unknown_members.enumerate_idx() {
            if !cells[cell_idx].value.is_unknown() {
                continue;
            }
            let mut weighted_sum = 0.0f64;
            for ((_, stats), &w) in tallies.iter().zip(bucket_weights) {
                if w > 0.0 {
                    let n = stats.n.into_f64();
                    if n > 0.0 {
                        weighted_sum += w * (stats.cell_mine_tally[unknown_idx].into_f64() / n);
                    }
                }
            }
            visit(cell_idx, (weighted_sum / total_w).clamp(0.0, 1.0), is_exact);
        }
    }

    fn visit_weighted_probabilities(
        &self,
        cells: &[Cell],
        bucket_weights: &[f64],
        is_exact: bool,
        visit: impl FnMut(CellIdx, f64, bool),
    ) {
        match &self.stats_by_mine_count {
            U64(tallies) => Self::visit_weighted_probabilities_helper(
                &self.unknown_members,
                tallies,
                cells,
                bucket_weights,
                is_exact,
                visit,
            ),
            U128(tallies) => Self::visit_weighted_probabilities_helper(
                &self.unknown_members,
                tallies,
                cells,
                bucket_weights,
                is_exact,
                visit,
            ),
        }
    }

    pub(super) fn visit_density_weighted_probabilities(
        &self,
        cells: &[Cell],
        density: f64,
        exact_if_single_count: bool,
        visit: impl FnMut(CellIdx, f64, bool),
    ) {
        let (flagged_count, unknown_count) = self.flagged_and_unknown_counts(cells);
        if unknown_count == 0 {
            return;
        }
        let Some(buckets) = self.tally_buckets(flagged_count) else {
            return;
        };

        if buckets.len() == 1 {
            let weights = [1.0];
            self.visit_weighted_probabilities(
                cells,
                &weights,
                self.complete && exact_if_single_count,
                visit,
            );
            return;
        }

        let p = if density.is_nan() {
            0.20
        } else {
            density.clamp(0.0, 1.0)
        };

        let mut weights = vec![0.0f64; buckets.len()];
        if p <= 0.0 {
            weights[0] = 1.0;
        } else if p >= 1.0 {
            *weights.last_mut().unwrap() = 1.0;
        } else {
            let log_odds = (p / (1.0 - p)).ln();
            let mut max_log = f64::NEG_INFINITY;
            let mut logs = Vec::with_capacity(buckets.len());
            for &(m, n) in &buckets {
                if n <= 0.0 {
                    logs.push(f64::NEG_INFINITY);
                    continue;
                }
                let lw = (m as f64) * log_odds + n.ln();
                max_log = max_log.max(lw);
                logs.push(lw);
            }
            for (w, lw) in weights.iter_mut().zip(logs) {
                if lw.is_finite() {
                    *w = (lw - max_log).exp();
                }
            }
        }

        self.visit_weighted_probabilities(cells, &weights, false, visit);
    }
}

/// Sparse-offset polynomial of normalized solution counts indexed by partition mine count.
#[derive(Clone)]
struct ProbPoly {
    offset: usize,
    coeffs: Vec<f64>,
}

impl ProbPoly {
    fn empty() -> Self {
        Self {
            offset: 0,
            coeffs: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.coeffs.is_empty()
    }

    fn max_m(&self) -> usize {
        self.offset + self.coeffs.len() - 1
    }

    fn from_buckets(buckets: &[(usize, f64)]) -> Option<Self> {
        let m_min = buckets.first()?.0;
        let m_max = buckets.last()?.0;
        let max_n = buckets.iter().map(|&(_, n)| n).fold(0.0f64, f64::max);
        if max_n <= 0.0 {
            return None;
        }
        let mut coeffs = vec![0.0f64; m_max - m_min + 1];
        for &(m, n) in buckets {
            coeffs[m - m_min] = n / max_n;
        }
        Some(Self {
            offset: m_min,
            coeffs,
        })
    }

    fn normalize(offset: usize, mut coeffs: Vec<f64>) -> Self {
        let max_val = coeffs.iter().copied().fold(0.0f64, f64::max);
        if max_val <= 0.0 || !max_val.is_finite() {
            return Self::empty();
        }
        let inv = 1.0 / max_val;
        for c in &mut coeffs {
            *c *= inv;
        }
        Self { offset, coeffs }
    }

    fn trim(&self, valid_min: usize, valid_max: usize) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        let lo = self.offset.max(valid_min);
        let hi = self.max_m().min(valid_max);
        if lo > hi {
            return Self::empty();
        }
        let coeffs = self.coeffs[(lo - self.offset)..=(hi - self.offset)].to_vec();
        Self::normalize(lo, coeffs)
    }

    fn mul_trimmed(a: &Self, b: &Self, valid_min: usize, valid_max: usize) -> Self {
        if a.is_empty() || b.is_empty() {
            return Self::empty();
        }
        let lo = (a.offset + b.offset).max(valid_min);
        let hi = (a.max_m() + b.max_m()).min(valid_max);
        if lo > hi {
            return Self::empty();
        }

        let mut out = vec![0.0f64; hi - lo + 1];
        let b_max_idx = b.coeffs.len() - 1;
        for (ia, &ca) in a.coeffs.iter().enumerate() {
            if ca == 0.0 {
                continue;
            }
            let a_m = a.offset + ia;
            let base = a_m + b.offset;
            let j_lo = lo.saturating_sub(base);
            let Some(j_hi_raw) = hi.checked_sub(base) else {
                continue;
            };
            let j_hi = j_hi_raw.min(b_max_idx);
            if j_lo > j_hi {
                continue;
            }
            for (ib, &cb) in b.coeffs[j_lo..=j_hi].iter().enumerate() {
                out[base + j_lo + ib - lo] += ca * cb;
            }
        }
        Self::normalize(lo, out)
    }
}

enum ProdChild {
    Leaf(usize),
    Branch(Box<ProdNode>, Box<ProdNode>),
}

struct ProdNode {
    min_m: usize,
    max_m: usize,
    poly: ProbPoly,
    child: ProdChild,
}

impl ProdNode {
    fn build(polys: &[ProbPoly], l: usize, r: usize) -> Self {
        if l + 1 == r {
            let p = &polys[l];
            return Self {
                min_m: p.offset,
                max_m: p.max_m(),
                poly: p.clone(),
                child: ProdChild::Leaf(l),
            };
        }
        let mid = l + (r - l) / 2;
        let left = Box::new(Self::build(polys, l, mid));
        let right = Box::new(Self::build(polys, mid, r));
        let min_m = left.min_m + right.min_m;
        let max_m = left.max_m + right.max_m;
        let poly = ProbPoly::mul_trimmed(&left.poly, &right.poly, min_m, max_m);
        Self {
            min_m,
            max_m,
            poly,
            child: ProdChild::Branch(left, right),
        }
    }

    fn collect_leave_one_out(
        &self,
        outer_dp: &ProbPoly,
        s_lo: usize,
        s_hi: usize,
        out: &mut [ProbPoly],
    ) {
        let trimmed = outer_dp.trim(
            s_lo.saturating_sub(self.max_m),
            s_hi.saturating_sub(self.min_m),
        );
        if trimmed.is_empty() {
            return;
        }
        match &self.child {
            ProdChild::Leaf(idx) => {
                out[*idx] = trimmed;
            }
            ProdChild::Branch(left, right) => {
                let left_outer = ProbPoly::mul_trimmed(
                    &trimmed,
                    &right.poly,
                    s_lo.saturating_sub(left.max_m),
                    s_hi.saturating_sub(left.min_m),
                );
                let right_outer = ProbPoly::mul_trimmed(
                    &trimmed,
                    &left.poly,
                    s_lo.saturating_sub(right.max_m),
                    s_hi.saturating_sub(right.min_m),
                );
                left.collect_leave_one_out(&left_outer, s_lo, s_hi, out);
                right.collect_leave_one_out(&right_outer, s_lo, s_hi, out);
            }
        }
    }
}

/// Computes exact global-mine-count-weighted cell probabilities across all completed partitions.
///
/// Precondition: every partition in `parts` has `complete == true`.
pub(super) fn visit_exact_mine_probabilities<'a>(
    parts: impl IntoIterator<Item = &'a PartitionStatsByMineCount>,
    cells: &[Cell],
    remaining_mines_all_unknowns: i64,
    exterior_unknowns: usize,
    mut visit: impl FnMut(CellIdx, f64, bool),
) {
    if remaining_mines_all_unknowns < 0 {
        return;
    }
    let rem = remaining_mines_all_unknowns as usize;

    struct VarPartition<'a> {
        stats: &'a PartitionStatsByMineCount,
        buckets: Vec<(usize, f64)>,
    }

    let mut fixed_parts: Vec<&PartitionStatsByMineCount> = Vec::new();
    let mut fixed_partition_mines = 0usize;
    let mut var_parts: Vec<VarPartition<'a>> = Vec::new();
    let mut var_polys: Vec<ProbPoly> = Vec::new();

    for stats in parts {
        let (flagged_count, unknown_count) = stats.flagged_and_unknown_counts(cells);
        let Some(buckets) = stats.tally_buckets(flagged_count) else {
            return;
        };
        if buckets.len() == 1 {
            fixed_partition_mines += buckets[0].0;
            if unknown_count > 0 {
                fixed_parts.push(stats);
            }
        } else if unknown_count > 0 {
            let Some(poly) = ProbPoly::from_buckets(&buckets) else {
                return;
            };
            var_polys.push(poly);
            var_parts.push(VarPartition { stats, buckets });
        }
    }

    if var_parts.is_empty() {
        let rem_ext = rem as i64 - fixed_partition_mines as i64;
        if rem_ext < 0 || rem_ext > exterior_unknowns as i64 {
            return;
        }
        let weights = [1.0];
        for stats in fixed_parts {
            stats.visit_weighted_probabilities(cells, &weights, true, &mut visit);
        }
        return;
    }

    let root = ProdNode::build(&var_polys, 0, var_parts.len());
    let s_min = fixed_partition_mines + root.min_m;
    let s_max = fixed_partition_mines + root.max_m;
    let s_lo_i64 = (s_min as i64).max(rem as i64 - exterior_unknowns as i64);
    let s_hi_i64 = (s_max as i64).min(rem as i64);
    if s_lo_i64 > s_hi_i64 {
        return;
    }
    let s_lo = s_lo_i64 as usize;
    let s_hi = s_hi_i64 as usize;

    let initial_outer = ProbPoly {
        offset: fixed_partition_mines,
        coeffs: vec![1.0],
    };
    if ProbPoly::mul_trimmed(&initial_outer, &root.poly, s_lo, s_hi).is_empty() {
        return;
    }

    // Exact log C(exterior_unknowns, rem - s) relative to s = s_lo, computed via step ratios so
    // arbitrarily large boards never overflow f64.
    let mut ext_log = vec![0.0f64; s_hi - s_lo + 1];
    let mut r = rem - s_lo;
    for idx in 1..ext_log.len() {
        ext_log[idx] =
            ext_log[idx - 1] + (r as f64).ln() - ((exterior_unknowns - r + 1) as f64).ln();
        r -= 1;
    }

    // Emit fixed-mine-count partitions first now that global satisfiability is verified.
    let fixed_weights = [1.0];
    for stats in fixed_parts {
        stats.visit_weighted_probabilities(cells, &fixed_weights, true, &mut visit);
    }

    let mut leave_one_out = vec![ProbPoly::empty(); var_parts.len()];
    root.collect_leave_one_out(&initial_outer, s_lo, s_hi, &mut leave_one_out);

    for (vp, other_dp) in var_parts.iter().zip(leave_one_out.iter()) {
        if other_dp.is_empty() {
            continue;
        }
        let mut max_log = f64::NEG_INFINITY;
        for &(m_j, n_j) in &vp.buckets {
            if n_j <= 0.0 {
                continue;
            }
            let log_n = n_j.ln();
            for (k, &d) in other_dp.coeffs.iter().enumerate() {
                if d <= 0.0 {
                    continue;
                }
                let s = other_dp.offset + k + m_j;
                if (s_lo..=s_hi).contains(&s) {
                    max_log = max_log.max(d.ln() + log_n + ext_log[s - s_lo]);
                }
            }
        }
        if !max_log.is_finite() {
            continue;
        }

        let mut bucket_weights = Vec::with_capacity(vp.buckets.len());
        for &(m_j, n_j) in &vp.buckets {
            if n_j <= 0.0 {
                bucket_weights.push(0.0);
                continue;
            }
            let log_n = n_j.ln();
            let mut sum_w = 0.0f64;
            for (k, &d) in other_dp.coeffs.iter().enumerate() {
                if d <= 0.0 {
                    continue;
                }
                let s = other_dp.offset + k + m_j;
                if (s_lo..=s_hi).contains(&s) {
                    sum_w += (d.ln() + log_n + ext_log[s - s_lo] - max_log).exp();
                }
            }
            bucket_weights.push(sum_w);
        }

        vp.stats
            .visit_weighted_probabilities(cells, &bucket_weights, true, &mut visit);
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
    steps_remaining: u64,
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
            let remaining = cell.value.remaining_mines(cell.neighbors);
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
            steps_remaining: u64::MAX,
        }
    }

    fn solve_partition<const LIMITED: bool>(
        mut self,
        max_steps: u64,
    ) -> (PartitionStatsByMineCount, u64) {
        self.steps_remaining = max_steps;
        #[cfg(feature = "debug")]
        {
            eprintln!("Solving partition:\n{self:#}");
        }
        let complete = self
            .solve_helper::<LIMITED>(BitSet::ZERO, T::ONE)
            .is_continue();
        let steps_used = if LIMITED {
            max_steps - self.steps_remaining
        } else {
            0
        };
        #[cfg(feature = "debug")]
        {
            eprintln!("Solved partition (complete={complete}, steps_used={steps_used}):\n{self:#}");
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
            steps_used,
        )
    }

    fn solve_helper<const LIMITED: bool>(
        &mut self,
        mut mines: BitSet<T, UnknownIdx>,
        multiplier: T,
    ) -> ControlFlow<()> {
        if LIMITED {
            if self.steps_remaining == 0 {
                return ControlFlow::Break(());
            }
            self.steps_remaining -= 1;
        }

        let Some(IndexedSolutionCount { id, solution_count }) = self.ordered_by_solutions.pop_min()
        else {
            self.record_tally(multiplier, mines);
            return ControlFlow::Continue(());
        };

        #[cfg(feature = "debug")]
        {
            eprintln!("Solving - pop opened: id: {id}, multiplier: {multiplier}, mines: {mines}");
        }
        self.opened_locked.set_bit(id);

        let unsolved = self.unsolved[id];
        let unknown_groups = unsolved.unknown_groups & !self.groups_locked;
        if unknown_groups.is_empty() {
            // nothing more to do on this path
            self.solve_helper::<LIMITED>(mines, multiplier)?;
            self.ordered_by_solutions.update(id, solution_count);
            self.opened_locked.clear_bit(id);
            return ControlFlow::Continue(());
        }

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
            self.process_cell_solution::<LIMITED>(siblings, unknown_groups, mines, multiplier)?;
        } else if unknown_groups.len() == 1 {
            // single group: directly place the remaining mines into the one group
            let UnknownGroup { start, len } =
                self.unknown_groups[unknown_groups.min_bit().unwrap()];
            debug_assert!(remaining_mines < len);
            mines |= BitSet::range_mask(start, remaining_mines);
            self.process_cell_solution::<LIMITED>(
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
        }

        self.restore_siblings(siblings);
        self.groups_locked &= !unknown_groups;
        self.ordered_by_solutions.update(id, solution_count);
        self.opened_locked.clear_bit(id);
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

    /// Enumerates mine distributions across multiple unlocked groups for a cell.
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

    // Given the <= 8 unlocked groups `[(start_bit, group_len)]` for this clue:
    // Precompute suffix_cap[g] = 0; suffix_cap[j] = suffix_cap[j + 1] + groups[j].len
    fn visit_group_assignments(
        groups: &[UnknownGroup], // (start_bit, group_len), len <= 8
        suffix_cap: &[u8],       // remaining max capacity from j..g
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
    #[cfg(any(test, feature = "debug"))]
    pub(super) fn val(&self) -> u16 {
        self.0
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
        MineField, Point,
        solver::partition::{BitSet, PartitionId},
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
        let mut field = MineField::create(spec);
        assert!(!field.partitions.is_empty());
        let orig_partition_count = field.partitions.len();

        // Artificially elevate next_partition_id to u16::MAX
        field.next_partition_id = PartitionId::MAX;
        // Inject an obsolete cell partition_id that is NOT in field.partitions
        field.cells[9].partition_id.0 = PartitionId::COMPACT_THRESHOLD.0 + 155;

        field.compact_partition();

        assert_eq!(field.partitions.len(), orig_partition_count);
        assert_eq!(field.next_partition_id.0, orig_partition_count as u16 + 1);
        // Dangling partition ID on cell 9 was reset
        assert_eq!(field.cells[9].partition_id.0, 0);

        // All active partition members have IDs <= orig_partition_count
        for &pid in field.partitions.keys() {
            assert!(pid.0 <= orig_partition_count as u16);
        }

        // Solving further when next_partition_id > COMPACT_THRESHOLD automatically triggers
        // compaction
        field.next_partition_id = PartitionId(PartitionId::COMPACT_THRESHOLD.0 + 911);
        field
            .set_cell(crate::Cell {
                point: Point { x: 0, y: 1 },
                value: crate::CellValue::Opened(2),
            })
            .unwrap();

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
                let missing = cell.value.remaining_mines(cell.neighbors) as u8;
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

    fn assert_partition_matches_oracle(field: &mut MineField) {
        use std::collections::{BTreeMap, HashSet};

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
    fn test_bitset_and_permutation_iterator_edge_cases() {
        let mut bs2 = BitSet::<u128>::ZERO;
        assert!(!bs2.bit(0));
        assert!(!bs2.bit(63));
        assert!(!bs2.bit(64));
        assert!(!bs2.bit(127));

        bs2.set_bit(3);
        bs2.set_bit(63);
        bs2.set_bit(64);
        bs2.set_bit(127);
        assert!(bs2.bit(3));
        assert!(bs2.bit(63));
        assert!(bs2.bit(64));
        assert!(bs2.bit(127));
        assert!(!bs2.bit(65));
        assert_eq!(bs2.len(), 4);
        assert_eq!(bs2.iter().collect::<Vec<_>>(), vec![3, 63, 64, 127]);

        bs2.clear_bit(64);
        assert!(!bs2.bit(64));
        assert_eq!(bs2.iter().collect::<Vec<_>>(), vec![3, 63, 127]);
    }

    #[test]
    fn test_bitset_partition_solver_matches_oracle_across_patterns() {
        let specs = [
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
        // Every clue is locally consistent (1<3, 1<3, 1<3, 2<3) so basic solving makes no progress,
        // yet N+S = 3 != W+E = 2 has zero valid global solutions.
        let mut field = MineField::create(
            ".1.
             1.1
             .2.",
        );
        assert_eq!(field.partitions.len(), 1);
        assert_partition_matches_oracle(&mut field);
        let stats = field.partitions.values_mut().next().unwrap().solve(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
        );
        assert!(stats.stats_by_mine_count.is_empty());
        assert!(stats.stats_by_mine_count.get_u128(0).is_none());
    }

    #[test]
    fn test_bitset_partition_solver_n2_over_64_members() {
        // 71x2 board with row 0 all '1's and row 1 all unknown:
        // 71 % 3 == 2 gives 71 opened clues (>64) and 71 unknown cells (>64), forcing
        // BitSetPartitionSolver<u128>, with two valid 24-mine solutions: {i % 3 == 0} and {i % 3 ==
        // 1}.
        let width = 71usize;
        let spec = format!("{}\n{}", "1".repeat(width), ".".repeat(width));
        let mut field = MineField::create(&spec);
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
    fn test_bitset_partition_solver_unknown_groups_size3_plus() {
        let specs = [
            // Single clue touching a size-3 unknown group
            "1.
             ..",
            // Two coupled clues forming a size-2 group and a size-5 group
            "1..
             .2.
             ...",
        ];

        for spec in specs {
            let mut field = MineField::create(spec);
            assert_partition_matches_oracle(&mut field);
        }
    }

    #[test]
    fn test_bitset_partition_solver_deep_tree_and_max_siblings() {
        let deep_specs = [
            // Multi-level branching chain with overlapping clues and backtracks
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
            .expect("center clue must be in partition");
        assert_eq!(center_unsolved.opened_siblings.len(), 20);
        assert_partition_matches_oracle(&mut max_sibling_field);
    }

    #[test]
    fn test_bitset_partition_solver_u128_exceeds_u64_max() {
        // 20 alternating 3-pockets (10 top, 10 bottom) connected by 19 '1' bridge clues:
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
}
