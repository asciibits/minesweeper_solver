//! Global and per-partition mine probability calculation utilities.

use crate::{
    EntropySource,
    bitset::IndexBox,
    cell::{Cell, CellIdx, CellValue},
    grid::Point,
    mine_field::DEFAULT_MINE_DENSITY,
    options::SolverError,
    partition::{
        MineCountTallies::{U64, U128},
        Partition, PartitionId, PartitionStats, PartitionStatsByMineCount, TallyCount, UnknownIdx,
    },
    utils::{next_f64_unit, next_usize_below},
};

/// Calculated mine probability state for a cell on a [`crate::MineField`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CellProbability {
    /// Probabilities have not been calculated yet (or were invalidated by a board update).
    NotCalculated,
    /// Exact probability computed without density approximation.
    Exact(f64),
    /// Estimated probability from density weighting or an interrupted search.
    Estimated(f64),
}

impl CellProbability {
    /// Returns `Some(probability)` if calculated, or `None` for [`CellProbability::NotCalculated`].
    #[inline]
    pub const fn value(&self) -> Option<f64> {
        match *self {
            Self::NotCalculated => None,
            Self::Exact(p) | Self::Estimated(p) => Some(p),
        }
    }

    /// Returns `true` when a numeric probability is available.
    #[inline]
    pub const fn is_calculated(&self) -> bool {
        !matches!(self, Self::NotCalculated)
    }

    /// Returns `true` when this is [`CellProbability::Exact`].
    #[inline]
    pub const fn is_exact(&self) -> bool {
        matches!(self, Self::Exact(_))
    }
}

/// An un-inferred unknown cell on the active frontier paired with its [`CellProbability`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrontierCell {
    /// Board coordinates of the frontier cell.
    pub point: Point,
    /// Calculated mine probability, or [`CellProbability::NotCalculated`] prior to solving.
    pub probability: CellProbability,
}

impl Partition {
    /// Populates cached per-cell marginal probabilities for `self` using `density` weighting.
    ///
    /// Preconditions:
    /// - `cells` reflects the current visible board state for every member in `self`.
    ///
    /// Postconditions:
    /// - If `self.stats()` is `None`, clears cached probabilities on `self`.
    /// - Otherwise, stores an entry in `self.probabilities` for each un-inferred unknown member:
    ///   [`CellProbability::Exact`] when `stats` has a single valid mine count, or
    ///   [`CellProbability::Estimated`] otherwise (bounded to `0.0..=1.0`).
    pub(crate) fn cache_density_probabilities(&mut self, cells: &[Cell], density: f64) {
        let Some(stats) = self.stats() else {
            self.clear_probabilities();
            return;
        };
        let mut probs = Vec::new();
        stats.visit_density_weighted_probabilities(cells, density, true, |idx, prob, is_exact| {
            probs.push((
                idx,
                if is_exact {
                    CellProbability::Exact(prob)
                } else {
                    CellProbability::Estimated(prob)
                },
            ));
        });
        self.set_probabilities(probs);
    }
}

impl PartitionStatsByMineCount {
    pub(crate) fn flagged_and_unknown_counts(&self, cells: &[Cell]) -> (u16, usize) {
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

    /// Invokes `visit(cell_idx, mine_prob, is_exact)` for each un-inferred unknown member by
    /// weighting `tallies` per mine-count bucket using `bucket_weights`.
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

    fn visit_forced_with_support_helper<T: TallyCount>(
        unknown_members: &IndexBox<UnknownIdx, CellIdx>,
        tallies: &[(u16, PartitionStats<T>)],
        cells: &[Cell],
        support: &[bool],
        out: &mut Vec<(CellIdx, CellValue)>,
    ) {
        'unknown: for (unknown_idx, &cell_idx) in unknown_members.enumerate_idx() {
            if !cells[cell_idx].value.is_unknown() {
                continue;
            }
            let mut is_cleared = true;
            let mut is_flagged = true;
            for ((_, stats), &supported) in tallies.iter().zip(support) {
                if !supported {
                    continue;
                }
                let tally = stats.cell_mine_tally[unknown_idx];
                is_cleared &= tally == T::from(0);
                is_flagged &= tally == stats.n;
                if !is_cleared && !is_flagged {
                    continue 'unknown;
                }
            }
            if is_cleared || is_flagged {
                out.push((
                    cell_idx,
                    if is_cleared {
                        CellValue::CLEARED
                    } else {
                        CellValue::INF_MINE
                    },
                ));
            }
        }
    }

    /// Appends globally forced `(CellIdx, CLEARED | INF_MINE)` deductions restricted to the
    /// mine-count buckets where `support[bucket_idx]` is `true`.
    fn visit_forced_with_support(
        &self,
        cells: &[Cell],
        support: &[bool],
        out: &mut Vec<(CellIdx, CellValue)>,
    ) {
        match &self.stats_by_mine_count {
            U64(tallies) => Self::visit_forced_with_support_helper(
                &self.unknown_members,
                tallies,
                cells,
                support,
                out,
            ),
            U128(tallies) => Self::visit_forced_with_support_helper(
                &self.unknown_members,
                tallies,
                cells,
                support,
                out,
            ),
        }
    }

    /// Estimates per-cell mine probabilities by weighting each mine-count bucket `m` in
    /// `log2` space using prior `density` (`(p/(1-p))^m * n`), marking results exact only when
    /// `exact_if_single_count` is `true` and a single valid mine count exists.
    ///
    /// Preconditions:
    /// - `self.stats_by_mine_count` contains non-empty valid mine-count buckets matching
    ///   `self.unknown_members`.
    ///
    /// Postconditions:
    /// - Invokes `visit(idx, prob, is_exact)` once per still-`UNKNOWN` cell in
    ///   `self.unknown_members` with `prob` clamped to `0.0..=1.0` (skipped when no unknown members
    ///   remain or `tally_buckets` is empty); `is_exact` is `true` only when
    ///   `exact_if_single_count` is `true` and exactly one mine-count bucket exists.
    pub(crate) fn visit_density_weighted_probabilities(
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
            self.visit_weighted_probabilities(cells, &weights, exact_if_single_count, visit);
            return;
        }

        let weights = Self::density_bucket_weights(&buckets, density);

        self.visit_weighted_probabilities(cells, &weights, false, visit);
    }

    fn density_bucket_weights(buckets: &[(usize, f64)], density: f64) -> Vec<f64> {
        let p = if density.is_nan() {
            DEFAULT_MINE_DENSITY
        } else {
            density.clamp(0.0, 1.0)
        };

        let mut weights = vec![0.0f64; buckets.len()];
        if p <= 0.0 {
            weights[0] = 1.0;
        } else if p >= 1.0 {
            *weights.last_mut().unwrap() = 1.0;
        } else {
            let log2_odds = (p / (1.0 - p)).log2();
            let mut max_log2 = f64::NEG_INFINITY;
            let mut log2s = Vec::with_capacity(buckets.len());
            for &(m, n) in buckets {
                if n <= 0.0 {
                    log2s.push(f64::NEG_INFINITY);
                    continue;
                }
                let lw = (m as f64) * log2_odds + n.log2();
                max_log2 = max_log2.max(lw);
                log2s.push(lw);
            }
            for (w, lw) in weights.iter_mut().zip(log2s) {
                if lw.is_finite() {
                    *w = (lw - max_log2).exp2();
                }
            }
        }
        weights
    }

    /// Samples a valid mine count for this partition weighted by `density` (clamped to
    /// `min_total_mines..=max_total_mines` inclusive).
    pub(crate) fn sample_density_mine_count(
        &self,
        cells: &[Cell],
        density: f64,
        min_total_mines: usize,
        max_total_mines: usize,
        entropy: &mut impl EntropySource,
    ) -> Option<u16> {
        let (flagged_count, _) = self.flagged_and_unknown_counts(cells);
        let buckets = self.tally_buckets(flagged_count)?;
        let flagged = usize::from(flagged_count);
        let mut filtered = Vec::new();
        for &(m, n) in &buckets {
            let total_m = m + flagged;
            if total_m >= min_total_mines && total_m <= max_total_mines {
                filtered.push((m, n));
            }
        }
        if filtered.is_empty() {
            return None;
        }
        let weights = Self::density_bucket_weights(&filtered, density);
        let idx = sample_weighted_index(&weights, entropy)?;
        Some((filtered[idx].0 + flagged) as u16)
    }
}

/// Sparse-offset polynomial of normalized solution counts and exact boolean reachability support
/// indexed by partition mine count.
#[derive(Clone)]
struct ProbPoly {
    offset: usize,
    coeffs: Vec<f64>,
    support: Vec<bool>,
}

impl ProbPoly {
    fn empty() -> Self {
        Self {
            offset: 0,
            coeffs: Vec::new(),
            support: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.support.is_empty()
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
        let len = m_max - m_min + 1;
        let mut coeffs = vec![0.0f64; len];
        let mut support = vec![false; len];
        for &(m, n) in buckets {
            if n > 0.0 {
                let idx = m - m_min;
                coeffs[idx] = n / max_n;
                support[idx] = true;
            }
        }
        Some(Self {
            offset: m_min,
            coeffs,
            support,
        })
    }

    fn normalize(offset: usize, mut coeffs: Vec<f64>, support: Vec<bool>) -> Self {
        if !support.iter().any(|&s| s) {
            return Self::empty();
        }
        let max_val = coeffs.iter().copied().fold(0.0f64, f64::max);
        if max_val > 0.0 && max_val.is_finite() {
            let inv = 1.0 / max_val;
            for c in &mut coeffs {
                *c *= inv;
            }
        }
        Self {
            offset,
            coeffs,
            support,
        }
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
        let range = (lo - self.offset)..=(hi - self.offset);
        Self::normalize(
            lo,
            self.coeffs[range.clone()].to_vec(),
            self.support[range].to_vec(),
        )
    }

    /// Convolves `a` and `b` keeping only mine-count sums in `valid_min..=valid_max`, normalizing
    /// floating coefficients while preserving exact boolean `support`.
    fn mul_trimmed(a: &Self, b: &Self, valid_min: usize, valid_max: usize) -> Self {
        if a.is_empty() || b.is_empty() {
            return Self::empty();
        }
        let lo = (a.offset + b.offset).max(valid_min);
        let hi = (a.max_m() + b.max_m()).min(valid_max);
        if lo > hi {
            return Self::empty();
        }

        let len = hi - lo + 1;
        let mut out = vec![0.0f64; len];
        let mut out_support = vec![false; len];
        let b_max_idx = b.coeffs.len() - 1;
        for (ia, (&ca, &sa)) in a.coeffs.iter().zip(a.support.iter()).enumerate() {
            if !sa {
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
            for (ib, (&cb, &sb)) in b.coeffs[j_lo..=j_hi]
                .iter()
                .zip(b.support[j_lo..=j_hi].iter())
                .enumerate()
            {
                if sb {
                    let dst = base + j_lo + ib - lo;
                    out[dst] += ca * cb;
                    out_support[dst] = true;
                }
            }
        }
        Self::normalize(lo, out, out_support)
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

    /// Recursively pushes `outer_dp` (the product of all partitions outside this subtree) down to
    /// every leaf, storing at `out[leaf_idx]` the leave-one-out convolution constrained to total
    /// partition mine sums `s_lo..=s_hi`.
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

    fn sample_leaf_sums(
        &self,
        target_sum: usize,
        entropy: &mut impl EntropySource,
        out: &mut [usize],
    ) {
        match &self.child {
            ProdChild::Leaf(idx) => {
                out[*idx] = target_sum;
            }
            ProdChild::Branch(left, right) => {
                let lo = left.min_m.max(target_sum.saturating_sub(right.max_m));
                let hi = left.max_m.min(target_sum.saturating_sub(right.min_m));
                let mut candidates = Vec::with_capacity(hi.saturating_sub(lo) + 1);
                let mut weights = Vec::with_capacity(hi.saturating_sub(lo) + 1);
                for s_l in lo..=hi {
                    let s_r = target_sum - s_l;
                    if let (Some(c_l), Some(c_r)) = (left.poly.get(s_l), right.poly.get(s_r)) {
                        candidates.push(s_l);
                        weights.push(c_l * c_r);
                    }
                }
                let chosen_idx = sample_weighted_index(&weights, entropy)
                    .expect("supported ProdNode target_sum must have valid child split");
                let s_l = candidates[chosen_idx];
                left.sample_leaf_sums(s_l, entropy, out);
                right.sample_leaf_sums(target_sum - s_l, entropy, out);
            }
        }
    }
}

impl ProbPoly {
    fn get(&self, m: usize) -> Option<f64> {
        let idx = m.checked_sub(self.offset)?;
        if idx < self.support.len() && self.support[idx] && self.coeffs[idx] > 0.0 {
            Some(self.coeffs[idx])
        } else {
            None
        }
    }
}

fn sample_weighted_index(weights: &[f64], entropy: &mut impl EntropySource) -> Option<usize> {
    let mut sum = 0.0f64;
    let mut positive_count = 0usize;
    let mut last_positive = 0usize;
    for (i, &w) in weights.iter().enumerate() {
        if w > 0.0 && w.is_finite() {
            sum += w;
            positive_count += 1;
            last_positive = i;
        }
    }
    if positive_count == 0 {
        return None;
    }
    if sum <= 0.0 || !sum.is_finite() {
        let mut pick = next_usize_below(entropy, positive_count);
        for (i, &w) in weights.iter().enumerate() {
            if w > 0.0 && w.is_finite() {
                if pick == 0 {
                    return Some(i);
                }
                pick -= 1;
            }
        }
        return Some(last_positive);
    }
    let threshold = next_f64_unit(entropy) * sum;
    let mut acc = 0.0f64;
    for (i, &w) in weights.iter().enumerate() {
        if w > 0.0 && w.is_finite() {
            acc += w;
            if acc >= threshold {
                return Some(i);
            }
        }
    }
    Some(last_positive)
}

pub(crate) struct ExactGlobalOutcome {
    pub(crate) exterior_probability: CellProbability,
    pub(crate) forced_partition_cells: Vec<(CellIdx, CellValue)>,
    pub(crate) forced_exterior_value: Option<CellValue>,
    pub(crate) has_variable_partitions: bool,
}

/// Computes exact global-mine-count forced deductions and marginal probabilities across all
/// completed partitions (`parts`), returning `None` if no valid global mine assignment exists.
///
/// - `cells`: backing board slice used to read remaining un-flagged unknown counts.
/// - `remaining_mines_all_unknowns`: total board mines not yet accounted for by `Mine`/`INF_MINE`.
/// - `exterior_unknowns`: count of un-inferred unknown cells outside any partition.
/// - `calculate_probabilities`: when `true`, computes and caches exact marginal probabilities on
///   each partition as well as the common exterior probability.
///
/// Preconditions:
/// - Every partition in `parts` has `stats().is_some()`.
/// - `exterior_unknowns` equals the count of `UNKNOWN` cells not belonging to any partition.
///
/// Postconditions:
/// - Returns `None` if no global mine assignment is satisfiable across partitions + exterior; in
///   that case partition probability caches may be partially skipped and the caller is responsible
///   for clearing cached probabilities on `MineField`.
/// - Returns `Some(ExactGlobalOutcome)` when satisfiable:
///   - `forced_partition_cells` / `forced_exterior_value` list every cell guaranteed safe or mine
///     by global mine-count coupling (already reflected consistently in each `Exact` probability).
///   - When `calculate_probabilities == true`, every partition in `parts` has up-to-date cached
///     [`CellProbability::Exact`] entries for its remaining unknown members (empty for solved
///     partitions), and `exterior_probability` is `Exact` iff `exterior_unknowns > 0` (else
///     `NotCalculated`).
///   - When `calculate_probabilities == false`, skips leave-one-out log2 probability weighting and
///     returns `exterior_probability == CellProbability::NotCalculated`.
pub(crate) fn populate_exact_probabilities<'a>(
    parts: impl IntoIterator<Item = &'a mut Partition>,
    cells: &[Cell],
    remaining_mines_all_unknowns: i64,
    exterior_unknowns: usize,
    calculate_probabilities: bool,
) -> Option<ExactGlobalOutcome> {
    if remaining_mines_all_unknowns < 0 {
        return None;
    }
    let rem = remaining_mines_all_unknowns as usize;

    struct VarPartition<'a> {
        partition: &'a mut Partition,
        buckets: Vec<(usize, f64)>,
    }

    let mut fixed_parts: Vec<&'a mut Partition> = Vec::new();
    let mut fixed_partition_mines = 0usize;
    let mut var_parts: Vec<VarPartition<'a>> = Vec::new();
    let mut var_polys: Vec<ProbPoly> = Vec::new();

    for partition in parts {
        let stats = partition.stats()?;
        let (flagged_count, unknown_count) = stats.flagged_and_unknown_counts(cells);
        let buckets = stats.tally_buckets(flagged_count)?;
        if buckets.len() == 1 {
            fixed_partition_mines += buckets[0].0;
            if calculate_probabilities {
                if unknown_count > 0 {
                    fixed_parts.push(partition);
                } else {
                    partition.set_probabilities(Vec::new());
                }
            }
        } else if unknown_count > 0 {
            let poly = ProbPoly::from_buckets(&buckets)?;
            var_polys.push(poly);
            var_parts.push(VarPartition { partition, buckets });
        } else if calculate_probabilities {
            partition.set_probabilities(Vec::new());
        }
    }

    let fixed_weights = [1.0];
    if var_parts.is_empty() {
        let rem_ext = rem as i64 - fixed_partition_mines as i64;
        if rem_ext < 0 || rem_ext > exterior_unknowns as i64 {
            return None;
        }
        for partition in fixed_parts {
            let mut probs = Vec::new();
            partition.stats()?.visit_weighted_probabilities(
                cells,
                &fixed_weights,
                true,
                |idx, prob, _| {
                    probs.push((idx, CellProbability::Exact(prob)));
                },
            );
            partition.set_probabilities(probs);
        }
        let forced_exterior_value = if exterior_unknowns > 0 {
            if rem_ext == 0 {
                Some(CellValue::CLEARED)
            } else if rem_ext as usize == exterior_unknowns {
                Some(CellValue::INF_MINE)
            } else {
                None
            }
        } else {
            None
        };
        return Some(ExactGlobalOutcome {
            exterior_probability: if calculate_probabilities && exterior_unknowns > 0 {
                let ext_prob = (rem_ext as f64 / exterior_unknowns as f64).clamp(0.0, 1.0);
                CellProbability::Exact(ext_prob)
            } else {
                CellProbability::NotCalculated
            },
            forced_partition_cells: Vec::new(),
            forced_exterior_value,
            has_variable_partitions: false,
        });
    }

    let root = ProdNode::build(&var_polys, 0, var_parts.len());
    let s_min = fixed_partition_mines + root.min_m;
    let s_max = fixed_partition_mines + root.max_m;
    let s_lo_i64 = (s_min as i64).max(rem as i64 - exterior_unknowns as i64);
    let s_hi_i64 = (s_max as i64).min(rem as i64);
    if s_lo_i64 > s_hi_i64 {
        return None;
    }
    let s_lo = s_lo_i64 as usize;
    let s_hi = s_hi_i64 as usize;

    let initial_outer = ProbPoly {
        offset: fixed_partition_mines,
        coeffs: vec![1.0],
        support: vec![true],
    };
    let total_poly = ProbPoly::mul_trimmed(&initial_outer, &root.poly, s_lo, s_hi);
    if total_poly.is_empty() {
        return None;
    }

    // Exact log2 C(exterior_unknowns, rem - s) relative to s = s_lo, computed via step ratios so
    // arbitrarily large boards never overflow f64.
    let ext_log2 = if calculate_probabilities {
        let mut table = vec![0.0f64; s_hi - s_lo + 1];
        let mut r = rem - s_lo;
        for idx in 1..table.len() {
            table[idx] =
                table[idx - 1] + (r as f64).log2() - ((exterior_unknowns - r + 1) as f64).log2();
            r -= 1;
        }
        table
    } else {
        Vec::new()
    };

    let forced_exterior_value = if exterior_unknowns > 0 {
        let mut any_ext_mine = false;
        let mut any_ext_safe = false;
        for (i, &supported) in total_poly.support.iter().enumerate() {
            if supported {
                let s = total_poly.offset + i;
                let ext_mines = rem - s;
                any_ext_mine |= ext_mines > 0;
                any_ext_safe |= ext_mines < exterior_unknowns;
            }
        }
        match (any_ext_mine, any_ext_safe) {
            (false, true) => Some(CellValue::CLEARED),
            (true, false) => Some(CellValue::INF_MINE),
            _ => None,
        }
    } else {
        None
    };

    let exterior_prob = if !calculate_probabilities || exterior_unknowns == 0 {
        CellProbability::NotCalculated
    } else {
        let mut max_total_log2 = f64::NEG_INFINITY;
        for (i, &c) in total_poly.coeffs.iter().enumerate() {
            if c > 0.0 {
                let s = total_poly.offset + i;
                max_total_log2 = max_total_log2.max(c.log2() + ext_log2[s - s_lo]);
            }
        }
        if !max_total_log2.is_finite() {
            if forced_exterior_value == Some(CellValue::INF_MINE) {
                CellProbability::Exact(1.0)
            } else {
                CellProbability::Exact(0.0)
            }
        } else {
            let mut sum_w = 0.0f64;
            let mut expected_ext_mines = 0.0f64;
            for (i, &c) in total_poly.coeffs.iter().enumerate() {
                if c > 0.0 {
                    let s = total_poly.offset + i;
                    let w = (c.log2() + ext_log2[s - s_lo] - max_total_log2).exp2();
                    sum_w += w;
                    expected_ext_mines += w * ((rem - s) as f64);
                }
            }
            CellProbability::Exact(
                ((expected_ext_mines / sum_w) / exterior_unknowns as f64).clamp(0.0, 1.0),
            )
        }
    };

    // Populate fixed-mine-count partitions now that global satisfiability is verified.
    for partition in fixed_parts {
        let mut probs = Vec::new();
        partition.stats()?.visit_weighted_probabilities(
            cells,
            &fixed_weights,
            true,
            |idx, prob, _| {
                probs.push((idx, CellProbability::Exact(prob)));
            },
        );
        partition.set_probabilities(probs);
    }

    let mut leave_one_out = vec![ProbPoly::empty(); var_parts.len()];
    root.collect_leave_one_out(&initial_outer, s_lo, s_hi, &mut leave_one_out);

    let mut forced_partition_cells = Vec::new();
    for (vp, other_dp) in var_parts.into_iter().zip(leave_one_out.iter()) {
        if other_dp.is_empty() {
            if calculate_probabilities {
                vp.partition.clear_probabilities();
            }
            continue;
        }
        let mut bucket_support = Vec::with_capacity(vp.buckets.len());
        let mut max_log2 = f64::NEG_INFINITY;
        for &(m_j, n_j) in &vp.buckets {
            if n_j <= 0.0 {
                bucket_support.push(false);
                continue;
            }
            let log2_n = if calculate_probabilities {
                n_j.log2()
            } else {
                0.0
            };
            let mut supported = false;
            for (k, (&d, &ok)) in other_dp
                .coeffs
                .iter()
                .zip(other_dp.support.iter())
                .enumerate()
            {
                if !ok {
                    continue;
                }
                let s = other_dp.offset + k + m_j;
                if (s_lo..=s_hi).contains(&s) {
                    supported = true;
                    if calculate_probabilities && d > 0.0 {
                        max_log2 = max_log2.max(d.log2() + log2_n + ext_log2[s - s_lo]);
                    }
                }
            }
            bucket_support.push(supported);
        }

        let Some(stats) = vp.partition.stats() else {
            continue;
        };
        stats.visit_forced_with_support(cells, &bucket_support, &mut forced_partition_cells);

        if !calculate_probabilities {
            continue;
        }

        let mut bucket_weights = Vec::with_capacity(vp.buckets.len());
        if !max_log2.is_finite() {
            for &supported in &bucket_support {
                bucket_weights.push(if supported { 1.0 } else { 0.0 });
            }
        } else {
            for (&(m_j, n_j), &supported) in vp.buckets.iter().zip(&bucket_support) {
                if !supported {
                    bucket_weights.push(0.0);
                    continue;
                }
                let log2_n = n_j.log2();
                let mut sum_w = 0.0f64;
                for (k, &d) in other_dp.coeffs.iter().enumerate() {
                    if d <= 0.0 {
                        continue;
                    }
                    let s = other_dp.offset + k + m_j;
                    if (s_lo..=s_hi).contains(&s) {
                        sum_w += (d.log2() + log2_n + ext_log2[s - s_lo] - max_log2).exp2();
                    }
                }
                bucket_weights.push(sum_w);
            }
        }

        let mut probs = Vec::new();
        stats.visit_weighted_probabilities(cells, &bucket_weights, true, |idx, prob, _| {
            probs.push((idx, CellProbability::Exact(prob)));
        });
        vp.partition.set_probabilities(probs);
    }

    Some(ExactGlobalOutcome {
        exterior_probability: exterior_prob,
        forced_partition_cells,
        forced_exterior_value,
        has_variable_partitions: true,
    })
}

/// Samples exact globally coupled partition mine counts `(partition_id, target_mines)` and the
/// exact exterior mine count `ext_mines` uniformly across all valid global mine assignments.
pub(crate) fn sample_exact_partition_mine_counts(
    parts: &[(PartitionId, &Partition)],
    cells: &[Cell],
    remaining_mines_all_unknowns: i64,
    exterior_unknowns: usize,
    entropy: &mut impl EntropySource,
) -> Result<(Vec<(PartitionId, u16)>, usize), SolverError> {
    if remaining_mines_all_unknowns < 0 {
        return Err(SolverError::Unsatisfiable);
    }
    let rem = remaining_mines_all_unknowns as usize;

    let mut targets: Vec<(PartitionId, u16)> = Vec::with_capacity(parts.len());
    let mut fixed_mines = 0usize;
    let mut var_ids: Vec<(PartitionId, u16)> = Vec::new();
    let mut var_polys: Vec<ProbPoly> = Vec::new();

    for &(pid, partition) in parts {
        let Some(stats) = partition.stats() else {
            return Err(SolverError::Unsatisfiable);
        };
        let (flagged_count, unknown_count) = stats.flagged_and_unknown_counts(cells);
        let Some(buckets) = stats.tally_buckets(flagged_count) else {
            return Err(SolverError::Unsatisfiable);
        };
        if buckets.len() == 1 || unknown_count == 0 {
            let total_m = buckets[0].0 + usize::from(flagged_count);
            fixed_mines += buckets[0].0;
            targets.push((pid, total_m as u16));
        } else {
            let poly = ProbPoly::from_buckets(&buckets).ok_or(SolverError::Unsatisfiable)?;
            var_polys.push(poly);
            var_ids.push((pid, flagged_count));
        }
    }

    if var_polys.is_empty() {
        let rem_ext = rem as i64 - fixed_mines as i64;
        if rem_ext < 0 || rem_ext > exterior_unknowns as i64 {
            return Err(SolverError::Unsatisfiable);
        }
        return Ok((targets, rem_ext as usize));
    }

    let root = ProdNode::build(&var_polys, 0, var_polys.len());
    let s_min = fixed_mines + root.min_m;
    let s_max = fixed_mines + root.max_m;
    let s_lo_i64 = (s_min as i64).max(rem as i64 - exterior_unknowns as i64);
    let s_hi_i64 = (s_max as i64).min(rem as i64);
    if s_lo_i64 > s_hi_i64 {
        return Err(SolverError::Unsatisfiable);
    }
    let s_lo = s_lo_i64 as usize;
    let s_hi = s_hi_i64 as usize;

    let total_poly = root.poly.trim(s_lo - fixed_mines, s_hi - fixed_mines);
    if total_poly.is_empty() {
        return Err(SolverError::Unsatisfiable);
    }

    let mut ext_log2 = vec![0.0f64; s_hi - s_lo + 1];
    let mut r = rem - s_lo;
    for idx in 1..ext_log2.len() {
        ext_log2[idx] =
            ext_log2[idx - 1] + (r as f64).log2() - ((exterior_unknowns - r + 1) as f64).log2();
        r -= 1;
    }

    let mut max_total_log2 = f64::NEG_INFINITY;
    for (i, &c) in total_poly.coeffs.iter().enumerate() {
        if c > 0.0 {
            let s = total_poly.offset + fixed_mines + i;
            max_total_log2 = max_total_log2.max(c.log2() + ext_log2[s - s_lo]);
        }
    }
    let mut s_candidates = Vec::new();
    let mut s_weights = Vec::new();
    for (i, &c) in total_poly.coeffs.iter().enumerate() {
        if c > 0.0 {
            let s = total_poly.offset + fixed_mines + i;
            s_candidates.push(s);
            let w = if max_total_log2.is_finite() {
                (c.log2() + ext_log2[s - s_lo] - max_total_log2).exp2()
            } else {
                1.0
            };
            s_weights.push(w);
        }
    }
    let chosen_s_idx =
        sample_weighted_index(&s_weights, entropy).ok_or(SolverError::Unsatisfiable)?;
    let chosen_s = s_candidates[chosen_s_idx];

    let mut var_targets = vec![0usize; var_polys.len()];
    root.sample_leaf_sums(chosen_s - fixed_mines, entropy, &mut var_targets);
    for ((pid, flagged), m) in var_ids.into_iter().zip(var_targets) {
        targets.push((pid, (m + usize::from(flagged)) as u16));
    }

    Ok((targets, rem - chosen_s))
}
