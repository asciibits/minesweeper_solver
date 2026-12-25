//! On-demand contradiction diagnosis for [`MineField`] using partition isolation and QuickXplain
//! Minimal Unsatisfiable Subset (MUS) extraction.
//!
//! Unlike the fast read-only [`MineField::invalid_cells`], which checks only direct single-cell
//! violations and basic unit propagation, [`MineField::diagnose_invalid`] (and its
//! `_with_timeout` / `_with_options` variants) runs a layered solver oracle (unit propagation ->
//! `Pair` -> exact partition backtracking) and separates local clue contradictions from global
//! mine-count contradictions.

use std::collections::{HashSet, VecDeque};
use std::time::Duration;

use crate::{
    Dimensions, MineField, Point, SolveDepth, SolveLimits, SolveOptions, SolverError,
    cell::api::{Cell as UserCell, CellValue as UserCellValue},
    options::SolveBudget,
};

/// Configuration for [`MineField::diagnose_invalid_with_options`].
///
/// # Mine Semantics
/// By default (`include_mines_as_suspect = false`), explicit [`CellValue::Mine`](crate::CellValue::Mine) cells are
/// treated as fixed ground truth matching [`MineField`]'s contract, so only [`CellValue::Opened`](crate::CellValue::Opened)
/// clues can appear in a conflict's MUS. Set [`Self::with_include_mines_as_suspect`] to `true` in
/// editor or debugging UIs where user-entered mines/flags may themselves be mistaken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DiagnoseOptions {
    include_mines_as_suspect: bool,
    limits: SolveLimits,
}

impl DiagnoseOptions {
    /// Creates default diagnostic options (`include_mines_as_suspect = false`, unlimited budget).
    #[inline]
    pub const fn new() -> Self {
        Self {
            include_mines_as_suspect: false,
            limits: SolveLimits::new(),
        }
    }

    /// Controls whether explicit [`CellValue::Mine`](crate::CellValue::Mine) cells may be removed as suspect constraints
    /// during MUS extraction.
    ///
    /// - `false` (default): `Mine` cells are fixed ground truth; only `Opened` clues are blamed.
    /// - `true`: `Mine` cells touching a failing component compete alongside `Opened` clues inside
    ///   the MUS (e.g., on `*1*` with `true`, all three cells form the MUS; with `false`, only the
    ///   `1` cell does).
    #[inline]
    pub const fn with_include_mines_as_suspect(mut self, include: bool) -> Self {
        self.include_mines_as_suspect = include;
        self
    }

    /// Sets work and duration limits bounding the diagnostic search.
    #[inline]
    pub const fn with_limits(mut self, limits: SolveLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Bounds the diagnostic search to at most `max_work` abstract solver work units.
    #[inline]
    pub const fn with_max_work(mut self, max_work: u64) -> Self {
        self.limits = self.limits.with_max_work(max_work);
        self
    }

    /// Bounds the diagnostic search to at most `max_duration`.
    #[inline]
    pub const fn with_max_duration(mut self, max_duration: Duration) -> Self {
        self.limits = self.limits.with_max_duration(max_duration);
        self
    }

    /// Returns whether explicit [`CellValue::Mine`](crate::CellValue::Mine) cells are treated as removable suspect
    /// constraints.
    #[inline]
    pub const fn include_mines_as_suspect(&self) -> bool {
        self.include_mines_as_suspect
    }

    /// Returns the [`SolveLimits`] bounding this diagnostic run.
    #[inline]
    pub const fn limits(&self) -> SolveLimits {
        self.limits
    }
}

/// Pipeline stage where diagnostic limits were exhausted, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetPhase {
    /// All stages completed within the configured limits.
    None,
    /// Limits expired while checking whether a connected component is satisfiable.
    ComponentCheck,
    /// A contradiction was proven, and limits expired while shrinking its conflict set with
    /// QuickXplain (so `is_minimal()` is `false` on that conflict).
    MusShrinking,
    /// All components were individually satisfiable, and limits expired while computing global
    /// mine-count bounds or verifying reachability.
    GlobalMineCount,
}

/// High-level classification returned by [`MineField::diagnose_invalid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosisStatus {
    /// No local, partition-level, or global mine-count contradiction exists.
    Valid,
    /// One or more connected frontier components are unsatisfiable; see
    /// [`InvalidDiagnosis::conflicts`].
    ///
    /// Note: if limits expired while shrinking a proven conflict, `status()` remains
    /// `Contradiction` while [`InvalidDiagnosis::budget_phase`] reports
    /// [`BudgetPhase::MusShrinking`] and the affected conflict has `is_minimal() == false`.
    Contradiction,
    /// Every connected frontier component is individually satisfiable, but no combination of
    /// valid partition mine counts plus exterior unknowns can match `required` (the board's
    /// configured [`MineField::mine_count`]).
    ///
    /// Note that `min_possible <= required <= max_possible` is still possible when valid partition
    /// mine counts have non-contiguous gaps (for example, two components each permitting `{0, 2}`
    /// mines cannot sum to `1`).
    GlobalMineCount {
        /// Configured total mine count on the board.
        required: u32,
        /// Minimum total mines achievable across fixed mines and all valid partition assignments.
        min_possible: u32,
        /// Maximum total mines achievable across fixed mines, partitions, and exterior unknowns.
        max_possible: u32,
    },
    /// Work or duration limits expired before any contradiction was proven (either during
    /// [`BudgetPhase::ComponentCheck`] or [`BudgetPhase::GlobalMineCount`]).
    BudgetExhausted,
}

/// A single isolated contradiction inside one connected frontier component.
///
/// # Subtle Cases
/// - **Non-uniqueness:** A component can contain more than one valid Minimal Unsatisfiable Subset
///   (for example, four clues forcing mines around a `1`, where any three suffice). QuickXplain
///   deterministically returns *one* minimal subset.
/// - **Multiple conflicts in one component:** At most one MUS is returned per unsatisfiable
///   connected component. Re-run diagnosis after fixing or clearing a cell from the returned MUS to
///   uncover any remaining overlapping conflicts in that component.
/// - **Partial results on budget exhaustion:** When [`Self::is_minimal`] is `false`,
///   [`Self::clues`] is still guaranteed to be unsatisfiable (assuming `include_mines_as_suspect`
///   matches the caller's semantics), but it may contain extraneous cells because shrinking stopped
///   early.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidConflict {
    /// The unsatisfiable subset of removable constraints (opened clues, plus explicit `Mine` cells
    /// when [`DiagnoseOptions::include_mines_as_suspect`] is `true`). When
    /// [`Self::is_minimal`] is `true`, modifying or clearing *any single cell* in `clues`
    /// resolves this contradiction.
    clues: Vec<Point>,
    /// Subset of [`Self::clues`] that are explicit `Mine` cells (non-empty only when
    /// [`DiagnoseOptions::include_mines_as_suspect`] is `true`).
    suspect_mines: Vec<Point>,
    /// Cell coordinates where basic unit propagation directly collided (`forced_mines > value` or
    /// `forced_mines + unknown_neighbors < value`), if the contradiction is reachable by unit
    /// propagation. Empty for deeper contradictions requiring `Pair`/partition backtracking.
    witness_cells: Vec<Point>,
    /// `true` when `clues` was proven strictly minimal within the configured budget; `false` if
    /// shrinking aborted early due to [`DiagnoseOptions::limits`].
    is_minimal: bool,
    /// `true` if clearing all cells in [`Self::clues`] still leaves at least one *disjoint*
    /// unsatisfiable conflict inside the same connected component.
    ///
    /// Note: `false` only means no *disjoint* conflict remains; an overlapping conflict sharing a
    /// clue with `clues` may still exist and will be surfaced on the next diagnosis after repair.
    has_additional_conflicts: bool,
}

impl InvalidConflict {
    /// Returns the conflicting clue coordinates (and suspect `Mine` cells when enabled).
    #[inline]
    pub fn clues(&self) -> &[Point] {
        &self.clues
    }

    /// Returns the subset of [`Self::clues`] that are explicit `Mine` cells.
    ///
    /// Empty when [`DiagnoseOptions::include_mines_as_suspect`] is `false`.
    #[inline]
    pub fn suspect_mines(&self) -> &[Point] {
        &self.suspect_mines
    }

    /// Returns witness cell coordinates where basic unit propagation directly collided, if any.
    #[inline]
    pub fn witness_cells(&self) -> &[Point] {
        &self.witness_cells
    }

    /// Returns `true` if [`Self::clues`] was proven strictly minimal within budget.
    #[inline]
    pub const fn is_minimal(&self) -> bool {
        self.is_minimal
    }

    /// Returns `true` if clearing all cells in [`Self::clues`] still leaves a disjoint conflict
    /// in the same connected component.
    #[inline]
    pub const fn has_additional_conflicts(&self) -> bool {
        self.has_additional_conflicts
    }
}

/// Diagnostic report produced by [`MineField::diagnose_invalid`] and its variants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidDiagnosis {
    status: DiagnosisStatus,
    conflicts: Vec<InvalidConflict>,
    mine_count_bounds: Option<(u32, u32)>,
    budget_phase: BudgetPhase,
}

impl InvalidDiagnosis {
    /// Returns the overall [`DiagnosisStatus`].
    #[inline]
    pub const fn status(&self) -> DiagnosisStatus {
        self.status
    }

    /// Returns isolated conflicts (one per unsatisfiable connected component).
    ///
    /// Empty when [`Self::status`] is [`DiagnosisStatus::Valid`] or
    /// [`DiagnosisStatus::GlobalMineCount`].
    #[inline]
    pub fn conflicts(&self) -> &[InvalidConflict] {
        &self.conflicts
    }

    /// Returns `true` when no contradiction was found ([`DiagnosisStatus::Valid`]).
    #[inline]
    pub const fn is_valid(&self) -> bool {
        matches!(self.status, DiagnosisStatus::Valid)
    }

    /// Returns `(min_possible, max_possible)` achievable total mines when the board has no local
    /// partition contradiction and bounds completed within budget (populated for both
    /// [`DiagnosisStatus::Valid`] and [`DiagnosisStatus::GlobalMineCount`]).
    #[inline]
    pub const fn mine_count_bounds(&self) -> Option<(u32, u32)> {
        self.mine_count_bounds
    }

    /// Returns the configured total mine count when
    /// [`Self::status`] is [`DiagnosisStatus::GlobalMineCount`].
    #[inline]
    pub const fn required_mines(&self) -> Option<u32> {
        match self.status {
            DiagnosisStatus::GlobalMineCount { required, .. } => Some(required),
            _ => None,
        }
    }

    /// Returns the minimum achievable total mine count when available (populated for both
    /// [`DiagnosisStatus::Valid`] and [`DiagnosisStatus::GlobalMineCount`]).
    #[inline]
    pub const fn min_possible_mines(&self) -> Option<u32> {
        match self.mine_count_bounds {
            Some((min_m, _)) => Some(min_m),
            None => None,
        }
    }

    /// Returns the maximum achievable total mine count when available (populated for both
    /// [`DiagnosisStatus::Valid`] and [`DiagnosisStatus::GlobalMineCount`]).
    #[inline]
    pub const fn max_possible_mines(&self) -> Option<u32> {
        match self.mine_count_bounds {
            Some((_, max_m)) => Some(max_m),
            None => None,
        }
    }

    /// Returns the [`BudgetPhase`] where work or duration limits expired, or
    /// [`BudgetPhase::None`] if diagnosis completed cleanly.
    #[inline]
    pub const fn budget_phase(&self) -> BudgetPhase {
        self.budget_phase
    }

    /// Returns `true` if any stage hit its configured work or duration limit.
    #[inline]
    pub const fn timed_out(&self) -> bool {
        !matches!(self.budget_phase, BudgetPhase::None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Constraint {
    point: Point,
    value: UserCellValue,
}

enum SatResult {
    Sat,
    Unsat(Vec<Point>),
    BudgetExhausted,
}

struct Snapshot {
    dims: Dimensions,
    walls: Vec<Point>,
    fixed_mines: Vec<Point>,
    removable: Vec<Constraint>,
    mine_count: Option<u32>,
}

fn neighbor_points(dims: Dimensions, pt: Point) -> impl Iterator<Item = Point> {
    let x0 = pt.x.saturating_sub(1);
    let y0 = pt.y.saturating_sub(1);
    let x1 = (pt.x + 1).min(dims.width().saturating_sub(1));
    let y1 = (pt.y + 1).min(dims.height().saturating_sub(1));
    (y0..=y1).flat_map(move |y| {
        (x0..=x1).filter_map(move |x| (x != pt.x || y != pt.y).then_some(Point::new(x, y)))
    })
}

impl Snapshot {
    fn from_mine_field(field: &MineField, include_mines_as_suspect: bool) -> Self {
        let dims = field.dimensions();
        let mut walls = Vec::new();
        let mut fixed_mines = Vec::new();
        let mut removable = Vec::new();

        // Snapshot committed user-visible values only, ignoring solver-derived CLEARED / INF_MINE
        // so the MUS blames only actual input clues (never arbitrary propagation order).
        for pt in dims.points() {
            let cell = field.cell(pt);
            match cell.value {
                UserCellValue::Wall => walls.push(pt),
                UserCellValue::Mine => {
                    if include_mines_as_suspect {
                        removable.push(Constraint {
                            point: pt,
                            value: UserCellValue::Mine,
                        });
                    } else {
                        fixed_mines.push(pt);
                    }
                }
                UserCellValue::Opened(v) => removable.push(Constraint {
                    point: pt,
                    value: UserCellValue::Opened(v),
                }),
                UserCellValue::Unknown => {}
            }
        }

        removable.sort_by_key(|c| (c.point.y, c.point.x));
        Self {
            dims,
            walls,
            fixed_mines,
            removable,
            mine_count: field.mine_count(),
        }
    }

    /// Groups removable constraints into connected components where two constraints are linked if
    /// they are adjacent or share a common adjacent cell (ignoring walls).
    fn connected_components(&self) -> Vec<Vec<Constraint>> {
        let n = self.removable.len();
        if n == 0 {
            return Vec::new();
        }
        let wall_set: HashSet<Point> = self.walls.iter().copied().collect();
        let mut cell_to_constraints: Vec<Vec<usize>> =
            vec![Vec::new(); (self.dims.width() * self.dims.height()) as usize];
        let idx_of = |pt: Point| (pt.y * self.dims.width() + pt.x) as usize;

        for (ci, c) in self.removable.iter().enumerate() {
            cell_to_constraints[idx_of(c.point)].push(ci);
            if matches!(c.value, UserCellValue::Opened(_)) {
                for npt in neighbor_points(self.dims, c.point) {
                    if !wall_set.contains(&npt) {
                        cell_to_constraints[idx_of(npt)].push(ci);
                    }
                }
            }
        }

        let mut visited = vec![false; n];
        let mut components = Vec::new();
        let mut queue = VecDeque::new();
        for start in 0..n {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back(start);
            let mut comp = Vec::new();
            while let Some(ci) = queue.pop_front() {
                let c = self.removable[ci];
                comp.push(c);
                let mut visit_cell = |pt: Point| {
                    for &other in &cell_to_constraints[idx_of(pt)] {
                        if !visited[other] {
                            visited[other] = true;
                            queue.push_back(other);
                        }
                    }
                };
                visit_cell(c.point);
                if matches!(c.value, UserCellValue::Opened(_)) {
                    for npt in neighbor_points(self.dims, c.point) {
                        if !wall_set.contains(&npt) {
                            visit_cell(npt);
                        }
                    }
                }
            }
            comp.sort_by_key(|c| (c.point.y, c.point.x));
            components.push(comp);
        }
        components
    }

    /// Builds a minimal cropped `MineField` covering `constraints` (padded by 1 cell so every
    /// neighbor of every active `Opened` clue is preserved verbatim) with `mine_count = None`.
    fn build_cropped_field(&self, constraints: &[Constraint]) -> (MineField, Point) {
        let mut min_x = self.dims.width();
        let mut min_y = self.dims.height();
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        for c in constraints {
            min_x = min_x.min(c.point.x);
            min_y = min_y.min(c.point.y);
            max_x = max_x.max(c.point.x);
            max_y = max_y.max(c.point.y);
        }
        let x0 = min_x.saturating_sub(1);
        let y0 = min_y.saturating_sub(1);
        let x1 = (max_x + 1).min(self.dims.width() - 1);
        let y1 = (max_y + 1).min(self.dims.height() - 1);
        let crop_dims = Dimensions::new(x1 - x0 + 1, y1 - y0 + 1);
        let mut field = MineField::new(crop_dims);

        let mut cells = Vec::new();
        for &w in &self.walls {
            if w.x >= x0 && w.x <= x1 && w.y >= y0 && w.y <= y1 {
                cells.push(UserCell {
                    point: Point::new(w.x - x0, w.y - y0),
                    value: UserCellValue::Wall,
                });
            }
        }
        for &m in &self.fixed_mines {
            if m.x >= x0 && m.x <= x1 && m.y >= y0 && m.y <= y1 {
                cells.push(UserCell {
                    point: Point::new(m.x - x0, m.y - y0),
                    value: UserCellValue::Mine,
                });
            }
        }
        for c in constraints {
            cells.push(UserCell {
                point: Point::new(c.point.x - x0, c.point.y - y0),
                value: c.value,
            });
        }
        let _ = field.set_cells(cells);
        (field, Point::new(x0, y0))
    }

    fn build_full_raw_field(&self) -> MineField {
        let mut field = MineField::new(self.dims);
        let mut cells =
            Vec::with_capacity(self.walls.len() + self.fixed_mines.len() + self.removable.len());
        for &w in &self.walls {
            cells.push(UserCell {
                point: w,
                value: UserCellValue::Wall,
            });
        }
        for &m in &self.fixed_mines {
            cells.push(UserCell {
                point: m,
                value: UserCellValue::Mine,
            });
        }
        for &c in &self.removable {
            cells.push(UserCell {
                point: c.point,
                value: c.value,
            });
        }
        let _ = field.set_cells(cells);
        field
    }
}

fn check_sat(
    snapshot: &Snapshot,
    constraints: &[Constraint],
    budget: &mut SolveBudget,
) -> SatResult {
    if constraints.is_empty() {
        return SatResult::Sat;
    }
    if budget.check_exhausted() {
        return SatResult::BudgetExhausted;
    }

    let (mut field, origin) = snapshot.build_cropped_field(constraints);
    let translate = |pts: Vec<Point>| {
        pts.into_iter()
            .map(|p| Point::new(p.x + origin.x, p.y + origin.y))
            .collect::<Vec<_>>()
    };

    // Layer 1: fast read-only single-cell + basic unit propagation.
    let basic_invalid: Vec<Point> = field.invalid_cells().collect();
    if !basic_invalid.is_empty() {
        budget.consume_work(1);
        return SatResult::Unsat(translate(basic_invalid));
    }

    // Layer 2: Pair deduction pass (cheap and catches many overlapping conflicts).
    let pair_opts = apply_budget_to_options(
        SolveOptions::new()
            .with_solve_depth(SolveDepth::Pair)
            .with_return_early(false),
        budget,
    );
    let pair_outcome = field.solve_with_options(pair_opts);
    consume_outcome_work(pair_opts, pair_outcome.remaining_work(), budget);
    let pair_invalid: Vec<Point> = field.invalid_cells().collect();
    if !pair_invalid.is_empty() {
        return SatResult::Unsat(translate(pair_invalid));
    }
    if pair_outcome.was_interrupted() || budget.check_exhausted() {
        return SatResult::BudgetExhausted;
    }

    // Layer 3: exact Complete partition backtracking (unconstrained mine count).
    let complete_opts = apply_budget_to_options(
        SolveOptions::new()
            .with_solve_depth(SolveDepth::Complete)
            .with_return_early(false),
        budget,
    );
    let complete_outcome = field.solve_with_options(complete_opts);
    consume_outcome_work(complete_opts, complete_outcome.remaining_work(), budget);
    let complete_invalid: Vec<Point> = field.invalid_cells().collect();
    if !complete_invalid.is_empty() {
        return SatResult::Unsat(translate(complete_invalid));
    }
    if complete_outcome.was_interrupted() || budget.check_exhausted() {
        return SatResult::BudgetExhausted;
    }

    // Confirm no partition has zero solutions.
    let sample_opts = apply_budget_to_options(
        SolveOptions::new()
            .with_solve_depth(SolveDepth::Complete)
            .with_return_early(false),
        budget,
    );
    match field.sample_board_with_options(sample_opts, 1u64) {
        Ok(_) => SatResult::Sat,
        Err(SolverError::Unsatisfiable) => SatResult::Unsat(Vec::new()),
        Err(SolverError::BudgetExhausted) => SatResult::BudgetExhausted,
        Err(_) => SatResult::Unsat(Vec::new()),
    }
}

fn apply_budget_to_options(opts: SolveOptions, budget: &SolveBudget) -> SolveOptions {
    budget.remaining_options_for(opts)
}

fn consume_outcome_work(opts: SolveOptions, remaining: Option<u64>, budget: &mut SolveBudget) {
    if let Some(started) = opts.max_work() {
        let consumed = started.saturating_sub(remaining.unwrap_or(0));
        budget.consume_work(consumed);
    }
}

/// Junker's QuickXplain algorithm: given `background` (SAT) and `candidates` such that
/// `background ∪ candidates` is UNSAT, returns a strictly minimal subset `D ⊆ candidates` such
/// that `background ∪ D` is UNSAT.
fn quickxplain(
    snapshot: &Snapshot,
    background: &[Constraint],
    candidates: &[Constraint],
    budget: &mut SolveBudget,
) -> Result<Vec<Constraint>, ()> {
    if !background.is_empty() {
        match check_sat(snapshot, background, budget) {
            SatResult::Unsat(_) => return Ok(Vec::new()),
            SatResult::BudgetExhausted => return Err(()),
            SatResult::Sat => {}
        }
    }
    if candidates.len() <= 1 {
        return Ok(candidates.to_vec());
    }

    let mid = candidates.len() / 2;
    let (c1, c2) = candidates.split_at(mid);

    let mut b_plus_c1 = Vec::with_capacity(background.len() + c1.len());
    b_plus_c1.extend_from_slice(background);
    b_plus_c1.extend_from_slice(c1);
    let d2 = quickxplain(snapshot, &b_plus_c1, c2, budget)?;

    let mut b_plus_d2 = Vec::with_capacity(background.len() + d2.len());
    b_plus_d2.extend_from_slice(background);
    b_plus_d2.extend_from_slice(&d2);
    let mut d1 = quickxplain(snapshot, &b_plus_d2, c1, budget)?;

    d1.extend(d2);
    Ok(d1)
}

fn split_clues_and_suspect_mines(constraints: &[Constraint]) -> (Vec<Point>, Vec<Point>) {
    let clues = constraints.iter().map(|c| c.point).collect();
    let suspect_mines = constraints
        .iter()
        .filter(|c| c.value == UserCellValue::Mine)
        .map(|c| c.point)
        .collect();
    (clues, suspect_mines)
}

fn select_witness_cells(
    mus: &[Constraint],
    mus_witness: Vec<Point>,
    initial_witness: Vec<Point>,
) -> Vec<Point> {
    if !mus_witness.is_empty() {
        return mus_witness;
    }
    let mus_pts: HashSet<Point> = mus.iter().map(|c| c.point).collect();
    let intersecting: Vec<Point> = initial_witness
        .iter()
        .copied()
        .filter(|p| mus_pts.contains(p))
        .collect();
    if !intersecting.is_empty() {
        intersecting
    } else {
        initial_witness
    }
}

/// Fast O(|comp|) check for direct single-cell local violations before calling QuickXplain.
///
/// Matches [`MineField::invalid_cells`] semantics: an opened cell `p` with value `v` violates its
/// local bounds when either:
/// - `v > adj_unopened_and_mines` (not enough unopened/mine neighbors left to satisfy `v`), or
/// - `v < adj_fixed_mines` (already touches too many fixed ground-truth mines), or
/// - `include_mines_as_suspect` is `true` and `v < adj_fixed_mines + adj_suspect_mines`.
///
/// In the first two cases `{p}` is returned directly as a 1-cell MUS; in the third case, `p`
/// paired with the first `v - adj_fixed_mines + 1` adjacent suspect mines (at most 9 cells total)
/// forms an exact minimal MUS in O(1) without calling the solver.
fn direct_local_mus(snapshot: &Snapshot, comp: &[Constraint]) -> Option<InvalidConflict> {
    let w = snapshot.dims.width() as usize;
    let h = snapshot.dims.height() as usize;
    let idx_of = |pt: Point| pt.y as usize * w + pt.x as usize;

    const CELL_UNKNOWN: u8 = 0;
    const CELL_OPENED: u8 = 1;
    const CELL_WALL: u8 = 2;
    const CELL_FIXED_MINE: u8 = 3;
    const CELL_SUSPECT_MINE: u8 = 4;

    let mut kind = vec![CELL_UNKNOWN; w * h];
    for &pt in &snapshot.walls {
        kind[idx_of(pt)] = CELL_WALL;
    }
    for &pt in &snapshot.fixed_mines {
        kind[idx_of(pt)] = CELL_FIXED_MINE;
    }
    for c in comp {
        kind[idx_of(c.point)] = match c.value {
            UserCellValue::Opened(_) => CELL_OPENED,
            UserCellValue::Mine => CELL_SUSPECT_MINE,
            _ => CELL_UNKNOWN,
        };
    }

    for c in comp {
        let UserCellValue::Opened(target) = c.value else {
            continue;
        };
        let mut adj_fixed_mines = 0u8;
        let mut adj_possible = 0u8;
        let mut adj_suspect = Vec::new();
        for npt in neighbor_points(snapshot.dims, c.point) {
            match kind[idx_of(npt)] {
                CELL_FIXED_MINE => {
                    adj_fixed_mines += 1;
                    adj_possible += 1;
                }
                CELL_SUSPECT_MINE => {
                    adj_suspect.push(npt);
                    adj_possible += 1;
                }
                CELL_UNKNOWN => adj_possible += 1,
                _ => {}
            }
        }

        if target > adj_possible || target < adj_fixed_mines {
            return Some(InvalidConflict {
                clues: vec![c.point],
                suspect_mines: Vec::new(),
                witness_cells: vec![c.point],
                is_minimal: true,
                has_additional_conflicts: false,
            });
        }

        let total_mines = adj_fixed_mines as usize + adj_suspect.len();
        if (target as usize) < total_mines {
            adj_suspect.sort_by_key(|p| (p.y, p.x));
            let need = (target - adj_fixed_mines) as usize + 1;
            let suspect_mines: Vec<Point> = adj_suspect.into_iter().take(need).collect();
            let mut clues = Vec::with_capacity(1 + suspect_mines.len());
            clues.push(c.point);
            clues.extend_from_slice(&suspect_mines);
            clues.sort_by_key(|p| (p.y, p.x));
            return Some(InvalidConflict {
                clues,
                suspect_mines,
                witness_cells: vec![c.point],
                is_minimal: true,
                has_additional_conflicts: false,
            });
        }
    }
    None
}

/// Runs deterministic unit propagation with per-cell provenance tracking on `comp`.
///
/// When a collision is detected at opened cell `w`, walks backward along forcing-clue provenance
/// links to return `(cone, witness_cells)` where `cone` is typically far smaller than `comp`.
fn unit_prop_conflict_cone(
    snapshot: &Snapshot,
    comp: &[Constraint],
) -> Option<(Vec<Constraint>, Point)> {
    const STATE_UNKNOWN: u8 = 0;
    const STATE_SAFE: u8 = 1;
    const STATE_MINE: u8 = 2;

    let w = snapshot.dims.width() as usize;
    let h = snapshot.dims.height() as usize;
    let len = w * h;
    let idx_of = |pt: Point| pt.y as usize * w + pt.x as usize;

    let mut state = vec![STATE_UNKNOWN; len];
    let mut reason: Vec<Option<usize>> = vec![None; len];
    let mut is_opened = vec![false; len];

    for &pt in &snapshot.walls {
        state[idx_of(pt)] = STATE_SAFE;
    }
    for &pt in &snapshot.fixed_mines {
        state[idx_of(pt)] = STATE_MINE;
    }
    let mut queue = VecDeque::new();
    let mut in_queue = vec![false; comp.len()];
    for (ci, c) in comp.iter().enumerate() {
        let slot = idx_of(c.point);
        match c.value {
            UserCellValue::Opened(_) => {
                state[slot] = STATE_SAFE;
                reason[slot] = Some(ci);
                is_opened[slot] = true;
                in_queue[ci] = true;
                queue.push_back(ci);
            }
            UserCellValue::Mine => {
                state[slot] = STATE_MINE;
                reason[slot] = Some(ci);
            }
            _ => {}
        }
    }

    let mut cell_to_opened: Vec<Vec<usize>> = vec![Vec::new(); len];
    for (ci, c) in comp.iter().enumerate() {
        if matches!(c.value, UserCellValue::Opened(_)) {
            for npt in neighbor_points(snapshot.dims, c.point) {
                cell_to_opened[idx_of(npt)].push(ci);
            }
        }
    }

    while let Some(ci) = queue.pop_front() {
        in_queue[ci] = false;
        let c = comp[ci];
        let UserCellValue::Opened(target) = c.value else {
            continue;
        };

        let mut forced_mines = 0u8;
        let mut unknown_pts = [Point::new(0, 0); 8];
        let mut unknown_len = 0usize;
        for npt in neighbor_points(snapshot.dims, c.point) {
            match state[idx_of(npt)] {
                STATE_MINE => forced_mines += 1,
                STATE_SAFE => {}
                _ => {
                    unknown_pts[unknown_len] = npt;
                    unknown_len += 1;
                }
            }
        }

        let unknown_count = unknown_len as u8;
        if forced_mines > target || forced_mines + unknown_count < target {
            // Walk backward through provenance links to isolate the small causal cone.
            let mut in_cone = vec![false; comp.len()];
            let mut trace = VecDeque::new();
            in_cone[ci] = true;
            trace.push_back(ci);
            while let Some(cur) = trace.pop_front() {
                let cc = comp[cur];
                if !matches!(cc.value, UserCellValue::Opened(_)) {
                    continue;
                }
                for npt in neighbor_points(snapshot.dims, cc.point) {
                    if let Some(src) = reason[idx_of(npt)]
                        && !in_cone[src]
                    {
                        in_cone[src] = true;
                        trace.push_back(src);
                    }
                }
            }
            let cone: Vec<Constraint> = comp
                .iter()
                .enumerate()
                .filter_map(|(i, &cc)| in_cone[i].then_some(cc))
                .collect();
            return Some((cone, c.point));
        }

        if unknown_count == 0 {
            continue;
        }
        let forced_state = if forced_mines == target {
            STATE_SAFE
        } else if forced_mines + unknown_count == target {
            STATE_MINE
        } else {
            continue;
        };

        for &upt in &unknown_pts[..unknown_len] {
            let uslot = idx_of(upt);
            if state[uslot] == STATE_UNKNOWN {
                state[uslot] = forced_state;
                reason[uslot] = Some(ci);
                for &other_ci in &cell_to_opened[uslot] {
                    if !in_queue[other_ci] {
                        in_queue[other_ci] = true;
                        queue.push_back(other_ci);
                    }
                }
            }
        }
    }
    None
}

fn has_disjoint_conflict_bounded(
    snapshot: &Snapshot,
    comp: &[Constraint],
    mus_clues: &[Point],
    budget: &mut SolveBudget,
) -> bool {
    if budget.check_exhausted() {
        return false;
    }
    let mus_set: HashSet<Point> = mus_clues.iter().copied().collect();
    let remaining: Vec<Constraint> = comp
        .iter()
        .copied()
        .filter(|c| !mus_set.contains(&c.point))
        .collect();
    if remaining.is_empty() {
        return false;
    }
    // Cap this optional secondary check so a huge component with a trivial 1-cell conflict
    // finishes promptly instead of exhausting the caller's entire timeout.
    let mut probe_opts = SolveOptions::new()
        .with_max_work(250_000)
        .with_max_duration(Duration::from_millis(20))
        .with_return_early(false);
    probe_opts = budget.remaining_options_for(probe_opts);
    let mut probe_budget = SolveBudget::from_options(probe_opts);
    let res = check_sat(snapshot, &remaining, &mut probe_budget);
    budget.consume_work(probe_budget.work_used());
    matches!(res, SatResult::Unsat(_))
}

pub(crate) fn diagnose_mine_field(field: &MineField, options: DiagnoseOptions) -> InvalidDiagnosis {
    let snapshot = Snapshot::from_mine_field(field, options.include_mines_as_suspect);
    let mut init_opts = SolveOptions::new().with_return_early(false);
    if let Some(w) = options.limits.max_work() {
        init_opts = init_opts.with_max_work(w);
    }
    if let Some(d) = options.limits.max_duration() {
        init_opts = init_opts.with_max_duration(d);
    }
    let mut budget = SolveBudget::from_options(init_opts);
    let mut conflicts = Vec::new();
    let mut budget_phase = BudgetPhase::None;

    for comp in snapshot.connected_components() {
        if budget.check_exhausted() {
            budget_phase = BudgetPhase::ComponentCheck;
            break;
        }

        // Fast path 1: direct single-cell violation (zero solver calls, O(|comp|)).
        if let Some(mut conflict) = direct_local_mus(&snapshot, &comp) {
            budget.consume_work(1);
            conflict.has_additional_conflicts =
                has_disjoint_conflict_bounded(&snapshot, &comp, &conflict.clues, &mut budget);
            conflicts.push(conflict);
            continue;
        }

        // Fast path 2: unit-propagation provenance cone to avoid running QuickXplain on huge
        // connected components (e.g. 50x50 boards).
        let (candidate_set, initial_witness) =
            if let Some((cone, witness)) = unit_prop_conflict_cone(&snapshot, &comp) {
                budget.consume_work(1);
                let seed = if cone.len() < comp.len()
                    && matches!(
                        check_sat(&snapshot, &cone, &mut budget),
                        SatResult::Unsat(_)
                    ) {
                    cone
                } else {
                    comp.clone()
                };
                (seed, vec![witness])
            } else {
                match check_sat(&snapshot, &comp, &mut budget) {
                    SatResult::Sat => continue,
                    SatResult::BudgetExhausted => {
                        budget_phase = BudgetPhase::ComponentCheck;
                        break;
                    }
                    SatResult::Unsat(w) => (comp.clone(), w),
                }
            };

        match quickxplain(&snapshot, &[], &candidate_set, &mut budget) {
            Ok(mut mus) => {
                mus.sort_by_key(|c| (c.point.y, c.point.x));
                let (clues, suspect_mines) = split_clues_and_suspect_mines(&mus);
                let mus_witness = match check_sat(&snapshot, &mus, &mut budget) {
                    SatResult::Unsat(w) => w,
                    _ => Vec::new(),
                };
                let witness_cells = select_witness_cells(&mus, mus_witness, initial_witness);
                let has_additional_conflicts =
                    has_disjoint_conflict_bounded(&snapshot, &comp, &clues, &mut budget);

                conflicts.push(InvalidConflict {
                    clues,
                    suspect_mines,
                    witness_cells,
                    is_minimal: true,
                    has_additional_conflicts,
                });
            }
            Err(()) => {
                let (clues, suspect_mines) = split_clues_and_suspect_mines(&candidate_set);
                conflicts.push(InvalidConflict {
                    clues,
                    suspect_mines,
                    witness_cells: initial_witness,
                    is_minimal: false,
                    has_additional_conflicts: false,
                });
                budget_phase = BudgetPhase::MusShrinking;
                break;
            }
        }
    }

    if !conflicts.is_empty() {
        return InvalidDiagnosis {
            status: DiagnosisStatus::Contradiction,
            conflicts,
            mine_count_bounds: None,
            budget_phase,
        };
    }

    if !matches!(budget_phase, BudgetPhase::None) {
        return InvalidDiagnosis {
            status: DiagnosisStatus::BudgetExhausted,
            conflicts,
            mine_count_bounds: None,
            budget_phase,
        };
    }

    // No connected component is locally unsatisfiable; compute exact achievable mine-count bounds
    // for both Valid and GlobalMineCount responses.
    let mut full = snapshot.build_full_raw_field();
    let opts = apply_budget_to_options(
        SolveOptions::new()
            .with_solve_depth(SolveDepth::Complete)
            .with_return_early(false),
        &budget,
    );
    let outcome = full.solve_with_options(opts);
    consume_outcome_work(opts, outcome.remaining_work(), &mut budget);
    if outcome.was_interrupted() || budget.check_exhausted() {
        return InvalidDiagnosis {
            status: DiagnosisStatus::BudgetExhausted,
            conflicts,
            mine_count_bounds: None,
            budget_phase: BudgetPhase::GlobalMineCount,
        };
    }

    let mine_count_bounds = full.achievable_mine_count_range();
    if let Some(required) = snapshot.mine_count
        && let Some((min_possible, max_possible)) = mine_count_bounds
    {
        if required < min_possible || required > max_possible {
            return InvalidDiagnosis {
                status: DiagnosisStatus::GlobalMineCount {
                    required,
                    min_possible,
                    max_possible,
                },
                conflicts,
                mine_count_bounds,
                budget_phase: BudgetPhase::None,
            };
        }
        if full.reset_mine_count_for_diagnose(required).is_ok() {
            let sample_opts = apply_budget_to_options(
                SolveOptions::new()
                    .with_solve_depth(SolveDepth::Complete)
                    .with_return_early(false),
                &budget,
            );
            match full.sample_board_with_options(sample_opts, 1u64) {
                Ok(_) => {}
                Err(SolverError::Unsatisfiable) => {
                    return InvalidDiagnosis {
                        status: DiagnosisStatus::GlobalMineCount {
                            required,
                            min_possible,
                            max_possible,
                        },
                        conflicts,
                        mine_count_bounds,
                        budget_phase: BudgetPhase::None,
                    };
                }
                Err(SolverError::BudgetExhausted) => {
                    return InvalidDiagnosis {
                        status: DiagnosisStatus::BudgetExhausted,
                        conflicts,
                        mine_count_bounds,
                        budget_phase: BudgetPhase::GlobalMineCount,
                    };
                }
                Err(_) => {}
            }
        }
    }

    InvalidDiagnosis {
        status: DiagnosisStatus::Valid,
        conflicts,
        mine_count_bounds,
        budget_phase: BudgetPhase::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wall_box(dims: Dimensions, cells: impl IntoIterator<Item = UserCell>) -> MineField {
        let mut field = MineField::new(dims);
        for pt in dims.points() {
            field
                .set_cell(UserCell {
                    point: pt,
                    value: UserCellValue::Wall,
                })
                .unwrap();
        }
        field.set_cells(cells).unwrap();
        field
    }

    #[test]
    fn test_diagnose_shared_neighbor_mus() {
        let field = wall_box(
            Dimensions::new(10, 26),
            [
                UserCell {
                    point: Point::new(6, 23),
                    value: UserCellValue::Opened(1),
                },
                UserCell {
                    point: Point::new(7, 23),
                    value: UserCellValue::Opened(0),
                },
                UserCell {
                    point: Point::new(6, 24),
                    value: UserCellValue::Unknown,
                },
            ],
        );
        let diag = field.diagnose_invalid();
        assert_eq!(diag.status(), DiagnosisStatus::Contradiction);
        assert_eq!(diag.conflicts().len(), 1);
        let c = &diag.conflicts()[0];
        assert!(c.is_minimal());
        assert_eq!(c.clues(), &[Point::new(6, 23), Point::new(7, 23)]);
        assert_eq!(c.witness_cells(), &[Point::new(7, 23)]);
    }

    #[test]
    fn test_diagnose_zero_leaves_two_short_mus() {
        let field = wall_box(
            Dimensions::new(8, 5),
            [
                UserCell {
                    point: Point::new(4, 0),
                    value: UserCellValue::Opened(0),
                },
                UserCell {
                    point: Point::new(4, 1),
                    value: UserCellValue::Opened(2),
                },
                UserCell {
                    point: Point::new(5, 0),
                    value: UserCellValue::Unknown,
                },
                UserCell {
                    point: Point::new(5, 1),
                    value: UserCellValue::Unknown,
                },
                UserCell {
                    point: Point::new(5, 2),
                    value: UserCellValue::Unknown,
                },
            ],
        );
        let diag = field.diagnose_invalid();
        assert_eq!(diag.status(), DiagnosisStatus::Contradiction);
        assert_eq!(diag.conflicts().len(), 1);
        assert_eq!(
            diag.conflicts()[0].clues(),
            &[Point::new(4, 0), Point::new(4, 1)]
        );
        assert_eq!(diag.conflicts()[0].witness_cells(), &[Point::new(4, 1)]);
    }

    #[test]
    fn test_diagnose_three_forced_mines_around_one_mus() {
        let field = wall_box(
            Dimensions::new(8, 17),
            [
                UserCell {
                    point: Point::new(3, 12),
                    value: UserCellValue::Opened(1),
                },
                UserCell {
                    point: Point::new(6, 12),
                    value: UserCellValue::Opened(1),
                },
                UserCell {
                    point: Point::new(2, 14),
                    value: UserCellValue::Opened(1),
                },
                UserCell {
                    point: Point::new(4, 13),
                    value: UserCellValue::Unknown,
                },
                UserCell {
                    point: Point::new(5, 13),
                    value: UserCellValue::Unknown,
                },
                UserCell {
                    point: Point::new(3, 14),
                    value: UserCellValue::Unknown,
                },
                UserCell {
                    point: Point::new(4, 14),
                    value: UserCellValue::Opened(1),
                },
            ],
        );
        let diag = field.diagnose_invalid();
        assert_eq!(diag.status(), DiagnosisStatus::Contradiction);
        assert_eq!(diag.conflicts().len(), 1);
        assert!(diag.conflicts()[0].is_minimal());
        // With 3 forced mines around a 1, any 2 of the forcing clues + the 1 form a minimal MUS
        // (size 3 total, containing (4, 14)).
        let clues = diag.conflicts()[0].clues();
        assert_eq!(clues.len(), 3);
        assert!(clues.contains(&Point::new(4, 14)));
    }

    #[test]
    fn test_diagnose_include_mines_as_suspect_toggle() {
        let field = MineField::from_spec("*1*");

        let fixed = field.diagnose_invalid();
        assert_eq!(fixed.status(), DiagnosisStatus::Contradiction);
        assert_eq!(fixed.conflicts()[0].clues(), &[Point::new(1, 0)]);

        let suspect = field.diagnose_invalid_with_options(
            DiagnoseOptions::new().with_include_mines_as_suspect(true),
        );
        assert_eq!(suspect.status(), DiagnosisStatus::Contradiction);
        assert_eq!(
            suspect.conflicts()[0].clues(),
            &[Point::new(0, 0), Point::new(1, 0), Point::new(2, 0)]
        );
        assert_eq!(
            suspect.conflicts()[0].suspect_mines(),
            &[Point::new(0, 0), Point::new(2, 0)]
        );
        assert!(fixed.conflicts()[0].suspect_mines().is_empty());
    }

    #[test]
    fn test_diagnose_disjoint_conflicts_and_valid_board() {
        let invalid = MineField::from_spec("0.1@1.0");
        let diag = invalid.diagnose_invalid();
        assert_eq!(diag.status(), DiagnosisStatus::Contradiction);
        assert_eq!(diag.conflicts().len(), 2);

        let valid = MineField::from_spec(
            "0.1.
             ..22
             ...1",
        );
        let ok = valid.diagnose_invalid();
        assert!(ok.is_valid());
        assert!(ok.conflicts().is_empty());
    }

    #[test]
    fn test_diagnose_global_mine_count_contradiction() {
        // Two valid components: (0,0)=1 touching 1 unknown, (3,0)=1 touching 1 unknown.
        // Total achievable is strictly 2 mines; requiring 3 is a global mine-count conflict.
        let field = MineField::from_spec(
            "mines:3
             1.@1.
             @@@@@",
        );
        let diag = field.diagnose_invalid();
        assert_eq!(
            diag.status(),
            DiagnosisStatus::GlobalMineCount {
                required: 3,
                min_possible: 2,
                max_possible: 2,
            }
        );
        assert!(diag.conflicts().is_empty());
    }

    #[test]
    fn test_diagnose_pair_level_contradiction_beyond_unit_prop() {
        // Pure Pair contradiction (passes both local bounds and Basic unit propagation):
        // Row 0: 1  2  1  (forces mines at (0,1) and (2,1) via Pair)
        // Row 1: .  .  .
        // Row 2: @  1  @  ((1,2)=1 touches both (0,1) and (2,1) -> 2 > 1!)
        let field = MineField::from_spec(
            "121
             ...
             @1@",
        );
        assert!(field.invalid_cells().next().is_none());
        let diag = field.diagnose_invalid();
        assert_eq!(diag.status(), DiagnosisStatus::Contradiction);
        assert_eq!(diag.conflicts().len(), 1);
        assert!(diag.conflicts()[0].is_minimal());
        assert_eq!(
            diag.conflicts()[0].clues(),
            &[
                Point::new(0, 0),
                Point::new(1, 0),
                Point::new(2, 0),
                Point::new(1, 2),
            ]
        );
    }

    #[test]
    fn test_diagnose_board_a_local_two_cell_conflict() {
        let field = MineField::from_spec(
            "mines: 168
             .............
             .1112.212.10.
             .2.33.21.431.
             .2..21112..1.
             .24431101332.
             .1..2.1112.1.
             .3432222.322.
             ...212.323.2.
             .4.44.6.33.2.
             ..3......322.
             .1335....3...
             .01.2........
             .11121.......
             .3333..23....
             ........4332.
             .235.54..100.
             .103.5.42211.
             .202.5.312.2.
             .30114.42.5..
             .31102.5.4...
             .2.1013..532.
             .333112...32.
             ...4.21244...
             .5.5.3100.43.
             .4.412.334.2.
             .2.3123..4.3.
             .............",
        );
        let diag = field.diagnose_invalid();
        assert_eq!(diag.status(), DiagnosisStatus::Contradiction);
        assert!(!diag.timed_out());
        assert_eq!(diag.budget_phase(), BudgetPhase::None);
        assert_eq!(diag.conflicts().len(), 1);
        let c = &diag.conflicts()[0];
        assert!(c.is_minimal());
        assert_eq!(c.clues(), &[Point::new(8, 22), Point::new(8, 23)]);
        assert!(!c.witness_cells().is_empty());
        assert!(c.witness_cells().contains(&Point::new(8, 22)));
    }

    #[test]
    fn test_diagnose_board_b_cascading_contradiction_mus() {
        let field = MineField::from_spec(
            "mines: 192
             00000.........
             01112.212.10..
             02.33.21.431..
             02..21112..1..
             024431101332..
             01..2.1112.1..
             03432222.322..
             0..212.323.2..
             04.44.6.33.2..
             0.3......322..
             01335....3....
             001.2.........
             011121........
             .3333..23.....
             ........4332..
             .235.54..100..
             .103.5.42211..
             .202.5.312.2..
             .30114.42.5...
             .31102.5.4....
             .2.1013..532..
             .333112...32..
             ...4.21244....
             .5.5.3111.43..
             .4.412.334.2..
             .2.3123..4.3..
             ..............
             ..............",
        );
        let diag = field.diagnose_invalid();
        assert_eq!(diag.status(), DiagnosisStatus::Contradiction);
        assert_eq!(diag.conflicts().len(), 1);
        let c = &diag.conflicts()[0];
        assert!(c.is_minimal());
        assert!(c.clues().contains(&Point::new(4, 0)));
        assert!(c.clues().contains(&Point::new(4, 1)));
        assert!(c.clues().len() <= 5, "got clues: {:?}", c.clues());
        assert!(!c.witness_cells().is_empty());
        assert!(c.witness_cells().contains(&Point::new(4, 1)));
    }

    #[test]
    fn test_diagnose_board_c_global_and_valid_mine_count_bounds() {
        let base_grid = "
             0122101.1000.
             01..10111000.
             012211110000.
             000001.21100.
             11000112.210.
             .20111012.11.
             .411.1012211.
             ..211101.101.
             ..5211121111.
             ....11.1001..
             .8.522110011.
             ...3.2100000.
             .3222.210000.
             .10012.21100.
             .3210112.100.
             ...100011100.";

        let invalid = MineField::from_spec(&format!("mines: 48{base_grid}"));
        let diag = invalid.diagnose_invalid();
        assert_eq!(
            diag.status(),
            DiagnosisStatus::GlobalMineCount {
                required: 48,
                min_possible: 32,
                max_possible: 33,
            }
        );
        assert_eq!(diag.required_mines(), Some(48));
        assert_eq!(diag.min_possible_mines(), Some(32));
        assert_eq!(diag.max_possible_mines(), Some(33));
        assert_eq!(diag.mine_count_bounds(), Some((32, 33)));
        assert!(diag.conflicts().is_empty());

        for valid_mines in [32, 33] {
            let valid = MineField::from_spec(&format!("mines: {valid_mines}{base_grid}"));
            let vd = valid.diagnose_invalid();
            assert_eq!(vd.status(), DiagnosisStatus::Valid);
            assert!(vd.is_valid());
            assert_eq!(vd.min_possible_mines(), Some(32));
            assert_eq!(vd.max_possible_mines(), Some(33));
            assert_eq!(vd.mine_count_bounds(), Some((32, 33)));
        }
    }

    #[test]
    fn test_diagnose_board_d_populates_witness_cells() {
        let field = MineField::from_spec(
            "mines: 32
             111.21000
             .112.2110
             110112.21
             0111012.1
             01.100111
             022200000
             01.100000
             011100000
             121100111
             .3.2101.2
             .42.1023.
             .321212.2
             2.113.433
             1233..5..
             01..1....
             0123..4..
             0012322..
             001.221..
             2333.....
             ...2.....",
        );
        let invalid_pts: Vec<Point> = field.invalid_cells().collect();
        assert_eq!(invalid_pts, vec![Point::new(4, 14)]);

        let diag = field.diagnose_invalid();
        assert_eq!(diag.status(), DiagnosisStatus::Contradiction);
        assert_eq!(diag.conflicts().len(), 1);
        let c = &diag.conflicts()[0];
        assert!(c.is_minimal());
        assert!(c.clues().contains(&Point::new(4, 14)));
        assert!(!c.witness_cells().is_empty());
        assert!(c.witness_cells().contains(&Point::new(4, 14)));
    }

    #[test]
    fn test_diagnose_budget_phase_on_tight_limit() {
        let field = MineField::from_spec("0.1");
        let diag = field.diagnose_invalid_with_options(DiagnoseOptions::new().with_max_work(1));
        assert_eq!(diag.status(), DiagnosisStatus::Contradiction);
        assert!(diag.timed_out());
        assert_eq!(diag.budget_phase(), BudgetPhase::MusShrinking);
        assert!(!diag.conflicts()[0].is_minimal());

        let zero_budget =
            field.diagnose_invalid_with_options(DiagnoseOptions::new().with_max_work(0));
        assert_eq!(zero_budget.status(), DiagnosisStatus::BudgetExhausted);
        assert!(zero_budget.timed_out());
        assert_eq!(zero_budget.budget_phase(), BudgetPhase::ComponentCheck);
    }

    #[test]
    fn test_diagnose_30x16_mine_count_bounds_no_double_count() {
        // Regression test: a mine inferred inside a solved partition after `stats_by_mine_count`
        // was built previously caused `achievable_mine_count_range()` to double-count it, shifting
        // the reported range from [98, 100] to [99, 101] and making `mines: 101` report
        // GlobalMineCount despite lying inside [min_possible, max_possible].
        let base_grid = "
             1112..101123.2012322..22...2..
             .22.33212.3..311...23.23.413..
             12.222.12.434.124.432212.3.3.2
             01234.31113.3111.4.4.20112....
             001...20003.300224.5.412123...
             00245310002.2013.313.3.2.2..31
             122..1000011112..312121223..32
             .2.33210000112.322.100123.33..
             12111.100112.3210112222..3.222
             1101221001.33.100001..22332100
             .212.2001344.210111122101.2232
             2.23.2001...22111.101221112...
             222.2100134312.212212..10013.3
             .221111101.212.201.12.31000111
             3.3101.1013.211101112332110000
             2..10111002.200000001..2.10000";

        let opts = DiagnoseOptions::new().with_include_mines_as_suspect(true);
        for mines in 98u32..=100 {
            let f = MineField::from_spec(&format!("mines: {mines}{base_grid}"));
            let d = f.diagnose_invalid_with_options(opts);
            assert_eq!(d.status(), DiagnosisStatus::Valid, "mines={mines}");
            assert!(!d.timed_out());
            assert_eq!(d.mine_count_bounds(), Some((98, 100)));
        }
        for mines in [97u32, 101, 102] {
            let f = MineField::from_spec(&format!("mines: {mines}{base_grid}"));
            let d = f.diagnose_invalid_with_options(opts);
            assert_eq!(
                d.status(),
                DiagnosisStatus::GlobalMineCount {
                    required: mines,
                    min_possible: 98,
                    max_possible: 100,
                },
                "mines={mines}"
            );
            assert!(!d.timed_out());
            assert_eq!(d.budget_phase(), BudgetPhase::None);
            assert_eq!(d.mine_count_bounds(), Some((98, 100)));
        }
    }

    #[test]
    fn test_diagnose_50x50_direct_local_violation_fast_path() {
        // Large 50x50 connected component (~2,499 opened cells) with a single direct local
        // violation: (18, 40) = 8 surrounded by opened 0s (0 unopened neighbors).
        let mut field = MineField::new(Dimensions::new(50, 50));
        let mut cells = Vec::with_capacity(2500);
        for pt in field.dimensions().points() {
            let value = if pt == Point::new(18, 40) {
                UserCellValue::Opened(8)
            } else {
                UserCellValue::Opened(0)
            };
            cells.push(UserCell { point: pt, value });
        }
        field.set_cells(cells).unwrap();
        let _ = field.reset_mine_count_for_diagnose(500);

        let opts = DiagnoseOptions::new()
            .with_max_duration(Duration::from_millis(100))
            .with_include_mines_as_suspect(true);
        let diag = field.diagnose_invalid_with_options(opts);
        assert_eq!(diag.status(), DiagnosisStatus::Contradiction);
        assert!(!diag.timed_out());
        assert_eq!(diag.budget_phase(), BudgetPhase::None);
        assert_eq!(diag.conflicts().len(), 1);
        let c = &diag.conflicts()[0];
        assert!(c.is_minimal());
        assert_eq!(c.clues(), &[Point::new(18, 40)]);
        assert_eq!(c.witness_cells(), &[Point::new(18, 40)]);
    }
}
