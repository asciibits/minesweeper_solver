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

/// High-level classification returned by [`MineField::diagnose_invalid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosisStatus {
    /// No local, partition-level, or global mine-count contradiction exists.
    Valid,
    /// One or more connected frontier components are unsatisfiable; see
    /// [`InvalidDiagnosis::conflicts`].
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
    /// Work or duration limits expired before satisfiability or MUS minimality could be proven.
    /// Any partial or already-isolated conflicts are still returned in
    /// [`InvalidDiagnosis::conflicts`].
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
    /// Cell coordinates where basic unit propagation directly collided (`forced_mines > value` or
    /// `forced_mines + unknown_neighbors < value`), if the contradiction is reachable by unit
    /// propagation. Empty for deeper contradictions requiring `Pair`/partition backtracking.
    witness_cells: Vec<Point>,
    /// `true` when `clues` was proven strictly minimal within the configured budget; `false` if
    /// shrinking aborted early due to [`DiagnoseOptions::limits`].
    is_minimal: bool,
}

impl InvalidConflict {
    /// Returns the conflicting clue coordinates (and suspect `Mine` cells when enabled).
    #[inline]
    pub fn clues(&self) -> &[Point] {
        &self.clues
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
}

/// Diagnostic report produced by [`MineField::diagnose_invalid`] and its variants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidDiagnosis {
    status: DiagnosisStatus,
    conflicts: Vec<InvalidConflict>,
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
    let mut hit_budget = false;

    for comp in snapshot.connected_components() {
        match check_sat(&snapshot, &comp, &mut budget) {
            SatResult::Sat => {}
            SatResult::BudgetExhausted => {
                hit_budget = true;
                break;
            }
            SatResult::Unsat(initial_witness) => {
                match quickxplain(&snapshot, &[], &comp, &mut budget) {
                    Ok(mut mus) => {
                        mus.sort_by_key(|c| (c.point.y, c.point.x));
                        let clues = mus.iter().map(|c| c.point).collect();
                        let witness_cells = match check_sat(&snapshot, &mus, &mut budget) {
                            SatResult::Unsat(w) => w,
                            _ => initial_witness,
                        };
                        conflicts.push(InvalidConflict {
                            clues,
                            witness_cells,
                            is_minimal: true,
                        });
                    }
                    Err(()) => {
                        let clues = comp.iter().map(|c| c.point).collect();
                        conflicts.push(InvalidConflict {
                            clues,
                            witness_cells: initial_witness,
                            is_minimal: false,
                        });
                        hit_budget = true;
                        break;
                    }
                }
            }
        }
    }

    if !conflicts.is_empty() {
        return InvalidDiagnosis {
            status: if hit_budget {
                DiagnosisStatus::BudgetExhausted
            } else {
                DiagnosisStatus::Contradiction
            },
            conflicts,
        };
    }

    if hit_budget {
        return InvalidDiagnosis {
            status: DiagnosisStatus::BudgetExhausted,
            conflicts,
        };
    }

    // No connected component is locally unsatisfiable; check global mine count if set.
    if let Some(required) = snapshot.mine_count {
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
            };
        }

        if let Some((min_possible, max_possible)) = full.achievable_mine_count_range() {
            if required < min_possible || required > max_possible {
                return InvalidDiagnosis {
                    status: DiagnosisStatus::GlobalMineCount {
                        required,
                        min_possible,
                        max_possible,
                    },
                    conflicts,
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
                        };
                    }
                    Err(SolverError::BudgetExhausted) => {
                        return InvalidDiagnosis {
                            status: DiagnosisStatus::BudgetExhausted,
                            conflicts,
                        };
                    }
                    Err(_) => {}
                }
            }
        }
    }

    InvalidDiagnosis {
        status: DiagnosisStatus::Valid,
        conflicts,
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
}
