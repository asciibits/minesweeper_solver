//! Core Minesweeper solver state and partition orchestration.
use std::{
    cmp::{Reverse, max},
    fmt::{self, Debug, Display},
    time::Duration,
};

#[cfg(test)]
use std::collections::HashMap;

#[cfg(test)]
use crate::cell::NeighborSets;
#[cfg(any(debug_assertions, test, feature = "metrics"))]
use crate::metrics::GameOutcome;
use crate::{
    Board, BoardConfig, CellProbability, Dimensions, EntropySource, FrontierCell, InferredValue,
    LevelGranularity, SolveDepth, SolveOptions, SolveOutcome, SolverError,
    cell::{
        BoardCell, Cell, CellIdx, CellValue, DifficultyLevel, FlagMask, GuardedQueue, IndexedCell,
        IndexedCellValue, InferenceStats, UserCell, UserCellValue, cell_idx, coordinates,
        create_grid_with_border, reset_grid_with_border,
    },
    effort,
    grid::{BitBoard, BitBoardIdx, DirectionSet, Point},
    metrics::{Activity, Counter, Extremum, Metrics},
    options::{
        BasicPassOutcome, PartitionSolveSummary, PrefixOutcome, SolveBudget, SolvePassOutcome,
    },
    partition::{
        Partition, PartitionForcedOutcome, PartitionId, PartitionMap, PartitionSolveOutcome,
    },
    probability::{
        ExactGlobalOutcome, populate_exact_probabilities, sample_exact_partition_mine_counts,
    },
    utils::{next_f64_unit, sample_k_in_place},
};

/// Represents the current visible state of an in-progress Minesweeper game, along with deduced
/// safe/mine cells and calculated probabilities.
///
/// # Optimal Usage
///
/// Updating cells via [`MineField::set_cell`], [`MineField::set_cells`], or
/// [`MineField::update_with_spec`] indexes the new board state without running solver deductions
/// automatically. Invoke a solver explicitly depending on your goal:
///
/// - **When probabilities are not needed:** Call [`MineField::solve_until_safe`] to stop as soon as
///   at least one safe cell is deduced, or call [`MineField::solve`] to exhaustively run all
///   logical deductions across the board; use their `_with_timeout` or `_with_options` variants to
///   bound wall-clock time/work, cap [`SolveDepth`] ([`SolveDepth::Basic`], [`SolveDepth::Pair`],
///   [`SolveDepth::Complete`]), or request [`LevelGranularity::Detailed`] difficulty attribution.
///   These skip calculating probability distributions and populate
///   [`MineField::inferred_safe_cells`] and [`MineField::inferred_mine_cells`] (check
///   [`MineField::has_inferred_safe_cells`], [`MineField::has_inferred_mine_cells`], or
///   [`MineField::has_inferred_cells`] for constant-time existence queries).
/// - **When probabilities are needed (e.g., to pick the safest guess):** Call
///   [`MineField::calculate_probabilities`] (or [`MineField::calculate_probabilities_with_timeout`]
///   / [`MineField::calculate_probabilities_with_options`] to bound latency or algorithmic work),
///   which ensures exhaustive logical deductions have run first (reusing any cached tallies) and
///   populates [`MineField::frontier_cells`] (sorted safest-first),
///   [`MineField::exterior_probability`], and [`MineField::cell_probability`].
///
/// ```
/// use minesweeper_solver::MineField;
///
/// let mut field = MineField::with_mine_count(minesweeper_solver::BoardConfig::new(3, 2, 1));
/// field.update_with_spec("1..\n...");
///
/// // 1. Try fast logical deductions without probabilities first:
/// if !field.solve_until_safe() {
///     // 2. Stuck: compute probabilities to rank uncertain frontier and exterior cells:
///     field.calculate_probabilities();
///     let safest_frontier = field.frontier_cells().next().unwrap();
///     let exterior_prob = field.exterior_probability();
///     assert!(safest_frontier.probability.is_calculated());
///     assert!(exterior_prob.is_calculated());
/// }
/// ```
///
/// # Board Modifications
///
/// [`MineField`] supports arbitrary cell edits (changing opened counts, toggling walls/mines, or
/// reverting cells back to [`CellValue::Unknown`](crate::CellValue::Unknown)), invalidating stale
/// deductions cleanly while preserving unrelated regions. However, it is optimized for normal
/// progressive gameplay where [`CellValue::Unknown`](crate::CellValue::Unknown) cells transition
/// consistently with current inferences (`InferredValue::Safe(_)` → `Opened`,
/// `InferredValue::Mine(_)` → `Mine`); editing opened counts or setting values inconsistent with
/// existing inferences clears cached deductions in that connected component and performs extra
/// recomputation.
///
/// # Invalid Boards
///
/// Contradictory opened cells or unsatisfiable mine counts do not error or panic: locally
/// impossible opened cells are recorded in [`MineField::invalid_cells`] (causing
/// [`MineField::is_won`] to return `false`),
/// and globally unsatisfiable boards leave uncertain cell probabilities as
/// [`CellProbability::NotCalculated`]. Later edits that resolve the contradiction automatically
/// clear those entries from [`MineField::invalid_cells`].
///
/// # Mine Count
///
/// - **When `mine_count` is provided** (via [`MineField::with_mine_count`], [`MineField::reset`],
///   or a `mines: <N>` header in [`MineField::from_spec`]): exhaustive logical solving uses the
///   remaining global mine count to deduce forced safe or mine cells across disjoint frontier and
///   exterior regions (e.g. endgames), [`MineField::calculate_probabilities`] computes exact
///   probabilities ([`CellProbability::Exact`]) when all regions finish within solver limits (or
///   falls back to remaining mine density as [`CellProbability::Estimated`] otherwise), and opening
///   every non-mine cell marks the board won ([`MineField::is_won`]).
/// - **When `mine_count` is omitted (`None`)** (via [`MineField::new`] or [`MineField::from_spec`]
///   without a `mines:` header): Deductions rely only on local/connected constraint regions,
///   exterior unknowns cannot be deduced, and probabilities requiring mine-count weighting are
///   returned as [`CellProbability::Estimated`] using a fallback mine density prior (`0.20` by
///   default, or the density configured on [`SolveOptions::with_fallback_density`] via
///   [`MineField::calculate_probabilities_with_options`]). [`MineField::is_won`] requires all
///   unknown cells to be resolved (and no pending safe inferences remaining).
#[derive(Clone)]
pub struct MineField {
    /// Width of the board in cells, including the shared border column of `WALL` cells (`width +
    /// 1`).
    pub(crate) width_with_border: u32,
    /// Height of the board in cells, including the top and bottom border rows of `WALL` cells
    /// (`height + 2`).
    pub(crate) height_with_border: u32,
    /// Precomputed signed index offsets for all 8 compass neighbors (`NW..SE`).
    pub(crate) neighbor_offsets: [i32; 8],
    /// Total number of mines on the board.
    pub(crate) mine_count: Option<u32>,
    /// Row-major contiguous array of packed 8-byte per-cell state (value, monotonic solved
    /// [`DifficultyLevel`], 16-bit flags, neighbor masks).
    pub(crate) cells: Box<[Cell]>,
    /// Per-cell [`PartitionId`] stored parallel to `cells` so 16-bit queue/state flags fit inside
    /// the 8-byte `Cell`. Kept strictly synchronized with [`FlagMask::IN_PARTITION`] (`!= ZERO`
    /// iff `IN_PARTITION` is marked and `self.partitions.contains_key(&pid)`).
    pub(crate) partition_ids: Box<[PartitionId]>,
    /// Number of interior cells currently in an opened (`0..=8`) state.
    opened_count: u32,
    /// Number of interior cells currently in [`CellValue::UNKNOWN`] state.
    unknown_count: u32,
    /// Number of interior cells currently in `MINE` or `INF_MINE` state.
    known_mine_count: u32,
    /// Number of interior cells currently set to `WALL`.
    wall_count: u32,
    /// Active board partitions keyed by [`PartitionId`].
    pub(crate) partitions: PartitionMap,
    /// Next unique ID to assign to a newly walked partition.
    pub(crate) next_partition_id: PartitionId,
    /// User-supplied cell updates waiting to be applied by [`MineField::index_pending`].
    pub(crate) pending: Vec<IndexedCellValue>,
    /// Queue of `Opened` (or formerly-`Opened` cells reverting in the current batch) whose
    /// breaking changes require inferences in their connected components to be reset. Intended
    /// strictly for `Opened` (or freshly reverted) cells.
    pub(crate) desolve_queue: GuardedQueue<{ FlagMask::DESOLVE_QUEUE.mask() }>,
    /// Reusable scratch buffer used by [`MineField::process_desolved`] (lazily allocated on first
    /// desolve).
    desolve_buf: Vec<CellIdx>,
    /// Reusable visited-cell scratch list cleared on exit from [`MineField::process_desolved`].
    desolve_visited: Vec<CellIdx>,
    /// Reusable BFS buffers used by [`MineField::partition`] to collect partition members.
    partition_opened_buf: Vec<CellIdx>,
    partition_unknown_buf: Vec<CellIdx>,
    /// Reusable buffer for ordering partitions by size without per-solve heap allocations.
    partition_order_buf: Vec<(u16, PartitionId)>,
    /// Queue of `Opened` ([`CellValue::is_opened`]) cells whose neighbors may have become
    /// trivially solvable at [`DifficultyLevel::Basic`]. Intended only for `Opened` cells (any
    /// entry overwritten to non-`Opened` before draining is skipped).
    pub(crate) basic_queue: GuardedQueue<{ FlagMask::BASIC_QUEUE.mask() }>,
    /// Queue of unsettled `Opened` cells (`>= 2` unknown neighbors, valid) staged for
    /// [`DifficultyLevel::Pair`] pairwise deduction. Intended only for `Opened` cells (any
    /// entry overwritten before draining is skipped).
    pub(crate) subset_queue: GuardedQueue<{ FlagMask::SUBSET_QUEUE.mask() }>,
    /// Queue of dirty `Opened` frontier cells staged for partition rebuilding in
    /// [`Self::partition`]. Intended only for `Opened` cells (any entry overwritten or resolved
    /// before draining is skipped).
    pub(crate) partition_dirty_queue: GuardedQueue<{ FlagMask::PARTITION_DIRTY.mask() }>,
    /// Performance and step counters recorded during solving.
    pub(crate) metrics: Metrics,
    /// Per-[`DifficultyLevel`] inference accounting maintained across the lifetime of the game.
    inference_stats: InferenceStats,
    /// Deduced safe (`CLEARED`) cell indices kept up to date across solve passes.
    pub(crate) cleared_cells: Vec<CellIdx>,
    /// Deduced mine (`INF_MINE`) cell indices kept up to date across solve passes.
    pub(crate) flagged_cells: Vec<CellIdx>,
    /// Whether `cleared_cells` / `flagged_cells` contain stale entries awaiting compaction.
    dirty_cleared: bool,
    dirty_flagged: bool,
    /// Subset of inferred cells deduced via global `mine_count` rather than local/partition rules.
    global_inferred: Vec<CellIdx>,
    /// Whether the pairwise pass ran to completion since the last board-modifying update.
    pair_complete: bool,
    /// Cached completion summary when exhaustive partition + global logical solving finished over
    /// all current partitions and global `mine_count` (independent of whether probabilities ran).
    complete_logical_summary: Option<PartitionSolveSummary>,
    /// Memoized calculated probabilities and frontier ordering for the current board state.
    ///
    /// Acts as the authoritative validity gate for per-partition [`Partition::probabilities`]
    /// caches: when `None`, queries return `NotCalculated` even if surviving partitions still hold
    /// older boxed slices from a prior solve.
    probabilities: Option<ProbabilityCache>,
    /// Contradictory opened cells cached by [`Self::process_basic`] and pruned by
    /// [`Self::compact_inferred_lists`] (`IN_INVALID`). Unprocessed contradictions still sitting
    /// on `basic_queue` before [`DifficultyLevel::Basic`] runs are checked on demand by
    /// [`Self::invalid_cells`] and [`Self::is_won`].
    pub(crate) invalid_cells: Vec<CellIdx>,
    /// Monotonic bordered-grid cursor pointing to the first row-major exterior `UNKNOWN` cell
    /// (or `interior_end()` when none remain).
    exterior_cursor: CellIdx,
}

#[derive(Debug, Clone)]
struct ProbabilityCache {
    summary: PartitionSolveSummary,
    fallback_density: Option<f64>,
    exterior_probability: CellProbability,
    frontier: Vec<FrontierCell>,
}

pub(crate) const MAX_SIZE: u32 = u32::MAX >> 9;
pub(crate) const DEFAULT_MINE_DENSITY: f64 = 0.20;

pub(crate) fn normalize_fallback_density(density: f64) -> f64 {
    if density.is_nan() {
        DEFAULT_MINE_DENSITY
    } else {
        density.clamp(0.0, 1.0)
    }
}

struct InteriorUnknownIter<'a> {
    field: &'a MineField,
    offset: CellIdx,
    end: CellIdx,
    wants_frontier: bool,
}

impl Iterator for InteriorUnknownIter<'_> {
    type Item = Point;

    fn next(&mut self) -> Option<Self::Item> {
        while self.offset < self.end {
            let idx = self.offset;
            self.offset = self.offset.inc();
            let cell = self.field.cells[idx];
            if cell.value.is_unknown()
                && (cell.neighbors.opened().is_empty() != self.wants_frontier)
            {
                return Some(self.field.coordinates(idx));
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (
            0,
            Some(self.end.val().saturating_sub(self.offset.val()) as usize),
        )
    }
}

enum FrontierIter<'a> {
    Cached(std::slice::Iter<'a, FrontierCell>),
    Unresolved(InteriorUnknownIter<'a>),
}

impl Iterator for FrontierIter<'_> {
    type Item = FrontierCell;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Cached(iter) => iter.next().copied(),
            Self::Unresolved(iter) => iter.next().map(|point| FrontierCell {
                point,
                probability: CellProbability::NotCalculated,
            }),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Cached(iter) => iter.size_hint(),
            Self::Unresolved(iter) => iter.size_hint(),
        }
    }
}

impl MineField {
    /// Creates a new [`MineField`] with the given dimensions and no total mine count constraint.
    ///
    /// All cells are initialized to [`CellValue::Unknown`](crate::CellValue::Unknown).
    ///
    /// # Errors
    ///
    /// * Returns [`SolverError::AreaTooSmall`] if `dimensions.width == 0` or `dimensions.height ==
    ///   0`.
    /// * Returns [`SolverError::AreaTooLarge`] if the bordered cell count exceeds the solver's
    ///   supported grid limit.
    pub fn try_new(dimensions: Dimensions) -> Result<MineField, SolverError> {
        Self::new_helper(dimensions, None)
    }

    /// Creates a new [`MineField`] with the given dimensions and no total mine count constraint.
    ///
    /// # Panics
    ///
    /// Panics if `dimensions` fails [`Self::try_new`] validation.
    pub fn new(dimensions: Dimensions) -> MineField {
        Self::try_new(dimensions).unwrap()
    }

    /// Creates a new [`MineField`] with the given [`BoardConfig`] (dimensions and total mine
    /// count).
    ///
    /// All cells are initialized to [`CellValue::Unknown`](crate::CellValue::Unknown).
    ///
    /// # Errors
    ///
    /// * Returns [`SolverError::AreaTooSmall`] if `config.width() == 0` or `config.height() == 0`.
    /// * Returns [`SolverError::AreaTooLarge`] if the bordered cell count exceeds the solver's
    ///   supported grid limit.
    /// * Returns [`SolverError::MineCountTooLarge`] if `config.mine_count > config.area()`.
    pub fn try_with_mine_count(config: BoardConfig) -> Result<MineField, SolverError> {
        Self::new_helper(config.dimensions, Some(config.mine_count))
    }

    /// Creates a new [`MineField`] with the given [`BoardConfig`] (dimensions and total mine
    /// count).
    ///
    /// # Panics
    ///
    /// Panics if `config` fails [`Self::try_with_mine_count`] validation.
    pub fn with_mine_count(config: BoardConfig) -> MineField {
        Self::try_with_mine_count(config).unwrap()
    }
    /// Validates board dimensions (accounting for border `WALL` padding) and optional `mine_count`.
    pub(crate) fn validate_config(
        dimensions: Dimensions,
        mine_count: Option<u32>,
    ) -> Result<(), SolverError> {
        let Dimensions { width, height } = dimensions;
        let area = (width as usize).saturating_mul(height as usize);
        // Area with room for WALL cells on the top, bottom, left, plus 1 extra for last cell's SE
        let border_area = ((width as usize) + 1)
            .saturating_mul((height as usize) + 2)
            .saturating_add(1);
        if border_area > MAX_SIZE as usize {
            return Err(SolverError::AreaTooLarge { dimensions });
        }
        if area == 0 {
            return Err(SolverError::AreaTooSmall);
        }
        if let Some(mine_count) = mine_count
            && mine_count as usize > area
        {
            return Err(SolverError::MineCountTooLarge {
                board_config: BoardConfig {
                    mine_count,
                    dimensions,
                },
            });
        }
        Ok(())
    }

    fn new_helper(
        dimensions: Dimensions,
        mine_count: Option<u32>,
    ) -> Result<MineField, SolverError> {
        Self::validate_config(dimensions, mine_count)?;
        let area = dimensions.area() as usize;
        let perimeter = dimensions.perimeter() as usize;

        let cells = create_grid_with_border(dimensions);
        let partition_ids = vec![PartitionId::ZERO; cells.len()].into_boxed_slice();

        let width_with_border = dimensions.width + 1;
        let field = MineField {
            // make room for a set of WALL cells between rows
            width_with_border,
            // make room for a set of WALL cells above and below the interior cells
            height_with_border: dimensions.height + 2,
            neighbor_offsets: CellIdx::neighbor_offsets(width_with_border),
            mine_count,
            cells,
            partition_ids,
            opened_count: 0,
            unknown_count: area as u32,
            known_mine_count: 0,
            wall_count: 0,
            partitions: PartitionMap::with_capacity(16),
            next_partition_id: PartitionId::ONE,
            pending: Vec::with_capacity(area / 4),
            desolve_queue: GuardedQueue::with_capacity(0),
            desolve_buf: Vec::new(),
            desolve_visited: Vec::new(),
            partition_opened_buf: Vec::new(),
            partition_unknown_buf: Vec::new(),
            partition_order_buf: Vec::new(),
            basic_queue: GuardedQueue::with_capacity(perimeter),
            subset_queue: GuardedQueue::with_capacity(perimeter),
            partition_dirty_queue: GuardedQueue::with_capacity(area / 4),
            metrics: Metrics::default(),
            inference_stats: InferenceStats::default(),
            cleared_cells: Vec::with_capacity(perimeter / 2),
            flagged_cells: Vec::new(),
            dirty_cleared: false,
            dirty_flagged: false,
            global_inferred: Vec::new(),
            pair_complete: false,
            complete_logical_summary: None,
            probabilities: None,
            invalid_cells: Vec::new(),
            exterior_cursor: CellIdx::from(width_with_border + 1),
        };

        Ok(field)
    }

    /// Resets this [`MineField`] back to an all-unknown board of the same dimensions with
    /// `mine_count`, reusing existing internal allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::MineCountTooLarge`] if `mine_count > width * height`.
    pub fn reset(&mut self, mine_count: Option<u32>) -> Result<(), SolverError> {
        let dimensions = self.dimensions();
        if let Some(mine_count) = mine_count
            && mine_count > dimensions.area()
        {
            return Err(SolverError::MineCountTooLarge {
                board_config: BoardConfig {
                    dimensions,
                    mine_count,
                },
            });
        }

        reset_grid_with_border(&mut self.cells, dimensions);
        self.partition_ids.fill(PartitionId::ZERO);
        self.mine_count = mine_count;
        self.opened_count = 0;
        self.unknown_count = dimensions.area();
        self.known_mine_count = 0;
        self.wall_count = 0;
        self.partitions.clear();
        self.next_partition_id = PartitionId::ONE;
        self.pending.clear();
        self.desolve_queue.clear();
        self.desolve_buf.clear();
        self.desolve_visited.clear();
        self.partition_opened_buf.clear();
        self.partition_unknown_buf.clear();
        self.partition_order_buf.clear();
        self.basic_queue.clear();
        self.subset_queue.clear();
        self.partition_dirty_queue.clear();
        self.metrics = Metrics::default();
        self.inference_stats = InferenceStats::default();
        self.cleared_cells.clear();
        self.flagged_cells.clear();
        self.dirty_cleared = false;
        self.dirty_flagged = false;
        self.global_inferred.clear();
        self.pair_complete = false;
        self.complete_logical_summary = None;
        self.probabilities = None;
        self.invalid_cells.clear();
        self.exterior_cursor = CellIdx::from(self.width_with_border + 1);
        Ok(())
    }

    /// Parses an ASCII `field_spec` into a [`MineField`] (see the
    /// [specification format](crate#specification-format)), returning an error instead of panicking
    /// on malformed input.
    ///
    /// Dimensions are determined by the maximum `x + 1` and `y + 1` coordinates encountered across
    /// all grid rows in `field_spec` (including `'.'` and `' '`). If the first non-empty line is
    /// `mines: <N>`, the field is configured with total mine count `N`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidSpec`] if the `mines:` header or any grid character is
    /// invalid, or [`SolverError`] if the inferred dimensions or mine count fail [`MineField::new`]
    /// / [`MineField::with_mine_count`] validation.
    pub fn try_from_spec(field_spec: &str) -> Result<MineField, SolverError> {
        let (mine_count, grid_spec) = Self::try_split_spec_mine_count(field_spec)?;
        Self::try_create_helper(mine_count, grid_spec)
    }

    /// Parses an ASCII `field_spec` into a [`MineField`] (see [`crate#specification-format`]).
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{MineField, Point, CellValue};
    /// // Creates a 4x2 MineField without a global mine_count constraint:
    /// // - Opened(1) at (1, 0)
    /// // - Mine at (2, 0)
    /// // - Opened(1) at (3, 1)
    /// // - Unknown everywhere else
    /// let field = MineField::from_spec(
    ///     ".1*.
    ///      ...1",
    /// );
    /// assert_eq!(field.dimensions().width(), 4);
    /// assert_eq!(field.dimensions().height(), 2);
    /// assert_eq!(field.mine_count(), None);
    /// assert_eq!(field.cell(Point { x: 1, y: 0 }).value, CellValue::Opened(1));
    /// assert_eq!(field.cell(Point { x: 2, y: 0 }).value, CellValue::Mine);
    /// assert_eq!(field.cell(Point { x: 3, y: 1 }).value, CellValue::Opened(1));
    ///
    /// // Specify total board mines with a `mines: <N>` header line:
    /// let counted = MineField::from_spec(
    ///     "mines: 2
    ///      .1..
    ///      ....",
    /// );
    /// assert_eq!(counted.mine_count(), Some(2));
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if [`MineField::try_from_spec`] returns an error.
    #[track_caller]
    pub fn from_spec(field_spec: &str) -> MineField {
        Self::try_from_spec(field_spec).unwrap_or_else(|e| panic!("{e}"))
    }

    fn try_create_helper(
        mine_count: Option<u32>,
        grid_spec: &str,
    ) -> Result<MineField, SolverError> {
        let (dimensions, cell_iter) = Self::try_cells_and_size_from_spec(grid_spec)?;

        let mut field = MineField::new_helper(dimensions, mine_count)?;
        for cell in cell_iter {
            field.pending.push(IndexedCellValue {
                idx: field.cell_idx(cell.point),
                value: cell.value.into(),
            });
        }
        field.apply_updates();

        Ok(field)
    }

    /// Returns the dimensions of the board in cells.
    #[inline]
    pub const fn dimensions(&self) -> Dimensions {
        Dimensions::new(self.width_with_border - 1, self.height_with_border - 2)
    }

    /// Returns the total number of mines on the board.
    #[inline]
    pub const fn mine_count(&self) -> Option<u32> {
        self.mine_count
    }

    /// Returns the number of currently opened cells on the board.
    #[inline]
    pub const fn opened_count(&self) -> u32 {
        self.opened_count
    }

    /// Returns the number of remaining unresolved [`CellValue::Unknown`](crate::CellValue::Unknown)
    /// cells on the board (excluding cells already inferred safe or mine).
    #[inline]
    pub const fn unknown_count(&self) -> u32 {
        self.unknown_count
    }

    /// Returns the number of interior wall cells (`@`) currently on the board.
    #[inline]
    pub const fn wall_count(&self) -> u32 {
        self.wall_count
    }

    #[inline]
    fn is_cell_invalid(&self, idx: CellIdx) -> bool {
        let cell = self.cells[idx];
        cell.value.is_opened() && cell.value.is_invalid(cell.neighbors)
    }

    /// Returns a snapshot of the solver performance and step-count [`Metrics`] collected for this
    /// [`MineField`].
    pub fn metrics(&self) -> Metrics {
        self.metrics
    }

    /// Returns an already-inferred safe cell satisfying `predicate` if one exists, or the best
    /// unknown cell satisfying `predicate` using only whatever probabilities and inferences are
    /// already available on this [`MineField`] without computing probabilities, or `None` if no
    /// matching unknown cells remain.
    pub(crate) fn best_guess_fast_with_predicate(
        &self,
        mut predicate: impl FnMut(Point) -> bool,
    ) -> Option<Point> {
        if let Some(safe) = self.inferred_safe_cells().find(|&pt| predicate(pt)) {
            return Some(safe);
        }
        let best_frontier = self
            .frontier_cells()
            .find(|fc| predicate(fc.point))
            .map(|fc| (fc.point, fc.probability.value().unwrap_or(1.0)));

        let best_exterior = self.exterior_cells().find(|&pt| predicate(pt)).map(|pt| {
            let ext_prob = self.exterior_probability().value().unwrap_or(1.0);
            (pt, ext_prob)
        });

        match (best_frontier, best_exterior) {
            (Some((fp, fp_prob)), Some((ep, ep_prob))) => {
                Some(if ep_prob < fp_prob { ep } else { fp })
            }
            (Some((fp, _)), None) => Some(fp),
            (None, Some((ep, _))) => Some(ep),
            (None, None) => None,
        }
    }

    /// Returns all currently unflagged mines directly forced by `Basic` logic on visible clues
    /// (unknown neighbors of opened clues whose `remaining_mines == unknown_count`), in row-major
    /// order.
    ///
    /// This performs a single-step visible scan without mutating `self` or cascading through
    /// unrevealed safe cells.
    pub fn direct_basic_mines(&self) -> Vec<Point> {
        let visible = self.new_scratch_from_visible();
        let dims = visible.dimensions();
        let mask = Self::collect_direct_basic_mines(&visible);
        dims.points()
            .filter(|&pt| mask[(pt.y as usize) * (dims.width as usize) + (pt.x as usize)])
            .collect()
    }

    /// Returns the next recommended [`Hint`] using [`HintOptions::default`] (including deduced
    /// mines, no chording, and probabilistic fallback when no logical deduction exists).
    ///
    /// Returns `None` if no unrevealed non-mine non-wall cells remain.
    pub fn hint(&mut self) -> Option<Hint> {
        self.hint_with_options(HintOptions::default())
    }

    /// Like [`MineField::hint`], bounding search and probabilistic fallback to `timeout`.
    pub fn hint_with_timeout(&mut self, timeout: Duration) -> Option<Hint> {
        self.hint_with_options(
            HintOptions::default()
                .with_solve_options(SolveOptions::new().with_max_duration(timeout)),
        )
    }

    /// Like [`MineField::hint`], governed by `options`.
    pub fn hint_with_options(&mut self, options: HintOptions) -> Option<Hint> {
        let visible = self.new_scratch_from_visible();
        if visible.unknown_count == 0 {
            return None;
        }
        let mut budget = SolveBudget::from_options(options.solve_options);
        if !budget.check_exhausted()
            && let Some(logical) = Self::logical_hint_on_visible(&visible, options, &mut budget)
        {
            return Some(logical);
        }
        self.probabilistic_guess_hint(options.solve_options, &budget)
    }

    fn probabilistic_guess_hint(
        &mut self,
        solve_options: SolveOptions,
        budget: &SolveBudget,
    ) -> Option<Hint> {
        let fallback_opts = budget
            .remaining_options_for(solve_options)
            .with_level_granularity(LevelGranularity::Detailed);
        self.calculate_probabilities_with_options(fallback_opts);
        self.best_guess_fast_with_predicate(|_| true)
            .map(|point| Hint::Open {
                point,
                mines: Vec::new(),
                kind: HintKind::Probabilistic(self.cell_probability(point)),
            })
    }

    fn collect_direct_basic_mines(visible: &MineField) -> Vec<bool> {
        let dims = visible.dimensions();
        let area = dims.area() as usize;
        let pos = |pt: Point| (pt.y as usize) * (dims.width as usize) + (pt.x as usize);
        let mut mask = vec![false; area];
        for pt in dims.points() {
            let idx = visible.cell_idx(pt);
            let cell = visible.cells[idx];
            if !cell.value.is_opened() || cell.value.is_invalid(cell.neighbors) {
                continue;
            }
            let rem = cell.remaining_mines();
            let unknown = cell.neighbors.unknown();
            if rem > 0 && rem as usize == usize::from(unknown.len()) {
                for n_idx in idx.neighbor_iter(&visible.neighbor_offsets, unknown) {
                    mask[pos(visible.coordinates(n_idx))] = true;
                }
            }
        }
        mask
    }

    fn best_ready_chord(visible: &MineField) -> Option<Point> {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct ReadyChordKey {
            opened: Reverse<usize>,
            mine_count: u8,
            y: u32,
            x: u32,
        }
        let dims = visible.dimensions();
        let mut best: Option<(ReadyChordKey, Point)> = None;
        for pt in dims.points() {
            let idx = visible.cell_idx(pt);
            let cell = visible.cells[idx];
            if !cell.value.is_opened() || cell.value.is_invalid(cell.neighbors) {
                continue;
            }
            let unk_len = usize::from(cell.neighbors.unknown().len());
            if cell.remaining_mines() == 0 && unk_len >= 2 {
                let key = ReadyChordKey {
                    opened: Reverse(unk_len),
                    mine_count: cell.value.mine_count(),
                    y: pt.y,
                    x: pt.x,
                };
                if best.is_none_or(|(best_key, _)| key < best_key) {
                    best = Some((key, pt));
                }
            }
        }
        best.map(|(_, target)| target)
    }

    fn best_direct_basic_open(
        visible: &MineField,
        direct_basic_mines: &[bool],
        include_mines: bool,
    ) -> Option<(Point, Vec<Point>)> {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct BasicOpenKey {
            unk_len: usize,
            mine_count: u8,
            y: u32,
            x: u32,
        }
        let dims = visible.dimensions();
        let pos = |pt: Point| (pt.y as usize) * (dims.width as usize) + (pt.x as usize);
        let mut best: Option<(BasicOpenKey, Point, CellIdx)> = None;

        for pt in dims.points() {
            let idx = visible.cell_idx(pt);
            let cell = visible.cells[idx];
            if !cell.value.is_opened() || cell.value.is_invalid(cell.neighbors) {
                continue;
            }
            let rem = cell.remaining_mines();
            let unknown = cell.neighbors.unknown();
            let unk_len = usize::from(unknown.len());
            if rem < 0 || unk_len <= rem as usize {
                continue;
            }
            let mut inferred_mine_count = 0usize;
            for n_idx in idx.neighbor_iter(&visible.neighbor_offsets, unknown) {
                if direct_basic_mines[pos(visible.coordinates(n_idx))] {
                    inferred_mine_count += 1;
                }
            }
            if inferred_mine_count == rem as usize {
                let mine_count = cell.value.mine_count();
                for n_idx in idx.neighbor_iter(&visible.neighbor_offsets, unknown) {
                    let n_pt = visible.coordinates(n_idx);
                    if !direct_basic_mines[pos(n_pt)] {
                        let key = BasicOpenKey {
                            unk_len,
                            mine_count,
                            y: n_pt.y,
                            x: n_pt.x,
                        };
                        if best.is_none_or(|(best_key, _, _)| key < best_key) {
                            best = Some((key, n_pt, idx));
                        }
                    }
                }
            }
        }

        let (_, point, forcing_idx) = best?;
        let mut mines = Vec::new();
        if include_mines {
            let forcing_unknown = visible.cells[forcing_idx].neighbors.unknown();
            for n_idx in forcing_idx.neighbor_iter(&visible.neighbor_offsets, forcing_unknown) {
                let n_pt = visible.coordinates(n_idx);
                if direct_basic_mines[pos(n_pt)] {
                    mines.push(n_pt);
                }
            }
            mines.sort_unstable_by_key(|p| (p.y, p.x));
        }
        Some((point, mines))
    }

    fn collect_pair_data(
        visible: &MineField,
        pair_or_basic_mines: &mut [bool],
    ) -> Option<(Point, CellIdx, CellIdx, BitBoard)> {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct PairOpenKey {
            max_rem: i8,
            max_raw: u8,
            min_rem: i8,
            min_raw: u8,
            y: u32,
            x: u32,
        }
        let dims = visible.dimensions();
        let area = dims.area() as usize;
        let width_with_border = visible.width_with_border;
        let pos = |pt: Point| (pt.y as usize) * (dims.width as usize) + (pt.x as usize);
        let mut pair_safe: Vec<Option<(PairOpenKey, CellIdx, CellIdx, BitBoard)>> =
            vec![None; area];

        for pt in dims.points() {
            let idx = visible.cell_idx(pt);
            let cell = visible.cells[idx];
            if !cell.value.is_opened() || cell.value.is_invalid(cell.neighbors) {
                continue;
            }
            let unknown = cell.neighbors.unknown();
            if unknown.len() < 2 {
                continue;
            }
            let (_, siblings_in_grid) = visible.sibling_boards_around(idx, unknown);
            if siblings_in_grid.is_empty() {
                continue;
            }
            let cell_unknown = BitBoard::at_center(unknown);
            let cell_rem = cell.remaining_mines();
            let cell_raw = cell.value.mine_count();

            for sibling_grid_idx in siblings_in_grid.iter() {
                let sibling_idx = sibling_grid_idx.cell_idx_from_center(idx, width_with_border);
                if sibling_idx <= idx {
                    continue;
                }
                let sibling = visible.cells[sibling_idx];
                if !sibling.value.is_opened() || sibling.value.is_invalid(sibling.neighbors) {
                    continue;
                }
                let sibling_unknown =
                    BitBoard::centered_at(sibling.neighbors.unknown(), sibling_grid_idx);
                let sibling_rem = sibling.remaining_mines();
                let sibling_raw = sibling.value.mine_count();
                if let Some((flagged_grid, cleared_grid)) =
                    Self::pair_deduction(cell_unknown, cell_rem, sibling_unknown, sibling_rem)
                {
                    for flagged_grid_idx in flagged_grid.iter() {
                        let f_idx = flagged_grid_idx.cell_idx_from_center(idx, width_with_border);
                        pair_or_basic_mines[pos(visible.coordinates(f_idx))] = true;
                    }
                    for cleared_grid_idx in cleared_grid.iter() {
                        let c_idx = cleared_grid_idx.cell_idx_from_center(idx, width_with_border);
                        let c_pt = visible.coordinates(c_idx);
                        let key = PairOpenKey {
                            max_rem: cell_rem.max(sibling_rem),
                            max_raw: cell_raw.max(sibling_raw),
                            min_rem: cell_rem.min(sibling_rem),
                            min_raw: cell_raw.min(sibling_raw),
                            y: c_pt.y,
                            x: c_pt.x,
                        };
                        let slot = &mut pair_safe[pos(c_pt)];
                        if slot.is_none_or(|(best_key, _, _, _)| key < best_key) {
                            *slot = Some((key, idx, sibling_idx, flagged_grid));
                        }
                    }
                }
            }
        }

        let mut best: Option<(PairOpenKey, Point, CellIdx, CellIdx, BitBoard)> = None;
        for pt in dims.points() {
            if let Some((key, idx, sibling_idx, flagged_grid)) = pair_safe[pos(pt)]
                && best.is_none_or(|(best_key, _, _, _, _)| key < best_key)
            {
                best = Some((key, pt, idx, sibling_idx, flagged_grid));
            }
        }
        best.map(|(_, pt, idx, sibling_idx, flagged_grid)| (pt, idx, sibling_idx, flagged_grid))
    }

    fn collect_pair_open_mines(
        visible: &MineField,
        direct_basic_mines: &[bool],
        center_idx: CellIdx,
        sibling_idx: CellIdx,
        flagged_grid: BitBoard,
    ) -> Vec<Point> {
        let dims = visible.dimensions();
        let width_with_border = visible.width_with_border;
        let pos = |pt: Point| (pt.y as usize) * (dims.width as usize) + (pt.x as usize);
        let mut mines = Vec::new();
        for flagged_grid_idx in flagged_grid.iter() {
            let f_idx = flagged_grid_idx.cell_idx_from_center(center_idx, width_with_border);
            mines.push(visible.coordinates(f_idx));
        }
        for clue_idx in [center_idx, sibling_idx] {
            let unknown = visible.cells[clue_idx].neighbors.unknown();
            for n_idx in clue_idx.neighbor_iter(&visible.neighbor_offsets, unknown) {
                let n_pt = visible.coordinates(n_idx);
                if direct_basic_mines[pos(n_pt)] {
                    mines.push(n_pt);
                }
            }
        }
        mines.sort_unstable_by_key(|p| (p.y, p.x));
        mines.dedup();
        mines
    }

    fn collect_component_inferred_mines(
        solver: &MineField,
        seed_point: Point,
        level: DifficultyLevel,
    ) -> Vec<Point> {
        if !solver.has_inferred_mine_cells() {
            return Vec::new();
        }
        let mut mines: Vec<Point> = if matches!(
            level,
            DifficultyLevel::EndgameMineCount | DifficultyLevel::MineCount
        ) {
            solver.inferred_mine_cells().collect()
        } else {
            let dims = solver.dimensions();
            let area = dims.area() as usize;
            let pos = |pt: Point| (pt.y as usize) * (dims.width as usize) + (pt.x as usize);
            let mut visited_cells = vec![false; area];
            let mut visited_clues = vec![false; area];
            let mut queue = Vec::new();
            let mut head = 0usize;

            visited_cells[pos(seed_point)] = true;
            queue.push(seed_point);

            let mut component_mines = Vec::new();
            while head < queue.len() {
                let pt = queue[head];
                head += 1;
                for dir in DirectionSet::all_neighbors(pt, dims) {
                    let clue_pt = pt.neighbor(dir);
                    let clue_pos = pos(clue_pt);
                    if visited_clues[clue_pos]
                        || !solver.cells[solver.cell_idx(clue_pt)].value.is_opened()
                    {
                        continue;
                    }
                    visited_clues[clue_pos] = true;
                    for nbr_dir in DirectionSet::all_neighbors(clue_pt, dims) {
                        let nbr_pt = clue_pt.neighbor(nbr_dir);
                        let nbr_pos = pos(nbr_pt);
                        if visited_cells[nbr_pos] {
                            continue;
                        }
                        let val = solver.cells[solver.cell_idx(nbr_pt)].value;
                        if val.is_opened() || val.is_wall() || val == CellValue::MINE {
                            continue;
                        }
                        visited_cells[nbr_pos] = true;
                        if val == CellValue::INF_MINE {
                            component_mines.push(nbr_pt);
                        }
                        queue.push(nbr_pt);
                    }
                }
            }
            component_mines
        };
        mines.sort_unstable_by_key(|p| (p.y, p.x));
        mines
    }

    fn mine_mask_from_solver(solver: &MineField) -> Vec<bool> {
        let dims = solver.dimensions();
        let mut mask = vec![false; dims.area() as usize];
        for pt in solver.inferred_mine_cells() {
            mask[(pt.y as usize) * (dims.width as usize) + (pt.x as usize)] = true;
        }
        mask
    }

    fn logical_hint_on_visible(
        visible: &MineField,
        options: HintOptions,
        budget: &mut SolveBudget,
    ) -> Option<Hint> {
        let direct_basic_mines = Self::collect_direct_basic_mines(visible);
        let ready_chord = if options.chord_strategy != ChordStrategy::None {
            Self::best_ready_chord(visible)
        } else {
            None
        };
        let basic_chord = if options.chord_strategy != ChordStrategy::None {
            Self::best_chord_for_mine_mask(visible, &direct_basic_mines)
        } else {
            None
        };
        let basic_open =
            Self::best_direct_basic_open(visible, &direct_basic_mines, options.include_mines);

        if options.chord_strategy == ChordStrategy::None
            && let Some((point, mines)) = basic_open
        {
            return Some(Hint::Open {
                point,
                mines,
                kind: HintKind::Logical(DifficultyLevel::Basic),
            });
        }
        if options.chord_strategy == ChordStrategy::Local {
            if let Some(target) = ready_chord {
                return Some(Hint::Chord {
                    target,
                    mines: Vec::new(),
                    level: DifficultyLevel::Basic,
                });
            }
            if let Some((target, mines)) = basic_chord {
                return Some(Hint::Chord {
                    target,
                    mines,
                    level: DifficultyLevel::Basic,
                });
            }
            if let Some((point, mines)) = basic_open {
                return Some(Hint::Open {
                    point,
                    mines,
                    kind: HintKind::Logical(DifficultyLevel::Basic),
                });
            }
        } else if matches!(
            options.chord_strategy,
            ChordStrategy::Skilled | ChordStrategy::Aggressive
        ) {
            if let Some(target) = ready_chord {
                return Some(Hint::Chord {
                    target,
                    mines: Vec::new(),
                    level: DifficultyLevel::Basic,
                });
            }
            if let Some((target, mines)) = basic_chord {
                return Some(Hint::Chord {
                    target,
                    mines,
                    level: DifficultyLevel::Basic,
                });
            }
        }

        let mut pair_or_basic_mines = direct_basic_mines.clone();
        let pair_open_data = Self::collect_pair_data(visible, &mut pair_or_basic_mines);
        let pair_chord = if options.chord_strategy != ChordStrategy::None {
            Self::best_chord_for_mine_mask(visible, &pair_or_basic_mines)
        } else {
            None
        };

        let make_pair_open = |data: Option<(Point, CellIdx, CellIdx, BitBoard)>| {
            data.map(|(point, center_idx, sibling_idx, flagged_grid)| {
                let mines = if options.include_mines {
                    Self::collect_pair_open_mines(
                        visible,
                        &direct_basic_mines,
                        center_idx,
                        sibling_idx,
                        flagged_grid,
                    )
                } else {
                    Vec::new()
                };
                Hint::Open {
                    point,
                    mines,
                    kind: HintKind::Logical(DifficultyLevel::Pair),
                }
            })
        };

        match options.chord_strategy {
            ChordStrategy::None => {
                if let Some(hint) = make_pair_open(pair_open_data) {
                    return Some(hint);
                }
            }
            ChordStrategy::Local => {
                if let Some((target, mines)) = pair_chord {
                    return Some(Hint::Chord {
                        target,
                        mines,
                        level: DifficultyLevel::Pair,
                    });
                }
                if let Some(hint) = make_pair_open(pair_open_data) {
                    return Some(hint);
                }
            }
            ChordStrategy::Skilled => {
                if let Some((target, mines)) = pair_chord {
                    return Some(Hint::Chord {
                        target,
                        mines,
                        level: DifficultyLevel::Pair,
                    });
                }
                if let Some((point, mines)) = basic_open {
                    return Some(Hint::Open {
                        point,
                        mines,
                        kind: HintKind::Logical(DifficultyLevel::Basic),
                    });
                }
                if let Some(hint) = make_pair_open(pair_open_data) {
                    return Some(hint);
                }
            }
            ChordStrategy::Aggressive => {
                if let Some((target, mines)) = pair_chord {
                    return Some(Hint::Chord {
                        target,
                        mines,
                        level: DifficultyLevel::Pair,
                    });
                }
            }
        }

        // Deepen from `visible` for cascaded Basic/Pair or `EndgameMineCount..=Complex`,
        // checking cross-level / level-local chords where requested.
        let mut solver = visible.clone();
        let mut fallback_open: Option<Hint> = if options.chord_strategy == ChordStrategy::Aggressive
        {
            if let Some((point, mines)) = basic_open {
                Some(Hint::Open {
                    point,
                    mines,
                    kind: HintKind::Logical(DifficultyLevel::Basic),
                })
            } else {
                make_pair_open(pair_open_data)
            }
        } else {
            None
        };

        let check_chord_at = |solver: &MineField, level: DifficultyLevel| -> Option<Hint> {
            let mask = Self::mine_mask_from_solver(solver);
            Self::best_chord_for_mine_mask(visible, &mask).map(|(target, mines)| Hint::Chord {
                target,
                mines,
                level,
            })
        };

        let record_open_from_solver =
            |solver: &MineField, level: DifficultyLevel| -> Option<Hint> {
                solver.inferred_safe_cells().next().map(|point| {
                    let mines = if options.include_mines {
                        Self::collect_component_inferred_mines(solver, point, level)
                    } else {
                        Vec::new()
                    };
                    Hint::Open {
                        point,
                        mines,
                        kind: HintKind::Logical(level),
                    }
                })
            };

        let check_chords = matches!(
            options.chord_strategy,
            ChordStrategy::Local | ChordStrategy::Aggressive
        );
        let return_early_on_open = options.chord_strategy != ChordStrategy::Aggressive;

        let basic_opts = SolveOptions::new()
            .with_solve_depth(SolveDepth::Basic)
            .with_return_early(return_early_on_open);
        let basic_prefix = solver.solve_logical_prefix(SolveDepth::Basic, basic_opts, budget);
        if check_chords && let Some(chord) = check_chord_at(&solver, DifficultyLevel::Basic) {
            return Some(chord);
        }
        if fallback_open.is_none()
            && basic_prefix.found_safe
            && let Some(open) = record_open_from_solver(&solver, DifficultyLevel::Basic)
        {
            if return_early_on_open {
                return Some(open);
            }
            fallback_open = Some(open);
        }
        if basic_prefix.interrupted || budget.check_exhausted() {
            return fallback_open;
        }

        let pair_opts = SolveOptions::new()
            .with_solve_depth(SolveDepth::Pair)
            .with_return_early(return_early_on_open);
        let pair_prefix = solver.solve_logical_prefix(SolveDepth::Pair, pair_opts, budget);
        if check_chords && let Some(chord) = check_chord_at(&solver, DifficultyLevel::Pair) {
            return Some(chord);
        }
        if fallback_open.is_none()
            && pair_prefix.found_safe
            && let Some(open) = record_open_from_solver(&solver, DifficultyLevel::Pair)
        {
            if return_early_on_open {
                return Some(open);
            }
            fallback_open = Some(open);
        }
        if pair_prefix.interrupted || budget.check_exhausted() {
            return fallback_open;
        }

        for level in [
            DifficultyLevel::EndgameMineCount,
            DifficultyLevel::TripleLinear,
            DifficultyLevel::TripleCoupled,
            DifficultyLevel::MineCount,
            DifficultyLevel::Contradiction,
            DifficultyLevel::Complex,
        ] {
            let mut first_iter = true;
            loop {
                let prefix = solver.solve_logical_prefix(SolveDepth::Pair, pair_opts, budget);
                if check_chords && let Some(chord) = check_chord_at(&solver, level) {
                    return Some(chord);
                }
                if fallback_open.is_none()
                    && prefix.found_safe
                    && let Some(open) = record_open_from_solver(&solver, level)
                {
                    if return_early_on_open {
                        return Some(open);
                    }
                    fallback_open = Some(open);
                }
                if prefix.interrupted || budget.check_exhausted() {
                    return fallback_open;
                }
                if !first_iter && !prefix.made_progress {
                    break;
                }
                first_iter = false;
                let (found_cleared, made_progress) =
                    solver.solve_complete_up_to_level(level, budget, return_early_on_open);
                if check_chords && let Some(chord) = check_chord_at(&solver, level) {
                    return Some(chord);
                }
                if fallback_open.is_none()
                    && found_cleared
                    && let Some(open) = record_open_from_solver(&solver, level)
                {
                    if return_early_on_open {
                        return Some(open);
                    }
                    fallback_open = Some(open);
                }
                if !made_progress || budget.check_exhausted() {
                    break;
                }
            }
            if budget.check_exhausted() {
                return fallback_open;
            }
        }

        fallback_open
    }

    fn best_chord_for_mine_mask(
        scratch: &MineField,
        mine_mask: &[bool],
    ) -> Option<(Point, Vec<Point>)> {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct FlagChordKey {
            saved: Reverse<isize>,
            clicks: usize,
            mine_count: u8,
            y: u32,
            x: u32,
        }
        let dims = scratch.dimensions();
        let pos = |pt: Point| (pt.y as usize) * (dims.width as usize) + (pt.x as usize);
        let mut best: Option<(FlagChordKey, Point, Vec<Point>)> = None;

        for pt in dims.points() {
            let idx = scratch.cell_idx(pt);
            let cell = scratch.cells[idx];
            if !cell.value.is_opened() || cell.value.is_invalid(cell.neighbors) {
                continue;
            }
            let rem = cell.remaining_mines();
            let unknown = cell.neighbors.unknown();
            let unk_len = usize::from(unknown.len());
            if rem <= 0 || unk_len <= rem as usize {
                continue;
            }

            let mut flags = Vec::with_capacity(rem as usize);
            for n_idx in idx.neighbor_iter(&scratch.neighbor_offsets, unknown) {
                let n_pt = scratch.coordinates(n_idx);
                if mine_mask[pos(n_pt)] {
                    flags.push(n_pt);
                }
            }
            if flags.len() != rem as usize {
                continue;
            }

            let clicks = flags.len() + 1;
            let cells_opened = unk_len - flags.len();
            if cells_opened > 1 && clicks <= cells_opened {
                let clicks_saved = (cells_opened - clicks) as isize;
                let key = FlagChordKey {
                    saved: Reverse(clicks_saved),
                    clicks,
                    mine_count: cell.value.mine_count(),
                    y: pt.y,
                    x: pt.x,
                };
                if best.as_ref().is_none_or(|(best_key, _, _)| key < *best_key) {
                    flags.sort_unstable_by_key(|p| (p.y, p.x));
                    best = Some((key, pt, flags));
                }
            }
        }

        best.map(|(_, target, mines)| (target, mines))
    }

    fn new_scratch_from_visible(&self) -> MineField {
        let mut scratch = match self.mine_count {
            Some(mines) => {
                MineField::with_mine_count(BoardConfig::from_dimensions(self.dimensions(), mines))
            }
            None => MineField::new(self.dimensions()),
        };
        self.populate_visible_into(&mut scratch);
        scratch
    }

    fn populate_visible_into(&self, scratch: &mut MineField) {
        let _ = scratch.reset(self.mine_count);
        let visible_cells = self.dimensions().points().filter_map(|point| {
            let cell = self.cells[self.cell_idx(point)];
            if cell.value.is_opened() {
                Some(crate::Cell {
                    point,
                    value: UserCellValue::Opened(cell.value.mine_count()),
                })
            } else if cell.value == CellValue::MINE {
                Some(crate::Cell::mine(point))
            } else if cell.value.is_wall() {
                Some(crate::Cell {
                    point,
                    value: UserCellValue::Wall,
                })
            } else {
                None
            }
        });
        let _ = scratch.set_cells(visible_cells);
    }

    pub(crate) fn easiest_hint_with_scratch_effort_and_budget(
        &self,
        scratch: &mut MineField,
        budget: &mut SolveBudget,
        predicate: impl FnMut(Point) -> bool,
    ) -> (Option<EasiestHint>, u64) {
        if budget.check_exhausted() {
            return (None, 0);
        }
        self.populate_visible_into(scratch);
        self.easiest_hint_on_prepared_scratch(scratch, budget, predicate)
    }

    fn easiest_hint_on_prepared_scratch(
        &self,
        scratch: &mut MineField,
        budget: &mut SolveBudget,
        mut predicate: impl FnMut(Point) -> bool,
    ) -> (Option<EasiestHint>, u64) {
        if budget.check_exhausted() {
            return (None, 0);
        }

        let basic_opts = SolveOptions::new()
            .with_solve_depth(SolveDepth::Basic)
            .with_return_early(true);
        let basic_prefix = scratch.solve_logical_prefix(SolveDepth::Basic, basic_opts, budget);
        if basic_prefix.found_safe
            && let Some(point) = scratch.inferred_safe_cells().find(|&pt| predicate(pt))
        {
            let effort = scratch
                .inference_stats()
                .total_effort_hundredths()
                .max(effort::base_wave_effort(DifficultyLevel::Basic));
            return (
                Some(EasiestHint {
                    point,
                    kind: HintKind::Logical(DifficultyLevel::Basic),
                }),
                effort,
            );
        }
        if basic_prefix.interrupted || budget.check_exhausted() {
            return (None, 0);
        }

        let pair_prev_effort = scratch.inference_stats().total_effort_hundredths();
        let pair_opts = SolveOptions::new()
            .with_solve_depth(SolveDepth::Pair)
            .with_return_early(true);
        let pair_prefix = scratch.solve_logical_prefix(SolveDepth::Pair, pair_opts, budget);
        if pair_prefix.found_safe
            && let Some(point) = scratch.inferred_safe_cells().find(|&pt| predicate(pt))
        {
            let effort = scratch
                .inference_stats()
                .total_effort_hundredths()
                .saturating_sub(pair_prev_effort)
                .max(effort::base_wave_effort(DifficultyLevel::Pair));
            return (
                Some(EasiestHint {
                    point,
                    kind: HintKind::Logical(DifficultyLevel::Pair),
                }),
                effort,
            );
        }
        if pair_prefix.interrupted || budget.check_exhausted() {
            return (None, 0);
        }

        for level in [
            DifficultyLevel::EndgameMineCount,
            DifficultyLevel::TripleLinear,
            DifficultyLevel::TripleCoupled,
            DifficultyLevel::MineCount,
            DifficultyLevel::Contradiction,
            DifficultyLevel::Complex,
        ] {
            let level_prev_effort = scratch.inference_stats().total_effort_hundredths();
            let mut first_iter = true;
            loop {
                let prefix = scratch.solve_logical_prefix(SolveDepth::Pair, pair_opts, budget);
                if prefix.found_safe
                    && let Some(point) = scratch.inferred_safe_cells().find(|&pt| predicate(pt))
                {
                    let effort = scratch
                        .inference_stats()
                        .total_effort_hundredths()
                        .saturating_sub(level_prev_effort)
                        .max(effort::base_wave_effort(level));
                    return (
                        Some(EasiestHint {
                            point,
                            kind: HintKind::Logical(level),
                        }),
                        effort,
                    );
                }
                if prefix.interrupted || budget.check_exhausted() {
                    return (None, 0);
                }
                if !first_iter && !prefix.made_progress {
                    break;
                }
                first_iter = false;
                let (found_cleared, made_progress) =
                    scratch.solve_complete_up_to_level(level, budget, true);
                if found_cleared
                    && let Some(point) = scratch.inferred_safe_cells().find(|&pt| predicate(pt))
                {
                    let effort = scratch
                        .inference_stats()
                        .total_effort_hundredths()
                        .saturating_sub(level_prev_effort)
                        .max(effort::base_wave_effort(level));
                    return (
                        Some(EasiestHint {
                            point,
                            kind: HintKind::Logical(level),
                        }),
                        effort,
                    );
                }
                if !made_progress || budget.check_exhausted() {
                    break;
                }
            }
            if budget.check_exhausted() {
                return (None, 0);
            }
        }

        (None, 0)
    }

    fn solve_complete_up_to_level(
        &mut self,
        max_level: DifficultyLevel,
        budget: &mut SolveBudget,
        return_early: bool,
    ) -> (bool, bool) {
        self.prepare_partition_solve();
        let mut summary = PartitionSolveSummary::default();
        let mut found_cleared = false;
        let mut made_progress = false;

        let mut partitions = std::mem::take(&mut self.partitions);
        for p in partitions.values_mut() {
            let (cleared, inferred) = self.solve_partition_entry(
                p,
                LevelGranularity::Detailed,
                budget,
                &mut summary,
                max_level,
                return_early,
            );
            found_cleared |= cleared;
            made_progress |= inferred;
            if return_early && found_cleared {
                break;
            }
        }
        self.partitions = partitions;

        if (!return_early || !found_cleared) && self.mine_count.is_some() {
            let (global_cleared, global_inferred) =
                self.populate_global_outcome(0.2, None, max_level);
            found_cleared |= global_cleared;
            made_progress |= global_inferred;
        }

        self.finish_partition_solve();
        (found_cleared, made_progress)
    }
}

/// Reason behind a [`Hint`] recommendation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HintKind {
    /// Cell is logically guaranteed safe at this lowest [`DifficultyLevel`] bottleneck.
    Logical(DifficultyLevel),
    /// No logical safe deduction exists; cell is a probabilistic fallback guess.
    Probabilistic(CellProbability),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct EasiestHint {
    pub(crate) point: Point,
    pub(crate) kind: HintKind,
}

/// Controls how [`MineField::hint_with_options`] and
/// [`Game::hint_with_options`](crate::Game::hint_with_options) use chord recommendations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ChordStrategy {
    /// Never recommend chords; always return a single unknown cell to open.
    #[default]
    None,
    /// Strictly within the current easiest deduction tier, recommend a chord when
    /// `clicks <= cells_opened` and `cells_opened > 1` before opening a single cell at that tier.
    Local,
    /// Skilled-player ordering: ready chords -> Direct Basic flag+chord -> Direct Pair flag+chord
    /// -> Direct Basic open -> Direct Pair open -> deeper tiers -> probabilistic fallback.
    Skilled,
    /// Maximize click savings by searching for qualifying chords across all logical tiers
    /// (`Basic..=Complex`) before falling back to single-cell opens.
    Aggressive,
}

/// Configuration for [`MineField::hint_with_options`] and
/// [`Game::hint_with_options`](crate::Game::hint_with_options).
///
/// Defaults to including deduced mines (`include_mines = true`) with [`ChordStrategy::None`]
/// ("fully flagged").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HintOptions {
    include_mines: bool,
    chord_strategy: ChordStrategy,
    solve_options: SolveOptions,
}

impl Default for HintOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl HintOptions {
    /// Creates default hint options (`include_mines = true`, [`ChordStrategy::None`]).
    #[inline]
    pub const fn new() -> Self {
        Self {
            include_mines: true,
            chord_strategy: ChordStrategy::None,
            solve_options: SolveOptions::new(),
        }
    }

    /// Easiest single-cell opening without mines or chords (`include_mines = false`,
    /// [`ChordStrategy::None`]).
    #[inline]
    pub const fn easiest() -> Self {
        Self::new().with_mines(false)
    }

    /// Fully flagged easiest opening (`include_mines = true`, [`ChordStrategy::None`]).
    #[inline]
    pub const fn fully_flagged() -> Self {
        Self::new()
    }

    /// Level-strict chord mode (`include_mines = true`, [`ChordStrategy::Local`]).
    #[inline]
    pub const fn local_chords() -> Self {
        Self::new().with_chord_strategy(ChordStrategy::Local)
    }

    /// Skilled-player click-saving mode (`include_mines = true`, [`ChordStrategy::Skilled`]).
    #[inline]
    pub const fn skilled() -> Self {
        Self::new().with_chord_strategy(ChordStrategy::Skilled)
    }

    /// Aggressive cross-level chord optimization (`include_mines = true`,
    /// [`ChordStrategy::Aggressive`]).
    #[inline]
    pub const fn aggressive() -> Self {
        Self::new().with_chord_strategy(ChordStrategy::Aggressive)
    }

    /// Controls whether deduced mines participating in a [`Hint::Open`] deduction are included.
    #[inline]
    pub const fn with_mines(mut self, include_mines: bool) -> Self {
        self.include_mines = include_mines;
        self
    }

    /// Returns whether deduced mines participating in [`Hint::Open`] deductions are included.
    #[inline]
    pub const fn include_mines(self) -> bool {
        self.include_mines
    }

    /// Sets the [`ChordStrategy`] used by [`MineField::hint_with_options`].
    #[inline]
    pub const fn with_chord_strategy(mut self, chord_strategy: ChordStrategy) -> Self {
        self.chord_strategy = chord_strategy;
        self
    }

    /// Returns the configured [`ChordStrategy`].
    #[inline]
    pub const fn chord_strategy(self) -> ChordStrategy {
        self.chord_strategy
    }

    /// Sets underlying [`SolveOptions`] (work budget, timeout, and fallback mine density).
    #[inline]
    pub const fn with_solve_options(mut self, solve_options: SolveOptions) -> Self {
        self.solve_options = solve_options;
        self
    }

    /// Returns the underlying [`SolveOptions`].
    #[inline]
    pub const fn solve_options(self) -> SolveOptions {
        self.solve_options
    }
}

/// Recommended move returned by [`MineField::hint`] and [`Game::hint`](crate::Game::hint).
#[derive(Debug, Clone, PartialEq)]
pub enum Hint {
    /// Open a single unknown cell (`point`), optionally flagging `mines` first.
    Open {
        /// Coordinate of the unknown cell to open.
        point: Point,
        /// Mines involved in deducing `point` (when [`HintOptions::include_mines`] is `true`).
        mines: Vec<Point>,
        /// Why this cell was chosen (logical [`DifficultyLevel`] or fallback
        /// [`CellProbability`]).
        kind: HintKind,
    },
    /// Flag zero or more mines (`mines`), then chord the already-opened `target`.
    Chord {
        /// Already-opened cell to chord.
        target: Point,
        /// Unknown mine cells to mark before chording `target` (empty when `target` already has
        /// all mines marked).
        mines: Vec<Point>,
        /// Difficulty tier of the mine deductions enabling this chord.
        level: DifficultyLevel,
    },
}

impl Hint {
    /// Returns `true` if this hint recommends chording (`Hint::Chord`).
    #[inline]
    pub const fn is_chord(&self) -> bool {
        matches!(self, Self::Chord { .. })
    }

    /// Coordinate of the unknown cell to open (`Open`), or the opened cell to chord (`Chord`).
    #[inline]
    pub const fn point(&self) -> Point {
        match self {
            Self::Open { point, .. } => *point,
            Self::Chord { target, .. } => *target,
        }
    }

    /// Mines to mark before executing the action (`Open` or `Chord`).
    #[inline]
    pub fn mines(&self) -> &[Point] {
        match self {
            Self::Open { mines, .. } | Self::Chord { mines, .. } => mines,
        }
    }

    /// Underlying [`HintKind`] for this move.
    #[inline]
    pub const fn kind(&self) -> HintKind {
        match self {
            Self::Open { kind, .. } => *kind,
            Self::Chord { level, .. } => HintKind::Logical(*level),
        }
    }

    /// Returns `true` if this move is backed by a logical deduction.
    #[inline]
    pub const fn is_logical(&self) -> bool {
        matches!(self.kind(), HintKind::Logical(_))
    }

    /// Lowest [`DifficultyLevel`] required for this move, or `None` for probabilistic guesses.
    #[inline]
    pub const fn level(&self) -> Option<DifficultyLevel> {
        match self.kind() {
            HintKind::Logical(level) => Some(level),
            HintKind::Probabilistic(_) => None,
        }
    }

    /// Mine probability for probabilistic guesses, or `None` for logical moves.
    #[inline]
    pub const fn probability(&self) -> Option<CellProbability> {
        match self.kind() {
            HintKind::Logical(_) => None,
            HintKind::Probabilistic(prob) => Some(prob),
        }
    }
}

impl MineField {
    /// Returns `true` if the board has no invalid opened cells and every safe cell has been opened
    /// (or, when [`MineField::mine_count`] is unset, no unknown or un-opened safe cells remain).
    #[inline]
    pub fn is_won(&self) -> bool {
        let resolved = match self.mine_count {
            Some(mines) => self.opened_count + mines + self.wall_count == self.dimensions().area(),
            None => self.unknown_count == 0 && self.cleared_cells.is_empty(),
        };
        resolved
            && !self
                .invalid_cells
                .iter()
                .any(|&idx| self.is_cell_invalid(idx))
            && !self.basic_queue.iter().any(|idx| self.is_cell_invalid(idx))
    }

    /// Returns the [`BoardCell`] at the given coordinate `point`.
    ///
    /// # Panics
    ///
    /// Panics if `point` is outside `self.dimensions()`.
    #[track_caller]
    pub fn cell(&self, point: Point) -> BoardCell {
        assert!(self.dimensions().contains(point));
        let cell = self.cells[self.cell_idx(point)];
        BoardCell::from_cell_state(point, cell.value, cell.inferred_level)
    }

    /// Returns cumulative per-[`DifficultyLevel`] inference accounting for this [`MineField`].
    #[inline]
    pub const fn inference_stats(&self) -> &InferenceStats {
        &self.inference_stats
    }

    /// Applies a batch of cell updates to an existing [`MineField`] using an ASCII `field_spec`
    /// (see the [specification format](crate#specification-format)).
    ///
    /// Cells marked `'.'` or `' '` are left untouched, while `'_'`, `'x'`, and `'#'` reset cells to
    /// [CellValue::Unknown`](crate::CellValue::Unknown).
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{MineField, Point, CellValue};
    /// let mut field = MineField::from_spec(
    ///     "1..1
    ///      ....",
    /// );
    ///
    /// // Reveal (1, 0) as Opened(2) and flag (2, 1) as a Mine, leaving all '.' cells untouched:
    /// field.update_with_spec(
    ///     ".2
    ///      ..*",
    /// );
    /// assert_eq!(field.cell(Point { x: 0, y: 0 }).value, CellValue::Opened(1));
    /// assert_eq!(field.cell(Point { x: 1, y: 0 }).value, CellValue::Opened(2));
    /// assert_eq!(field.cell(Point { x: 2, y: 1 }).value, CellValue::Mine);
    ///
    /// // Revert (1, 0) back to CellValue::Unknown using '_':
    /// field.update_with_spec("._");
    /// assert_eq!(field.cell(Point { x: 1, y: 0 }).value, CellValue::Unknown);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if:
    /// - `field_spec` starts with a `mines: <N>` header whose count cannot be parsed or does not
    ///   match `self.mine_count()`.
    /// - `field_spec` contains an invalid character.
    /// - Any non-skipped coordinate in `field_spec` lies outside `field`'s dimensions.
    #[track_caller]
    pub fn update_with_spec(&mut self, field_spec: &str) {
        let (header_mines, grid_spec) = Self::split_spec_mine_count(field_spec);
        if let Some(n) = header_mines {
            assert_eq!(
                self.mine_count,
                Some(n),
                "Spec mine count ({n}) does not match field mine count ({:?})",
                self.mine_count
            );
        }
        for cell in Self::cells_from_spec(grid_spec) {
            assert!(
                self.dimensions().contains(cell.point),
                "Coordinates {} out of bounds for {} field",
                cell.point,
                self.dimensions()
            );
            self.pending.push(IndexedCellValue {
                idx: self.cell_idx(cell.point),
                value: cell.value.into(),
            });
        }
        self.apply_updates();
    }

    /// Applies a single [`Cell`](crate::Cell) update to the board without running solver
    /// deductions. Call [`MineField::solve`] or [`MineField::solve_until_safe`] to compute new
    /// inferences.
    ///
    /// # Errors
    ///
    /// * Returns [`SolverError::CoordinatesOutOfBounds`] if `cell.point` is outside the board
    ///   dimensions.
    /// * Returns [`SolverError::InvalidOpenedCount`] if `cell.value` is `CellValue::Opened(n)` with
    ///   `n > 8`.
    #[track_caller]
    pub fn set_cell(&mut self, cell: crate::Cell) -> Result<(), SolverError> {
        self.set_cells([cell])
    }

    /// Applies a batch of [`Cell`](crate::Cell) updates to the board without running solver
    /// deductions. Call [`MineField::solve`] or [`MineField::solve_until_safe`] to compute new
    /// inferences.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{Cell, CellValue, DifficultyLevel, InferredValue, MineField, Point};
    /// let mut field = MineField::new(minesweeper_solver::Dimensions::new(3, 1));
    /// field
    ///     .set_cells([
    ///         Cell { point: Point::new(0, 0), value: CellValue::Mine },
    ///         Cell { point: Point::new(1, 0), value: CellValue::Opened(1) },
    ///     ])
    ///     .unwrap();
    /// assert_eq!(field.cell(Point::new(2, 0)).inferred, InferredValue::None);
    ///
    /// field.solve();
    /// assert_eq!(
    ///     field.cell(Point::new(2, 0)).inferred,
    ///     InferredValue::Safe(DifficultyLevel::Basic)
    /// );
    /// ```
    ///
    /// # Errors
    ///
    /// * Returns [`SolverError::CoordinatesOutOfBounds`] if any cell in `cells` lies outside the
    ///   board.
    /// * Returns [`SolverError::InvalidOpenedCount`] if any cell in `cells` has
    ///   `CellValue::Opened(n)` with `n > 8`.
    ///
    /// If an error is returned, no cells from `cells` are applied.
    pub fn set_cells(
        &mut self,
        cells: impl IntoIterator<Item = crate::Cell>,
    ) -> Result<(), SolverError> {
        let prev_len = self.pending.len();
        for cell in cells.into_iter() {
            if !self.dimensions().contains(cell.point) {
                self.pending.truncate(prev_len);
                return Err(SolverError::CoordinatesOutOfBounds {
                    point: cell.point,
                    dimensions: self.dimensions(),
                });
            }
            if let UserCellValue::Opened(count) = cell.value
                && count > 8
            {
                self.pending.truncate(prev_len);
                return Err(SolverError::InvalidOpenedCount {
                    point: cell.point,
                    count,
                });
            }
            self.pending.push(IndexedCellValue {
                idx: self.cell_idx(cell.point),
                value: cell.value.into(),
            });
        }

        self.apply_updates();
        Ok(())
    }

    /// Iterates over every cell in row-major order as a [`BoardCell`]. For fast access to
    /// deduced or contradictory cells, refer to [`MineField::inferred_safe_cells`],
    /// [`MineField::inferred_mine_cells`], and [`MineField::invalid_cells`].
    pub fn cells(&self) -> impl Iterator<Item = BoardCell> + use<'_> {
        let dimensions = self.dimensions();
        dimensions.points().map(|point| {
            let cell = self.cells[self.cell_idx(point)];
            BoardCell::from_cell_state(point, cell.value, cell.inferred_level)
        })
    }

    /// Returns `true` if any unknown cell is currently deduced as safe ([`InferredValue::Safe`])
    /// without draining [`MineField::inferred_safe_cells`].
    #[inline]
    pub fn has_inferred_safe_cells(&self) -> bool {
        if self.dirty_cleared {
            self.inferred_safe_cells().next().is_some()
        } else {
            !self.cleared_cells.is_empty()
        }
    }

    /// Returns an iterator over unknown [`Point`] coordinates currently deduced as safe
    /// ([`InferredValue::Safe`]).
    pub fn inferred_safe_cells(&self) -> impl Iterator<Item = Point> + use<'_> {
        self.cleared_cells
            .iter()
            .filter(|&&idx| self.cells[idx].value == CellValue::CLEARED)
            .map(|&idx| self.coordinates(idx))
    }

    /// Upper bound on cells that can still receive new [`DifficultyLevel`] inferences (`UNKNOWN`
    /// plus revertible `global_inferred` cells).
    #[inline]
    pub(crate) fn remaining_inferable_count(&self) -> u32 {
        self.unknown_count
            .saturating_add(self.global_inferred.len() as u32)
    }

    /// Returns `true` if any unknown cell is currently deduced as a mine ([`InferredValue::Mine`])
    /// without draining [`MineField::inferred_mine_cells`].
    #[inline]
    pub fn has_inferred_mine_cells(&self) -> bool {
        if self.dirty_flagged {
            self.inferred_mine_cells().next().is_some()
        } else {
            !self.flagged_cells.is_empty()
        }
    }

    /// Returns an iterator over unknown [`Point`] coordinates currently deduced as mines
    /// ([`InferredValue::Mine`]).
    pub fn inferred_mine_cells(&self) -> impl Iterator<Item = Point> + use<'_> {
        self.flagged_cells
            .iter()
            .filter(|&&idx| self.cells[idx].value == CellValue::INF_MINE)
            .map(|&idx| self.coordinates(idx))
    }

    /// Returns `true` if any unknown cell is currently deduced as either safe or a mine
    /// ([`MineField::has_inferred_safe_cells`] or [`MineField::has_inferred_mine_cells`]).
    #[inline]
    pub fn has_inferred_cells(&self) -> bool {
        self.has_inferred_safe_cells() || self.has_inferred_mine_cells()
    }

    /// Returns an iterator over contradictory opened cell [`Point`] coordinates currently on the
    /// board, without mutating solver state or requiring a mine count.
    ///
    /// Includes both direct single-cell violations (`value < known_mines` or
    /// `value > known_mines + unknown_neighbors`) and multi-cell contradictions reachable via
    /// deterministic fixed-point basic unit propagation when un-propagated edits remain in
    /// `basic_queue`.
    pub fn invalid_cells(&self) -> impl Iterator<Item = Point> + use<'_> {
        let mut invalid = Vec::new();
        if self.invalid_cells.is_empty() && self.basic_queue.is_empty() {
            return invalid.into_iter();
        }

        let mut in_invalid = vec![false; self.cells.len()];
        for &idx in &self.invalid_cells {
            if self.is_cell_invalid(idx) && !in_invalid[idx.val() as usize] {
                in_invalid[idx.val() as usize] = true;
                invalid.push(self.coordinates(idx));
            }
        }

        if !self.basic_queue.is_empty() {
            self.collect_unit_propagation_invalid(&mut in_invalid, &mut invalid);
        }

        invalid.into_iter()
    }

    /// Runs an on-demand diagnostic to isolate minimal unsatisfiable clue sets (MUS) or global
    /// mine-count contradictions.
    ///
    /// Unlike the fast [`Self::invalid_cells`], this uses partition isolation, a layered solver
    /// oracle (unit propagation -> `Pair` -> exact partition backtracking), and QuickXplain
    /// shrinking. Equivalent to `self.diagnose_invalid_with_options(DiagnoseOptions::new())`.
    ///
    /// See [`DiagnoseOptions`](crate::DiagnoseOptions), [`DiagnosisStatus`](crate::DiagnosisStatus),
    /// and [`InvalidConflict`](crate::InvalidConflict) for mine semantics, non-uniqueness, and
    /// multiple-conflict caveats.
    pub fn diagnose_invalid(&self) -> crate::InvalidDiagnosis {
        crate::diagnose::diagnose_mine_field(self, crate::DiagnoseOptions::new())
    }

    /// Like [`Self::diagnose_invalid`], bounded by `timeout`.
    pub fn diagnose_invalid_with_timeout(&self, timeout: Duration) -> crate::InvalidDiagnosis {
        crate::diagnose::diagnose_mine_field(
            self,
            crate::DiagnoseOptions::new().with_max_duration(timeout),
        )
    }

    /// Like [`Self::diagnose_invalid`], configured by `options`.
    pub fn diagnose_invalid_with_options(
        &self,
        options: crate::DiagnoseOptions,
    ) -> crate::InvalidDiagnosis {
        crate::diagnose::diagnose_mine_field(self, options)
    }

    /// Computes the `(min_possible, max_possible)` total mine count achievable across committed
    /// known/inferred mines, solved partitions, and exterior unknowns.
    ///
    /// Returns `None` if any partition lacks completed stats.
    pub(crate) fn achievable_mine_count_range(&self) -> Option<(u32, u32)> {
        let mut min_m = self.known_mine_count;
        let mut max_m = self.known_mine_count;
        for p in self.partitions.values() {
            let stats = p.stats()?;
            // `stats_by_mine_count` includes any `unknown_members` subsequently committed as
            // `INF_MINE` (already counted in `known_mine_count`), so subtract `flagged` to avoid
            // double-counting.
            let (flagged, _) = stats.flagged_and_unknown_counts(&self.cells);
            let (pmin, pmax) = stats.stats_by_mine_count.mine_count_range()?;
            min_m = min_m.saturating_add(u32::from(pmin.checked_sub(flagged)?));
            max_m = max_m.saturating_add(u32::from(pmax.checked_sub(flagged)?));
        }
        let mut exterior = 0u32;
        for pt in self.dimensions().points() {
            let cell = self.cells[self.cell_idx(pt)];
            if cell.value.is_unknown() && !cell.flags.is_marked_mask(FlagMask::IN_PARTITION.mask())
            {
                exterior += 1;
            }
        }
        max_m = max_m.saturating_add(exterior);
        Some((min_m, max_m))
    }

    pub(crate) fn reset_mine_count_for_diagnose(
        &mut self,
        mine_count: u32,
    ) -> Result<(), SolverError> {
        let area = self.dimensions().area();
        if mine_count > area {
            return Err(SolverError::Unsatisfiable);
        }
        self.mine_count = Some(mine_count);
        Ok(())
    }

    /// Runs a deterministic, read-only fixed-point basic unit-propagation pass over pending
    /// opened cells (and any opened neighbors touched by newly forced cells), appending newly
    /// violated opened cell coordinates to `invalid` without duplicates.
    fn collect_unit_propagation_invalid(&self, in_invalid: &mut [bool], invalid: &mut Vec<Point>) {
        const STATE_UNKNOWN: u8 = 0;
        const STATE_SAFE: u8 = 1;
        const STATE_MINE: u8 = 2;

        let len = self.cells.len();
        let mut state = vec![STATE_UNKNOWN; len];
        let mut in_queue = vec![false; len];
        let mut queue = std::collections::VecDeque::new();

        // Seed in deterministic row-major CellIdx order so output is independent of queue
        // insertion history.
        let mut initial: Vec<CellIdx> = self
            .basic_queue
            .iter()
            .filter(|&idx| self.cells[idx].value.is_opened())
            .collect();
        initial.sort_by_key(|idx| idx.val());
        for idx in initial {
            let slot = idx.val() as usize;
            if !in_queue[slot] {
                in_queue[slot] = true;
                queue.push_back(idx);
            }
        }

        let offsets = self.neighbor_offsets;
        while let Some(idx) = queue.pop_front() {
            let slot = idx.val() as usize;
            in_queue[slot] = false;
            if in_invalid[slot] {
                continue;
            }

            let cell = self.cells[idx];
            if !cell.value.is_opened() {
                continue;
            }

            let target = cell.value.mine_count();
            let mut forced_mines = cell.neighbors.mines().len();
            let mut unknown_buf = [CellIdx::from(0u32); 8];
            let mut unknown_len = 0usize;
            for n_idx in idx.neighbor_iter(&offsets, cell.neighbors.unknown()) {
                match state[n_idx.val() as usize] {
                    STATE_MINE => forced_mines += 1,
                    STATE_SAFE => {}
                    _ => {
                        unknown_buf[unknown_len] = n_idx;
                        unknown_len += 1;
                    }
                }
            }

            let unknown_count = unknown_len as u8;
            if forced_mines > target || forced_mines + unknown_count < target {
                in_invalid[slot] = true;
                invalid.push(self.coordinates(idx));
                continue;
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

            for &u_idx in &unknown_buf[..unknown_len] {
                let u_slot = u_idx.val() as usize;
                if state[u_slot] == STATE_UNKNOWN {
                    state[u_slot] = forced_state;
                    let opened_mask = self.cells[u_idx].neighbors.opened();
                    for n_idx in u_idx.neighbor_iter(&offsets, opened_mask) {
                        let n_slot = n_idx.val() as usize;
                        if !in_invalid[n_slot] && !in_queue[n_slot] {
                            in_queue[n_slot] = true;
                            queue.push_back(n_idx);
                        }
                    }
                }
            }
        }
    }

    /// Returns the calculated or trivial mine probability for the cell at `point`.
    ///
    /// - Known or inferred mines (`CellValue::Mine` / [`InferredValue::Mine`]) return `Exact(1.0)`.
    /// - Opened cells, inferred safe cells ([`InferredValue::Safe`]), and walls return
    ///   `Exact(0.0)`.
    /// - Un-inferred `Unknown` cells return `NotCalculated` until
    ///   [`MineField::calculate_probabilities`] (or one of its `_with_timeout` / `_with_options`
    ///   variants) is called, and return to `NotCalculated` after any board-modifying update.
    ///
    /// # Panics
    ///
    /// Panics if `point` is outside `self.dimensions()`.
    #[track_caller]
    pub fn cell_probability(&self, point: Point) -> CellProbability {
        assert!(self.dimensions().contains(point));
        let idx = self.cell_idx(point);
        let cell = self.cells[idx];
        if cell.value.is_mine() {
            return CellProbability::Exact(1.0);
        }
        if !cell.value.is_unknown() {
            return CellProbability::Exact(0.0);
        }
        let Some(prob_cache) = &self.probabilities else {
            return CellProbability::NotCalculated;
        };
        if !cell.flags.is_marked_mask(FlagMask::IN_PARTITION.mask()) {
            return prob_cache.exterior_probability;
        }
        let pid = self.partition_id(idx);
        self.partitions
            .get(&pid)
            .and_then(|partition| partition.probability_for(idx))
            .unwrap_or(prob_cache.exterior_probability)
    }

    #[inline]
    fn interior_end(&self) -> CellIdx {
        CellIdx::from((self.cells.len() - (self.width_with_border as usize + 1)) as u32)
    }

    #[inline]
    fn has_exterior_cells(&self) -> bool {
        self.exterior_cursor < self.interior_end()
    }

    fn advance_exterior_cursor(&mut self) {
        let end = self.interior_end();
        while self.exterior_cursor < end {
            let cell = self.cells[self.exterior_cursor];
            if cell.value.is_unknown() && cell.neighbors.opened().is_empty() {
                break;
            }
            self.exterior_cursor = self.exterior_cursor.inc();
        }
    }

    /// Returns the common calculated mine probability for un-inferred `Unknown` exterior cells
    /// (cells not adjacent to any opened cell).
    ///
    /// Returns [`CellProbability::NotCalculated`] if probabilities have not been calculated yet,
    /// were invalidated by a board update, or no exterior unknown cells remain on the board.
    pub fn exterior_probability(&self) -> CellProbability {
        if !self.has_exterior_cells() {
            return CellProbability::NotCalculated;
        }
        self.probabilities
            .as_ref()
            .map(|cache| cache.exterior_probability)
            .unwrap_or(CellProbability::NotCalculated)
    }

    /// Returns an iterator over all currently `Unknown` exterior cells (unknown cells not
    /// adjacent to any opened cell). All yielded cells share [`MineField::exterior_probability`].
    pub fn exterior_cells(&self) -> impl Iterator<Item = Point> + use<'_> {
        InteriorUnknownIter {
            field: self,
            offset: self.exterior_cursor,
            end: self.interior_end(),
            wants_frontier: false,
        }
    }

    /// Returns an iterator over all currently `Unknown` frontier cells (cells adjacent to at least
    /// one opened cell).
    ///
    /// When probabilities have been calculated via [`MineField::calculate_probabilities`] (or one
    /// of its `_with_timeout` / `_with_options` variants), entries are yielded in ascending mine
    /// probability order (safest first, with ties broken deterministically by grid position).
    /// Before calculating probabilities or after a board update, entries are yielded in row-major
    /// order carrying [`CellProbability::NotCalculated`].
    pub fn frontier_cells(&self) -> impl Iterator<Item = FrontierCell> + use<'_> {
        if let Some(prob_cache) = &self.probabilities {
            FrontierIter::Cached(prob_cache.frontier.iter())
        } else {
            FrontierIter::Unresolved(InteriorUnknownIter {
                field: self,
                offset: CellIdx::from(self.width_with_border + 1),
                end: self.interior_end(),
                wants_frontier: true,
            })
        }
    }

    /// Collects all un-inferred frontier unknowns paired with cached partition probabilities (using
    /// `exterior_probability` for skipped/interrupted partitions) sorted safest-first.
    fn build_cached_frontier(&self, exterior_probability: CellProbability) -> Vec<FrontierCell> {
        let mut ranked: Vec<(CellIdx, CellProbability)> = Vec::new();
        for partition in self.partitions.values() {
            if let Some(cached) = partition.cached_probabilities() {
                ranked.extend(
                    cached
                        .iter()
                        .copied()
                        .filter(|&(idx, _)| self.cells[idx].value.is_unknown()),
                );
            } else {
                for idx in partition.unknown_members() {
                    if self.cells[idx].value.is_unknown() {
                        ranked.push((idx, exterior_probability));
                    }
                }
            }
        }
        ranked.sort_unstable_by(|&(idx_a, prob_a), &(idx_b, prob_b)| {
            let key_a = prob_a.value().unwrap_or(f64::INFINITY);
            let key_b = prob_b.value().unwrap_or(f64::INFINITY);
            key_a.total_cmp(&key_b).then_with(|| idx_a.cmp(&idx_b))
        });
        let mut frontier = Vec::with_capacity(ranked.len());
        for (idx, probability) in ranked {
            frontier.push(FrontierCell {
                point: self.coordinates(idx),
                probability,
            });
        }
        frontier
    }

    /// Progressively runs solver passes until at least one safe cell is deduced (accessible via
    /// [`MineField::inferred_safe_cells`]), without calculating marginal probabilities.
    ///
    /// Equivalent to
    /// `self.solve_with_options(SolveOptions::new().with_return_early(true)).has_safe_cell()`.
    /// Always drains [`DifficultyLevel::Basic`] completely across the board first, returning `true`
    /// immediately once any safe cell is already known or deduced. Higher passes stop early once a
    /// safe deduction is found.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{DifficultyLevel, InferredValue, MineField, Point};
    /// // Coupled 3-clue pattern requires multi-clue constraint solving to deduce (1, 0) as safe:
    /// let mut field = MineField::from_spec("1.1\n...\n@1@");
    /// assert!(field.solve_until_safe());
    /// assert_eq!(
    ///     field.cell(Point::new(1, 0)).inferred,
    ///     InferredValue::Safe(DifficultyLevel::Complex)
    /// );
    /// ```
    pub fn solve_until_safe(&mut self) -> bool {
        self.solve_with_options(SolveOptions::new().with_return_early(true))
            .has_safe_cell()
    }

    /// Like [`MineField::solve_until_safe`], bounding total solver execution to `timeout`.
    ///
    /// Returns `true` if at least one safe cell is known or deduced before `timeout` expires.
    pub fn solve_until_safe_with_timeout(&mut self, timeout: Duration) -> bool {
        self.solve_with_options(
            SolveOptions::new()
                .with_return_early(true)
                .with_max_duration(timeout),
        )
        .has_safe_cell()
    }

    /// Exhaustively runs all logical deductions across the board without calculating marginal
    /// probabilities.
    ///
    /// Preserves region tallies so a subsequent [`MineField::calculate_probabilities`] call can
    /// reuse completed search work. Returns `true` if all regions completed within solver size
    /// limits (`128` opened or `128` unknown cells per frontier component).
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{CellProbability, DifficultyLevel, InferredValue, MineField, Point};
    /// let mut field = MineField::from_spec("1.1@.1.\n...@...\n@1@@@@@");
    /// assert!(field.solve());
    /// assert_eq!(
    ///     field.cell(Point::new(1, 0)).inferred,
    ///     InferredValue::Safe(DifficultyLevel::Complex)
    /// );
    /// // Forced safe/mine cells already report 0.0 / 1.0, while unforced cells stay
    /// // NotCalculated until `calculate_probabilities()` is called:
    /// assert_eq!(field.cell_probability(Point::new(1, 0)), CellProbability::Exact(0.0));
    /// assert_eq!(field.cell_probability(Point::new(4, 0)), CellProbability::NotCalculated);
    /// ```
    pub fn solve(&mut self) -> bool {
        self.solve_with_options(SolveOptions::new()).is_complete()
    }

    /// Like [`MineField::solve`], bounding solver execution to `timeout`.
    ///
    /// Returns `true` if all regions completed within both `timeout` and solver size limits.
    pub fn solve_with_timeout(&mut self, timeout: Duration) -> bool {
        self.solve_with_options(SolveOptions::new().with_max_duration(timeout))
            .is_complete()
    }

    /// Runs logical deductions governed by `options` (including [`SolveDepth`],
    /// `return_early`, budgets, and [`LevelGranularity`]), returning a [`SolveOutcome`] with
    /// completion status, interruption flags, and remaining budget for subsequent calls.
    pub fn solve_with_options(&mut self, options: SolveOptions) -> SolveOutcome {
        let normalized_options = options.normalize();
        let mut budget = SolveBudget::from_options(normalized_options);
        let (complete, interrupted, skipped_too_large, has_safe_cell) =
            self.solve_with_budget(normalized_options, false, &mut budget);
        budget.into_outcome(
            normalized_options,
            complete,
            interrupted,
            skipped_too_large,
            has_safe_cell,
        )
    }

    pub(crate) fn solve_until_safe_with_budget(
        &mut self,
        granularity: LevelGranularity,
        budget: &mut SolveBudget,
    ) -> (bool, bool) {
        let options = SolveOptions::new()
            .with_return_early(true)
            .with_level_granularity(granularity);
        let (_, interrupted, _, has_safe_cell) = self.solve_with_budget(options, true, budget);
        (has_safe_cell, interrupted)
    }

    pub(crate) fn solve_basic_with_budget(&mut self, budget: &mut SolveBudget) -> (bool, bool) {
        let options = SolveOptions::new()
            .with_solve_depth(SolveDepth::Basic)
            .with_return_early(true);
        let (_, interrupted, _, has_safe_cell) = self.solve_with_budget(options, true, budget);
        (has_safe_cell, interrupted)
    }

    fn solve_with_budget(
        &mut self,
        options: SolveOptions,
        forced_only: bool,
        budget: &mut SolveBudget,
    ) -> (bool, bool, bool, bool) {
        let depth = options.solve_depth;
        if options.return_early && self.basic_queue.is_empty() && self.has_inferred_safe_cells() {
            let complete = match depth {
                SolveDepth::Basic => true,
                SolveDepth::Pair => self.pair_complete,
                SolveDepth::Complete => self
                    .cached_complete_summary()
                    .is_some_and(|s| s.is_complete()),
            };
            return (complete, false, false, true);
        }

        let prefix = self.solve_logical_prefix(depth, options, budget);
        if prefix.interrupted {
            self.sync_difficulty_metrics();
            return (
                false,
                true,
                false,
                prefix.found_safe || self.has_inferred_safe_cells(),
            );
        }
        if options.return_early && prefix.found_safe {
            let complete = match depth {
                SolveDepth::Basic => true,
                SolveDepth::Pair => !prefix.exited_early && self.pair_complete,
                SolveDepth::Complete => self
                    .cached_complete_summary()
                    .is_some_and(|s| s.is_complete()),
            };
            self.sync_difficulty_metrics();
            return (complete, false, false, true);
        }
        if depth < SolveDepth::Complete {
            self.sync_difficulty_metrics();
            return (
                true,
                false,
                false,
                prefix.found_safe || self.has_inferred_safe_cells(),
            );
        }
        if let Some(summary) = self.cached_complete_summary() {
            self.sync_difficulty_metrics();
            return (
                summary.is_complete(),
                false,
                summary.skipped_too_large > 0,
                self.has_inferred_safe_cells(),
            );
        }

        let outcome = self.run_depth(SolveDepth::Complete, options, false, forced_only, budget);
        self.sync_difficulty_metrics();
        (
            !outcome.exited_early && outcome.summary.is_complete(),
            outcome.summary.interrupted > 0,
            outcome.summary.skipped_too_large > 0,
            outcome.found_safe,
        )
    }

    #[inline]
    fn sync_difficulty_metrics(&mut self) {
        #[cfg(any(debug_assertions, test, feature = "metrics"))]
        {
            let playable_cells = self.dimensions().area().saturating_sub(self.wall_count);
            self.metrics.set_difficulty(
                self.inference_stats.peak_level(),
                self.inference_stats.difficulty_score(playable_cells),
            );
        }
    }

    /// Computes marginal mine probabilities across all unresolved frontier and exterior cells,
    /// ensuring exhaustive logical deductions have run first (reusing any cached region tallies
    /// from prior [`MineField::solve`] / [`MineField::solve_until_safe`] calls).
    ///
    /// Returns `true` when every region completed exhaustively, or `false` if any exceeded the
    /// solver's component size limit (`128` opened or `128` unknown cells per frontier component).
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{CellProbability, MineField, Point};
    /// let mut field = MineField::from_spec(".1.");
    /// assert!(field.calculate_probabilities());
    /// assert_eq!(field.cell_probability(Point::new(0, 0)), CellProbability::Exact(0.5));
    /// assert_eq!(field.cell_probability(Point::new(2, 0)), CellProbability::Exact(0.5));
    /// ```
    pub fn calculate_probabilities(&mut self) -> bool {
        self.calculate_probabilities_with_options(SolveOptions::new())
            .is_complete()
    }

    /// Like [`MineField::calculate_probabilities`], bounding exhaustive region search to
    /// `timeout` and falling back to density estimates if interrupted.
    pub fn calculate_probabilities_with_timeout(&mut self, timeout: Duration) -> bool {
        self.calculate_probabilities_with_options(SolveOptions::new().with_max_duration(timeout))
            .is_complete()
    }

    /// Like [`MineField::calculate_probabilities`], governed by `options` and returning a
    /// [`SolveOutcome`] with completion status and remaining budgets for reuse.
    ///
    /// `options.return_early()` and `options.solve_depth()` are ignored here because probability
    /// calculation requires exhaustive evaluation across the full board. When
    /// [`MineField::mine_count`] is `None` or a region is interrupted,
    /// uncertain probabilities use [`SolveOptions::fallback_density`] (default `0.20`).
    ///
    /// # Entry Preconditions & Exit Postconditions
    /// - Entry: arbitrary valid/invalid [`MineField`] state after user updates.
    /// - Exit (prefix interrupted by budget): returns [`SolveOutcome`] with `was_interrupted() ==
    ///   true`; un-evaluated `Basic` cells stay intact and cell probabilities remain
    ///   [`CellProbability::NotCalculated`].
    /// - Exit (prefix complete): exhaustive partition + global solving runs (reusing any cached
    ///   region tallies) and populates [`MineField::cell_probability`] /
    ///   [`MineField::frontier_cells`] / [`MineField::exterior_probability`] (with `Estimated`
    ///   fallback if interrupted or oversized, or `NotCalculated` only if the board is globally
    ///   unsatisfiable).
    pub fn calculate_probabilities_with_options(&mut self, options: SolveOptions) -> SolveOutcome {
        let normalized_options = options.normalize();
        let mut budget = SolveBudget::from_options(normalized_options);
        let (complete, interrupted, skipped_too_large, has_safe_cell) =
            self.calculate_probabilities_core(normalized_options, &mut budget);
        budget.into_outcome(
            normalized_options,
            complete,
            interrupted,
            skipped_too_large,
            has_safe_cell,
        )
    }

    /// Samples a random valid [`Board`] consistent with all visible clues, walls, and optional
    /// [`MineField::mine_count`] on this [`MineField`].
    ///
    /// When all frontier partitions complete exhaustively, draws an exact uniform sample across
    /// all valid global layouts; if a partition exceeds `128` cells, falls back to randomized
    /// backtracking with unit propagation.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{CellValue, MineField, Point};
    /// let mut field = MineField::from_spec("mines: 1\n1..\n...");
    /// let board = field.sample_board(1u64).unwrap();
    /// assert_eq!(board.mine_count(), 1);
    /// assert_eq!(board.cell_value(Point::new(0, 0)), CellValue::Opened(1));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Unsatisfiable`] if no valid board satisfies the current clues and
    /// mine count.
    pub fn sample_board(&mut self, entropy: impl EntropySource) -> Result<Board, SolverError> {
        self.sample_board_with_options(SolveOptions::new(), entropy)
    }

    /// Like [`MineField::sample_board`], bounding solving and sampling to `timeout`.
    pub fn sample_board_with_timeout(
        &mut self,
        timeout: Duration,
        entropy: impl EntropySource,
    ) -> Result<Board, SolverError> {
        self.sample_board_with_options(SolveOptions::new().with_max_duration(timeout), entropy)
    }

    /// Like [`MineField::sample_board`], governed by `options` (`max_duration`, `max_work`, and
    /// `fallback_density` are honored).
    ///
    /// Allocates up to `70%` of any configured work or duration budget to exhaustive partition
    /// solving, reserving `30%` (plus any unused portion) so sampling or heuristic fallback can
    /// still complete if exact counting interrupts.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Unsatisfiable`] if no valid board exists, or
    /// [`SolverError::BudgetExhausted`] if `options` stops execution before a valid board is
    /// found.
    pub fn sample_board_with_options(
        &mut self,
        options: SolveOptions,
        mut entropy: impl EntropySource,
    ) -> Result<Board, SolverError> {
        let solve_opts = options
            .normalize()
            .with_solve_depth(SolveDepth::Complete)
            .with_return_early(false);
        let mut total_budget = SolveBudget::from_options(solve_opts);

        let mut primary_opts = solve_opts;
        if let Some(work) = solve_opts.max_work() {
            let reserved = work.saturating_mul(30) / 100;
            primary_opts = primary_opts.with_max_work(work - reserved);
        }
        if let Some(dur) = solve_opts.max_duration() {
            let reserved = dur.mul_f64(0.30);
            primary_opts = primary_opts.with_max_duration(dur.saturating_sub(reserved));
        }

        let outcome = self.solve_with_options(primary_opts);
        if let Some(primary_work) = primary_opts.max_work() {
            let consumed = primary_work.saturating_sub(outcome.remaining_work().unwrap_or(0));
            total_budget.consume_work(consumed);
        }

        if self.invalid_cells().next().is_some() {
            return Err(SolverError::Unsatisfiable);
        }
        if let Some(total_mines) = self.mine_count {
            let known = self.known_mine_count as usize;
            let unks = self.unknown_count as usize;
            let total = total_mines as usize;
            if known > total || known + unks < total {
                return Err(SolverError::Unsatisfiable);
            }
        }

        if (!self.basic_queue.is_empty()
            || !self.subset_queue.is_empty()
            || !self.partition_dirty_queue.is_empty())
            && total_budget.check_exhausted()
        {
            return Err(SolverError::BudgetExhausted);
        }

        let had_global = !self.global_inferred.is_empty();
        if had_global {
            self.clear_global_inferred();
        }
        if !self.partition_dirty_queue.is_empty() {
            self.partition();
        }

        let res =
            self.sample_board_core(solve_opts.fallback_density, &mut total_budget, &mut entropy);
        if had_global {
            self.populate_global_outcome(
                solve_opts.fallback_density,
                None,
                DifficultyLevel::Complex,
            );
            self.compact_inferred_lists();
        }
        res
    }

    fn sample_board_core(
        &mut self,
        fallback_density: f64,
        budget: &mut SolveBudget,
        entropy: &mut impl EntropySource,
    ) -> Result<Board, SolverError> {
        if self.invalid_cells().next().is_some() {
            return Err(SolverError::Unsatisfiable);
        }

        let mut is_mine = vec![false; self.cells.len()];
        let mut walls = Vec::with_capacity(self.wall_count as usize);
        let mut exterior_unknowns = Vec::new();
        for pt in self.dimensions().points() {
            let idx = self.cell_idx(pt);
            let cell = self.cells[idx];
            if cell.value.is_wall() {
                walls.push(pt);
            } else if cell.value.is_mine() {
                is_mine[idx.val() as usize] = true;
            } else if cell.value.is_unknown()
                && !cell.flags.is_marked_mask(FlagMask::IN_PARTITION.mask())
            {
                exterior_unknowns.push(idx);
            }
        }

        let estimated_density = if let Some(total_mines) = self.mine_count {
            if self.unknown_count > 0 {
                ((total_mines as f64 - self.known_mine_count as f64) / self.unknown_count as f64)
                    .clamp(0.0, 1.0)
            } else {
                DEFAULT_MINE_DENSITY
            }
        } else {
            normalize_fallback_density(fallback_density)
        };

        let all_complete = self.partitions.values().all(|p| p.stats().is_some());
        let mut partitions = std::mem::take(&mut self.partitions);

        let sample_res: Result<(), SolverError> = (|| {
            match (self.mine_count, all_complete) {
                (Some(total_mines), true) => {
                    let rem = total_mines as i64 - self.known_mine_count as i64;
                    let part_refs: Vec<(PartitionId, &Partition)> = partitions.iter().collect();
                    let (targets, ext_mines) = sample_exact_partition_mine_counts(
                        &part_refs,
                        &self.cells,
                        rem,
                        exterior_unknowns.len(),
                        entropy,
                    )?;
                    for (pid, target_m) in targets {
                        let p = partitions.get_mut(&pid).unwrap();
                        let mines = p.sample_for_mine_count(
                            &self.cells,
                            &self.neighbor_offsets,
                            self.width_with_border,
                            target_m,
                            budget,
                            entropy,
                        )?;
                        for idx in mines {
                            is_mine[idx.val() as usize] = true;
                        }
                    }
                    for &idx in sample_k_in_place(&mut exterior_unknowns, ext_mines, entropy) {
                        is_mine[idx.val() as usize] = true;
                    }
                }
                (Some(total_mines), false) => {
                    let mut rem = (total_mines as usize)
                        .checked_sub(self.known_mine_count as usize)
                        .ok_or(SolverError::Unsatisfiable)?;
                    let ext_len = exterior_unknowns.len();
                    let mut solved_pids = Vec::new();
                    let mut unsolved_pids = Vec::new();
                    let mut total_unsolved_unks = 0usize;
                    for (pid, p) in partitions.iter() {
                        if p.stats().is_some() {
                            solved_pids.push((pid, p.unknown_count(&self.cells)));
                        } else {
                            let u = p.unknown_count(&self.cells);
                            total_unsolved_unks += u;
                            unsolved_pids.push((pid, u));
                        }
                    }
                    let solved_total_unks: usize = solved_pids.iter().map(|&(_, u)| u).sum();
                    let mut rem_solved_unks = solved_total_unks;
                    for (pid, p_unk) in solved_pids {
                        rem_solved_unks -= p_unk;
                        let other_cap = rem_solved_unks + total_unsolved_unks + ext_len;
                        let min_unflagged = rem.saturating_sub(other_cap);
                        let max_unflagged = rem.min(p_unk);
                        let p = partitions.get_mut(&pid).unwrap();
                        let (target_m, unflagged_picked) = {
                            let stats = p.stats().unwrap();
                            let (flagged, _) = stats.flagged_and_unknown_counts(&self.cells);
                            let min_total = min_unflagged + usize::from(flagged);
                            let max_total = max_unflagged + usize::from(flagged);
                            let target = stats
                                .sample_density_mine_count(
                                    &self.cells,
                                    estimated_density,
                                    min_total,
                                    max_total,
                                    entropy,
                                )
                                .ok_or(SolverError::Unsatisfiable)?;
                            (target, usize::from(target) - usize::from(flagged))
                        };
                        let mines = p.sample_for_mine_count(
                            &self.cells,
                            &self.neighbor_offsets,
                            self.width_with_border,
                            target_m,
                            budget,
                            entropy,
                        )?;
                        for idx in mines {
                            is_mine[idx.val() as usize] = true;
                        }
                        rem -= unflagged_picked;
                    }

                    let mut rem_unsolved_unks = total_unsolved_unks;
                    for (pid, p_unk) in unsolved_pids {
                        rem_unsolved_unks -= p_unk;
                        let other_cap = rem_unsolved_unks + ext_len;
                        let min_m = rem.saturating_sub(other_cap);
                        let max_m = rem.min(p_unk);
                        let p = partitions.get_mut(&pid).unwrap();
                        let mines = p.sample_heuristic(
                            &self.cells,
                            &self.neighbor_offsets,
                            self.width_with_border,
                            min_m,
                            max_m,
                            estimated_density,
                            budget,
                            entropy,
                        )?;
                        rem -= mines.len();
                        for idx in mines {
                            is_mine[idx.val() as usize] = true;
                        }
                    }
                    if rem > ext_len {
                        return Err(SolverError::Unsatisfiable);
                    }
                    for &idx in sample_k_in_place(&mut exterior_unknowns, rem, entropy) {
                        is_mine[idx.val() as usize] = true;
                    }
                }
                (None, _) => {
                    for p in partitions.values_mut() {
                        let mines = if let Some(stats) = p.stats() {
                            let target_m = stats
                                .sample_density_mine_count(
                                    &self.cells,
                                    estimated_density,
                                    0,
                                    usize::MAX,
                                    entropy,
                                )
                                .ok_or(SolverError::Unsatisfiable)?;
                            p.sample_for_mine_count(
                                &self.cells,
                                &self.neighbor_offsets,
                                self.width_with_border,
                                target_m,
                                budget,
                                entropy,
                            )?
                        } else {
                            let p_unk = p.unknown_count(&self.cells);
                            p.sample_heuristic(
                                &self.cells,
                                &self.neighbor_offsets,
                                self.width_with_border,
                                0,
                                p_unk,
                                estimated_density,
                                budget,
                                entropy,
                            )?
                        };
                        for idx in mines {
                            is_mine[idx.val() as usize] = true;
                        }
                    }
                    for &idx in &exterior_unknowns {
                        if next_f64_unit(entropy) < estimated_density {
                            is_mine[idx.val() as usize] = true;
                        }
                    }
                }
            }
            Ok(())
        })();

        self.partitions = partitions;
        sample_res?;

        let mine_pts: Vec<Point> = self
            .dimensions()
            .points()
            .filter(|&pt| is_mine[self.cell_idx(pt).val() as usize])
            .collect();
        Board::try_from_points_with_walls(self.dimensions(), mine_pts, walls)
    }

    pub(crate) fn calculate_probabilities_with_budget(
        &mut self,
        granularity: LevelGranularity,
        budget: &mut SolveBudget,
    ) -> (bool, bool) {
        let normalized_options = SolveOptions::new()
            .with_level_granularity(granularity)
            .normalize();
        let (_, interrupted, _, has_safe_cell) =
            self.calculate_probabilities_core(normalized_options, budget);
        (has_safe_cell, interrupted)
    }

    fn calculate_probabilities_core(
        &mut self,
        normalized_options: SolveOptions,
        budget: &mut SolveBudget,
    ) -> (bool, bool, bool, bool) {
        let prefix = self.solve_logical_prefix(SolveDepth::Pair, normalized_options, budget);
        if prefix.interrupted {
            self.sync_difficulty_metrics();
            return (
                false,
                true,
                false,
                prefix.found_safe || self.has_inferred_safe_cells(),
            );
        }

        if let Some(summary) =
            self.cached_probabilities_summary(Some(normalized_options.fallback_density))
        {
            self.metrics.inc(Counter::ProbabilityCacheHits);
            self.sync_difficulty_metrics();
            return (
                summary.is_complete(),
                false,
                summary.skipped_too_large > 0,
                self.has_inferred_safe_cells(),
            );
        }

        let outcome = self.run_depth(
            SolveDepth::Complete,
            normalized_options,
            true,
            false,
            budget,
        );
        self.sync_difficulty_metrics();
        (
            outcome.summary.is_complete(),
            outcome.summary.interrupted > 0,
            outcome.summary.skipped_too_large > 0,
            outcome.found_safe,
        )
    }

    #[cfg(test)]
    fn calculate_probabilities_with_work_summary(&mut self, max_work: u64) -> SolveOutcome {
        self.calculate_probabilities_with_options(SolveOptions::new().with_max_work(max_work))
    }

    fn invalidate_probabilities(&mut self) {
        self.probabilities = None;
    }

    #[inline]
    fn cached_complete_logical_summary(&self) -> Option<PartitionSolveSummary> {
        self.partition_dirty_queue
            .is_empty()
            .then_some(())
            .and(self.complete_logical_summary)
            .filter(|summary| summary.interrupted == 0)
    }

    #[inline]
    fn cached_complete_summary(&self) -> Option<PartitionSolveSummary> {
        self.cached_complete_logical_summary()
            .or_else(|| self.cached_probabilities_summary(None))
    }

    #[inline]
    fn cached_probabilities_summary(
        &self,
        fallback_density: Option<f64>,
    ) -> Option<PartitionSolveSummary> {
        self.partition_dirty_queue
            .is_empty()
            .then_some(())
            .and(self.probabilities.as_ref())
            .filter(|cache| {
                cache.summary.interrupted == 0
                    && fallback_density.is_none_or(|density| {
                        cache
                            .fallback_density
                            .is_none_or(|cached| cached == density)
                    })
            })
            .map(|cache| cache.summary)
    }

    /// Dispatches a single solver depth (`depth`) under `opts` and shared `budget`.
    ///
    /// # Entry Preconditions
    /// - For [`SolveDepth::Basic`]: `basic_queue` holds `Opened` cells needing `Basic` reduction.
    /// - For [`SolveDepth::Pair`] / [`SolveDepth::Complete`]: `basic_queue` MUST be empty (all
    ///   preceding `Basic` deductions settled so every active partition constraint satisfies `0 <
    ///   remaining_mines < unknown_count`).
    ///
    /// # Exit Postconditions
    /// - Returns [`SolvePassOutcome`] reflecting whether a safe cell is available (`found_safe`),
    ///   whether any cell was newly inferred (`made_progress`), whether a higher pass stopped early
    ///   due to `opts.return_early` (`exited_early`; always `false` for [`SolveDepth::Basic`]), and
    ///   partition completion/interruption counts.
    /// - Remaining work and elapsed duration have been deducted from `budget`.
    fn run_depth(
        &mut self,
        depth: SolveDepth,
        opts: SolveOptions,
        calculate_probabilities: bool,
        forced_only: bool,
        budget: &mut SolveBudget,
    ) -> SolvePassOutcome {
        match depth {
            SolveDepth::Basic => {
                let basic = self.solve_basic_pass(budget);
                let mut summary = PartitionSolveSummary::default();
                if basic.interrupted {
                    summary.interrupted = 1;
                }
                SolvePassOutcome {
                    found_safe: basic.found_safe || self.has_inferred_safe_cells(),
                    made_progress: basic.made_progress,
                    exited_early: false,
                    summary,
                }
            }
            SolveDepth::Pair => self.solve_pair_pass(budget),
            SolveDepth::Complete => {
                self.solve_complete_pass(opts, calculate_probabilities, forced_only, budget)
            }
        }
    }

    /// Runs the local solver passes below [`SolveDepth::Complete`] (up to
    /// `max_depth.min(Pair)`).
    ///
    /// # Entry Preconditions
    /// - Any pending edits have already been indexed via [`Self::apply_updates`].
    ///
    /// # Exit Postconditions
    /// - If `interrupted == false`: `basic_queue` is guaranteed empty (even when
    ///   `opts.return_early` skips higher passes), because `Basic` always drains the entire queue
    ///   unless interrupted by `budget`.
    /// - If `max_depth >= SolveDepth::Pair`, `!interrupted`, and `!exited_early`:
    ///   `self.pair_complete` is `true` and all reachable `Basic` / `Pair` deductions have settled
    ///   (safe precondition to enter [`SolveDepth::Complete`]).
    /// - If `interrupted == true`: remaining items stay on `basic_queue` (if halted in `Basic`) and
    ///   callers must NOT advance to [`SolveDepth::Complete`].
    fn solve_logical_prefix(
        &mut self,
        max_depth: SolveDepth,
        opts: SolveOptions,
        budget: &mut SolveBudget,
    ) -> PrefixOutcome {
        let mut found_safe = false;
        let mut made_progress = false;
        loop {
            let basic = self.run_depth(SolveDepth::Basic, opts, false, false, budget);
            found_safe |= basic.found_safe;
            made_progress |= basic.made_progress;
            if basic.summary.interrupted > 0 {
                return PrefixOutcome {
                    found_safe,
                    made_progress,
                    interrupted: true,
                    exited_early: true,
                };
            }
            if max_depth < SolveDepth::Pair {
                return PrefixOutcome {
                    found_safe,
                    made_progress,
                    interrupted: false,
                    exited_early: false,
                };
            }
            if opts.return_early && found_safe {
                return PrefixOutcome {
                    found_safe: true,
                    made_progress,
                    interrupted: false,
                    exited_early: true,
                };
            }
            if self.pair_complete {
                debug_assert!(self.basic_queue.is_empty() && self.subset_queue.is_empty());
                return PrefixOutcome {
                    found_safe,
                    made_progress,
                    interrupted: false,
                    exited_early: false,
                };
            }

            let pair = self.run_depth(SolveDepth::Pair, opts, false, false, budget);
            found_safe |= pair.found_safe;
            made_progress |= pair.made_progress;
            if pair.summary.interrupted > 0 {
                return PrefixOutcome {
                    found_safe,
                    made_progress,
                    interrupted: true,
                    exited_early: true,
                };
            }
            if opts.return_early && found_safe {
                return PrefixOutcome {
                    found_safe: true,
                    made_progress,
                    interrupted: false,
                    exited_early: true,
                };
            }
            if !pair.made_progress {
                break;
            }
        }
        if self.basic_queue.is_empty() && self.subset_queue.is_empty() {
            self.pair_complete = true;
        }
        PrefixOutcome {
            found_safe,
            made_progress,
            interrupted: false,
            exited_early: false,
        }
    }

    /// Runs full-board [`DifficultyLevel::Basic`] reductions over `basic_queue` within `budget`,
    /// ignoring `opts.return_early`.
    ///
    /// # Entry Preconditions
    /// - Neighbor bitmasks, `invalid_cells`, and `cells` match the committed board state (via
    ///   [`Self::apply_updates`] or an upstream solver pass).
    /// - `basic_queue` holds `Opened` cells queued since the last pass (empty is a no-op).
    /// - `budget` tracks remaining deterministic work units and optional wall-clock deadline.
    ///
    /// # Exit Postconditions
    /// - Drains every reachable single-cell cascade (`CLEARED` / `INF_MINE` at
    ///   [`DifficultyLevel::Basic`]) across the board unless interrupted by `budget` (never aborts
    ///   early on safe cells).
    /// - Cleans `cleared_cells`, `flagged_cells`, `invalid_cells`, `inference_stats`, and
    ///   `exterior_cursor`; sets `cells[idx].inferred_level` to `Some(DifficultyLevel::Basic)` on
    ///   newly inferred neighbors.
    /// - Queues eligible valid opened candidates (`>= 2` unknown neighbors) onto `subset_queue`
    ///   without double-queuing onto `partition_dirty_queue`, and queues remaining unsettled/dirty
    ///   opened cells (`< 2` unknowns with unknowns/invalidity) onto `partition_dirty_queue`.
    /// - When `interrupted == false`: `basic_queue` is empty and all non-invalid remaining frontier
    ///   opened cells satisfy `0 < remaining_mines < unknown_count`.
    /// - When `interrupted == true`: halts cleanly between `basic_queue` items with any partial
    ///   inferences committed and untouched cells preserved on `basic_queue` for resumption.
    /// - `budget` reflects consumed work units and timeout state.
    fn solve_basic_pass(&mut self, budget: &mut SolveBudget) -> BasicPassOutcome {
        let t = self.metrics.start_timer();
        let outcome = self.process_basic(budget);
        self.compact_inferred_lists();
        let d_inf = self
            .metrics
            .record_duration(Activity::BasicSolveInferences, t);
        self.metrics.record_elapsed(Activity::BasicSolve, d_inf);
        self.advance_exterior_cursor();
        if outcome.made_progress {
            self.inference_stats.record_wave(DifficultyLevel::Basic);
        }
        outcome
    }

    /// Returns `(seen_once_siblings, seen_twice_siblings)` in the 8×8 `BitBoard` centered on `idx`,
    /// excluding `idx` itself (`BitBoard::CENTER`).
    #[inline]
    fn sibling_boards_around(&self, idx: CellIdx, unknown: DirectionSet) -> (BitBoard, BitBoard) {
        let mut seen_once = BitBoard::EMPTY;
        let mut seen_twice = BitBoard::EMPTY;
        for (n_idx, direction_index) in idx.neighbor_dirs_iter(&self.neighbor_offsets, unknown) {
            let unknown_neighbor = self.cells[n_idx];
            let opened_in_grid = BitBoard::neighbor_from_center(
                unknown_neighbor.neighbors.opened(),
                direction_index,
            );
            seen_twice |= seen_once & opened_in_grid;
            seen_once |= opened_in_grid;
        }
        (seen_once - BitBoard::CENTER, seen_twice - BitBoard::CENTER)
    }

    /// Evaluates two overlapping clues in `BitBoard` coordinates, returning `(flagged_grid,
    /// cleared_grid)` if `cell_remaining - sibling_remaining` hits an extreme set-difference bound.
    #[inline]
    fn pair_deduction(
        cell_unknown: BitBoard,
        cell_remaining: i8,
        sibling_unknown: BitBoard,
        sibling_remaining: i8,
    ) -> Option<(BitBoard, BitBoard)> {
        let intersect = sibling_unknown & cell_unknown;
        let cell_alone = cell_unknown - intersect;
        let sibling_alone = sibling_unknown - intersect;
        if cell_alone.is_empty() && sibling_alone.is_empty() {
            return None;
        }
        let diff = cell_remaining - sibling_remaining;
        if diff == cell_alone.len() as i8 {
            Some((cell_alone, sibling_alone))
        } else if -diff == sibling_alone.len() as i8 {
            Some((sibling_alone, cell_alone))
        } else {
            None
        }
    }

    /// Evaluates opened frontier cells on `subset_queue` against overlapping siblings in an 8×8
    /// local bitboard window, forwarding unsettled opened cells onto `partition_dirty_queue`.
    ///
    /// # Entry Preconditions
    /// - `basic_queue` is empty.
    ///
    /// # Exit Postconditions
    /// - Evaluates opened cells from `subset_queue` (forwarding unsettled cells onto
    ///   `partition_dirty_queue`) until either `subset_queue` drains, `budget` is exhausted, or a
    ///   cell finishes its sibling checks with newly inferred cells (returning `made_progress =
    ///   true` so `solve_logical_prefix` immediately cascades [`DifficultyLevel::Basic`]).
    /// - Newly inferred cells are marked at [`DifficultyLevel::Pair`] and their `Opened` neighbors
    ///   are staged onto `basic_queue`.
    fn solve_pair_pass(&mut self, budget: &mut SolveBudget) -> SolvePassOutcome {
        let width = self.width_with_border;
        let mut found_safe = false;
        let mut made_progress = false;
        while !self.subset_queue.is_empty() {
            if budget.check_exhausted() {
                return SolvePassOutcome {
                    found_safe,
                    made_progress,
                    exited_early: true,
                    summary: PartitionSolveSummary {
                        interrupted: 1,
                        ..PartitionSolveSummary::default()
                    },
                };
            }
            let Some(IndexedCell { idx, cell }) = self.subset_queue.pop(&mut self.cells) else {
                break;
            };
            budget.consume_work(SUBSET_CHECK_WORK);
            if !cell.value.is_opened() {
                continue;
            }
            let unknown = cell.neighbors.unknown();
            if !unknown.is_empty() || cell.flags.is_marked_mask(FlagMask::IN_PARTITION.mask()) {
                self.partition_dirty_queue.push(&mut self.cells, idx);
            }
            if unknown.len() < 2 || cell.value.is_invalid(cell.neighbors) {
                continue;
            }

            let (_, siblings_in_grid) = self.sibling_boards_around(idx, unknown);
            if siblings_in_grid.is_empty() {
                continue;
            }

            let cell_unknown = BitBoard::at_center(unknown);
            let cell_remaining = cell.remaining_mines();
            let mut max_wave_effort = 0u64;

            for sibling_grid_idx in siblings_in_grid.iter() {
                let sibling_idx = sibling_grid_idx.cell_idx_from_center(idx, width);
                debug_assert!((sibling_idx.val() as usize) < self.cells.len());
                let sibling = self.cells[sibling_idx];
                if sibling.value.is_invalid(sibling.neighbors) {
                    continue;
                }
                budget.consume_work(SUBSET_COMPARE_WORK);
                let sibling_unknown =
                    BitBoard::centered_at(sibling.neighbors.unknown(), sibling_grid_idx);
                debug_assert!((sibling_unknown & cell_unknown).len() >= 2);
                let sibling_remaining = sibling.remaining_mines();
                if let Some((flagged_grid, cleared_grid)) = Self::pair_deduction(
                    cell_unknown,
                    cell_remaining,
                    sibling_unknown,
                    sibling_remaining,
                ) {
                    let mut inferred_any = false;
                    let mut cell_alone_changed = false;
                    let mut has_hole_target = false;
                    for flagged_grid_idx in flagged_grid.iter() {
                        let flagged_idx = flagged_grid_idx.cell_idx_from_center(idx, width);
                        has_hole_target |= effort::is_hole_target(self.cells[flagged_idx]);
                        cell_alone_changed |= cell_unknown.is_set(flagged_grid_idx);
                        if self.change_cell_value(
                            flagged_idx,
                            CellValue::INF_MINE,
                            Some(DifficultyLevel::Pair),
                            true,
                        ) {
                            inferred_any = true;
                            budget.consume_work(SUBSET_INFERENCE_WORK);
                        }
                    }
                    for cleared_grid_idx in cleared_grid.iter() {
                        let cleared_idx = cleared_grid_idx.cell_idx_from_center(idx, width);
                        has_hole_target |= effort::is_hole_target(self.cells[cleared_idx]);
                        cell_alone_changed |= cell_unknown.is_set(cleared_grid_idx);
                        if self.change_cell_value(
                            cleared_idx,
                            CellValue::CLEARED,
                            Some(DifficultyLevel::Pair),
                            true,
                        ) {
                            inferred_any = true;
                            found_safe = true;
                            budget.consume_work(SUBSET_INFERENCE_WORK);
                        }
                    }
                    if inferred_any {
                        max_wave_effort = max_wave_effort.max(effort::pair_pattern_effort(
                            cell,
                            sibling,
                            sibling_grid_idx,
                            cell_unknown,
                            sibling_unknown,
                            has_hole_target,
                        ));
                    }
                    made_progress |= inferred_any;
                    if cell_alone_changed && inferred_any {
                        // `idx` was re-queued on `basic_queue` and its local neighbor counts
                        // changed; exit before reusing stale `cell_unknown` / `cell_remaining`.
                        break;
                    }
                }
            }
            if made_progress {
                self.inference_stats.record_wave_effort(
                    DifficultyLevel::Pair,
                    max_wave_effort.max(effort::PAIR_BASE),
                );
                return SolvePassOutcome {
                    found_safe,
                    made_progress: true,
                    exited_early: false,
                    summary: PartitionSolveSummary::default(),
                };
            }
        }
        SolvePassOutcome::default()
    }

    /// Materializes incremental partitions before [`DifficultyLevel::Complex`] search.
    ///
    /// # Entry Preconditions
    /// - `basic_queue` is empty (or cleared once prior global-only inferences are reverted).
    ///
    /// # Exit Postconditions
    /// - Any prior `global_inferred` cells are reverted to `Unknown`, exposing untouched partition
    ///   tallies under their pre-global state.
    /// - `partition_dirty_queue` is empty and `self.partitions` contains one [`Partition`] per
    ///   connected unsolved `(Opened, Unknown)` frontier component.
    fn prepare_partition_solve(&mut self) {
        if !self.global_inferred.is_empty() {
            self.clear_global_inferred();
        }
        if !self.partition_dirty_queue.is_empty() {
            let t = self.metrics.start_timer();
            self.partition();
            self.metrics.record_duration(Activity::Partition, t);
        }
    }

    /// Finalizes bookkeeping after exhaustive partition + global deductions.
    ///
    /// # Entry Preconditions
    /// - Called strictly at the end of [`Self::solve_complete_pass`] (never after an interrupted
    ///   `Basic` pass).
    /// - `basic_queue`, `subset_queue`, and `partition_dirty_queue` remain empty throughout
    ///   [`Self::solve_complete_pass`] because partition/global inferences pass `queue_updates =
    ///   false` to [`Self::change_cell_value`].
    ///
    /// # Exit Postconditions
    /// - `cleared_cells` / `flagged_cells` are compacted and `exterior_cursor` is advanced past
    ///   resolved cells while preserving active partitions and cached probabilities.
    fn finish_partition_solve(&mut self) {
        debug_assert!(
            self.basic_queue.is_empty()
                && self.subset_queue.is_empty()
                && self.partition_dirty_queue.is_empty()
        );
        self.compact_inferred_lists();
        self.advance_exterior_cursor();
    }

    /// Executes partition + global deductions according to `opts` and `budget`.
    ///
    /// # Entry Preconditions
    /// - [`Self::solve_logical_prefix`] finished without interruption (`basic_queue` is empty).
    ///
    /// # Exit Postconditions
    /// - All partition results solved before exit are cached in `self.partitions`.
    /// - When `calculate_probabilities == true`: `self.probabilities` holds calculated
    ///   [`CellProbability`] values (exact or density-estimated fallback), unless the board is
    ///   globally unsatisfiable (in which case `self.probabilities` is `None`).
    /// - When `!exited_early && summary.interrupted == 0 && !use_forced_only`: caches
    ///   `self.complete_logical_summary`.
    /// - `budget` reflects consumed work and elapsed duration.
    fn solve_complete_pass(
        &mut self,
        opts: SolveOptions,
        calculate_probabilities: bool,
        forced_only: bool,
        budget: &mut SolveBudget,
    ) -> SolvePassOutcome {
        self.prepare_partition_solve();

        let exhausted_before_complete = budget.check_exhausted();
        let mut summary = PartitionSolveSummary::default();
        let mut found_cleared = false;
        let mut made_progress = false;
        let mut exited_early = false;

        let can_skip_global = !calculate_probabilities
            && self.mine_count.is_none_or(|total_mines| {
                let part_unknowns: usize = self
                    .partitions
                    .values()
                    .map(|p| p.unknown_count(&self.cells))
                    .sum();
                let ext_unknowns = (self.unknown_count as usize).saturating_sub(part_unknowns);
                let rem = total_mines as i64 - self.known_mine_count as i64;
                rem > part_unknowns as i64 && rem < ext_unknowns as i64
            });
        let use_forced_only = forced_only && opts.return_early && can_skip_global;

        if opts.return_early
            && opts.level_granularity == LevelGranularity::Detailed
            && !calculate_probabilities
        {
            return self.solve_complete_detailed_return_early(
                opts,
                use_forced_only,
                can_skip_global,
                exhausted_before_complete,
                budget,
            );
        }

        if opts.return_early || (budget.is_limited() && self.partitions.len() > 1) {
            let mut ordered = std::mem::take(&mut self.partition_order_buf);
            ordered.clear();
            ordered.extend(
                self.partitions
                    .iter()
                    .filter(|(_, p)| {
                        !opts.return_early
                            || !(if use_forced_only {
                                p.has_cached_logical_solve()
                            } else {
                                p.stats().is_some()
                            })
                    })
                    .map(|(pid, p)| (p.len(), pid)),
            );
            ordered.sort_unstable();

            let mut partitions = std::mem::take(&mut self.partitions);
            for &(_, pid) in &ordered {
                let p = partitions.get_mut(&pid).unwrap();
                let (cleared, inferred) = if use_forced_only {
                    self.solve_partition_forced_entry(
                        p,
                        opts.level_granularity,
                        budget,
                        &mut summary,
                        DifficultyLevel::Complex,
                        opts.return_early,
                    )
                } else {
                    self.solve_partition_entry(
                        p,
                        opts.level_granularity,
                        budget,
                        &mut summary,
                        DifficultyLevel::Complex,
                        opts.return_early,
                    )
                };
                found_cleared |= cleared;
                made_progress |= inferred;
                if opts.return_early && found_cleared {
                    exited_early = true;
                    break;
                }
            }
            self.partitions = partitions;
            ordered.clear();
            self.partition_order_buf = ordered;
        } else {
            let mut partitions = std::mem::take(&mut self.partitions);
            for p in partitions.values_mut() {
                let (cleared, inferred) = self.solve_partition_entry(
                    p,
                    opts.level_granularity,
                    budget,
                    &mut summary,
                    DifficultyLevel::Complex,
                    opts.return_early,
                );
                found_cleared |= cleared;
                made_progress |= inferred;
            }
            self.partitions = partitions;
        }

        if !exited_early && !can_skip_global {
            let needs_global = calculate_probabilities
                || self.mine_count.is_some_and(|total_mines| {
                    let part_unknowns: usize = self
                        .partitions
                        .values()
                        .map(|p| p.unknown_count(&self.cells))
                        .sum();
                    let ext_unknowns = (self.unknown_count as usize).saturating_sub(part_unknowns);
                    let rem = total_mines as i64 - self.known_mine_count as i64;
                    !(rem > part_unknowns as i64 && rem < ext_unknowns as i64)
                });
            if needs_global {
                if exhausted_before_complete {
                    if summary.interrupted == 0 {
                        summary.interrupted += 1;
                    }
                } else {
                    let t_prob = self.metrics.start_timer();
                    let (global_cleared, global_inferred) = self.populate_global_outcome(
                        opts.fallback_density,
                        calculate_probabilities.then_some(summary),
                        DifficultyLevel::Complex,
                    );
                    found_cleared |= global_cleared;
                    made_progress |= global_inferred;
                    let activity = if calculate_probabilities {
                        Activity::ProbabilityCalculation
                    } else {
                        Activity::GlobalDeduction
                    };
                    self.metrics.record_duration(activity, t_prob);
                }
            }
        }

        self.finish_partition_solve();
        if !exited_early && summary.interrupted == 0 && !use_forced_only {
            self.complete_logical_summary = Some(summary);
        } else if made_progress {
            self.complete_logical_summary = None;
        }
        SolvePassOutcome {
            found_safe: found_cleared || self.has_inferred_safe_cells(),
            made_progress,
            exited_early,
            summary,
        }
    }

    /// Global level-ordered `return_early` complete pass for `LevelGranularity::Detailed`.
    ///
    /// Escalates `[EndgameMineCount, TripleLinear, TripleCoupled, MineCount, Contradiction,
    /// Complex]` across all partitions and global constraints, returning immediately as soon as any
    /// safe cell is deduced at the lowest possible [`DifficultyLevel`] bottleneck.
    fn solve_complete_detailed_return_early(
        &mut self,
        opts: SolveOptions,
        use_forced_only: bool,
        can_skip_global: bool,
        exhausted_before_complete: bool,
        budget: &mut SolveBudget,
    ) -> SolvePassOutcome {
        const LEVELS: [DifficultyLevel; 6] = [
            DifficultyLevel::EndgameMineCount,
            DifficultyLevel::TripleLinear,
            DifficultyLevel::TripleCoupled,
            DifficultyLevel::MineCount,
            DifficultyLevel::Contradiction,
            DifficultyLevel::Complex,
        ];

        let mut summary = PartitionSolveSummary::default();
        let mut found_cleared = false;
        let mut made_progress = false;
        let mut exited_early = false;
        let mut ordered = std::mem::take(&mut self.partition_order_buf);
        ordered.clear();
        ordered.extend(self.partitions.iter().map(|(pid, p)| (p.len(), pid)));
        ordered.sort_unstable();

        for &level in &LEVELS {
            if matches!(
                level,
                DifficultyLevel::EndgameMineCount | DifficultyLevel::MineCount
            ) && (can_skip_global || self.mine_count.is_none())
            {
                continue;
            }

            let part_max_level = match level {
                DifficultyLevel::EndgameMineCount => DifficultyLevel::Pair,
                DifficultyLevel::MineCount => DifficultyLevel::TripleCoupled,
                _ => level,
            };

            if !ordered.is_empty() {
                let mut partitions = std::mem::take(&mut self.partitions);
                let prev_skipped = summary.skipped_too_large;
                let prev_interrupted = summary.interrupted;
                let mut idx = 0usize;
                while idx < ordered.len() {
                    let pid = ordered[idx].1;
                    let p = partitions.get_mut(&pid).unwrap();
                    let (cleared, inferred) = if use_forced_only {
                        self.solve_partition_forced_entry(
                            p,
                            LevelGranularity::Detailed,
                            budget,
                            &mut summary,
                            part_max_level,
                            true,
                        )
                    } else {
                        self.solve_partition_entry(
                            p,
                            LevelGranularity::Detailed,
                            budget,
                            &mut summary,
                            part_max_level,
                            true,
                        )
                    };
                    found_cleared |= cleared;
                    made_progress |= inferred;
                    if cleared {
                        exited_early = true;
                        break;
                    }
                    if summary.interrupted > prev_interrupted {
                        break;
                    }
                    // If `p` solved exhaustively (cached stats/forced) with zero pending forced
                    // cells, or was skipped as TooLarge, skip re-visiting it on higher levels.
                    let prune_this = summary.skipped_too_large > prev_skipped
                        || (!inferred
                            && level != DifficultyLevel::EndgameMineCount
                            && !p.has_pending_forced_cells(&self.cells));
                    if prune_this {
                        ordered.remove(idx);
                    } else {
                        idx += 1;
                    }
                }
                self.partitions = partitions;
                if exited_early || summary.interrupted > prev_interrupted {
                    break;
                }
            }

            if !can_skip_global
                && matches!(
                    level,
                    DifficultyLevel::EndgameMineCount
                        | DifficultyLevel::MineCount
                        | DifficultyLevel::Complex
                )
            {
                let needs_global = self.mine_count.is_some_and(|total_mines| {
                    let part_unknowns: usize = self
                        .partitions
                        .values()
                        .map(|p| p.unknown_count(&self.cells))
                        .sum();
                    let ext_unknowns = (self.unknown_count as usize).saturating_sub(part_unknowns);
                    let rem = total_mines as i64 - self.known_mine_count as i64;
                    !(rem > part_unknowns as i64 && rem < ext_unknowns as i64)
                });
                if needs_global {
                    if exhausted_before_complete || budget.check_exhausted() {
                        if summary.interrupted == 0 {
                            summary.interrupted += 1;
                        }
                        break;
                    }
                    let t_prob = self.metrics.start_timer();
                    let (global_cleared, global_inferred) =
                        self.populate_global_outcome(opts.fallback_density, None, level);
                    found_cleared |= global_cleared;
                    made_progress |= global_inferred;
                    self.metrics
                        .record_duration(Activity::GlobalDeduction, t_prob);
                    if global_cleared {
                        exited_early = true;
                        break;
                    }
                }
            }
        }

        ordered.clear();
        self.partition_order_buf = ordered;
        self.finish_partition_solve();
        if !exited_early && summary.interrupted == 0 && !use_forced_only {
            self.complete_logical_summary = Some(summary);
        } else if made_progress {
            self.complete_logical_summary = None;
        }
        SolvePassOutcome {
            found_safe: found_cleared || self.has_inferred_safe_cells(),
            made_progress,
            exited_early,
            summary,
        }
    }

    /// Evaluates `C - S1 - S2` over three aligned `BitBoard` unknown masks, returning
    /// `(flagged_grid, cleared_grid)` if either extreme mine/safe bound is reached.
    #[inline]
    fn triple_linear_deduction(
        u_c: BitBoard,
        c_rem: i8,
        u_1: BitBoard,
        r_1: i8,
        u_2: BitBoard,
        r_2: i8,
    ) -> Option<(BitBoard, BitBoard)> {
        let u_12_union = u_1 | u_2;
        let pos = u_c - u_12_union;
        let neg = (u_12_union - u_c) | (u_c & u_1 & u_2);
        if pos.is_empty() && neg.is_empty() {
            return None;
        }
        let min_mag =
            (u_1 - u_c).len() as i8 + (u_2 - u_c).len() as i8 + (u_c & u_1 & u_2).len() as i8;
        let diff = c_rem - r_1 - r_2;
        if diff == pos.len() as i8 {
            Some((pos, neg))
        } else if -diff == min_mag {
            Some((neg, pos))
        } else {
            None
        }
    }

    /// Checks whether 3-clue system `clues = [(u1, r1), (u2, r2), (u3, r3)]` is unsatisfiable
    /// under the hypothesis `t = hypothesis_is_mine` (`7`-region Venn integer feasibility check).
    fn triple_refutes_hypothesis(
        clues: [(BitBoard, i8); 3],
        t_bit: BitBoard,
        hypothesis_is_mine: bool,
    ) -> bool {
        let [(u1, mut r1), (u2, mut r2), (u3, mut r3)] = clues;
        let u1_has_t = !(u1 & t_bit).is_empty();
        let u2_has_t = !(u2 & t_bit).is_empty();
        let u3_has_t = !(u3 & t_bit).is_empty();
        let u1p = u1 - t_bit;
        let u2p = u2 - t_bit;
        let u3p = u3 - t_bit;
        if hypothesis_is_mine {
            r1 -= u1_has_t as i8;
            r2 -= u2_has_t as i8;
            r3 -= u3_has_t as i8;
        }
        if r1 < 0
            || r1 > u1p.len() as i8
            || r2 < 0
            || r2 > u2p.len() as i8
            || r3 < 0
            || r3 > u3p.len() as i8
        {
            return true;
        }

        let c1 = (u1p - (u2p | u3p)).len() as i8;
        let c2 = (u2p - (u1p | u3p)).len() as i8;
        let c3 = (u3p - (u1p | u2p)).len() as i8;
        let c12 = ((u1p & u2p) - u3p).len() as i8;
        let c13 = ((u1p & u3p) - u2p).len() as i8;
        let c23 = ((u2p & u3p) - u1p).len() as i8;
        let c123 = (u1p & u2p & u3p).len() as i8;

        for x123 in 0..=c123.min(r1).min(r2).min(r3) {
            let max_12 = c12.min(r1 - x123).min(r2 - x123);
            for x12 in 0..=max_12 {
                let max_13 = c13.min(r1 - x123 - x12).min(r3 - x123);
                for x13 in 0..=max_13 {
                    let x1 = r1 - x123 - x12 - x13;
                    if x1 > c1 {
                        continue;
                    }
                    let rem2 = r2 - x123 - x12;
                    let rem3 = r3 - x123 - x13;
                    let lo = 0.max(rem2 - c2).max(rem3 - c3);
                    let hi = c23.min(rem2).min(rem3);
                    if lo <= hi {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn can_infer_basic(&self, idx: CellIdx, target_value: CellValue) -> bool {
        let offsets = self.neighbor_offsets;
        for n_idx in idx.neighbor_iter(&offsets, self.cells[idx].neighbors.opened()) {
            let cell = self.cells[n_idx];
            if !cell.value.is_opened() || cell.value.is_invalid(cell.neighbors) {
                continue;
            }
            let inferred = cell.value.infer_neighbors(cell.neighbors);
            if inferred == Some(target_value) {
                return true;
            }
        }
        false
    }

    fn pair_inference_effort(&self, idx: CellIdx, target_value: CellValue) -> Option<u64> {
        let offsets = self.neighbor_offsets;
        let width = self.width_with_border;
        let want_mine = target_value == CellValue::INF_MINE;
        let target_hole = effort::is_hole_target(self.cells[idx]);
        for (c_idx, dir_idx) in idx.neighbor_dirs_iter(&offsets, self.cells[idx].neighbors.opened())
        {
            let c_cell = self.cells[c_idx];
            if !c_cell.value.is_opened() || c_cell.value.is_invalid(c_cell.neighbors) {
                continue;
            }
            let unknown = c_cell.neighbors.unknown();
            if unknown.len() < 2 {
                continue;
            }
            let (_, siblings) = self.sibling_boards_around(c_idx, unknown);
            if siblings.is_empty() {
                continue;
            }
            let idx_bit = BitBoardIdx::center_neighbor(7 - dir_idx);
            let u_c = BitBoard::at_center(unknown);
            let c_rem = c_cell.remaining_mines();
            for s_grid_idx in siblings.iter() {
                let s_idx = s_grid_idx.cell_idx_from_center(c_idx, width);
                let s_cell = self.cells[s_idx];
                if !s_cell.value.is_opened() || s_cell.value.is_invalid(s_cell.neighbors) {
                    continue;
                }
                let u_s = BitBoard::centered_at(s_cell.neighbors.unknown(), s_grid_idx);
                if let Some((flagged_grid, cleared_grid)) =
                    Self::pair_deduction(u_c, c_rem, u_s, s_cell.remaining_mines())
                {
                    let matches = if want_mine {
                        flagged_grid.is_set(idx_bit)
                    } else {
                        cleared_grid.is_set(idx_bit)
                    };
                    if matches {
                        return Some(effort::pair_pattern_effort(
                            c_cell,
                            s_cell,
                            s_grid_idx,
                            u_c,
                            u_s,
                            target_hole,
                        ));
                    }
                }
            }
        }
        None
    }

    fn triple_forces_around_hub(
        &self,
        c_idx: CellIdx,
        idx_bit: BitBoardIdx,
        target_value: CellValue,
        required_sibling: Option<BitBoardIdx>,
    ) -> Option<u64> {
        let c_cell = self.cells[c_idx];
        if !c_cell.value.is_opened() || c_cell.value.is_invalid(c_cell.neighbors) {
            return None;
        }
        let unknown = c_cell.neighbors.unknown();
        if unknown.len() < 2 {
            return None;
        }
        let (_, siblings) = self.sibling_boards_around(c_idx, unknown);
        if siblings.is_empty() {
            return None;
        }

        let width = self.width_with_border;
        let want_mine = target_value == CellValue::INF_MINE;
        let u_c = BitBoard::at_center(unknown);
        let c_rem = c_cell.remaining_mines();

        let mut list = [(
            BitBoard::EMPTY,
            0i8,
            BitBoardIdx::default(),
            CellIdx::from(0),
        ); 24];
        let mut len = 0usize;
        for s_grid_idx in siblings.iter() {
            let s_idx = s_grid_idx.cell_idx_from_center(c_idx, width);
            let s_cell = self.cells[s_idx];
            if !s_cell.value.is_opened() || s_cell.value.is_invalid(s_cell.neighbors) {
                continue;
            }
            list[len] = (
                BitBoard::centered_at(s_cell.neighbors.unknown(), s_grid_idx),
                s_cell.remaining_mines(),
                s_grid_idx,
                s_idx,
            );
            len += 1;
        }

        if let Some(req_grid_idx) = required_sibling {
            let &(u_1, r_1, s1_grid_idx, s1_idx) = list[..len]
                .iter()
                .find(|&&(_, _, g, _)| g == req_grid_idx)?;
            for &(u_2, r_2, s2_grid_idx, s2_idx) in &list[..len] {
                if s2_grid_idx == req_grid_idx {
                    continue;
                }
                if let Some((flagged_grid, cleared_grid)) =
                    Self::triple_linear_deduction(u_c, c_rem, u_1, r_1, u_2, r_2)
                {
                    let matches = if want_mine {
                        flagged_grid.is_set(idx_bit)
                    } else {
                        cleared_grid.is_set(idx_bit)
                    };
                    if matches {
                        return Some(effort::triple_linear_pattern_effort(
                            c_cell,
                            self.cells[s1_idx],
                            self.cells[s2_idx],
                            s1_grid_idx,
                            s2_grid_idx,
                        ));
                    }
                }
            }
        } else {
            for i in 0..len {
                let (u_1, r_1, s1_grid_idx, s1_idx) = list[i];
                for &(u_2, r_2, s2_grid_idx, s2_idx) in &list[i + 1..len] {
                    if let Some((flagged_grid, cleared_grid)) =
                        Self::triple_linear_deduction(u_c, c_rem, u_1, r_1, u_2, r_2)
                    {
                        let matches = if want_mine {
                            flagged_grid.is_set(idx_bit)
                        } else {
                            cleared_grid.is_set(idx_bit)
                        };
                        if matches {
                            return Some(effort::triple_linear_pattern_effort(
                                c_cell,
                                self.cells[s1_idx],
                                self.cells[s2_idx],
                                s1_grid_idx,
                                s2_grid_idx,
                            ));
                        }
                    }
                }
            }
        }
        None
    }

    fn triple_linear_inference_effort(&self, idx: CellIdx, target_value: CellValue) -> Option<u64> {
        let offsets = self.neighbor_offsets;
        let width = self.width_with_border;
        for (n_idx, dir_idx) in idx.neighbor_dirs_iter(&offsets, self.cells[idx].neighbors.opened())
        {
            let rev_dir = 7 - dir_idx;
            let idx_bit = BitBoardIdx::center_neighbor(rev_dir);
            // Role 1: `idx` directly touches hub `C = n_idx`.
            if let Some(effort) = self.triple_forces_around_hub(n_idx, idx_bit, target_value, None)
            {
                return Some(effort);
            }
            // Role 2: `idx` touches `S1 = n_idx` outside `C`, where `C ∈ seen_twice(S1)`.
            let s1_cell = self.cells[n_idx];
            if !s1_cell.value.is_opened() || s1_cell.value.is_invalid(s1_cell.neighbors) {
                continue;
            }
            let s1_unknown = s1_cell.neighbors.unknown();
            if s1_unknown.len() < 2 {
                continue;
            }
            let (_, seen_twice) = self.sibling_boards_around(n_idx, s1_unknown);
            for c_grid_idx in seen_twice.iter() {
                let c_idx = c_grid_idx.cell_idx_from_center(n_idx, width);
                let s1_grid_idx = BitBoardIdx::inverse_around_center(c_grid_idx);
                let idx_in_c_grid = s1_grid_idx.step_dir(rev_dir);
                if let Some(effort) = self.triple_forces_around_hub(
                    c_idx,
                    idx_in_c_grid,
                    target_value,
                    Some(s1_grid_idx),
                ) {
                    return Some(effort);
                }
            }
        }
        None
    }

    fn can_infer_triple_coupled(&self, idx: CellIdx, target_value: CellValue) -> bool {
        let offsets = self.neighbor_offsets;
        let width = self.width_with_border;
        // Testing `t = !target_value`: if `target_value == CLEARED`, hypothesis is mine (`true`).
        let hypothesis_is_mine = target_value == CellValue::CLEARED;

        for (e1_idx, dir_idx) in
            idx.neighbor_dirs_iter(&offsets, self.cells[idx].neighbors.opened())
        {
            let e1_cell = self.cells[e1_idx];
            if !e1_cell.value.is_opened() || e1_cell.value.is_invalid(e1_cell.neighbors) {
                continue;
            }
            let e1_unknown = e1_cell.neighbors.unknown();
            let u1 = BitBoard::at_center(e1_unknown);
            let r1 = e1_cell.remaining_mines();
            let t_bit = BitBoard::from_bit(BitBoardIdx::center_neighbor(7 - dir_idx));

            let (seen_once, _) = self.sibling_boards_around(e1_idx, e1_unknown);
            let mut siblings = [(BitBoard::EMPTY, 0i8); 24];
            let mut len = 0usize;
            for s_grid_idx in seen_once.iter() {
                let s_idx = s_grid_idx.cell_idx_from_center(e1_idx, width);
                let s_cell = self.cells[s_idx];
                if !s_cell.value.is_opened() || s_cell.value.is_invalid(s_cell.neighbors) {
                    continue;
                }
                siblings[len] = (
                    BitBoard::centered_at(s_cell.neighbors.unknown(), s_grid_idx),
                    s_cell.remaining_mines(),
                );
                len += 1;
            }

            for i in 0..len {
                let (u2, r2) = siblings[i];
                for &(u3, r3) in &siblings[i + 1..len] {
                    if (u2 & u3).is_empty() {
                        continue;
                    }
                    if Self::triple_refutes_hypothesis(
                        [(u1, r1), (u2, r2), (u3, r3)],
                        t_bit,
                        hypothesis_is_mine,
                    ) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn can_infer_contradiction(
        &self,
        idx: CellIdx,
        target_value: CellValue,
        scratch_slot: &mut Option<MineField>,
    ) -> bool {
        let hyp = if target_value == CellValue::CLEARED {
            CellValue::MINE
        } else {
            CellValue::CLEARED
        };
        let scratch = match scratch_slot {
            Some(existing) => {
                existing.clone_from(self);
                existing
            }
            None => scratch_slot.insert(self.clone()),
        };
        scratch.pair_complete = false;
        scratch.change_cell_value(idx, hyp, Some(DifficultyLevel::Basic), true);
        scratch.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        !scratch.invalid_cells.is_empty()
    }

    fn commit_partition_level_wave(
        &mut self,
        pending: &mut Vec<(CellIdx, CellValue)>,
        matched: &mut Vec<(CellIdx, CellValue)>,
        contradiction_scratch: &mut Option<MineField>,
        level: DifficultyLevel,
        found_cleared: &mut bool,
        made_progress: &mut bool,
    ) -> bool {
        matched.clear();
        let mut max_pattern_effort = effort::base_wave_effort(level);
        pending.retain(|&(idx, value)| {
            let effort_opt = match level {
                DifficultyLevel::Basic => self
                    .can_infer_basic(idx, value)
                    .then_some(effort::BASIC_BASE),
                DifficultyLevel::Pair => self.pair_inference_effort(idx, value),
                DifficultyLevel::TripleLinear => self.triple_linear_inference_effort(idx, value),
                DifficultyLevel::TripleCoupled => self
                    .can_infer_triple_coupled(idx, value)
                    .then_some(effort::base_wave_effort(level)),
                DifficultyLevel::Contradiction => self
                    .can_infer_contradiction(idx, value, contradiction_scratch)
                    .then_some(effort::base_wave_effort(level)),
                DifficultyLevel::Complex => Some(effort::base_wave_effort(level)),
                DifficultyLevel::EndgameMineCount | DifficultyLevel::MineCount => {
                    unreachable!("Global deductions are applied via apply_global_deduction")
                }
            };
            if let Some(effort) = effort_opt {
                max_pattern_effort = max_pattern_effort.max(effort);
                matched.push((idx, value));
                false
            } else {
                true
            }
        });
        if matched.is_empty() {
            return false;
        }
        let mut committed_count = 0usize;
        for (idx, value) in matched.drain(..) {
            if self.change_cell_value(idx, value, Some(level), false) {
                committed_count += 1;
                *made_progress = true;
                *found_cleared |= value == CellValue::CLEARED;
            }
        }
        if committed_count > 0 {
            let total_effort = effort::wave_effort(level, max_pattern_effort, committed_count);
            self.inference_stats.record_wave_effort(level, total_effort);
        }
        true
    }

    fn apply_partition_forced_detailed(
        &mut self,
        mut pending: Vec<(CellIdx, CellValue)>,
        max_level: DifficultyLevel,
        return_early: bool,
    ) -> (bool, bool) {
        let mut found_cleared = false;
        let mut made_progress = false;
        let mut matched = Vec::with_capacity(pending.len());
        let mut contradiction_scratch = None;
        'outer: while !pending.is_empty() {
            for &level in &[
                DifficultyLevel::Basic,
                DifficultyLevel::Pair,
                DifficultyLevel::TripleLinear,
                DifficultyLevel::TripleCoupled,
                DifficultyLevel::Contradiction,
                DifficultyLevel::Complex,
            ] {
                if level > max_level {
                    break 'outer;
                }
                if self.commit_partition_level_wave(
                    &mut pending,
                    &mut matched,
                    &mut contradiction_scratch,
                    level,
                    &mut found_cleared,
                    &mut made_progress,
                ) {
                    if return_early && found_cleared {
                        while self.commit_partition_level_wave(
                            &mut pending,
                            &mut matched,
                            &mut contradiction_scratch,
                            DifficultyLevel::Basic,
                            &mut found_cleared,
                            &mut made_progress,
                        ) {}
                        break 'outer;
                    }
                    continue 'outer;
                }
            }
            break;
        }
        (found_cleared, made_progress)
    }

    /// Solves partition `p` within `budget`, deducting work units from `budget`, applying any
    /// forced cells according to `granularity`, and updating `summary` on interruption or size
    /// skip.
    ///
    /// # Entry Preconditions
    /// - Every opened member of `p` is unreduced (`0 < remaining_mines < unknown_count`).
    ///
    /// # Exit Postconditions
    /// - Returns `(found_cleared, made_progress)`.
    /// - `p.stats` holds cached tallies when `Solved` (left `None` if `Interrupted` or `TooLarge`).
    /// - `summary.interrupted` or `summary.skipped_too_large` is incremented when `p` did not
    ///   finish exhaustively.
    fn solve_partition_entry(
        &mut self,
        p: &mut Partition,
        granularity: LevelGranularity,
        budget: &mut SolveBudget,
        summary: &mut PartitionSolveSummary,
        max_level: DifficultyLevel,
        return_early: bool,
    ) -> (bool, bool) {
        let was_cached = p.stats().is_some();
        let part_len = p.len();
        let t = self.metrics.start_timer();
        let (outcome, steps_done) = p.solve_with_budget(
            &self.cells,
            &self.neighbor_offsets,
            self.width_with_border,
            budget,
        );
        if was_cached {
            self.metrics.inc(Counter::PartitionCacheHits);
        } else if matches!(outcome, PartitionSolveOutcome::TooLarge) {
            self.metrics.inc(Counter::PartitionsSkippedTooLarge);
        } else if matches!(outcome, PartitionSolveOutcome::Solved(_)) || steps_done > 0 {
            self.metrics.record_partition_solve(
                part_len,
                t,
                steps_done,
                matches!(outcome, PartitionSolveOutcome::Solved(_)),
            );
        }

        match outcome {
            PartitionSolveOutcome::Solved(solve) => match granularity {
                LevelGranularity::Fast => {
                    let mut found_cleared = false;
                    let mut made_progress = false;
                    solve.visit_forced_cells(|idx, value| {
                        if self.change_cell_value(idx, value, Some(DifficultyLevel::Complex), false)
                        {
                            made_progress = true;
                            found_cleared |= value == CellValue::CLEARED;
                        }
                    });
                    if made_progress {
                        self.inference_stats.record_fast_complex_wave();
                    }
                    (found_cleared, made_progress)
                }
                LevelGranularity::Detailed => {
                    let mut forced = Vec::new();
                    solve.visit_forced_cells(|idx, value| {
                        if self.cells[idx].value == CellValue::UNKNOWN {
                            forced.push((idx, value));
                        }
                    });
                    if forced.is_empty() {
                        (false, false)
                    } else {
                        self.apply_partition_forced_detailed(forced, max_level, return_early)
                    }
                }
            },
            PartitionSolveOutcome::Interrupted => {
                summary.interrupted += 1;
                (false, false)
            }
            PartitionSolveOutcome::TooLarge => {
                summary.skipped_too_large += 1;
                (false, false)
            }
        }
    }

    /// Witness-pruned forced-cell counterpart to [`Self::solve_partition_entry`], used when
    /// `return_early` is enabled and global mine-count coupling cannot force any cells.
    fn solve_partition_forced_entry(
        &mut self,
        p: &mut Partition,
        granularity: LevelGranularity,
        budget: &mut SolveBudget,
        summary: &mut PartitionSolveSummary,
        max_level: DifficultyLevel,
        return_early: bool,
    ) -> (bool, bool) {
        let was_cached = p.has_cached_logical_solve();
        let part_len = p.len();
        let t = self.metrics.start_timer();
        let (outcome, steps_done) = p.solve_forced_with_budget(
            &self.cells,
            &self.neighbor_offsets,
            self.width_with_border,
            budget,
        );
        let solved = matches!(
            outcome,
            PartitionForcedOutcome::SolvedStats(_) | PartitionForcedOutcome::SolvedForced(_)
        );
        if was_cached {
            self.metrics.inc(Counter::PartitionCacheHits);
        } else if matches!(outcome, PartitionForcedOutcome::TooLarge) {
            self.metrics.inc(Counter::PartitionsSkippedTooLarge);
        } else if solved || steps_done > 0 {
            self.metrics
                .record_partition_solve(part_len, t, steps_done, solved);
        }

        match outcome {
            PartitionForcedOutcome::SolvedStats(solve) => match granularity {
                LevelGranularity::Fast => {
                    let mut found_cleared = false;
                    let mut made_progress = false;
                    solve.visit_forced_cells(|idx, value| {
                        if self.change_cell_value(idx, value, Some(DifficultyLevel::Complex), false)
                        {
                            made_progress = true;
                            found_cleared |= value == CellValue::CLEARED;
                        }
                    });
                    if made_progress {
                        self.inference_stats.record_fast_complex_wave();
                    }
                    (found_cleared, made_progress)
                }
                LevelGranularity::Detailed => {
                    let mut forced = Vec::new();
                    solve.visit_forced_cells(|idx, value| {
                        if self.cells[idx].value == CellValue::UNKNOWN {
                            forced.push((idx, value));
                        }
                    });
                    if forced.is_empty() {
                        (false, false)
                    } else {
                        self.apply_partition_forced_detailed(forced, max_level, return_early)
                    }
                }
            },
            PartitionForcedOutcome::SolvedForced(slice) => match granularity {
                LevelGranularity::Fast => {
                    let mut found_cleared = false;
                    let mut made_progress = false;
                    for &(idx, value) in slice {
                        if self.change_cell_value(idx, value, Some(DifficultyLevel::Complex), false)
                        {
                            made_progress = true;
                            found_cleared |= value == CellValue::CLEARED;
                        }
                    }
                    if made_progress {
                        self.inference_stats.record_fast_complex_wave();
                    }
                    (found_cleared, made_progress)
                }
                LevelGranularity::Detailed => {
                    let forced: Vec<_> = slice
                        .iter()
                        .copied()
                        .filter(|&(idx, _)| self.cells[idx].value == CellValue::UNKNOWN)
                        .collect();
                    if forced.is_empty() {
                        (false, false)
                    } else {
                        self.apply_partition_forced_detailed(forced, max_level, return_early)
                    }
                }
            },
            PartitionForcedOutcome::Interrupted => {
                summary.interrupted += 1;
                (false, false)
            }
            PartitionForcedOutcome::TooLarge => {
                summary.skipped_too_large += 1;
                (false, false)
            }
        }
    }

    /// Applies global mine-count deductions and (when `cache_summary` is `Some`) populates exact
    /// or density-estimated marginal probabilities using `fallback_density` if `mine_count` is
    /// unset or partitions are incomplete.
    ///
    /// # Entry Preconditions
    /// - `basic_queue`, `subset_queue`, and `partition_dirty_queue` have already been reconciled
    ///   into `self.partitions` by [`Self::prepare_partition_solve`].
    ///
    /// # Exit Postconditions
    /// - Returns `(found_cleared, made_progress)`.
    /// - When `cache_summary` is `Some`:
    ///   - Sets `self.probabilities` and per-partition probability caches for every partition when
    ///     `mine_count` is satisfiable (exact when all partitions are complete, or `Estimated`
    ///     density-weighted otherwise).
    ///   - Clears partition probability caches and sets `self.probabilities = None` when
    ///     `mine_count` is globally unsatisfiable.
    /// - When `cache_summary` is `None`: leaves `self.probabilities` untouched and applies only
    ///   globally forced safe/mine deductions (if any).
    fn populate_global_outcome(
        &mut self,
        fallback_density: f64,
        cache_summary: Option<PartitionSolveSummary>,
        max_level: DifficultyLevel,
    ) -> (bool, bool) {
        let calculate_probabilities = cache_summary.is_some();
        let mut found_cleared = false;
        let mut made_progress = false;
        let normalized_fallback = normalize_fallback_density(fallback_density);

        let (estimated_density, cached_fallback_density) = if let Some(total_mines) =
            self.mine_count
        {
            let border_pad = self.width_with_border as usize + 1;
            let total_unknowns = self.unknown_count as usize;
            let total_known_mines = self.known_mine_count as usize;

            let all_complete = self.partitions.values().all(|p| p.stats().is_some());
            if all_complete {
                let partition_unknowns: usize = self
                    .partitions
                    .values()
                    .filter_map(|p| p.stats())
                    .map(|stats| stats.flagged_and_unknown_counts(&self.cells).1)
                    .sum();
                let exterior_unknowns = total_unknowns.saturating_sub(partition_unknowns);
                let remaining_mines = total_mines as i64 - total_known_mines as i64;

                let outcome = if self.partitions.is_empty() {
                    if remaining_mines >= 0 && remaining_mines <= exterior_unknowns as i64 {
                        let forced_exterior_value = if exterior_unknowns > 0 {
                            if remaining_mines == 0 {
                                Some(CellValue::CLEARED)
                            } else if remaining_mines as usize == exterior_unknowns {
                                Some(CellValue::INF_MINE)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        Some(ExactGlobalOutcome {
                            exterior_probability: if calculate_probabilities
                                && exterior_unknowns > 0
                            {
                                let p = (remaining_mines as f64 / exterior_unknowns as f64)
                                    .clamp(0.0, 1.0);
                                CellProbability::Exact(p)
                            } else {
                                CellProbability::NotCalculated
                            },
                            forced_partition_cells: Vec::new(),
                            forced_exterior_value,
                            has_variable_partitions: false,
                        })
                    } else {
                        None
                    }
                } else {
                    populate_exact_probabilities(
                        self.partitions.values_mut(),
                        &self.cells,
                        remaining_mines,
                        exterior_unknowns,
                        calculate_probabilities,
                    )
                };

                if let Some(exact) = outcome {
                    let global_level = if exact.has_variable_partitions {
                        DifficultyLevel::MineCount
                    } else {
                        DifficultyLevel::EndgameMineCount
                    };
                    if global_level <= max_level {
                        let mut committed_count = 0usize;
                        for (idx, value) in exact.forced_partition_cells {
                            if self.apply_global_deduction(idx, value, global_level) {
                                committed_count += 1;
                                made_progress = true;
                                found_cleared |= value == CellValue::CLEARED;
                            }
                        }
                        if let Some(ext_val) = exact.forced_exterior_value {
                            for idx in
                                (border_pad as u32..self.interior_end().val()).map(CellIdx::from)
                            {
                                let cell = self.cells[idx];
                                if cell.value.is_unknown()
                                    && !cell.flags.is_marked_mask(FlagMask::IN_PARTITION.mask())
                                    && self.apply_global_deduction(idx, ext_val, global_level)
                                {
                                    committed_count += 1;
                                    made_progress = true;
                                    found_cleared |= ext_val == CellValue::CLEARED;
                                }
                            }
                        }
                        if committed_count > 0 {
                            let effort = effort::wave_effort(
                                global_level,
                                effort::base_wave_effort(global_level),
                                committed_count,
                            );
                            self.inference_stats
                                .record_wave_effort(global_level, effort);
                        }
                    }
                    if let Some(summary) = cache_summary {
                        let frontier = self.build_cached_frontier(exact.exterior_probability);
                        self.probabilities = Some(ProbabilityCache {
                            summary,
                            fallback_density: None,
                            exterior_probability: exact.exterior_probability,
                            frontier,
                        });
                    }
                } else if calculate_probabilities {
                    for partition in self.partitions.values_mut() {
                        partition.clear_probabilities();
                    }
                    self.invalidate_probabilities();
                }
                return (found_cleared, made_progress);
            }

            if !calculate_probabilities {
                return (false, false);
            }
            if total_unknowns > 0 {
                let est = ((total_mines as f64 - total_known_mines as f64) / total_unknowns as f64)
                    .clamp(0.0, 1.0);
                (normalize_fallback_density(est), None)
            } else {
                (normalized_fallback, Some(normalized_fallback))
            }
        } else {
            if !calculate_probabilities {
                return (false, false);
            }
            (normalized_fallback, Some(normalized_fallback))
        };

        let Some(summary) = cache_summary else {
            return (found_cleared, made_progress);
        };
        for partition in self.partitions.values_mut() {
            partition.cache_density_probabilities(&self.cells, estimated_density);
        }
        let exterior_probability = CellProbability::Estimated(estimated_density);
        let frontier = self.build_cached_frontier(exterior_probability);
        self.probabilities = Some(ProbabilityCache {
            summary,
            fallback_density: cached_fallback_density,
            exterior_probability,
            frontier,
        });
        (found_cleared, made_progress)
    }

    #[inline]
    fn update_value_counts(&mut self, prev_value: CellValue, new_value: CellValue) {
        if prev_value.is_opened() {
            self.opened_count -= 1;
        } else if prev_value.is_unknown() {
            self.unknown_count -= 1;
        } else if prev_value.is_mine() {
            self.known_mine_count -= 1;
        } else if prev_value.is_wall() {
            self.wall_count -= 1;
        }

        if new_value.is_opened() {
            self.opened_count += 1;
        } else if new_value.is_unknown() {
            self.unknown_count += 1;
        } else if new_value.is_mine() {
            self.known_mine_count += 1;
        } else if new_value.is_wall() {
            self.wall_count += 1;
        }
    }

    #[inline]
    fn mark_invalid_if_needed(&mut self, idx: CellIdx) {
        let cell = self.cells[idx];
        if cell.value.is_opened()
            && cell.value.is_invalid(cell.neighbors)
            && self.cells[idx].flags.mark_mask(FlagMask::IN_INVALID.mask())
        {
            self.invalid_cells.push(idx);
        }
    }

    /// Updates `self.cells[idx].value` to `new_value`, maintains `inferred_level` and
    /// `inference_stats`, synchronizes neighbor direction bitmasks, queues affected opened cells
    /// onto `desolve_queue` and `basic_queue`, and eagerly dissolves any invalidated pre-`Complete`
    /// partition membership.
    ///
    /// Returns `false` if the cell already held `new_value`.
    ///
    /// # Invariants
    /// - `cells[idx].inferred_level` stores `inference_level` when `new_value.is_inferred()`,
    ///   preserves prior `inference_stats` on confirmation (`CLEARED -> Opened`, `INF_MINE ->
    ///   MINE`) while resetting `inferred_level` to `None`, and unrecords stats when reverting or
    ///   contradicting an existing inference.
    fn change_cell_value(
        &mut self,
        idx: CellIdx,
        new_value: CellValue,
        inference_level: Option<DifficultyLevel>,
        queue_updates: bool,
    ) -> bool {
        #[cfg(feature = "debug")]
        let pre_change = self.clone();

        let prev_value = self.cells[idx].value;
        if prev_value == new_value {
            return false;
        }
        #[cfg(feature = "debug")]
        {
            eprintln!("Applying change: ({idx}): {prev_value} -> {new_value}");
        }

        // Update the new value and all neighbor back references
        self.cells[idx].value = new_value;
        self.update_value_counts(prev_value, new_value);
        if new_value.is_inferred() {
            if prev_value.is_inferred()
                && let Some(prev_level) = self.cells[idx].inferred_level.take()
            {
                self.inference_stats.unrecord(prev_value, prev_level);
            }
            let level = inference_level.expect("inferred CellValue requires a DifficultyLevel");
            self.cells[idx].inferred_level = Some(level);
            self.inference_stats.record(new_value, level);
        } else if prev_value.is_inferred()
            && let Some(prev_level) = self.cells[idx].inferred_level.take()
        {
            let is_confirmation = (prev_value == CellValue::CLEARED && new_value.is_opened())
                || (prev_value == CellValue::INF_MINE && new_value == CellValue::MINE);
            if !is_confirmation {
                self.inference_stats.unrecord(prev_value, prev_level);
            }
        }
        let border_pad = self.width_with_border + 1;
        if prev_value.is_opened() {
            let earliest = CellIdx::from(idx.val().saturating_sub(border_pad).max(border_pad));
            self.exterior_cursor = self.exterior_cursor.min(earliest);
        } else if new_value.is_unknown() {
            self.exterior_cursor = self.exterior_cursor.min(idx);
        }
        let prev_global_inferred = self.cells[idx]
            .flags
            .is_marked_mask(FlagMask::GLOBAL_INFERRED.mask());
        if !new_value.is_inferred() {
            self.cells[idx]
                .flags
                .clear_mask(FlagMask::GLOBAL_INFERRED.mask());
        }
        if prev_value == CellValue::CLEARED {
            self.dirty_cleared = true;
        } else if prev_value == CellValue::INF_MINE {
            self.dirty_flagged = true;
        }
        if new_value == CellValue::CLEARED {
            if self.cells[idx].flags.mark_mask(FlagMask::IN_CLEARED.mask()) {
                self.cleared_cells.push(idx);
            }
        } else if new_value == CellValue::INF_MINE
            && self.cells[idx].flags.mark_mask(FlagMask::IN_FLAGGED.mask())
        {
            self.flagged_cells.push(idx);
        }

        idx.update_neighbors(
            &mut self.cells,
            self.width_with_border,
            prev_value,
            new_value,
        );
        #[cfg(feature = "debug")]
        {
            // This does a full board validation with all neighbor references after each change.
            // This is quite expensive.
            Self::validate_board(self, &pre_change, idx, new_value);
        }

        if queue_updates {
            let was_in_partition = self.cells[idx]
                .flags
                .is_marked_mask(FlagMask::IN_PARTITION.mask());

            // If `idx` was previously opened, any partition/solved state recorded under it may be
            // stale.
            if prev_value.is_opened() {
                self.desolve_queue.push(&mut self.cells, idx);
            }
            if new_value.is_opened() {
                self.basic_queue.push(&mut self.cells, idx);
            }

            let neighbors = self.cells[idx].neighbors;
            let mine_changed = prev_value.is_mine() != new_value.is_mine();
            // Queue neighbor desolves if we changed our neighbors' known mine count, cleared an
            // opened/mine cell, or explicitly overwrote a globally-inferred cell; whenever
            // `desolve_neighbors` holds (or when unknown/mine visibility changed), queue opened
            // neighbors onto `basic_queue` in the same pass.
            let desolve_neighbors = (!prev_value.is_unknown() && mine_changed)
                || (prev_global_inferred && !new_value.is_unknown() && !new_value.is_opened());
            if (prev_value.is_unknown()
                || new_value.is_unknown()
                || mine_changed
                || (prev_global_inferred && !new_value.is_unknown()))
                && !neighbors.opened().is_empty()
            {
                let offsets = self.neighbor_offsets;
                for n_idx in idx.neighbor_iter(&offsets, neighbors.opened()) {
                    if desolve_neighbors {
                        self.desolve_queue.push(&mut self.cells, n_idx);
                    }
                    self.basic_queue.push(&mut self.cells, n_idx);
                }
            }
            if was_in_partition {
                let old_pid = self.partition_id(idx);
                if old_pid != PartitionId::ZERO {
                    self.dissolve_partition(old_pid);
                }
            }
        }
        true
    }

    fn apply_global_deduction(
        &mut self,
        idx: CellIdx,
        value: CellValue,
        level: DifficultyLevel,
    ) -> bool {
        if self.cells[idx].value.is_unknown()
            && self.change_cell_value(idx, value, Some(level), false)
        {
            if self.cells[idx]
                .flags
                .mark_mask(FlagMask::GLOBAL_INFERRED.mask())
            {
                self.global_inferred.push(idx);
            }
            return true;
        }
        false
    }

    fn clear_global_inferred(&mut self) {
        // Reverts global-only deductions directly to `UNKNOWN` via `update_neighbors` (instead of
        // `change_cell_value`) so untouched partitions retain their cached `stats` tallies under
        // the exact pre-global board state; `compact_inferred_lists` prunes `cleared_cells` /
        // `flagged_cells` and clears `IN_CLEARED` / `IN_FLAGGED` at the end of the solve pass.
        let global = std::mem::take(&mut self.global_inferred);
        for idx in global {
            self.cells[idx]
                .flags
                .clear_mask(FlagMask::GLOBAL_INFERRED.mask());
            let prev_value = self.cells[idx].value;
            if prev_value.is_inferred() {
                if let Some(prev_level) = self.cells[idx].inferred_level.take() {
                    self.inference_stats.unrecord(prev_value, prev_level);
                }
                if prev_value == CellValue::CLEARED {
                    self.dirty_cleared = true;
                } else if prev_value == CellValue::INF_MINE {
                    self.dirty_flagged = true;
                }
                self.cells[idx].value = CellValue::UNKNOWN;
                self.update_value_counts(prev_value, CellValue::UNKNOWN);
                self.exterior_cursor = self.exterior_cursor.min(idx);
                idx.update_neighbors(
                    &mut self.cells,
                    self.width_with_border,
                    prev_value,
                    CellValue::UNKNOWN,
                );
            }
        }
    }

    fn compact_inferred_lists(&mut self) {
        if self.dirty_cleared {
            self.dirty_cleared = false;
            self.cleared_cells.retain(|&idx| {
                let keep = self.cells[idx].value == CellValue::CLEARED;
                if !keep {
                    self.cells[idx]
                        .flags
                        .clear_mask(FlagMask::IN_CLEARED.mask());
                }
                keep
            });
        }
        if self.dirty_flagged {
            self.dirty_flagged = false;
            self.flagged_cells.retain(|&idx| {
                let keep = self.cells[idx].value == CellValue::INF_MINE;
                if !keep {
                    self.cells[idx]
                        .flags
                        .clear_mask(FlagMask::IN_FLAGGED.mask());
                }
                keep
            });
        }
        if !self.invalid_cells.is_empty() {
            self.invalid_cells.retain(|&idx| {
                let cell = self.cells[idx];
                let keep = cell.value.is_opened() && cell.value.is_invalid(cell.neighbors);
                if !keep {
                    self.cells[idx]
                        .flags
                        .clear_mask(FlagMask::IN_INVALID.mask());
                }
                keep
            });
        }
    }

    #[cfg(feature = "debug")]
    fn validate_board(&self, pre_change: &MineField, source_idx: CellIdx, new_value: CellValue) {
        fn failure(
            field: &MineField,
            pre_change: &MineField,
            source_idx: CellIdx,
            n_idx: CellIdx,
            infer_idx: CellIdx,
            new_value: CellValue,
        ) {
            eprintln!(
                "\nBoard validation failure (source idx: {source_idx}, neighbor idx: {n_idx}, infer idx: {infer_idx}, new_value: {new_value}.\nPost-change:"
            );
            eprintln!("{}", field.colored());
            eprintln!("{:#?}", field);
            eprintln!("Pre-change:\n");
            eprintln!("{}", pre_change.colored());
            eprintln!("{:#?}", pre_change);
            panic!();
        }
        for (idx, cell) in self.cells.iter().copied().enumerate() {
            use crate::grid::DirectionSet;

            if cell.value.is_wall() {
                continue;
            }
            let n_idx = CellIdx::from(idx as u32);
            let neighbors = self.cells[n_idx].neighbors;
            for infer_idx in n_idx.neighbor_iter(&self.neighbor_offsets, neighbors.opened()) {
                if !self.cells[infer_idx].value.is_opened() {
                    failure(self, pre_change, source_idx, n_idx, infer_idx, new_value);
                }
            }
            for infer_idx in n_idx.neighbor_iter(&self.neighbor_offsets, neighbors.unknown()) {
                if !self.cells[infer_idx].value.is_unknown() {
                    failure(self, pre_change, source_idx, n_idx, infer_idx, new_value);
                }
            }
            for infer_idx in n_idx.neighbor_iter(&self.neighbor_offsets, neighbors.mines()) {
                if !self.cells[infer_idx].value.is_mine() {
                    failure(self, pre_change, source_idx, n_idx, infer_idx, new_value);
                }
            }
            for infer_idx in n_idx.neighbor_iter(&self.neighbor_offsets, neighbors.inferred()) {
                if !self.cells[infer_idx].value.is_inferred() {
                    failure(self, pre_change, source_idx, n_idx, infer_idx, new_value);
                }
            }
            for infer_idx in
                n_idx.neighbor_iter(&self.neighbor_offsets, DirectionSet::ALL - neighbors.all())
            {
                if !self.cells[infer_idx].value.is_wall() {
                    failure(self, pre_change, source_idx, n_idx, infer_idx, new_value);
                }
            }
        }
    }

    #[inline]
    fn partition_id(&self, idx: CellIdx) -> PartitionId {
        self.partition_ids[idx]
    }

    /// Dissolves partition `pid` if still active in `self.partitions`, resetting `partition_ids`
    /// and [`FlagMask::IN_PARTITION`] across all its members and staging any still-unsettled
    /// `Opened` members (not already queued on `basic_queue` or `subset_queue`) onto
    /// `partition_dirty_queue`.
    fn dissolve_partition(&mut self, pid: PartitionId) {
        let Some(partition) = self.partitions.remove(&pid) else {
            return;
        };
        let queued_mask = FlagMask::BASIC_QUEUE.mask() | FlagMask::SUBSET_QUEUE.mask();
        let (opened, unknown) = partition.member_slices();
        for &idx in unknown {
            self.set_partition_id(idx, PartitionId::ZERO);
        }
        for &idx in opened {
            self.set_partition_id(idx, PartitionId::ZERO);
            let cell = self.cells[idx];
            if cell.value.is_opened()
                && !cell.neighbors.unknown().is_empty()
                && !cell.flags.is_marked_mask(queued_mask)
            {
                self.partition_dirty_queue.push(&mut self.cells, idx);
            }
        }
        if self.partitions.is_empty() {
            self.partitions.clear();
            self.next_partition_id = PartitionId::ONE;
        }
    }

    /// Updates `partition_ids[idx]` and keeps [`FlagMask::IN_PARTITION`] in sync.
    #[inline]
    pub(crate) fn set_partition_id(&mut self, idx: CellIdx, pid: PartitionId) {
        self.partition_ids[idx] = pid;
        if pid != PartitionId::ZERO {
            self.cells[idx]
                .flags
                .mark_mask(FlagMask::IN_PARTITION.mask());
        } else {
            self.cells[idx]
                .flags
                .clear_mask(FlagMask::IN_PARTITION.mask());
        }
    }

    /// Remaps active [`PartitionId`] values densely from `PartitionId::ONE`, clearing any stale
    /// non-zero IDs (and [`FlagMask::IN_PARTITION`]) not present in `self.partitions`.
    pub(crate) fn compact_partition(&mut self) {
        let mut id_map = vec![PartitionId::ZERO; self.partitions.slots_len()];
        let mut new_partitions = PartitionMap::with_capacity(self.partitions.len() + 1);
        let mut new_pid = PartitionId::ONE;
        for (old_pid, partition) in self.partitions.drain() {
            id_map[old_pid.val() as usize] = new_pid;
            new_partitions.insert(new_pid, partition);
            new_pid = new_pid.inc();
        }
        self.partitions = new_partitions;
        for (cell, pid) in self.cells.iter_mut().zip(self.partition_ids.iter_mut()) {
            if *pid > PartitionId::ZERO {
                let mapped = id_map
                    .get(pid.val() as usize)
                    .copied()
                    .unwrap_or(PartitionId::ZERO);
                *pid = mapped;
                if mapped == PartitionId::ZERO {
                    cell.flags.clear_mask(FlagMask::IN_PARTITION.mask());
                }
            }
        }
        self.next_partition_id = new_pid;
    }

    /// Indexes pending user updates and resets any stale deductions invalidated by breaking edits,
    /// without running solver deductions.
    ///
    /// # Entry Preconditions
    /// - `self.pending` contains buffered user edits since the previous commit.
    ///
    /// # Exit Postconditions
    /// - `self.pending` and `self.desolve_queue` are empty; cell neighbor masks, counters,
    ///   `inferred_level`, and `inference_stats` match the committed user values (newly introduced
    ///   invalid opened cells are evaluated on demand via `basic_queue` until
    ///   [`Self::process_basic`] caches them in `invalid_cells`).
    /// - If any cell changed, `probabilities`, `complete_logical_summary`, `pair_complete`, and
    ///   `global_inferred` caches are cleared/reset before desolving.
    /// - Modified or exposed opened cells are queued on `self.basic_queue`; surviving opened cells
    ///   from dissolved partitions are queued on `self.partition_dirty_queue` when not already
    ///   queued on `basic_queue` or `subset_queue`.
    /// - No new [`DifficultyLevel`] inferences are run automatically.
    pub(crate) fn apply_updates(&mut self) {
        #[cfg(feature = "debug")]
        let debug = true;

        let slots_len = self.partitions.slots_len();
        if self.next_partition_id > PartitionId::COMPACT_THRESHOLD
            || slots_len > (self.partitions.len() * 2).max(512)
        {
            self.compact_partition();
        }

        // index the new pending changes
        #[cfg(feature = "debug")]
        if debug {
            eprintln!(
                "New Update Pass ({})",
                self.metrics.activity(Activity::BasicSolve).count() + 1
            );
            eprintln!("Pre indexing:");
            eprintln!("{:#?}", self);
            eprintln!("{}", self.colored());
        }
        let t = self.metrics.start_timer();
        if self.index_pending() {
            self.invalidate_probabilities();
            self.pair_complete = false;
            self.complete_logical_summary = None;
            self.clear_global_inferred();
        }
        let d_index = self.metrics.record_duration(Activity::Indexing, t);

        // process the "desolved" queue - i.e. reset all inferences attached to the provided cells
        #[cfg(feature = "debug")]
        if debug {
            eprintln!("Post indexing, Pre desolved:");
            eprintln!("{:#?}", self);
            eprintln!("{}", self.colored());
        }
        let t = self.metrics.start_timer();
        self.process_desolved();
        self.compact_inferred_lists();
        let d_desolve = self.metrics.record_duration(Activity::Desolve, t);

        self.metrics
            .record_elapsed(Activity::BasicSolve, d_index + d_desolve);
        self.advance_exterior_cursor();
        #[cfg(any(debug_assertions, test, feature = "metrics"))]
        if self.metrics.outcome() != GameOutcome::Lost && self.is_won() {
            self.metrics.set_outcome(GameOutcome::Won);
        }
        self.sync_difficulty_metrics();
    }

    fn index_pending(&mut self) -> bool {
        let mut changed = false;
        #[cfg(any(debug_assertions, test, feature = "metrics"))]
        let first_move = self.opened_count == 0;
        #[cfg(any(debug_assertions, test, feature = "metrics"))]
        let mut deferred_opened = Vec::new();
        for i in 0..self.pending.len() {
            let IndexedCellValue { idx, value } = self.pending[i];
            #[cfg(any(debug_assertions, test, feature = "metrics"))]
            {
                let cell = self.cells[idx];
                if !first_move && cell.value.is_unknown() {
                    if value == CellValue::MINE {
                        self.metrics.inc(Counter::Guesses);
                        self.metrics.set_outcome(GameOutcome::Lost);
                    } else if value.is_opened() {
                        if value.mine_count() == 0 {
                            if !self.has_zero_neighbor(idx, cell.neighbors.opened()) {
                                self.metrics.inc(Counter::Guesses);
                            }
                        } else {
                            deferred_opened.push(idx);
                        }
                    }
                }
            }
            changed |= self.change_cell_value(idx, value, None, true);
        }
        #[cfg(any(debug_assertions, test, feature = "metrics"))]
        for idx in deferred_opened {
            let opened = self.cells[idx].neighbors.opened();
            if !self.has_zero_neighbor(idx, opened) {
                self.metrics.inc(Counter::Guesses);
            }
        }
        self.pending.clear();
        changed
    }

    #[cfg(any(debug_assertions, test, feature = "metrics"))]
    #[inline]
    fn has_zero_neighbor(&self, idx: CellIdx, opened_neighbors: DirectionSet) -> bool {
        for n_idx in idx.neighbor_iter(&self.neighbor_offsets, opened_neighbors) {
            let val = self.cells[n_idx].value;
            if val.is_opened() && val.mine_count() == 0 {
                return true;
            }
        }
        false
    }

    /// Iteratively resets inferences rooted at `desolve_queue` cells across connected components,
    /// marking visited cells with [`FlagMask::DESOLVE_VISITED`], dissolving touched partitions, and
    /// queueing affected `Opened` cells onto `basic_queue` and `partition_dirty_queue`.
    fn process_desolved(&mut self) {
        if !self.desolve_queue.is_empty() {
            let mut queue = std::mem::take(&mut self.desolve_buf);
            let mut visited = std::mem::take(&mut self.desolve_visited);
            queue.clear();
            visited.clear();
            let est_cap = 2 * (self.width_with_border + self.height_with_border) as usize;
            if queue.capacity() < est_cap {
                queue.reserve(est_cap);
            }
            while let Some(IndexedCell { idx, cell: _ }) = self.desolve_queue.pop(&mut self.cells) {
                if self.cells[idx]
                    .flags
                    .mark_mask(FlagMask::DESOLVE_VISITED.mask())
                {
                    visited.push(idx);
                    queue.push(idx);
                    while let Some(idx) = queue.pop() {
                        self.desolve_opened(idx, &mut queue, &mut visited);
                    }
                }
            }
            for &idx in &visited {
                self.cells[idx]
                    .flags
                    .clear_mask(FlagMask::DESOLVE_VISITED.mask());
            }
            visited.clear();
            self.desolve_visited = visited;
            self.desolve_buf = queue;
        }
    }

    /// Reverts all inferred neighbors of `idx`, dissolving any partition containing `idx`, queueing
    /// `idx` (if still `Opened`) onto `basic_queue`, and pushing newly exposed opened neighbors
    /// onto `queue` for further desolving.
    fn desolve_opened(
        &mut self,
        idx: CellIdx,
        queue: &mut Vec<CellIdx>,
        visited: &mut Vec<CellIdx>,
    ) {
        let neighbors = self.cells[idx].neighbors;
        let offsets = self.neighbor_offsets;
        #[cfg(feature = "debug")]
        {
            eprintln!("Desolving {idx} (inferred: {})", neighbors.inferred());
        }

        if self.cells[idx]
            .flags
            .is_marked_mask(FlagMask::IN_PARTITION.mask())
        {
            let pid = self.partition_id(idx);
            if pid != PartitionId::ZERO {
                self.dissolve_partition(pid);
            }
        }
        if self.cells[idx].value.is_opened() {
            self.basic_queue.push(&mut self.cells, idx);
        }

        // reset all inferred neighbors
        self.metrics.add(
            Counter::NeighborVisits,
            u64::from(neighbors.inferred().len()),
        );
        for inferred_idx in idx.neighbor_iter(&offsets, neighbors.inferred()) {
            let inferred_cell = self.cells[inferred_idx];
            if self.cells[inferred_idx]
                .flags
                .mark_mask(FlagMask::DESOLVE_VISITED.mask())
            {
                visited.push(inferred_idx);
                let inferred_neighbors = inferred_cell.neighbors;
                #[cfg(feature = "debug")]
                {
                    eprintln!(
                        "Resetting inferred {inferred_idx} (opened: {})",
                        inferred_neighbors.opened()
                    );
                }

                // reset inferred to unknown (dissolves any partition owning `inferred_idx` and
                // queues affected `Opened` neighbors onto `basic_queue`)
                self.change_cell_value(inferred_idx, CellValue::UNKNOWN, None, true);

                // walk all opened neighbors
                self.metrics.add(
                    Counter::NeighborVisits,
                    u64::from(inferred_neighbors.opened().len()),
                );
                for opened_idx in inferred_idx.neighbor_iter(&offsets, inferred_neighbors.opened())
                {
                    if self.cells[opened_idx]
                        .flags
                        .mark_mask(FlagMask::DESOLVE_VISITED.mask())
                    {
                        visited.push(opened_idx);
                        queue.push(opened_idx);
                    }
                }
            }
        }
    }

    /// Drains `basic_queue`, applying single-cell neighbor inferences (`all mines` / `all safe`)
    /// at [`DifficultyLevel::Basic`], recording contradictory opened cells in `invalid_cells`, and
    /// staging `Opened` candidates onto `subset_queue` (or `partition_dirty_queue` when ineligible
    /// for `Pair`).
    ///
    /// # Entry Preconditions
    /// - Neighbor bitmasks match the current committed cell values.
    /// - `basic_queue` holds `Opened` cells queued for single-cell evaluation (any cell overwritten
    ///   before draining is ignored).
    ///
    /// # Exit Postconditions
    /// - Never aborts early on safe cells; cascades all reachable single-cell deductions until
    ///   `basic_queue` empties or `budget.check_exhausted()` returns `true`.
    /// - Queues valid opened cells with `>= 2` unknown neighbors onto `subset_queue` (avoiding
    ///   double-queuing onto `partition_dirty_queue`), and queues remaining dirty opened cells onto
    ///   `partition_dirty_queue`. Appends any newly unsatisfiable opened cells to `invalid_cells`,
    ///   and charges `budget` [`BASIC_CHECK_WORK`] (`1`) per popped check plus
    ///   [`BASIC_INFERENCE_WORK`] (`2`) per newly inferred neighbor.
    /// - Callers ([`Self::solve_basic_pass`]) are responsible for compacting `cleared_cells` /
    ///   `flagged_cells` / `invalid_cells` and advancing `exterior_cursor`.
    /// - If `interrupted == false`: `basic_queue` is empty and all non-invalid opened cells are
    ///   reduced (`0 < remaining_mines < unknown_count`).
    /// - If `interrupted == true`: halts cleanly between `basic_queue` items leaving unprocessed
    ///   items on `basic_queue` for resumption; callers must NOT enter [`SolveDepth::Pair`] or
    ///   [`SolveDepth::Complete`] while `basic_queue` is non-empty.
    fn process_basic(&mut self, budget: &mut SolveBudget) -> BasicPassOutcome {
        let mut made_progress = false;
        let mut found_safe = false;

        let offsets = self.neighbor_offsets;
        while !self.basic_queue.is_empty() {
            if budget.check_exhausted() {
                return BasicPassOutcome {
                    found_safe,
                    made_progress,
                    interrupted: true,
                };
            }
            let Some(idx) = self.basic_queue.pop_keep_mask() else {
                break;
            };
            budget.consume_work(BASIC_CHECK_WORK);

            let cell = self.cells[idx];
            if cell.value.is_opened() {
                let unknown_neighbors = cell.neighbors.unknown();
                if !unknown_neighbors.is_empty()
                    && let Some(value) = cell.value.infer_neighbors(cell.neighbors)
                {
                    self.metrics
                        .add(Counter::NeighborVisits, u64::from(unknown_neighbors.len()));
                    for n_idx in idx.neighbor_iter(&offsets, unknown_neighbors) {
                        if self.change_cell_value(n_idx, value, Some(DifficultyLevel::Basic), true)
                        {
                            made_progress = true;
                            budget.consume_work(BASIC_INFERENCE_WORK);
                            if value == CellValue::CLEARED {
                                found_safe = true;
                            }
                        }
                    }
                }
                let updated = self.cells[idx];
                if updated.neighbors.unknown().len() >= 2
                    && !updated.value.is_invalid(updated.neighbors)
                {
                    self.subset_queue.push(&mut self.cells, idx);
                } else if !updated.neighbors.unknown().is_empty()
                    || updated.flags.is_marked_mask(FlagMask::IN_PARTITION.mask())
                {
                    self.partition_dirty_queue.push(&mut self.cells, idx);
                }
                self.mark_invalid_if_needed(idx);
            }
            self.basic_queue.clear_mask(&mut self.cells, idx);
        }
        BasicPassOutcome {
            found_safe,
            made_progress,
            interrupted: false,
        }
    }

    /// Drains `partition_dirty_queue` (`Opened` cells only) and walks connected `(Opened, Unknown)`
    /// frontier components via [`Self::build_partition`].
    ///
    /// # Exit Postconditions
    /// - `partition_dirty_queue` is empty, every stale entry in `partition_ids` is cleared, and
    ///   `self.partitions` matches every active frontier component.
    pub(crate) fn partition(&mut self) {
        if self.partition_dirty_queue.is_empty() {
            return;
        }

        let mut partition_steps = 0u64;
        let mut opened_buf = std::mem::take(&mut self.partition_opened_buf);
        let mut unknown_buf = std::mem::take(&mut self.partition_unknown_buf);
        let est_cap = (self.width_with_border + self.height_with_border) as usize;
        if opened_buf.capacity() < est_cap {
            opened_buf.reserve(est_cap);
        }
        if unknown_buf.capacity() < est_cap {
            unknown_buf.reserve(est_cap);
        }

        while let Some(IndexedCell { idx, cell }) = self.partition_dirty_queue.pop(&mut self.cells)
        {
            partition_steps += 1;
            if !cell.value.is_opened() || cell.neighbors.unknown().is_empty() {
                continue;
            }
            if self.partition_id(idx) == PartitionId::ZERO {
                partition_steps += self.build_partition(idx, &mut opened_buf, &mut unknown_buf);
            }
        }

        self.metrics.add(Counter::PartitionSteps, partition_steps);
        self.partition_opened_buf = opened_buf;
        self.partition_unknown_buf = unknown_buf;
    }

    /// BFS-walks the connected bipartite `(Opened, Unknown)` component starting from opened cell
    /// `root_idx`:
    /// - `opened_buf` / `unknown_buf`: reusable scratch vectors cleared and filled with members.
    ///
    /// Returns the total component member count.
    fn build_partition(
        &mut self,
        root_idx: CellIdx,
        opened_buf: &mut Vec<CellIdx>,
        unknown_buf: &mut Vec<CellIdx>,
    ) -> u64 {
        opened_buf.clear();
        unknown_buf.clear();

        let next_pid = self.next_partition_id;
        let offsets = self.neighbor_offsets;
        self.set_partition_id(root_idx, next_pid);
        opened_buf.push(root_idx);

        let mut opened_cursor = 0;
        let mut unknown_cursor = 0;

        while opened_cursor < opened_buf.len() || unknown_cursor < unknown_buf.len() {
            while opened_cursor < opened_buf.len() {
                let idx = opened_buf[opened_cursor];
                opened_cursor += 1;
                let unknown = self.cells[idx].neighbors.unknown();
                self.metrics
                    .add(Counter::NeighborVisits, u64::from(unknown.len()));
                for n_idx in idx.neighbor_iter(&offsets, unknown) {
                    let pid = self.partition_id(n_idx);
                    if pid != next_pid {
                        if pid != PartitionId::ZERO {
                            self.dissolve_partition(pid);
                        }
                        self.set_partition_id(n_idx, next_pid);
                        unknown_buf.push(n_idx);
                    }
                }
            }
            while unknown_cursor < unknown_buf.len() {
                let idx = unknown_buf[unknown_cursor];
                unknown_cursor += 1;
                let opened = self.cells[idx].neighbors.opened();
                self.metrics
                    .add(Counter::NeighborVisits, u64::from(opened.len()));
                for n_idx in idx.neighbor_iter(&offsets, opened) {
                    let pid = self.partition_id(n_idx);
                    if pid != next_pid {
                        if pid != PartitionId::ZERO {
                            self.dissolve_partition(pid);
                        }
                        self.set_partition_id(n_idx, next_pid);
                        opened_buf.push(n_idx);
                    }
                }
            }
        }

        let len = (opened_buf.len() + unknown_buf.len()) as u32;
        debug_assert!(len >= 2);
        self.next_partition_id = next_pid.inc();
        self.metrics.inc(Counter::PartitionsCreated);
        self.metrics
            .observe(Extremum::MaxPartitionSize, u64::from(len));
        self.partitions.insert(
            next_pid,
            Partition::new(opened_buf.as_slice(), unknown_buf.as_slice()),
        );
        self.metrics
            .observe(Extremum::MaxPartitions, self.partitions.len() as u64);
        u64::from(len)
    }

    /// Get the cell index for the given x/y coordinates.
    pub(crate) fn cell_idx(&self, Point { x, y }: Point) -> CellIdx {
        CellIdx::from(cell_idx(
            Point { x: x + 1, y: y + 1 },
            self.width_with_border,
        ))
    }

    fn coordinates(&self, idx: CellIdx) -> Point {
        let Point { x, y } = coordinates(idx.val(), self.width_with_border);
        Point { x: x - 1, y: y - 1 }
    }

    /// Strips an optional `mines: <N>` header line from `spec`, returning `(Some(N), rest)` or
    /// `(None, spec)`.
    pub(crate) fn try_split_spec_mine_count(
        spec: &str,
    ) -> Result<(Option<u32>, &str), SolverError> {
        let mut offset = 0;
        for line in spec.split_inclusive('\n') {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                if let Some(rest) = trimmed.strip_prefix("mines:") {
                    let count =
                        rest.trim()
                            .parse::<u32>()
                            .map_err(|e| SolverError::InvalidSpec {
                                message: format!(
                                    "Invalid mines count in spec header {trimmed:?}: {e}"
                                ),
                            })?;
                    return Ok((Some(count), &spec[offset + line.len()..]));
                }
                break;
            }
            offset += line.len();
        }
        Ok((None, spec))
    }

    /// Strips an optional `mines: <N>` header line from `spec`, returning `(Some(N), rest)` or
    /// `(None, spec)`.
    #[track_caller]
    pub(crate) fn split_spec_mine_count(spec: &str) -> (Option<u32>, &str) {
        Self::try_split_spec_mine_count(spec).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Parses `grid_spec` into trimmed non-empty `(Point, char)` pairs.
    pub(crate) fn spec_coords(grid_spec: &str) -> impl Iterator<Item = (Point, char)> + '_ {
        grid_spec
            .split('\n')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .enumerate()
            .flat_map(|(y, l)| {
                l.chars().enumerate().map(move |(x, ch)| {
                    (
                        Point {
                            x: x as u32,
                            y: y as u32,
                        },
                        ch,
                    )
                })
            })
    }

    /// Maps a single [`MineField`]/[`Board`](crate::Board) spec character to its [`UserCellValue`]
    /// (or `None` for skipped `'.'`/`' '`).
    pub(crate) fn try_spec_char_to_value(c: char) -> Result<Option<UserCellValue>, SolverError> {
        match c {
            '*' => Ok(Some(UserCellValue::Mine)),
            n @ '0'..='8' => Ok(Some(UserCellValue::Opened(n as u8 - b'0'))),
            '_' | 'x' | '#' => Ok(Some(UserCellValue::Unknown)),
            '@' => Ok(Some(UserCellValue::Wall)),
            ' ' | '.' => Ok(None),
            _ => Err(SolverError::InvalidSpec {
                message: format!("Invalid field character: {c:?}"),
            }),
        }
    }

    /// Maps a single [`MineField`]/[`Board`](crate::Board) spec character to its [`UserCellValue`]
    /// (or `None` for skipped `'.'`/`' '`).
    #[track_caller]
    pub(crate) fn spec_char_to_value(c: char) -> Option<UserCellValue> {
        Self::try_spec_char_to_value(c).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Parses `field_spec` into an iterator of [`Cell`] updates, omitting skipped (`'.'` and `' '`)
    /// positions.
    fn cells_from_spec(field_spec: &str) -> impl Iterator<Item = UserCell> + '_ {
        Self::spec_coords(field_spec).filter_map(|(point, ch)| {
            Self::spec_char_to_value(ch).map(|value| UserCell { point, value })
        })
    }

    /// Parses `field_spec` and returns the inferred `(width, height)` board dimensions along with
    /// all non-skipped [`Cell`] updates.
    pub(crate) fn try_cells_and_size_from_spec(
        field_spec: &str,
    ) -> Result<(Dimensions, Vec<UserCell>), SolverError> {
        let mut width = 0;
        let mut height = 0;
        let mut cells = Vec::new();
        for (point, ch) in Self::spec_coords(field_spec) {
            width = max(width, point.x + 1);
            height = max(height, point.y + 1);
            if let Some(value) = Self::try_spec_char_to_value(ch)? {
                cells.push(UserCell { point, value });
            }
        }
        Ok((Dimensions { width, height }, cells))
    }
}

impl Display for MineField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(mine_count) = self.mine_count {
            writeln!(f, "mines: {mine_count}")?;
        }
        let mut last_y = 0;
        for pt in self.dimensions().points() {
            if last_y != pt.y {
                writeln!(f)?;
                last_y = pt.y;
            }
            let BoardCell {
                value, inferred, ..
            } = self.cell(pt);
            let char = match (value, inferred) {
                (UserCellValue::Mine, _) => '*',
                (UserCellValue::Wall, _) => '@',
                (UserCellValue::Opened(n), _) => char::from(b'0' + n),
                (UserCellValue::Unknown, InferredValue::None) => '.',
                (UserCellValue::Unknown, InferredValue::Safe(_)) => '#',
                (UserCellValue::Unknown, InferredValue::Mine(_)) => 'x',
            };
            write!(f, "{char}")?;
        }
        writeln!(f)?;
        Ok(())
    }
}

impl Debug for MineField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn write_comma_separated<I, T, F>(
            f: &mut fmt::Formatter<'_>,
            iter: I,
            mut format_item: F,
        ) -> fmt::Result
        where
            I: IntoIterator<Item = T>,
            F: FnMut(&mut fmt::Formatter<'_>, T) -> fmt::Result,
        {
            let mut first = true;
            for item in iter {
                if !first {
                    write!(f, ",")?;
                }
                first = false;
                format_item(f, item)?;
            }
            Ok(())
        }

        let spacer = if f.alternate() { "\n  " } else { " " };
        write!(
            f,
            "MineField ({}x{}",
            self.dimensions().width(),
            self.dimensions().height()
        )?;
        if let Some(mine_count) = self.mine_count {
            write!(f, ", {mine_count}*")?;
        }
        write!(f, ") {{")?;
        write!(f, "{spacer}cells: [")?;
        for (idx, &cell) in self.cells.iter().enumerate() {
            let pt = coordinates(idx as u32, self.width_with_border);
            if pt.x == 0 || pt.y == 0 || pt.y == self.height_with_border - 1 {
                continue;
            }
            let idx = CellIdx::from(idx as u32);
            write!(f, "{spacer}  {idx:3}: {cell}")?;
        }
        write!(f, "{spacer}],")?;
        write!(f, "{spacer}pending: [")?;
        write_comma_separated(f, &self.pending, |f, c| {
            write!(f, "({}: {})", c.idx, c.value)
        })?;
        write!(f, "],")?;
        write!(f, "{spacer}desolve: [")?;
        write_comma_separated(f, self.desolve_queue.iter(), |f, i| write!(f, "{i}"))?;
        write!(f, "],")?;
        write!(f, "{spacer}basic: [")?;
        write_comma_separated(f, self.basic_queue.iter(), |f, i| write!(f, "{i}"))?;
        write!(f, "],")?;
        write!(f, "{spacer}subset: [")?;
        write_comma_separated(f, self.subset_queue.iter(), |f, i| write!(f, "{i}"))?;
        write!(f, "],")?;
        write!(f, "{spacer}partition dirty: [")?;
        write_comma_separated(f, self.partition_dirty_queue.iter(), |f, i| {
            write!(f, "{i}")
        })?;
        write!(f, "],")?;
        write!(f, "{spacer}cleared: [")?;
        write_comma_separated(f, &self.cleared_cells, |f, i| write!(f, "{i}"))?;
        write!(f, "],")?;
        write!(f, "{spacer}flagged: [")?;
        write_comma_separated(f, &self.flagged_cells, |f, i| write!(f, "{i}"))?;
        write!(f, "],")?;
        write!(f, "{spacer}invalid cells: [")?;
        write_comma_separated(f, &self.invalid_cells, |f, i| write!(f, "{i}"))?;
        write!(f, "],")?;
        write!(f, "{spacer}next partition id: {},", self.next_partition_id)?;
        write!(f, "{spacer}partitions: [")?;
        for (pid, partition) in self.partitions.iter() {
            write!(f, "{spacer}  {:3}: {partition},", pid.val())?;
        }
        write!(f, "{spacer}],")?;
        if f.alternate() {
            writeln!(f)?;
        }
        write!(f, "}}")
    }
}

impl MineField {
    /// Rebuilds a fresh [`MineField`] from the non-inferred known cells of this field and solves it
    /// from scratch.
    #[cfg(test)]
    pub(crate) fn rebuild_from_scratch(&self) -> Self {
        let mut field = Self::new_helper(self.dimensions(), self.mine_count).unwrap();
        for pt in self.dimensions().points() {
            let idx = self.cell_idx(pt);
            let val = self.cells[idx].value;
            if !val.is_inferred() && val != CellValue::UNKNOWN {
                field.pending.push(IndexedCellValue { idx, value: val });
            }
        }
        field.apply_updates();
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
        field
    }
}

const BASIC_CHECK_WORK: u64 = 1;
const BASIC_INFERENCE_WORK: u64 = 2;
const SUBSET_CHECK_WORK: u64 = 1;
const SUBSET_COMPARE_WORK: u64 = 1;
const SUBSET_INFERENCE_WORK: u64 = 2;

impl std::str::FromStr for MineField {
    type Err = SolverError;

    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_from_spec(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BoardConfig, Game, StartConstraint,
        cell::InferredValue,
        grid::{DirectionSet, E, W},
    };

    /// Asserts structural invariants across the 4 neighbor bitmasks in [`NeighborSets`]:
    /// - `unknown`, `opened`, `mines`, and `inferred` are subsets of `all()`.
    /// - `unknown`, `opened`, and `mines` are pairwise disjoint.
    /// - `inferred` cannot overlap with `unknown` or `opened` (only `Cleared` and `InfMine` are
    ///   inferred).
    fn assert_neighbor_invariants(neighbors: NeighborSets) {
        let all_neighbors = neighbors.all();
        // all direction sets are subsets of all_neighbors
        assert_eq!(neighbors.unknown() | all_neighbors, all_neighbors);
        assert_eq!(neighbors.mines() | all_neighbors, all_neighbors);
        assert_eq!(neighbors.opened() | all_neighbors, all_neighbors);
        assert_eq!(neighbors.inferred() | all_neighbors, all_neighbors);

        // unknown, opened, and mines are pairwise disjoint
        assert_eq!(neighbors.mines() & neighbors.unknown(), DirectionSet::EMPTY);
        assert_eq!(neighbors.opened() & neighbors.mines(), DirectionSet::EMPTY);
        assert_eq!(
            neighbors.opened() & neighbors.unknown(),
            DirectionSet::EMPTY
        );

        // no such thing as an "inferred unknown" or an "inferred opened"
        assert_eq!(
            neighbors.inferred() & neighbors.unknown(),
            DirectionSet::EMPTY
        );
        assert_eq!(
            neighbors.opened() & neighbors.inferred(),
            DirectionSet::EMPTY
        );
    }

    fn assert_partition_invariants(field: &MineField) {
        let mut partition_sizes: HashMap<PartitionId, u16> = HashMap::new();
        for (cell, &pid) in field.cells.iter().zip(field.partition_ids.iter()) {
            assert_eq!(
                cell.flags.is_marked(FlagMask::IN_PARTITION),
                pid != PartitionId::ZERO
            );
            if pid != PartitionId::ZERO {
                assert!(pid < field.next_partition_id);
                *partition_sizes.entry(pid).or_insert(0) += 1;
            }
        }
        for (pid, partition) in &field.partitions {
            assert_ne!(pid, PartitionId::ZERO);
            assert_eq!(partition_sizes.get(&pid), Some(&partition.len()));
        }
    }

    fn assert_all_invariants(field: &MineField) {
        let mut opened = 0u32;
        let mut unknown = 0u32;
        let mut known_mine = 0u32;
        let mut wall = 0u32;
        for pt in field.dimensions().points() {
            let v = field.cells[field.cell_idx(pt)].value;
            if v.is_opened() {
                opened += 1;
            } else if v.is_unknown() {
                unknown += 1;
            } else if v.is_mine() {
                known_mine += 1;
            } else if v.is_wall() {
                wall += 1;
            }
        }
        assert_eq!(field.opened_count, opened);
        assert_eq!(field.unknown_count, unknown);
        assert_eq!(field.known_mine_count, known_mine);
        assert_eq!(field.wall_count, wall);
        assert!(!field.dirty_cleared && !field.dirty_flagged);
        let border_pad = field.width_with_border + 1;
        let end = field.interior_end();
        let expected_exterior = (border_pad..end.val())
            .map(CellIdx::from)
            .find(|&idx| {
                let c = field.cells[idx];
                c.value.is_unknown() && c.neighbors.opened().is_empty()
            })
            .unwrap_or(end);
        assert_eq!(field.exterior_cursor, expected_exterior);
        for cell in field.cells.iter() {
            assert_neighbor_invariants(cell.neighbors);
        }
        assert_partition_invariants(field);
    }

    fn partition_cell_count(field: &MineField, pid: PartitionId) -> usize {
        field.partition_ids.iter().filter(|&&p| p == pid).count()
    }

    #[test]
    fn test_wall_cells_creation_and_solving() {
        let mut field = MineField::from_spec(
            "1@.
             .*.",
        );
        assert_eq!(field.cell(Point { x: 1, y: 0 }).value, UserCellValue::Wall);
        assert_eq!(
            field.cell(Point { x: 0, y: 1 }).inferred,
            InferredValue::None
        );
        field.solve();
        assert_eq!(
            field.cell(Point { x: 0, y: 1 }).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
        assert_eq!(field.wall_count(), 1);

        let field = MineField::from_spec("1@_");
        assert_eq!(field.invalid_cells().next(), Some(Point { x: 0, y: 0 }));
    }

    #[test]
    fn test_create_minefield_basic_example() {
        let mut field = MineField::from_spec(
            ".1* 
             .  1",
        );
        assert_eq!(field.dimensions(), Dimensions::new(4, 2));
        assert_eq!(field.mine_count(), None);

        assert_eq!(
            field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(field.cell(Point { x: 2, y: 0 }).value, UserCellValue::Mine);
        assert_eq!(
            field.cell(Point { x: 3, y: 0 }).value,
            UserCellValue::Unknown
        );
        for x in 0..3u32 {
            assert_eq!(field.cell(Point { x, y: 1 }).value, UserCellValue::Unknown);
        }
        assert_eq!(
            field.cell(Point { x: 3, y: 1 }).value,
            UserCellValue::Opened(1)
        );

        field.solve();
        for pt in [
            Point { x: 0, y: 0 },
            Point { x: 3, y: 0 },
            Point { x: 0, y: 1 },
            Point { x: 1, y: 1 },
            Point { x: 2, y: 1 },
        ] {
            assert_eq!(
                field.cell(pt).inferred,
                InferredValue::Safe(DifficultyLevel::Basic)
            );
        }
    }

    #[test]
    fn test_create_minefield_all_supported_characters() {
        // Test '0'..='8', '*', 'x', '#', ' ', '.', '_', and '@'
        //  ..***
        //  ..78*
        //  *.***
        //  @....
        let field = MineField::from_spec(
            "01234
             5678*
             *x#._
             @....",
        );
        assert_eq!(field.dimensions(), Dimensions::new(5, 4));
        assert_eq!(field.mine_count(), None);

        for x in 0..5u32 {
            assert_eq!(
                field.cell(Point { x, y: 0 }).value,
                UserCellValue::Opened(x as u8)
            );
        }
        for x in 0..4u32 {
            assert_eq!(
                field.cell(Point { x, y: 1 }).value,
                UserCellValue::Opened((x + 5) as u8)
            );
        }
        assert_eq!(field.cell(Point { x: 4, y: 1 }).value, UserCellValue::Mine);

        assert_eq!(field.cell(Point { x: 0, y: 2 }).value, UserCellValue::Mine);
        assert_eq!(
            field.cell(Point { x: 1, y: 2 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 2, y: 2 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 3, y: 2 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 4, y: 2 }).value,
            UserCellValue::Unknown
        );

        assert_eq!(field.cell(Point { x: 0, y: 3 }).value, UserCellValue::Wall);
        for x in 1..5u32 {
            assert_eq!(field.cell(Point { x, y: 3 }).value, UserCellValue::Unknown);
        }
    }

    #[test]
    fn test_update_minefield_preserves_skipped_and_reverts() {
        // Leading unspecified cell uses '.' because leading spaces are trimmed; ' ' and '.' skip.
        let mut field = MineField::from_spec(
            "1.2.
             . 1_x#*@",
        );
        assert_eq!(
            field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).value,
            UserCellValue::Opened(2)
        );
        assert_eq!(field.cell(Point { x: 6, y: 1 }).value, UserCellValue::Mine);
        assert_eq!(field.cell(Point { x: 7, y: 1 }).value, UserCellValue::Wall);

        // Update with '.' preserving (0,0) and (2,0), '*' at (1,0), '_' at (3,1), '1' at (0,1).
        field.update_with_spec(
            ".*..
             1.._",
        );
        assert_eq!(
            field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(field.cell(Point { x: 1, y: 0 }).value, UserCellValue::Mine);
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).value,
            UserCellValue::Opened(2)
        );
        assert_eq!(
            field.cell(Point { x: 0, y: 1 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            field.cell(Point { x: 3, y: 1 }).value,
            UserCellValue::Unknown
        );

        // Revert (1,0) and (2,0) back to Unknown with '_', preserving (0,0).
        field.update_with_spec(".__");
        assert_eq!(
            field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).value,
            UserCellValue::Unknown
        );
    }

    #[test]
    fn test_create_minefield_ragged_lines_and_1d_strips() {
        // Ragged lines: row 0 has length 2, row 1 has length 5 -> produces a 5x2 field
        // where missing trailing cells on row 0 default to Unknown.
        let ragged = MineField::from_spec(
            "1*
             ....2",
        );
        assert_eq!(ragged.dimensions(), Dimensions::new(5, 2));
        assert_eq!(
            ragged.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(ragged.cell(Point { x: 1, y: 0 }).value, UserCellValue::Mine);
        assert_eq!(
            ragged.cell(Point { x: 4, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            ragged.cell(Point { x: 4, y: 1 }).value,
            UserCellValue::Opened(2)
        );

        // 1x4 vertical strip
        let vertical = MineField::from_spec(
            "1
             .
             *
             1",
        );
        assert_eq!(vertical.dimensions(), Dimensions::new(1, 4));
        assert_eq!(
            vertical.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            vertical.cell(Point { x: 0, y: 1 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            vertical.cell(Point { x: 0, y: 2 }).value,
            UserCellValue::Mine
        );
        assert_eq!(
            vertical.cell(Point { x: 0, y: 3 }).value,
            UserCellValue::Opened(1)
        );
    }

    #[test]
    #[should_panic(expected = "Invalid field character")]
    fn test_create_minefield_invalid_char_9_panics() {
        MineField::from_spec("19*");
    }

    #[test]
    #[should_panic(expected = "Invalid field character")]
    fn test_create_minefield_invalid_char_letter_panics() {
        MineField::from_spec("1Z*");
    }

    #[test]
    #[should_panic]
    fn test_create_minefield_empty_spec_panics() {
        MineField::from_spec("");
    }

    #[test]
    fn test_new_minefield_validation() {
        let field = MineField::new(Dimensions::new(10, 10));
        assert_eq!(field.dimensions(), Dimensions::new(10, 10));
        assert_eq!(field.unknown_count(), 100);
        assert_eq!(
            field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Unknown
        );

        // AreaTooLarge (both saturating overflow and exact MAX_SIZE boundary)
        let err = MineField::try_new(Dimensions::new(u32::MAX, u32::MAX)).unwrap_err();
        assert!(matches!(err, SolverError::AreaTooLarge { .. }));
        assert!(err.to_string().contains("must be below"));
        let dimensions = Dimensions::new(MAX_SIZE, 1);
        assert_eq!(
            MineField::try_new(dimensions).unwrap_err(),
            SolverError::AreaTooLarge { dimensions }
        );

        // MineCountTooLarge
        let board_config = BoardConfig::new(4, 4, 17);
        let err = MineField::try_with_mine_count(board_config).unwrap_err();
        assert_eq!(err, SolverError::MineCountTooLarge { board_config });
        assert!(err.to_string().contains("must be less than or equal to"));

        // 0x0 field rejected as AreaTooSmall
        assert!(matches!(
            MineField::try_new(Dimensions::new(0, 0)),
            Err(SolverError::AreaTooSmall)
        ));
    }

    #[test]
    fn test_set_cell_out_of_bounds() {
        let mut field = MineField::new(Dimensions::new(3, 3));
        let err = field
            .set_cell(UserCell {
                point: Point { x: 3, y: 0 },
                value: UserCellValue::Opened(1),
            })
            .unwrap_err();
        assert_eq!(
            err,
            SolverError::CoordinatesOutOfBounds {
                point: Point { x: 3, y: 0 },
                dimensions: Dimensions::new(3, 3)
            }
        );
        assert!(err.to_string().contains("outside the mine field"));

        let err_y = field
            .set_cell(UserCell {
                point: Point { x: 0, y: 3 },
                value: UserCellValue::Opened(1),
            })
            .unwrap_err();
        assert!(matches!(err_y, SolverError::CoordinatesOutOfBounds { .. }));
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_update_x_out_of_bounds_panics() {
        let mut field = MineField::new(Dimensions::new(2, 2));
        field.update_with_spec("..1");
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_update_y_out_of_bounds_panics() {
        let mut field = MineField::new(Dimensions::new(2, 2));
        field.update_with_spec("..\n..\n1");
    }

    #[test]
    fn test_partitioning_and_repartitioning_across_updates() {
        // 5x2 board with Opened(1) at top-left (0, 0) and top-right (4, 0)
        // Each corner has 3 unknown neighbors (choose(3, 1) = 3 > 1), so neither is trivially
        // solved.
        let mut field = MineField::from_spec(
            "1...1
             .....",
        );
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        let c00 = field.cell_idx(Point::new(0, 0));
        let c40 = field.cell_idx(Point::new(4, 0));
        let c20 = field.cell_idx(Point::new(2, 0));
        let c10 = field.cell_idx(Point::new(1, 0));
        let c30 = field.cell_idx(Point::new(3, 0));

        // Two disconnected frontier components:
        // Left: {(0,0), (1,0), (0,1), (1,1)} (4 cells)
        // Right: {(4,0), (3,0), (4,1), (3,1)} (4 cells)
        assert_eq!(field.partitions.len(), 2);
        let p_left = field.partition_id(c00);
        let p_right = field.partition_id(c40);
        assert_ne!(p_left, PartitionId::ZERO);
        assert_ne!(p_right, PartitionId::ZERO);
        assert_ne!(p_left, p_right);
        assert_eq!(partition_cell_count(&field, p_left), 4);
        assert_eq!(partition_cell_count(&field, p_right), 4);
        assert_eq!(field.partition_id(c20), PartitionId::ZERO);
        assert!(field.cells[c20].neighbors.opened().is_empty());
        assert!(field.cells[c20].neighbors.inferred().is_empty());
        assert_all_invariants(&field);

        // Reveal the middle top cell (2, 0) as Opened(2): now both components are bridged
        // into a single 10-cell partition!
        field.update_with_spec("..2");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert_eq!(field.partitions.len(), 1);
        let merged_pid = field.partition_id(c20);
        assert_ne!(merged_pid, PartitionId::ZERO);
        assert_eq!(partition_cell_count(&field, merged_pid), 10);
        assert_eq!(field.cells[c10].neighbors.opened(), W | E);
        assert_eq!(field.cells[c30].neighbors.opened(), W | E);
        assert_all_invariants(&field);
    }

    #[test]
    fn test_partition_split_with_distant_non_dirty_cells() {
        // 5x2 board: reveal (1, 0) = Opened(1) and (3, 0) = Opened(1).
        // Initially all 10 cells are connected via (2, 0) and (2, 1) into a single partition.
        let mut field = MineField::from_spec(
            ".1.1.
             .....",
        );
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        let c00 = field.cell_idx(Point::new(0, 0));
        let c10 = field.cell_idx(Point::new(1, 0));
        let c20 = field.cell_idx(Point::new(2, 0));
        let c30 = field.cell_idx(Point::new(3, 0));
        let c40 = field.cell_idx(Point::new(4, 0));
        let c01 = field.cell_idx(Point::new(0, 1));
        let c41 = field.cell_idx(Point::new(4, 1));

        assert_eq!(field.partitions.len(), 1);
        let initial_pid = field.partition_id(c00);
        assert_ne!(initial_pid, PartitionId::ZERO);
        for pt in field.dimensions().points() {
            assert_eq!(field.partition_id(field.cell_idx(pt)), initial_pid);
        }

        // Now reveal the bridge cell (2, 0) as Opened(0).
        // `process_basic` infers (1, 1), (2, 1), and (3, 1) as InferredValue::Safe,
        // and the subsequent partition pass splits the board into two 3-cell
        // partitions: {(0,0), (0,1), (1,0)} and {(3,0), (4,0), (4,1)}, while (2,0)
        // and its inferred-safe neighbors get partition_id == 0.
        field.update_with_spec("..0");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();

        assert_eq!(field.partitions.len(), 2);
        assert!(field.cells[c20].neighbors.unknown().is_empty());

        let left_pid = field.partition_id(c00);
        let right_pid = field.partition_id(c40);
        assert_ne!(left_pid, PartitionId::ZERO);
        assert_ne!(right_pid, PartitionId::ZERO);
        assert_ne!(left_pid, right_pid);
        assert_eq!(field.partition_id(c10), left_pid);
        assert_eq!(field.partition_id(c01), left_pid);
        assert_eq!(field.partition_id(c30), right_pid);
        assert_eq!(field.partition_id(c41), right_pid);
        assert_eq!(partition_cell_count(&field, left_pid), 3);
        assert_eq!(partition_cell_count(&field, right_pid), 3);

        // Verify all cells and partitions remain consistent
        assert_all_invariants(&field);
    }

    #[test]
    fn test_batch_adjacent_cells_with_shared_opened_neighbor() {
        let mut field = MineField::from_spec(
            ".2.
             ...",
        );

        // In one batch, set both (0, 0) and (2, 0) to Mine, and (1, 1) to Opened(2).
        field.update_with_spec(
            "*.*
             .2.",
        );
        field.solve();

        let mut safe: Vec<_> = field.inferred_safe_cells().collect();
        safe.sort();
        assert_eq!(safe, vec![Point::new(0, 1), Point::new(2, 1)]);
        assert!(field.invalid_cells().next().is_none());
        assert_eq!(field.unknown_count(), 0);
    }

    #[test]
    fn test_repeated_and_reverted_staging_on_same_cell() {
        let mut field = MineField::from_spec(".1.");

        // Stage (0, 0) as Mine -> revert to Unknown -> stage again as Mine in one batch.
        field
            .set_cells([
                UserCell {
                    point: Point { x: 0, y: 0 },
                    value: UserCellValue::Mine,
                },
                UserCell {
                    point: Point { x: 0, y: 0 },
                    value: UserCellValue::Unknown,
                },
                UserCell {
                    point: Point { x: 0, y: 0 },
                    value: UserCellValue::Mine,
                },
            ])
            .unwrap();

        field.solve();
        assert_eq!(field.cell(Point { x: 0, y: 0 }).value, UserCellValue::Mine);
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
        assert!(field.invalid_cells().next().is_none());
        assert_eq!(field.unknown_count(), 0);
    }

    #[test]
    fn test_basic_solve_cascade_multi_step_chain() {
        // Hop 1: (0,0)=1 -> (1,0)=Mine. Hop 2: (2,0)=2 -> (3,0)=Mine. Hop 3: (4,0)=1 -> (5,0)=Safe.
        let mut field = MineField::from_spec("1.2.1.");
        field.solve();
        let mut mines: Vec<_> = field.inferred_mine_cells().collect();
        mines.sort();
        assert_eq!(mines, vec![Point::new(1, 0), Point::new(3, 0)]);
        assert_eq!(
            field.inferred_safe_cells().collect::<Vec<_>>(),
            vec![Point::new(5, 0)]
        );
    }

    #[test]
    fn test_inference_compatible_update_preserves_inferences() {
        let mut field = MineField::from_spec("1...");
        field.solve();
        assert_eq!(
            field.cell(Point::new(1, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );

        // Inference-compatible update keeps (1,0)=Mine and satisfies (2,0)=1, inferring (3,0) Safe
        // on the next Basic pass.
        field.update_with_spec("..1");
        assert_eq!(
            field.cell(Point::new(1, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );
        field.solve();
        assert_eq!(
            field.cell(Point::new(1, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );
        assert_eq!(
            field.cell(Point::new(3, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
    }

    #[test]
    fn test_inference_breaking_updates_clear_and_recompute_inferences() {
        let mut field = MineField::from_spec(".2.");
        field.solve();
        assert_eq!(
            field.cell(Point::new(0, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );
        assert_eq!(
            field.cell(Point::new(2, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );

        // Case A: Relax opened cell (1,0) from 2 -> 1 clears both Mine inferences.
        field.update_with_spec(".1");
        field.solve();
        assert_eq!(field.cell(Point::new(0, 0)).inferred, InferredValue::None);
        assert_eq!(field.cell(Point::new(2, 0)).inferred, InferredValue::None);
        assert_eq!(field.unknown_count(), 2);

        // Opened(0) infers both neighbors Safe.
        field.update_with_spec(".0");
        field.solve();
        assert_eq!(
            field.cell(Point::new(0, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
        assert_eq!(
            field.cell(Point::new(2, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );

        // Case B: Override inferred Safe at (0,0) to Mine and update (1,0) to 1 -> (2,0) stays
        // Safe.
        field.update_with_spec("*1");
        field.solve();
        assert_eq!(field.cell(Point::new(0, 0)).value, UserCellValue::Mine);
        assert_eq!(field.cell(Point::new(0, 0)).inferred, InferredValue::None);
        assert_eq!(
            field.cell(Point::new(2, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );

        // Case C: Clear (0,0) and (1,0) back to Unknown -> all inferences cleared.
        field.update_with_spec("__");
        assert!(field.inferred_safe_cells().next().is_none());
        assert!(field.inferred_mine_cells().next().is_none());
    }

    #[test]
    fn test_inference_breaking_update_preserves_untouched_partitions() {
        let mut field = MineField::from_spec("1...1");
        field.solve();
        assert_eq!(
            field.cell(Point::new(1, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );
        assert_eq!(
            field.cell(Point::new(3, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );

        // Breaking update on LEFT opened cell changes (1,0) to Safe while keeping RIGHT (3,0) Mine.
        field.update_with_spec("0");
        field.solve();
        assert_eq!(
            field
                .cells()
                .filter_map(|v| v.inferred.is_safe().then_some(v.point))
                .collect::<Vec<_>>(),
            vec![Point { x: 1, y: 0 }]
        );
        assert_eq!(
            field
                .cells()
                .filter_map(|v| v.inferred.is_mine().then_some(v.point))
                .collect::<Vec<_>>(),
            vec![Point { x: 3, y: 0 }]
        );
    }

    #[test]
    fn test_invalid_resolved_by_editing_other_cell_or_invalid_cell_itself() {
        let mut field = MineField::from_spec("0.1");
        field.solve();
        let invalid: Vec<_> = field.invalid_cells().collect();
        if field.cell(Point::new(1, 0)).inferred.is_mine() {
            assert_eq!(invalid, vec![(0, 0).into()]);
        } else {
            assert_eq!(
                field.cell(Point::new(1, 0)).inferred,
                InferredValue::Safe(DifficultyLevel::Basic)
            );
            assert_eq!(invalid, vec![(2, 0).into()]);
        }

        // Case A: Resolve by editing (0,0) to Opened(1).
        field.update_with_spec("1");
        field.solve();
        assert!(field.invalid_cells().next().is_none());
        assert_eq!(
            field.cell(Point::new(1, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );

        // Re-introduce inconsistency sequentially.
        field.update_with_spec("0");
        field.solve();
        let invalid: Vec<_> = field.invalid_cells().collect();
        if field.cell(Point::new(1, 0)).inferred.is_mine() {
            assert_eq!(invalid, vec![(0, 0).into()]);
        } else {
            assert_eq!(invalid, vec![(2, 0).into()]);
            assert_eq!(
                field.cell(Point::new(1, 0)).inferred,
                InferredValue::Safe(DifficultyLevel::Basic)
            );
        }

        // Case B: Resolve by editing (2,0) itself to Opened(0).
        field.update_with_spec("..0");
        field.solve();
        assert!(field.invalid_cells().next().is_none());
        assert_eq!(
            field.cell(Point::new(1, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
    }

    #[test]
    fn test_invalid_sequential_discovery_and_untouched_partition_preservation() {
        let mut field = MineField::from_spec("..1.0.1");
        field.solve();
        assert_eq!(
            field.cell(Point::new(1, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );
        assert_eq!(field.invalid_cells().count(), 1);

        // Introducing a contradiction on the left preserves the right-side invalid opened cell.
        field.update_with_spec("0");
        field.solve();
        assert_eq!(field.invalid_cells().count(), 2);

        // Resolving only the left side retains only the right-side contradiction.
        field.update_with_spec("1*");
        field.solve();
        let invalid: Vec<_> = field.invalid_cells().collect();
        assert_eq!(invalid.len(), 1);
        assert!(invalid[0].x == 4 || invalid[0].x == 6);
    }

    #[test]
    fn test_invalid_cells_unit_propagation_shared_neighbor() {
        // Two adjacent cells disagreeing on one shared unopened neighbor:
        // (6, 23) = 1 with only unopened neighbor (6, 24) forces mine;
        // (7, 23) = 0 is adjacent to (6, 24) and forces safe.
        let mut field = MineField::new(Dimensions::new(10, 26));
        for pt in field.dimensions().points() {
            field
                .set_cell(UserCell {
                    point: pt,
                    value: UserCellValue::Wall,
                })
                .unwrap();
        }
        field
            .set_cells([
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
            ])
            .unwrap();

        let invalid: Vec<_> = field.invalid_cells().collect();
        assert_eq!(invalid, vec![Point::new(7, 23)]);
        // Must remain read-only (no inferences written to the field).
        assert!(!field.has_inferred_cells());
    }

    #[test]
    fn test_invalid_cells_unit_propagation_zero_leaves_two_short() {
        // (4, 0) = 0 forces (5, 0) and (5, 1) safe, leaving (4, 1) = 2 with only (5, 2) unopened.
        let mut field = MineField::new(Dimensions::new(8, 5));
        for pt in field.dimensions().points() {
            field
                .set_cell(UserCell {
                    point: pt,
                    value: UserCellValue::Wall,
                })
                .unwrap();
        }
        field
            .set_cells([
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
            ])
            .unwrap();

        let invalid: Vec<_> = field.invalid_cells().collect();
        assert_eq!(invalid, vec![Point::new(4, 1)]);
        assert!(!field.has_inferred_cells());
    }

    #[test]
    fn test_invalid_cells_unit_propagation_three_forced_mines_around_one() {
        // Multi-cell propagation forces (4, 13), (5, 13), and (3, 14) to be mines,
        // contradicting (4, 14) = 1 which touches all three.
        let mut field = MineField::new(Dimensions::new(8, 17));
        for pt in field.dimensions().points() {
            field
                .set_cell(UserCell {
                    point: pt,
                    value: UserCellValue::Wall,
                })
                .unwrap();
        }
        field
            .set_cells([
                // Helper clues that each uniquely force one mine (non-overlapping neighbors).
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
                // Forced mine targets.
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
                // Target cell touching all three forced mines.
                UserCell {
                    point: Point::new(4, 14),
                    value: UserCellValue::Opened(1),
                },
            ])
            .unwrap();

        let invalid: Vec<_> = field.invalid_cells().collect();
        assert_eq!(invalid, vec![Point::new(4, 14)]);
        assert!(!field.has_inferred_cells());
    }

    #[test]
    fn test_invalid_cells_valid_propagation_returns_empty() {
        // Multi-step unit-propagation chain that stays completely consistent
        // (valid solution has mines at (3, 0) and (3, 2)).
        let mut field = MineField::from_spec(
            "0.1.
             ..22
             ...1",
        );
        assert!(field.invalid_cells().next().is_none());
        field.solve();
        assert!(field.invalid_cells().next().is_none());

        // Single-cell local invalid and multi-cell contradiction remain deduplicated.
        let mut dup = MineField::from_spec("*1*\n0.1");
        let invalid: Vec<_> = dup.invalid_cells().collect();
        let mut uniq = invalid.clone();
        uniq.sort_by_key(|p| (p.y, p.x));
        uniq.dedup();
        assert_eq!(invalid.len(), uniq.len());
        assert!(invalid.contains(&Point::new(1, 0)));
        dup.solve();
        assert!(!dup.invalid_cells().collect::<Vec<_>>().is_empty());
    }

    #[test]
    fn test_repartition_after_basic_solve_splits_via_inferred_mine() {
        // 5x2 board where a bridge is inferred as Mine during process_basic,
        // splitting a single 10-cell partition into two independent 3-cell partitions:
        // - (2,0)=Opened(3) has only 3 unknown neighbors: (1,1), (2,1), (3,1) -> all 3 inferred as
        //   Mine!
        // - (1,0)=Opened(3) now has 2 inferred mines at (1,1) and (2,1), leaving 1 mine among
        //   {(0,0), (0,1)}!
        // - (3,0)=Opened(3) now has 2 inferred mines at (2,1) and (3,1), leaving 1 mine among
        //   {(4,0), (4,1)}!
        let mut field = MineField::from_spec(
            ".333.
             .....",
        );
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();

        // (1,1), (2,1), (3,1) are inferred as Mine and removed from partitions (partition_id == 0).
        // (2,0) has no remaining unknown neighbors and gets partition_id == 0.
        // The board splits into two 3-cell partitions:
        // Left:  {(0,0), (0,1), (1,0)}
        // Right: {(3,0), (4,0), (4,1)}
        assert_eq!(field.partitions.len(), 2);
        let c20 = field.cell_idx(Point::new(2, 0));
        assert_eq!(field.partition_id(c20), PartitionId::ZERO);
        for x in 1..=3 {
            let idx = field.cell_idx(Point { x, y: 1 });
            assert!(field.cells[idx].value.is_mine());
            assert_eq!(field.partition_id(idx), PartitionId::ZERO);
        }

        let c00 = field.cell_idx(Point::new(0, 0));
        let c40 = field.cell_idx(Point::new(4, 0));
        let left_pid = field.partition_id(c00);
        let right_pid = field.partition_id(c40);
        assert_ne!(left_pid, PartitionId::ZERO);
        assert_ne!(right_pid, PartitionId::ZERO);
        assert_ne!(left_pid, right_pid);
        assert_eq!(partition_cell_count(&field, left_pid), 3);
        assert_eq!(partition_cell_count(&field, right_pid), 3);
        assert_all_invariants(&field);
    }

    #[test]
    fn test_partition_split_leaves_no_stale_partition_ids() {
        // Initially one partition {0..=4} bridged through cell 2.
        let mut field = MineField::from_spec(".1.1.");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert_eq!(field.partitions.len(), 1);

        // Reverting cell 1 to Unknown leaves only {2, 3, 4} connected.
        field.update_with_spec("._");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert_eq!(field.partitions.len(), 1);
        let c1 = field.cell_idx(Point::new(1, 0));
        assert_eq!(field.partition_id(c1), PartitionId::ZERO);
        assert_all_invariants(&field);
    }

    #[test]
    fn test_partition_dissolution_leaves_no_stale_partition_ids() {
        let mut field = MineField::from_spec(".1.");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert_eq!(field.partitions.len(), 1);

        field.update_with_spec("._");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert!(field.partitions.is_empty());
        for &pid in field.partition_ids.iter() {
            assert_eq!(pid, PartitionId::ZERO);
        }
        assert_all_invariants(&field);
    }

    #[test]
    fn test_solve_queue_with_duplicates() {
        let field = MineField::from_spec(
            "2.13
             2.1.",
        );
        assert!(field.invalid_cells().next().is_some());
    }

    #[test]
    fn test_minefield_clone_and_rebuild_from_scratch() {
        let spec = "111\n1*1\n111";
        let field = MineField::from_spec(spec);

        // Exact clone preserves all internal cell states and partition structures
        let cloned = field.clone();
        assert_eq!(cloned.width_with_border, field.width_with_border);
        assert_eq!(cloned.height_with_border, field.height_with_border);
        assert_eq!(cloned.mine_count, field.mine_count);
        assert_eq!(cloned.next_partition_id, field.next_partition_id);
        assert_eq!(cloned.partitions.len(), field.partitions.len());
        for (c1, c2) in field.cells.iter().zip(cloned.cells.iter()) {
            assert_eq!(c1, c2);
        }

        // rebuild_from_scratch resets inferences and re-solves
        let rebuilt = field.rebuild_from_scratch();
        assert_eq!(rebuilt.width_with_border, field.width_with_border);
        assert_eq!(rebuilt.height_with_border, field.height_with_border);
        assert_eq!(rebuilt.mine_count, field.mine_count);
        for (c1, c2) in field.cells.iter().zip(rebuilt.cells.iter()) {
            assert_eq!(c1.value, c2.value);
        }
    }

    #[test]
    fn test_queue_draining_and_queue_flag_lifecycle() {
        let mut field = MineField::from_spec("1.1\n...\n1.1");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
        // Basic stages eligible opened candidates (`>= 2` unknowns) onto `subset_queue` without
        // double-queuing onto `partition_dirty_queue`.
        assert!(field.basic_queue.is_empty());
        assert!(!field.subset_queue.is_empty());
        assert!(field.partition_dirty_queue.is_empty());

        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        assert!(field.subset_queue.is_empty());
        assert!(!field.partition_dirty_queue.is_empty());

        field.partition();
        assert!(field.pending.is_empty());
        assert!(field.desolve_queue.is_empty());
        assert!(field.basic_queue.is_empty());
        assert!(field.subset_queue.is_empty());
        assert!(field.partition_dirty_queue.is_empty());
        for cell in field.cells.iter() {
            assert!(!cell.flags.is_marked(FlagMask::DESOLVE_QUEUE));
            assert!(!cell.flags.is_marked(FlagMask::DESOLVE_VISITED));
            assert!(!cell.flags.is_marked(FlagMask::BASIC_QUEUE));
            assert!(!cell.flags.is_marked(FlagMask::SUBSET_QUEUE));
            assert!(!cell.flags.is_marked(FlagMask::PARTITION_DIRTY));
        }

        // Before `process_basic` runs, `index_pending` queues opened cells on `basic_queue`.
        let c00 = field.cell_idx(Point::new(0, 0));
        field.pending.push(IndexedCellValue {
            idx: c00,
            value: CellValue::UNKNOWN,
        });
        field.index_pending();
        assert!(!field.desolve_queue.is_empty());
        for idx in field.basic_queue.iter() {
            assert!(field.cells[idx].value.is_opened());
            assert!(field.cells[idx].flags.is_marked(FlagMask::BASIC_QUEUE));
        }

        field.process_desolved();
        let mut budget = SolveBudget::unlimited();
        field.process_basic(&mut budget);
        assert!(field.basic_queue.is_empty());
        assert!(!field.cells[c00].flags.is_marked(FlagMask::BASIC_QUEUE));
        // Eager dissolve on `index_pending` / `process_desolved` already removed the partition and
        // queued only surviving unsettled `Opened` cells.
        assert!(field.partitions.is_empty());
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        assert!(field.subset_queue.is_empty());
        field.partition();
        assert!(field.partition_dirty_queue.is_empty());
        assert_all_invariants(&field);
    }

    #[test]
    fn test_process_desolved_multiple_partitions_avoids_redundant_walks() {
        // Two independent partitions: left (0,0) and right (4,0)
        let mut field = MineField::from_spec("1...1\n.....");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert_eq!(field.partitions.len(), 2);
        let pid_before = field.next_partition_id;

        // Break both partitions in the same cycle by reverting both back to unknown
        field.update_with_spec("_..._\n.....");
        assert!(field.desolve_queue.is_empty());
        // next_partition_id should not experience runaway increments (and resets to ONE when empty)
        assert!(field.next_partition_id <= pid_before.inc());
        assert_all_invariants(&field);
    }

    #[test]
    fn test_non_count_on_basic_queue() {
        let mut field = MineField::from_spec(".11.");
        field.update_with_spec(".__");
        assert!(field.calculate_probabilities());
        for cell in field.cells() {
            assert_eq!(cell.value, UserCellValue::Unknown);
            assert_eq!(cell.inferred, InferredValue::None);
        }

        let mut field = MineField::from_spec(".111.\n.....");
        field.update_with_spec(".__");
        assert!(field.calculate_probabilities());
        assert_eq!(
            field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 3, y: 0 }).value,
            UserCellValue::Opened(1)
        );
    }

    #[test]
    fn test_adjacent_walls_solve_isolation_and_reversion() {
        let mut field = MineField::from_spec(".@");
        field.update_with_spec("0");
        assert!(field.calculate_probabilities());
        assert_eq!(
            field.cell(Point::new(1, 0)).value,
            UserCellValue::Wall,
            "Wall at (1, 0) was overwritten by solver!"
        );

        // Reverting the wall restores adjacency so (0,0)=0 infers (1,0) as Safe.
        let mut field = MineField::from_spec("0@.");
        assert_eq!(field.cell(Point::new(1, 0)).value, UserCellValue::Wall);
        field.update_with_spec("._");
        field.solve();
        assert_eq!(
            field.cell(Point::new(1, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
    }

    #[test]
    fn test_revert_cleared_neighbor_reinfers_from_other_clue() {
        // (0,0)=0 infers (1,0) Safe; (2,0)=1 has Mine at (3,0) so reverting (0,0) re-infers it.
        let mut field = MineField::from_spec("0.1*");
        let p1 = Point::new(1, 0);
        field.solve();
        assert_eq!(
            field.cell(p1).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );

        field.update_with_spec("_");
        field.solve();
        assert_eq!(
            field.cell(p1).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
    }

    #[test]
    fn test_revert_opened_to_unknown_triggers_neighbor_solve() {
        let mut field = MineField::from_spec("01");
        let p1 = Point::new(1, 0);
        assert_eq!(field.cell(p1).value, UserCellValue::Opened(1));

        field.update_with_spec("._");
        field.solve();
        assert_eq!(field.cell(p1).value, UserCellValue::Unknown);
        assert_eq!(
            field.cell(p1).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
    }

    #[test]
    fn test_1x1_and_zero_dimension_boards() {
        assert!(matches!(
            MineField::try_new(Dimensions::new(5, 0)),
            Err(SolverError::AreaTooSmall)
        ));
        assert!(matches!(
            MineField::try_new(Dimensions::new(0, 5)),
            Err(SolverError::AreaTooSmall)
        ));

        let single_mine = MineField::with_mine_count(BoardConfig::new(1, 1, 1));
        assert_eq!(single_mine.mine_count(), Some(1));
        assert_eq!(single_mine.dimensions(), Dimensions::new(1, 1));
        assert!(single_mine.is_won());

        let mut f_zero = MineField::from_spec("0");
        assert_eq!(
            f_zero.cell(Point::new(0, 0)).value,
            UserCellValue::Opened(0)
        );
        assert!(f_zero.calculate_probabilities());
        assert!(f_zero.is_won());

        let f_unknown = MineField::from_spec(".");
        assert_eq!(
            f_unknown.cell(Point::new(0, 0)).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            f_unknown.cell(Point::new(0, 0)).inferred,
            InferredValue::None
        );
    }

    #[test]
    fn test_cleared_and_flagged_lists_and_cells_public_iterators() {
        let mut field = MineField::from_spec("1...");
        field.solve();
        let flagged_1: Vec<_> = field.inferred_mine_cells().collect();
        assert_eq!(flagged_1, vec![Point::new(1, 0)]);
        assert!(field.inferred_safe_cells().next().is_none());

        // Confirming the inferred mine directly updates `inferred_mine_cells` to no longer include
        // it.
        field.update_with_spec(".*..");
        assert!(field.inferred_mine_cells().next().is_none());

        // Revealing (2, 0)=1 uses confirmed mine at (1, 0) and newly infers (3, 0) as CLEARED.
        field.update_with_spec("..1.");
        field.solve();
        let cleared_3: Vec<_> = field.inferred_safe_cells().collect();
        assert_eq!(cleared_3, vec![Point::new(3, 0)]);

        // Unrelated updates preserve previously discovered `inferred_mine_cells` across basic
        // solves.
        let mut field2 = MineField::from_spec("1..@...");
        field2.solve();
        assert_eq!(
            field2.inferred_mine_cells().collect::<Vec<_>>(),
            vec![(1, 0).into()]
        );
        field2.update_with_spec("......0");
        field2.solve();
        assert_eq!(
            field2.inferred_mine_cells().collect::<Vec<_>>(),
            vec![(1, 0).into()]
        );

        let all_cells: Vec<_> = field.cells().collect();
        assert_eq!(all_cells.len(), 4);
        assert_eq!(all_cells[0].value, UserCellValue::Opened(1));
        assert_eq!(all_cells[1].value, UserCellValue::Mine);
        assert_eq!(all_cells[2].value, UserCellValue::Opened(1));
        assert_eq!(all_cells[3].value, UserCellValue::Unknown);
        assert_eq!(
            all_cells[3].inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
    }

    #[test]
    fn test_confirming_inferred_cells_is_non_breaking() {
        // 1.1.. -> (1,0)=Flagged, (3,0)=Cleared
        let mut field = MineField::from_spec("1.1..");
        field.solve();
        assert_eq!(
            field.cell(Point::new(1, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );
        assert_eq!(
            field.cell(Point::new(3, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );

        // Confirming inferred cells via set_cells stays non-breaking; (3,0)=1 then infers (4,0)
        // Mine on the next solve.
        field
            .set_cells([
                UserCell {
                    point: Point::new(1, 0),
                    value: UserCellValue::Mine,
                },
                UserCell {
                    point: Point::new(3, 0),
                    value: UserCellValue::Opened(1),
                },
            ])
            .unwrap();
        field.solve();
        assert_eq!(
            field.cell(Point::new(4, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );
    }

    #[test]
    fn test_wall_partition_split_and_rebridge() {
        // Two '1' opened cells bridged across (2,0)=2 into one 10-cell partition
        let mut field = MineField::from_spec(
            "1...1
             .....",
        );
        field.update_with_spec("..2");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert_eq!(field.partitions.len(), 1);

        // Replacing the bridge (2,0) with an interior wall splits into two 4-cell partitions
        field.update_with_spec("..@");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert_eq!(field.partitions.len(), 2);
        let c00 = field.cell_idx(Point::new(0, 0));
        let c40 = field.cell_idx(Point::new(4, 0));
        assert_ne!(field.partition_id(c00), field.partition_id(c40));

        // Restoring (2,0) as Opened(2) bridges the two partitions back into one
        field.update_with_spec("..2");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert_eq!(field.partitions.len(), 1);
        assert_eq!(field.partition_id(c00), field.partition_id(c40));
        assert_all_invariants(&field);
    }

    #[test]
    fn test_set_cell_updates_board_and_infers() {
        let mut field = MineField::new(Dimensions::new(3, 1));
        field
            .set_cell(UserCell {
                point: Point { x: 0, y: 0 },
                value: UserCellValue::Opened(1),
            })
            .unwrap();
        assert_eq!(
            field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Opened(1)
        );
        field.solve();
        assert_eq!(
            field.cell(Point { x: 1, y: 0 }).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );
        assert_all_invariants(&field);
    }

    #[test]
    fn test_set_cells_out_of_bounds_returns_error_without_solving() {
        let mut field = MineField::from_spec("1..\n...");
        let snapshot = field.clone();

        let err = field
            .set_cells([
                UserCell {
                    point: Point { x: 2, y: 0 },
                    value: UserCellValue::Opened(0),
                },
                UserCell {
                    point: Point { x: 3, y: 0 },
                    value: UserCellValue::Opened(0),
                },
            ])
            .unwrap_err();
        assert!(matches!(err, SolverError::CoordinatesOutOfBounds { .. }));
        assert_eq!(field.cells.as_ref(), snapshot.cells.as_ref());
        assert_eq!(field.partitions.len(), snapshot.partitions.len());
        assert!(field.pending.is_empty());

        // Subsequent valid updates must not apply staged cells from the failed batch.
        field
            .set_cell(UserCell {
                point: Point { x: 2, y: 1 },
                value: UserCellValue::Opened(0),
            })
            .unwrap();
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).value,
            UserCellValue::Unknown
        );

        let err = field
            .set_cells([
                UserCell {
                    point: Point { x: 2, y: 0 },
                    value: UserCellValue::Opened(0),
                },
                UserCell {
                    point: Point { x: 1, y: 1 },
                    value: UserCellValue::Opened(9),
                },
            ])
            .unwrap_err();
        assert_eq!(
            err,
            SolverError::InvalidOpenedCount {
                point: Point { x: 1, y: 1 },
                count: 9,
            }
        );
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert!(field.pending.is_empty());
    }

    #[test]
    fn test_cell_out_of_bounds_panics() {
        let field = MineField::new(Dimensions::new(2, 2));
        assert!(std::panic::catch_unwind(|| field.cell(Point { x: 2, y: 0 })).is_err());
        assert!(std::panic::catch_unwind(|| field.cell(Point { x: 0, y: 2 })).is_err());
    }

    #[test]
    fn test_minefield_display_formatting() {
        // 6x2 board exercising Opened ('1', '0'), Inferred Mine ('x'), Wall ('@'), Mine ('*'),
        // Inferred Safe ('#'), and Unknown ('.')
        let mut field = MineField::from_spec("1.@*..\n@@...0");
        field.solve();
        let expected = "\
            1x@*##\n\
            @@..#0\n";
        assert_eq!(field.to_string(), expected);
    }

    #[test]
    fn test_minefield_create_and_display_with_mines_header() {
        let mut field = MineField::from_spec(
            "mines: 1
             1..
             ...",
        );
        assert_eq!(field.mine_count(), Some(1));
        assert!(field.solve_until_safe());
        let displayed = field.to_string();
        assert_eq!(displayed, "mines: 1\n1.#\n..#\n");
        let reparsed = MineField::from_spec(&displayed);
        assert_eq!(reparsed.mine_count(), Some(1));

        field.update_with_spec("mines: 1\n10.\n...");
        assert_eq!(field.cell(Point::new(1, 0)).value, UserCellValue::Opened(0));

        assert!(std::panic::catch_unwind(|| MineField::from_spec("mines: nope\n..")).is_err());
        assert!(std::panic::catch_unwind(|| MineField::from_spec("mines: 5\n..")).is_err());
        assert!(std::panic::catch_unwind(|| MineField::from_spec("+.")).is_err());
        let mut mismatch = field.clone();
        assert!(
            std::panic::catch_unwind(move || mismatch.update_with_spec("mines: 2\n...")).is_err()
        );
    }

    #[test]
    fn test_detail_minefield_display() {
        let mut field = MineField::from_spec(
            "mines: 2
             .1.1.
             .....",
        );
        field.calculate_probabilities();
        let details = format!("{:#?}", field);
        assert!(details.contains("MineField (5x2, 2*)"));
        assert!(details.contains("pending: ["));
        assert!(details.contains("Partition {opened_members:"));

        let compact = format!("{:?}", field);
        assert!(compact.starts_with("MineField (5x2, 2*) {"));
    }

    #[test]
    fn test_singleton_partition_cleanup_resets_nonzero_partition_id() {
        // (0,0)=1 and (1,0)=1 share 2 unknown cells {(0,1), (1,1)} in a 4-cell partition
        let mut field = MineField::from_spec("11.\n...");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        let c10 = field.cell_idx(Point::new(1, 0));
        let pid = field.partition_id(c10);
        assert_ne!(pid, PartitionId::ZERO);

        // Reveal (2,0)=0 -> infers (1,1) Safe. Now (1,0)=1 has only 1 unknown neighbor (0,1),
        // which infers (0,1) Mine, dissolving the entire partition and resetting partition_ids.
        field.update_with_spec("..0");
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        field.partition();
        assert!(field.partitions.is_empty());
        assert_eq!(field.partition_id(c10), PartitionId::ZERO);
        assert_all_invariants(&field);
    }

    #[test]
    fn test_solve_with_work_limit_interrupts_runaway_and_estimates_probabilities() {
        // Degenerate lattice of '4' count cells surrounded by unknowns has huge branching with
        // little pruning; also include a small tractable 3-clue Complete partition separated by a
        // wall column (not solvable by Basic or Subset).
        let mut field = MineField::from_spec(
            ".......@1.1
             .4.4.4.@...
             .......@@1@
             .4.4.4.@@@@
             .......@@@@",
        );

        let summary = field.calculate_probabilities_with_work_summary(8_000);
        assert!(!summary.is_complete());
        // The small tractable partition runs first and finishes completely, forcing its safe/mine
        // cells.
        assert!(summary.was_interrupted());
        assert!(!summary.has_skipped_too_large());
        assert_eq!(summary.remaining_work(), Some(0));
        assert_eq!(field.metrics.counter(Counter::PartitionsSolved), 1);
        let steps = field.metrics.counter(Counter::PartitionSolveSteps);
        assert!(steps > 0 && steps <= 500);

        // Forced cells from the solved right partition were marked CLEARED / INF_MINE; the
        // interrupted 4-4-4 partition emitted NO forced inferences even if some cells happened to
        // stay 0 or 1 across sampled leaves.
        let inferred: Vec<_> = field
            .inferred_safe_cells()
            .chain(field.inferred_mine_cells())
            .collect();
        assert_eq!(inferred.len(), 4);
        for pt in inferred {
            assert!(pt.x >= 8 && pt.y <= 1);
        }

        // The interrupted 4-4-4 partition discards partial tallies and falls back to `Estimated`
        // board density.
        let frontier: Vec<_> = field.frontier_cells().collect();
        assert!(!frontier.is_empty());
        assert!(frontier.iter().all(|f| {
            matches!(f.probability, CellProbability::Estimated(p) if (p - 0.20).abs() < 1e-12)
                && f.point.x < 7
        }));
    }

    #[test]
    fn test_solve_with_work_limit_completes_when_re_run_with_unlimited_budget() {
        let mut field = MineField::from_spec(
            "1.1
             ...
             1.1",
        );
        // Work limit of 1 interrupts before finishing, leaving no forced cells
        let interrupted = field.calculate_probabilities_with_work_summary(1);
        assert!(interrupted.was_interrupted());
        assert_eq!(field.metrics.counter(Counter::PartitionsSolved), 0);
        assert!(field.inferred_safe_cells().next().is_none());
        assert!(field.inferred_mine_cells().next().is_none());

        // Re-running with a full budget overwrites the incomplete cache and finishes cleanly.
        assert!(field.calculate_probabilities());
        assert_eq!(field.metrics.counter(Counter::PartitionsSolved), 1);
    }

    #[test]
    fn test_solve_with_work_limit_skips_oversized_partitions() {
        // 131 % 3 == 2 keeps all 131 opened cells (> 128) bridged into a single oversized
        // partition even after Subset clears every `x % 3 == 2` unknown.
        let width = 131usize;
        let spec = format!("{}\n{}", "1".repeat(width), ".".repeat(width));
        let mut field = MineField::from_spec(&spec);

        let summary = field.calculate_probabilities_with_work_summary(10_000);
        assert!(!summary.is_complete());
        assert!(!summary.was_interrupted());
        assert!(summary.has_skipped_too_large());
        assert!(summary.remaining_work().is_some_and(|rem| rem < 10_000));
        assert_eq!(field.metrics.counter(Counter::PartitionsSolved), 0);
        assert_eq!(field.metrics.counter(Counter::PartitionsSkippedTooLarge), 1);
        assert_eq!(field.metrics.counter(Counter::PartitionSolveSteps), 0);

        // Unsolved oversized frontier cells fall back to Estimated density so all cells have
        // probabilities after solve().
        assert!(matches!(
            field.cell_probability(Point::new(0, 1)),
            CellProbability::Estimated(p) if (p - 0.20).abs() < 1e-12
        ));
    }

    #[test]
    fn test_excess_mines_marks_invalid_cells_and_recovers() {
        // Opened(1) at (1,0) already touches two Mines -> invalid.
        let mut field = MineField::from_spec("*1*");
        assert_eq!(
            field.invalid_cells().collect::<Vec<_>>(),
            vec![Point { x: 1, y: 0 }]
        );

        // Removing one mine clears the contradiction and (1,0) no longer blocks winning.
        field.update_with_spec("_");
        assert!(field.invalid_cells().next().is_none());
        assert_eq!(field.cell(Point::new(0, 0)).value, UserCellValue::Unknown);
    }

    fn create_with_mine_count(spec: &str, mine_count: u32) -> MineField {
        MineField::from_spec(&format!("mines:{mine_count}\n{spec}"))
    }

    #[test]
    fn test_deferred_partitioning_and_probability_lifecycle() {
        // 1-2-1 is brute-force solvable (not basic-solvable), `.1.` stays 50/50, and `*` / `.`
        // at the far right are separated by walls.
        let mut field = MineField::from_spec(
            "121@.1.@.*.
             ...@@@@@@@@",
        );
        // After basic solve only: no partitions built, brute-force unknown stays Unknown, and
        // non-UNKNOWN cells already report Exact(0.0)/Exact(1.0) while UNKNOWNs report
        // NotCalculated.
        assert!(field.partitions.is_empty());
        assert_eq!(field.cell(Point::new(0, 1)).value, UserCellValue::Unknown);
        assert_eq!(field.cell(Point::new(0, 1)).inferred, InferredValue::None);
        assert_eq!(
            field.cell_probability(Point::new(0, 1)),
            CellProbability::NotCalculated
        );
        assert_eq!(
            field.cell_probability(Point::new(4, 0)),
            CellProbability::NotCalculated
        );
        assert_eq!(
            field.cell_probability(Point::new(10, 0)),
            CellProbability::NotCalculated
        );
        assert_eq!(
            field.cell_probability(Point::new(0, 0)),
            CellProbability::Exact(0.0)
        );
        assert_eq!(
            field.cell_probability(Point::new(9, 0)),
            CellProbability::Exact(1.0)
        );
        assert_eq!(
            field.cell_probability(Point::new(3, 0)),
            CellProbability::Exact(0.0)
        );

        // Frontier cells are identifiable before solve() with NotCalculated probability.
        let pre_frontier: Vec<_> = field.frontier_cells().collect();
        assert!(
            pre_frontier
                .iter()
                .all(|f| f.probability == CellProbability::NotCalculated)
        );
        assert_eq!(pre_frontier.len(), 5);

        // Explicit calculate_probabilities() builds partitions, marks Safe/Mine, and populates
        // probabilities.
        assert!(field.calculate_probabilities());
        assert!(!field.partitions.is_empty());
        assert_eq!(
            field.inferred_safe_cells().collect::<Vec<_>>(),
            vec![Point::new(1, 1)]
        );
        let mut mines: Vec<_> = field.inferred_mine_cells().collect();
        mines.sort();
        assert_eq!(mines, vec![Point::new(0, 1), Point::new(2, 1)]);
        assert_eq!(
            field.cell_probability(Point::new(0, 1)),
            CellProbability::Exact(1.0)
        );
        assert_eq!(
            field.cell_probability(Point::new(1, 1)),
            CellProbability::Exact(0.0)
        );
        assert_eq!(
            field.cell_probability(Point::new(2, 1)),
            CellProbability::Exact(1.0)
        );
        assert_eq!(
            field.cell_probability(Point::new(4, 0)),
            CellProbability::Exact(0.5)
        );
        // Exterior unknown (10,0) also has a probability after solve() (`Estimated(0.20)`).
        assert_eq!(
            field.cell_probability(Point::new(10, 0)),
            CellProbability::Estimated(0.20)
        );

        // A no-op update preserves calculated probabilities; a real change invalidates them.
        field.update_with_spec("1");
        assert!(field.cell_probability(Point::new(4, 0)).is_calculated());
        field.update_with_spec("........0");
        assert_eq!(
            field.cell_probability(Point::new(4, 0)),
            CellProbability::NotCalculated
        );
        assert_eq!(
            field.cell_probability(Point::new(10, 0)),
            CellProbability::NotCalculated
        );
    }

    #[test]
    fn test_frontier_cells_ordered_by_lowest_probability() {
        // `.1.1.` has center (2,0) prob 0.8 and ends (0,0),(4,0) prob 0.2 under default 20%
        // density.
        let mut field = MineField::from_spec(".1.1.");
        field.calculate_probabilities();

        let frontier: Vec<_> = field.frontier_cells().collect();
        let pts: Vec<Point> = frontier.iter().map(|f| f.point).collect();
        assert_eq!(
            pts,
            vec![Point::new(0, 0), Point::new(4, 0), Point::new(2, 0)]
        );
        assert!(
            matches!(frontier[0].probability, CellProbability::Estimated(p) if (p - 0.2).abs() < 1e-12)
        );
        assert!(
            matches!(frontier[2].probability, CellProbability::Estimated(p) if (p - 0.8).abs() < 1e-12)
        );
    }

    #[test]
    fn test_partition_mine_probabilities_density_fallback() {
        // Partition solutions: (m=1: center=1) and (m=2: ends=1).
        let mut field = MineField::from_spec(".1.1.");
        field.calculate_probabilities();

        // Default density p=0.20 weights m=2 relative to m=1 by p/(1-p) = 0.25 => 4/5 vs 1/5.
        assert_eq!(
            field.cell_probability(Point::new(2, 0)),
            CellProbability::Estimated(0.8)
        );
        assert!(
            matches!(field.cell_probability(Point::new(0, 0)), CellProbability::Estimated(p) if (p - 0.2).abs() < 1e-12)
        );
        assert!(
            matches!(field.cell_probability(Point::new(4, 0)), CellProbability::Estimated(p) if (p - 0.2).abs() < 1e-12)
        );

        field.calculate_probabilities_with_options(SolveOptions::new().with_fallback_density(0.5));
        assert!(
            matches!(field.cell_probability(Point::new(2, 0)), CellProbability::Estimated(p) if (p - 0.5).abs() < 1e-12)
        );
        assert!(
            matches!(field.cell_probability(Point::new(0, 0)), CellProbability::Estimated(p) if (p - 0.5).abs() < 1e-12)
        );

        field.calculate_probabilities_with_options(SolveOptions::new().with_fallback_density(0.0));
        assert!(
            matches!(field.cell_probability(Point::new(2, 0)), CellProbability::Estimated(p) if (p - 1.0).abs() < 1e-12)
        );
        assert!(
            matches!(field.cell_probability(Point::new(0, 0)), CellProbability::Estimated(p) if p.abs() < 1e-12)
        );

        field.calculate_probabilities_with_options(SolveOptions::new().with_fallback_density(1.0));
        assert!(
            matches!(field.cell_probability(Point::new(2, 0)), CellProbability::Estimated(p) if p.abs() < 1e-12)
        );
        assert!(
            matches!(field.cell_probability(Point::new(0, 0)), CellProbability::Estimated(p) if (p - 1.0).abs() < 1e-12)
        );

        // Single mine-count partition doesn't depend on density, so probabilities are Exact.
        let mut exact_single = MineField::from_spec(".1.");
        exact_single.calculate_probabilities();
        assert_eq!(
            exact_single.cell_probability(Point::new(0, 0)),
            CellProbability::Exact(0.5)
        );
        assert_eq!(
            exact_single.cell_probability(Point::new(2, 0)),
            CellProbability::Exact(0.5)
        );
    }

    #[test]
    fn test_partition_mine_probabilities_exact_global_dp_single_and_multi_partition() {
        let mut field_m1 = create_with_mine_count(".1.1.", 1);
        field_m1.calculate_probabilities();
        assert!(
            matches!(field_m1.cell_probability(Point::new(2, 0)), CellProbability::Exact(p) if (p - 1.0).abs() < 1e-12)
        );
        assert!(
            matches!(field_m1.cell_probability(Point::new(0, 0)), CellProbability::Exact(p) if p.abs() < 1e-12)
        );
        assert!(
            matches!(field_m1.cell_probability(Point::new(4, 0)), CellProbability::Exact(p) if p.abs() < 1e-12)
        );

        let mut field_m2 = create_with_mine_count(".1.1.", 2);
        field_m2.calculate_probabilities();
        assert!(
            matches!(field_m2.cell_probability(Point::new(2, 0)), CellProbability::Exact(p) if p.abs() < 1e-12)
        );
        assert!(
            matches!(field_m2.cell_probability(Point::new(0, 0)), CellProbability::Exact(p) if (p - 1.0).abs() < 1e-12)
        );
        assert!(
            matches!(field_m2.cell_probability(Point::new(4, 0)), CellProbability::Exact(p) if (p - 1.0).abs() < 1e-12)
        );

        // Two `.1.1.` partitions separated by walls plus 10 isolated exterior unknowns:
        // Total mines = 3 allows:
        //   (1, 1, ext=1): C(10, 1) = 10 ways
        //   (1, 2, ext=0): C(10, 0) = 1 way
        //   (2, 1, ext=0): C(10, 0) = 1 way
        // Each partition gets m=1 with prob 11/12, m=2 with prob 1/12, and each exterior cell gets
        // (10/12)/10 = 1/12.
        let mut multi = create_with_mine_count(
            ".1.1.@.1.1.@
             @@@@@@@@@@@@
             ..........@@",
            3,
        );
        multi.calculate_probabilities();
        assert!(
            matches!(multi.cell_probability(Point::new(2, 0)), CellProbability::Exact(p) if (p - 11.0 / 12.0).abs() < 1e-12)
        );
        assert!(
            matches!(multi.cell_probability(Point::new(0, 0)), CellProbability::Exact(p) if (p - 1.0 / 12.0).abs() < 1e-12)
        );
        assert!(
            matches!(multi.cell_probability(Point::new(8, 0)), CellProbability::Exact(p) if (p - 11.0 / 12.0).abs() < 1e-12)
        );
        assert!(
            matches!(multi.cell_probability(Point::new(6, 0)), CellProbability::Exact(p) if (p - 1.0 / 12.0).abs() < 1e-12)
        );
        assert!(
            matches!(multi.cell_probability(Point::new(0, 2)), CellProbability::Exact(p) if (p - 1.0 / 12.0).abs() < 1e-12)
        );

        // Total expected mines across all cells on the board must equal `mine_count`.
        let sum: f64 = multi
            .cells()
            .map(|c| multi.cell_probability(c.point).value().unwrap())
            .sum();
        assert!((sum - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_partition_mine_probabilities_does_not_double_count_partition_forced_mines() {
        // Left partition forces 2 mines at (0,1) and (2,1); right `.1.1.` chooses m=1 or m=2.
        // With global mine_count=3 and 0 exterior unknowns, right partition must take m=1.
        let mut field = create_with_mine_count(
            "121@.1.1.
             ...@@@@@@",
            3,
        );
        field.calculate_probabilities();
        assert!(
            matches!(field.cell_probability(Point::new(6, 0)), CellProbability::Exact(p) if (p - 1.0).abs() < 1e-12)
        );
        assert!(
            matches!(field.cell_probability(Point::new(4, 0)), CellProbability::Exact(p) if p.abs() < 1e-12)
        );
        assert!(
            matches!(field.cell_probability(Point::new(8, 0)), CellProbability::Exact(p) if p.abs() < 1e-12)
        );
    }

    #[test]
    fn test_partition_mine_probabilities_large_board_no_overflow() {
        // 100x100 with 1806 mines produces huge C(U_out, R - s) combinatorics; verify log2 DP
        // stays finite and matches expected ~18% remaining density weighting.
        let mut field = MineField::with_mine_count(BoardConfig::new(100, 100, 1806));
        field
            .set_cells([
                UserCell {
                    point: Point::new(1, 0),
                    value: UserCellValue::Opened(1),
                },
                UserCell {
                    point: Point::new(3, 0),
                    value: UserCellValue::Opened(1),
                },
                UserCell {
                    point: Point::new(0, 1),
                    value: UserCellValue::Wall,
                },
                UserCell {
                    point: Point::new(1, 1),
                    value: UserCellValue::Wall,
                },
                UserCell {
                    point: Point::new(2, 1),
                    value: UserCellValue::Wall,
                },
                UserCell {
                    point: Point::new(3, 1),
                    value: UserCellValue::Wall,
                },
                UserCell {
                    point: Point::new(4, 1),
                    value: UserCellValue::Wall,
                },
            ])
            .unwrap();
        field.calculate_probabilities();

        let p20 = field.cell_probability(Point::new(2, 0));
        let p_ext = field.cell_probability(Point::new(50, 50));
        assert!(p20.is_exact() && p_ext.is_exact());
        assert!(p20.value().unwrap() > 0.75);
        assert!(p_ext.value().unwrap() > 0.15 && p_ext.value().unwrap() < 0.25);
    }

    #[test]
    fn test_partition_mine_probabilities_interrupted_uses_remaining_mine_density() {
        // Combine a small `.1.1.` partition with a runaway `4-4-4` lattice under finite mine_count.
        // Because `4-4-4` is interrupted, `.1.1.` falls back to remaining board mine density.
        let spec = ".......@.....
                    .4.4.4.@.1.1.
                    .......@@@@@@
                    .4.4.4.@@@@@@
                    .......@@@@@@";
        let mut low_density = create_with_mine_count(spec, 8);
        let summary_low = low_density.calculate_probabilities_with_work_summary(500);
        assert!(summary_low.was_interrupted());
        assert_eq!(low_density.metrics.counter(Counter::PartitionsSolved), 1);

        let mut high_density = create_with_mine_count(spec, 28);
        let summary_high = high_density.calculate_probabilities_with_work_summary(500);
        assert!(summary_high.was_interrupted());
        assert_eq!(high_density.metrics.counter(Counter::PartitionsSolved), 1);

        let p_low = low_density.cell_probability(Point::new(10, 1));
        let p_high = high_density.cell_probability(Point::new(10, 1));
        assert!(!p_low.is_exact() && !p_high.is_exact());
        // Higher remaining density shifts weight toward m=2 (ends=1, center=0) on `.1.1.`.
        assert!(p_low.value().unwrap() > p_high.value().unwrap());
    }

    #[test]
    fn test_global_mine_count_corner_solve() {
        // 3x3 corner with 1 known mine at (2,2), 1 exterior unknown at (0,0), and 3 frontier
        // unknowns {(1,0), (0,1), (1,1)}:
        // - remaining=1 (total=2): unique solution (1,1)=Mine, (0,0)=(1,0)=(0,1)=Safe
        // - remaining=2 (total=3): 2 solutions, all 4 cells at 0.5
        // - remaining=3 (total=4): unique solution (1,1)=Safe, (0,0)=(1,0)=(0,1)=Mine
        let spec = "..1
                    ..2
                    12*";

        let mut f_rem1 = create_with_mine_count(spec, 2);
        assert!(f_rem1.calculate_probabilities());
        assert_eq!(
            f_rem1.cell((1, 1).into()).inferred,
            InferredValue::Mine(DifficultyLevel::MineCount)
        );
        for pt in [(0, 0), (1, 0), (0, 1)] {
            assert_eq!(
                f_rem1.cell(pt.into()).inferred,
                InferredValue::Safe(DifficultyLevel::MineCount)
            );
            assert_eq!(
                f_rem1.cell_probability(pt.into()),
                CellProbability::Exact(0.0)
            );
        }
        assert_eq!(
            f_rem1.cell_probability((1, 1).into()),
            CellProbability::Exact(1.0)
        );
        assert_eq!(
            f_rem1.inferred_mine_cells().collect::<Vec<_>>(),
            vec![Point::new(1, 1)]
        );
        let mut cleared = f_rem1.inferred_safe_cells().collect::<Vec<_>>();
        cleared.sort();
        assert_eq!(
            cleared,
            vec![Point::new(0, 0), Point::new(0, 1), Point::new(1, 0)]
        );
        assert!(f_rem1.frontier_cells().next().is_none());

        let mut f_rem2 = create_with_mine_count(spec, 3);
        assert!(f_rem2.calculate_probabilities());
        assert!(f_rem2.inferred_safe_cells().next().is_none());
        assert!(f_rem2.inferred_mine_cells().next().is_none());
        for pt in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            assert_eq!(f_rem2.cell(pt.into()).value, UserCellValue::Unknown);
            assert_eq!(f_rem2.cell(pt.into()).inferred, InferredValue::None);
            assert_eq!(
                f_rem2.cell_probability(pt.into()),
                CellProbability::Exact(0.5)
            );
        }

        let mut f_rem3 = create_with_mine_count(spec, 4);
        assert!(f_rem3.calculate_probabilities());
        assert_eq!(
            f_rem3.cell((1, 1).into()).inferred,
            InferredValue::Safe(DifficultyLevel::MineCount)
        );
        assert_eq!(
            f_rem3.cell_probability((1, 1).into()),
            CellProbability::Exact(0.0)
        );
        for pt in [(0, 0), (1, 0), (0, 1)] {
            assert_eq!(
                f_rem3.cell(pt.into()).inferred,
                InferredValue::Mine(DifficultyLevel::MineCount)
            );
            assert_eq!(
                f_rem3.cell_probability(pt.into()),
                CellProbability::Exact(1.0)
            );
        }
        assert_eq!(
            f_rem3.inferred_safe_cells().collect::<Vec<_>>(),
            vec![Point::new(1, 1)]
        );
        let mut flagged = f_rem3.inferred_mine_cells().collect::<Vec<_>>();
        flagged.sort();
        assert_eq!(
            flagged,
            vec![Point::new(0, 0), Point::new(0, 1), Point::new(1, 0)]
        );
        assert!(f_rem3.frontier_cells().next().is_none());
    }

    #[test]
    fn test_global_mine_count_invalidation_on_update_and_re_solve() {
        let mut field = create_with_mine_count("..1\n..2\n12*", 2);
        assert!(field.calculate_probabilities());
        // Calling calculate_probabilities() again stays idempotent.
        assert!(field.calculate_probabilities());
        assert_eq!(
            field.inferred_mine_cells().collect::<Vec<_>>(),
            vec![Point::new(1, 1)]
        );

        // Reverting (2,0) back to Unknown breaks the prior mine=2 global deduction and clears
        // stale global-only inferences (including exterior (0,0)).
        field
            .set_cell(UserCell {
                point: Point::new(2, 0),
                value: UserCellValue::Unknown,
            })
            .unwrap();
        assert_eq!(field.cell((0, 0).into()).inferred, InferredValue::None);
        assert_eq!(
            field.cell_probability((0, 0).into()),
            CellProbability::NotCalculated
        );
        assert_all_invariants(&field);

        // Zero remaining mines on a board with no partitions clears all exterior unknowns.
        let mut empty = create_with_mine_count("*.\n..", 1);
        assert!(empty.calculate_probabilities());
        assert_eq!(empty.inferred_safe_cells().count(), 3);
        for pt in [(1, 0), (0, 1), (1, 1)] {
            assert_eq!(
                empty.cell(pt.into()).inferred,
                InferredValue::Safe(DifficultyLevel::EndgameMineCount)
            );
            assert_eq!(
                empty.cell_probability(pt.into()),
                CellProbability::Exact(0.0)
            );
        }
    }

    #[test]
    fn test_solve_until_safe_solves_smallest_first_without_probabilities() {
        // Three disconnected components separated by walls (none solvable by Basic or Subset):
        // - Small (x=0..1, 4 cells): `1.` (ambiguous -> yields 0 CLEARED cells)
        // - Medium (x=3..5, 7 cells): `1.1 / ... / @1@` -> yields CLEARED at `(4,0),(3,1),(5,1)`
        // - Large (x=7..11, 9 cells): `.1.1.` (`9` cells -> stays unsolved!)
        let mut field = MineField::from_spec(
            "1.@1.1@.1.1.
             ..@...@.....
             @@@@1@@@@@@@",
        );

        assert!(field.solve_until_safe());
        let mut safe: Vec<_> = field.inferred_safe_cells().collect();
        safe.sort();
        assert_eq!(safe, vec![(3, 1).into(), (4, 0).into(), (5, 1).into()]);
        assert_eq!(
            field.inferred_mine_cells().collect::<Vec<_>>(),
            vec![(4, 1).into()]
        );

        // Largest partition was not solved yet; small and medium were solved.
        let largest_pid = field.partition_id(field.cell_idx((8, 0).into()));
        assert_ne!(largest_pid, PartitionId::ZERO);
        assert!(field.partitions[&largest_pid].stats().is_none());

        let small_pid = field.partition_id(field.cell_idx((0, 0).into()));
        assert!(field.partitions[&small_pid].stats().is_some());

        // Probabilities are not calculated until calculate_probabilities().
        assert_eq!(
            field.cell_probability((1, 0).into()),
            CellProbability::NotCalculated
        );
        assert!(
            field
                .frontier_cells()
                .all(|f| f.probability == CellProbability::NotCalculated)
        );

        // Accessing probabilities requires calculate_probabilities(), which completes the skipped
        // large partition.
        assert!(field.calculate_probabilities());
        assert!(field.partitions[&largest_pid].stats().is_some());
        assert!(field.cell_probability((1, 0).into()).is_calculated());
        assert!(
            field
                .frontier_cells()
                .all(|f| f.probability.is_calculated())
        );

        // Calling solve_until_safe() when no SAFE cells exist and full solve
        // is cached preserves calculated probabilities and returns false.
        let mut stuck = MineField::from_spec(".1.");
        assert!(!stuck.solve_until_safe());
        assert_eq!(
            stuck.cell_probability((0, 0).into()),
            CellProbability::NotCalculated
        );
        assert!(stuck.calculate_probabilities());
        assert_eq!(
            stuck.cell_probability((0, 0).into()),
            CellProbability::Exact(0.5)
        );
        assert!(!stuck.solve_until_safe());
        assert_eq!(
            stuck.cell_probability((0, 0).into()),
            CellProbability::Exact(0.5)
        );
    }

    #[test]
    fn test_solve_until_safe_uses_global_mine_count_when_partitions_yield_none() {
        let mut solved_by_global = create_with_mine_count("..1\n..2\n12*", 2);
        assert!(solved_by_global.solve_until_safe());

        let mut cleared: Vec<_> = solved_by_global.inferred_safe_cells().collect();
        cleared.sort();
        assert_eq!(cleared, vec![(0, 0).into(), (0, 1).into(), (1, 0).into()]);
        assert_eq!(
            solved_by_global.inferred_mine_cells().collect::<Vec<_>>(),
            vec![(1, 1).into()]
        );
        // No probabilities computed during solve_until_safe().
        assert!(solved_by_global.probabilities.is_none());
        assert_eq!(
            solved_by_global.metrics.counter(Counter::PartitionsSolved),
            1
        );
        assert!(
            solved_by_global
                .metrics
                .counter(Counter::PartitionSolveSteps)
                > 0
        );
        assert_eq!(
            solved_by_global
                .metrics
                .activity(Activity::Partition)
                .count(),
            1
        );
        assert!(solved_by_global.metrics.counter(Counter::PartitionSteps) > 0);
        assert_eq!(
            solved_by_global
                .metrics
                .activity(Activity::GlobalDeduction)
                .count(),
            1
        );
        assert_eq!(
            solved_by_global
                .metrics
                .activity(Activity::ProbabilityCalculation)
                .count(),
            0
        );

        // Subsequent full solve preserves existing partitions and cached tallies without
        // re-solving.
        let created_before = solved_by_global.metrics.counter(Counter::PartitionsCreated);
        let steps_before = solved_by_global
            .metrics
            .counter(Counter::PartitionSolveSteps);
        assert!(solved_by_global.calculate_probabilities());
        assert_eq!(
            solved_by_global
                .metrics
                .counter(Counter::PartitionSolveSteps),
            steps_before
        );
        assert_eq!(
            solved_by_global.metrics.counter(Counter::PartitionsCreated),
            created_before
        );
        assert_eq!(
            solved_by_global
                .metrics
                .counter(Counter::PartitionCacheHits),
            1
        );
        assert_eq!(
            solved_by_global
                .metrics
                .activity(Activity::ProbabilityCalculation)
                .count(),
            1
        );
        assert!(solved_by_global.probabilities.is_some());

        let mut ambiguous = create_with_mine_count("..1\n..2\n12*", 3);
        assert!(!ambiguous.solve_until_safe());
        assert!(ambiguous.probabilities.is_none());
        assert_eq!(
            ambiguous.cell_probability((0, 0).into()),
            CellProbability::NotCalculated
        );
        let created_amb = ambiguous.metrics.counter(Counter::PartitionsCreated);
        let steps_amb_before = ambiguous.metrics.counter(Counter::PartitionSolveSteps);
        assert!(ambiguous.calculate_probabilities());
        assert_eq!(
            ambiguous.metrics.counter(Counter::PartitionSolveSteps),
            steps_amb_before
        );
        assert_eq!(
            ambiguous.metrics.counter(Counter::PartitionsCreated),
            created_amb
        );
        assert_eq!(ambiguous.metrics.counter(Counter::PartitionCacheHits), 1);
        assert_eq!(
            ambiguous.cell_probability((0, 0).into()),
            CellProbability::Exact(0.5)
        );
    }

    #[test]
    fn test_solve_memoizes_probabilities_and_reuses_tallies_across_densities() {
        let mut field = MineField::from_spec(".1.1.");
        assert!(
            field
                .calculate_probabilities_with_options(
                    SolveOptions::new()
                        .with_max_work(10_000)
                        .with_fallback_density(0.20),
                )
                .is_complete()
        );
        let first_steps = field.metrics.counter(Counter::PartitionSolveSteps);
        assert!(first_steps > 0);
        let partitions_created = field.metrics.counter(Counter::PartitionsCreated);
        assert_eq!(field.metrics.counter(Counter::PartitionsSolved), 1);
        assert_eq!(field.metrics.partition_profile().bucket_count(5), 1);
        assert!(matches!(
            field.cell_probability((2, 0).into()),
            CellProbability::Estimated(p) if (p - 0.8).abs() < 1e-12
        ));

        // Repeat calculate_probabilities with the same density is memoized completely.
        assert!(
            field
                .calculate_probabilities_with_options(
                    SolveOptions::new()
                        .with_max_work(10_000)
                        .with_fallback_density(0.20),
                )
                .is_complete()
        );
        assert_eq!(
            field.metrics.counter(Counter::PartitionSolveSteps),
            first_steps
        );
        assert_eq!(
            field.metrics.counter(Counter::PartitionsCreated),
            partitions_created
        );
        assert_eq!(field.metrics.counter(Counter::ProbabilityCacheHits), 1);
        assert_eq!(
            field
                .metrics
                .activity(Activity::ProbabilityCalculation)
                .count(),
            1
        );

        // Changing fallback density recomputes probabilities from cached tallies (0 DFS steps).
        assert!(
            field
                .calculate_probabilities_with_options(
                    SolveOptions::new()
                        .with_max_work(10_000)
                        .with_fallback_density(0.50),
                )
                .is_complete()
        );
        assert_eq!(
            field.metrics.counter(Counter::PartitionSolveSteps),
            first_steps
        );
        assert_eq!(
            field.metrics.counter(Counter::PartitionsCreated),
            partitions_created
        );
        assert_eq!(field.metrics.counter(Counter::PartitionCacheHits), 1);
        assert_eq!(
            field
                .metrics
                .activity(Activity::ProbabilityCalculation)
                .count(),
            2
        );
        assert!(matches!(
            field.cell_probability((2, 0).into()),
            CellProbability::Estimated(p) if (p - 0.5).abs() < 1e-12
        ));
    }

    #[test]
    fn test_minefield_counts_and_is_won() {
        // With mine_count set: unflagged exterior mines still count as won once all safe cells are
        // opened.
        let mut field = MineField::with_mine_count(BoardConfig::new(3, 1, 1));
        assert_eq!(field.opened_count(), 0);
        assert_eq!(field.unknown_count(), 3);
        assert!(!field.is_won());

        field
            .set_cells([
                UserCell {
                    point: Point::new(0, 0),
                    value: UserCellValue::Opened(0),
                },
                UserCell {
                    point: Point::new(1, 0),
                    value: UserCellValue::Opened(1),
                },
            ])
            .unwrap();
        field.solve();
        assert_eq!(field.opened_count(), 2);
        // Cell (2, 0) was inferred INF_MINE by Basic solver via the adjacent `1` count cell.
        assert_eq!(field.unknown_count(), 0);
        assert!(field.is_won());
        assert_all_invariants(&field);

        // Even with an isolated exterior mine that has never been inferred/flagged, opening all
        // safe cells wins (`4x1` with 2 mines: `(2, 0)` is flagged by count cell `1`, while `(3,
        // 0)` stays `UNKNOWN`).
        let mut with_unflagged_mine = MineField::with_mine_count(BoardConfig::new(4, 1, 2));
        with_unflagged_mine
            .set_cells([
                UserCell {
                    point: Point::new(0, 0),
                    value: UserCellValue::Opened(0),
                },
                UserCell {
                    point: Point::new(1, 0),
                    value: UserCellValue::Opened(1),
                },
            ])
            .unwrap();
        with_unflagged_mine
            .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
        assert_eq!(with_unflagged_mine.opened_count(), 2);
        assert_eq!(with_unflagged_mine.unknown_count(), 1);
        assert!(with_unflagged_mine.is_won());
        assert_all_invariants(&with_unflagged_mine);

        // Un-opened CLEARED cells do not count as won until opened.
        let mut pending_cleared = MineField::with_mine_count(BoardConfig::new(3, 1, 1));
        pending_cleared
            .set_cells([UserCell {
                point: Point::new(0, 0),
                value: UserCellValue::Opened(0),
            }])
            .unwrap();
        pending_cleared.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
        // (1, 0) was inferred CLEARED by basic_solve via the adjacent `0` cell, not opened yet.
        assert_eq!(pending_cleared.opened_count(), 1);
        assert_eq!(pending_cleared.unknown_count(), 1);
        assert!(!pending_cleared.is_won());

        // Without mine_count: won only when no Unknown or un-opened CLEARED cells remain.
        let mut unbounded = MineField::from_spec("1..\n");
        assert!(!unbounded.is_won());
        unbounded.update_with_spec("*10");
        assert!(unbounded.is_won());
        assert_all_invariants(&unbounded);

        // Interior walls reduce playable non-mine cells accurately.
        let mut walled = MineField::with_mine_count(BoardConfig::new(3, 1, 1));
        walled.update_with_spec("0@.");
        assert_eq!(walled.opened_count(), 1);
        assert_eq!(walled.unknown_count(), 1);
        assert_eq!(walled.wall_count(), 1);
        assert!(walled.is_won());
        assert_all_invariants(&walled);

        // Contradictory opened cells never report is_won.
        let mut invalid = MineField::with_mine_count(BoardConfig::new(2, 1, 1));
        invalid
            .set_cells([UserCell {
                point: Point::new(0, 0),
                value: UserCellValue::Opened(2),
            }])
            .unwrap();
        assert!(!invalid.is_won());
    }

    #[test]
    fn test_exterior_probability_and_exterior_cells() {
        // 4x2 board with `Opened(1)` at (0, 0) and 3 total mines:
        // Frontier unknowns touching (0, 0): {(1, 0), (0, 1), (1, 1)} (partition has 1 mine).
        // Exterior unknowns: {(2, 0), (3, 0), (2, 1), (3, 1)} (4 cells sharing 2 mines => 0.5).
        let mut field = MineField::with_mine_count(BoardConfig::new(4, 2, 3));
        field.update_with_spec("1");
        assert_eq!(field.exterior_probability(), CellProbability::NotCalculated);
        let expected_exterior = vec![
            Point::new(2, 0),
            Point::new(3, 0),
            Point::new(2, 1),
            Point::new(3, 1),
        ];
        assert_eq!(
            field.exterior_cells().collect::<Vec<_>>(),
            expected_exterior
        );

        assert!(field.calculate_probabilities());
        assert_eq!(field.exterior_probability(), CellProbability::Exact(0.5));
        assert_all_invariants(&field);

        // Revealing an opened cell covering the remaining exterior cells leaves zero exterior
        // cells, so exterior_cells() is empty and exterior_probability() returns NotCalculated even
        // after solving.
        field.update_with_spec("...2");
        assert_eq!(field.exterior_cells().next(), None);
        assert_eq!(field.exterior_probability(), CellProbability::NotCalculated);
        assert!(field.calculate_probabilities());
        assert_eq!(field.exterior_cells().next(), None);
        assert_eq!(field.exterior_probability(), CellProbability::NotCalculated);
        assert_all_invariants(&field);

        // Reverting (3, 0) back to Unknown rolls back `exterior_cursor` so exterior cells reappear.
        field.update_with_spec("..._");
        assert_eq!(
            field.exterior_cells().collect::<Vec<_>>(),
            vec![
                Point::new(2, 0),
                Point::new(3, 0),
                Point::new(2, 1),
                Point::new(3, 1)
            ]
        );
        assert!(field.calculate_probabilities());
        assert_eq!(field.exterior_probability(), CellProbability::Exact(0.5));
        assert_all_invariants(&field);

        // When no exterior cells exist on an exact-solved board from the start,
        // exterior_probability is NotCalculated rather than Exact(0.0).
        let mut no_ext = create_with_mine_count(".1.", 1);
        assert!(no_ext.calculate_probabilities());
        assert_eq!(no_ext.exterior_cells().next(), None);
        assert_eq!(
            no_ext.exterior_probability(),
            CellProbability::NotCalculated
        );
    }

    #[test]
    fn test_minefield_reset_and_error_atomicity() {
        let mut field = MineField::from_spec("1..\n...");
        assert!(field.calculate_probabilities());

        // Erroring reset leaves existing field intact.
        assert_eq!(
            field.reset(Some(7)),
            Err(SolverError::MineCountTooLarge {
                board_config: BoardConfig {
                    dimensions: Dimensions::new(3, 2),
                    mine_count: 7
                }
            })
        );
        assert_eq!(field.cell(Point::new(0, 0)).value, UserCellValue::Opened(1));
        assert_eq!(field.cell(Point::new(1, 0)).inferred, InferredValue::None);

        // Successful reset clears board, inferences, and probabilities while allowing reuse.
        field.reset(Some(1)).unwrap();
        assert_eq!(field.mine_count(), Some(1));
        assert_eq!(field.opened_count(), 0);
        assert_eq!(field.unknown_count(), 6);
        assert_eq!(field.wall_count(), 0);
        assert_eq!(
            field.cell_probability(Point::new(0, 0)),
            CellProbability::NotCalculated
        );

        field.update_with_spec("1..");
        assert!(field.solve_until_safe());
        assert_eq!(
            field.cell(Point::new(2, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::EndgameMineCount)
        );

        field.reset(None).unwrap();
        assert_eq!(field.mine_count(), None);
        assert!(!field.is_won());
    }

    #[test]
    fn test_solve_with_options_density_clamping_and_all_walls() {
        let mut clamped = MineField::from_spec(".1.1.");
        assert!(
            clamped
                .calculate_probabilities_with_options(SolveOptions::new().with_max_work(10_000))
                .is_complete()
        );

        // NaN defaults to 0.20, < 0.0 clamps to 0.0, and > 1.0 clamps to 1.0.
        assert!(
            clamped
                .calculate_probabilities_with_options(
                    SolveOptions::new()
                        .with_max_work(10_000)
                        .with_fallback_density(f64::NAN),
                )
                .is_complete()
        );
        assert!(matches!(
            clamped.cell_probability(Point::new(2, 0)),
            CellProbability::Estimated(p) if (p - 0.8).abs() < 1e-12
        ));
        assert!(
            clamped
                .calculate_probabilities_with_options(
                    SolveOptions::new()
                        .with_max_work(10_000)
                        .with_fallback_density(-5.0),
                )
                .is_complete()
        );
        assert!(matches!(
            clamped.cell_probability(Point::new(2, 0)),
            CellProbability::Estimated(p) if (p - 1.0).abs() < 1e-12
        ));
        assert!(
            clamped
                .calculate_probabilities_with_options(
                    SolveOptions::new()
                        .with_max_work(10_000)
                        .with_fallback_density(3.5),
                )
                .is_complete()
        );
        assert!(matches!(
            clamped.cell_probability(Point::new(0, 0)),
            CellProbability::Estimated(p) if (p - 1.0).abs() < 1e-12
        ));

        // Finite work limit interrupting solve returns `is_complete() == false` and
        // `was_interrupted() == true`.
        let mut tiny_budget = MineField::from_spec("1.1\n...\n1.1");
        let tiny_out =
            tiny_budget.calculate_probabilities_with_options(SolveOptions::new().with_max_work(20));
        assert!(!tiny_out.is_complete());
        assert!(tiny_out.was_interrupted());
        assert_eq!(tiny_out.remaining_work(), Some(0));
        assert!(!tiny_budget.cell_probability(Point::new(1, 0)).is_exact());
        assert!(
            tiny_budget
                .cell_probability(Point::new(1, 0))
                .is_calculated()
        );
        assert_eq!(CellProbability::NotCalculated.value(), None);
        assert!(!CellProbability::NotCalculated.is_calculated());
        assert!(!CellProbability::NotCalculated.is_exact());
        assert!(
            std::panic::catch_unwind(|| tiny_budget.cell_probability(Point::new(3, 0))).is_err()
        );

        // All-walls board has 0 playable cells and is immediately won with empty exterior.
        let mut all_walls = MineField::with_mine_count(BoardConfig::new(2, 2, 0));
        all_walls.update_with_spec("@@\n@@");
        assert_eq!(all_walls.wall_count(), 4);
        assert_eq!(all_walls.unknown_count(), 0);
        assert!(all_walls.is_won());
        assert!(all_walls.calculate_probabilities());
        assert_eq!(all_walls.exterior_cells().next(), None);
        assert_eq!(
            all_walls.exterior_probability(),
            CellProbability::NotCalculated
        );
    }

    #[test]
    fn test_solve_until_safe_global_impossible_and_u128_end_to_end() {
        // Global impossible fast path (`rem > part_unknowns` / `rem < ext_unknowns`):
        let mut impossible_ext = create_with_mine_count(".1.@.", 3);
        assert!(!impossible_ext.solve_until_safe());
        assert!(impossible_ext.inferred_safe_cells().next().is_none());

        // Contradictory partition not solvable by Basic or Subset (`Triad 1` forces `(2,1)=0`,
        // `Triad 2` forces `(4,2)=0`, yet `(3,1)=1` requires one of `{(2,1), (4,2)}` to be a mine)
        // returns false from solve_until_safe and yields no forced deductions.
        let mut unsatisfiable = create_with_mine_count(
            "1.1@@@@
             ...1@1@
             @1@@...
             @@@@1.1",
            3,
        );
        assert!(!unsatisfiable.solve_until_safe());
        assert!(unsatisfiable.calculate_probabilities());
        assert!(unsatisfiable.inferred_safe_cells().next().is_none());

        // End-to-end 71-member (> 64, u128) solvable frontier through MineField::solve_until_safe
        // and MineField::calculate_probabilities(): every `x % 3 == 2` cell is forced Safe
        // (Exact(0.0)), others 0.5.
        let width = 71usize;
        let spec = format!("mines: 24\n{}\n{}", "1".repeat(width), ".".repeat(width));
        let mut field = MineField::from_spec(&spec);
        // `solve_until_safe` stops cleanly as soon as Subset finds the first safe cell; then
        // `calculate_probabilities()` finishes the remaining `u128` frontier (71 opened > 64).
        assert!(field.solve_until_safe());
        assert!(field.inferred_safe_cells().next().is_some());
        assert!(field.calculate_probabilities());
        assert_eq!(field.inferred_safe_cells().count(), 23);
        for x in 0..width as u32 {
            let expected = if x % 3 == 2 { 0.0 } else { 0.5 };
            assert!(matches!(
                field.cell_probability(Point::new(x, 1)),
                CellProbability::Exact(p) if (p - expected).abs() < 1e-12
            ));
        }
    }

    #[test]
    fn test_explicit_solve_levels_no_auto_basic_and_logical_complete_phase() {
        // 1. Neither `create`, `update`, nor `set_cells` automatically runs `Basic` deductions,
        //    though immediate contradictions (`*1*`) are still recorded in `invalid_cells`.
        let mut field = MineField::from_spec("1..1\n....");
        assert!(field.inferred_safe_cells().next().is_none());
        assert!(field.inferred_mine_cells().next().is_none());
        assert_eq!(field.inference_stats().total(), 0);

        field.update_with_spec("...0");
        assert!(field.inferred_safe_cells().next().is_none());
        field
            .set_cell(UserCell {
                point: Point::new(0, 0),
                value: UserCellValue::Opened(0),
            })
            .unwrap();
        assert!(field.inferred_safe_cells().next().is_none());

        let invalid = MineField::from_spec("*1*");
        assert_eq!(
            invalid.invalid_cells().collect::<Vec<_>>(),
            vec![Point::new(1, 0)]
        );

        // 2. `.solve_depth(SolveDepth::Basic)` applies only basic single-cell deductions; `Pair`
        //    solves overlapping pair patterns (such as 1-2-1) without running `Complete` over
        //    remaining components (such as `.1.`).
        let mut only_121 = MineField::from_spec(
            "121@.1.
             ...@...",
        );
        assert!(
            only_121
                .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic))
                .is_complete()
        );
        assert_eq!(only_121.inference_stats().total(), 0);
        assert!(
            only_121
                .solve_with_options(
                    SolveOptions::new()
                        .with_solve_depth(SolveDepth::Pair)
                        .with_return_early(true),
                )
                .has_safe_cell()
        );
        assert_eq!(
            only_121.cell(Point::new(1, 1)).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
        assert_eq!(
            only_121.cell(Point::new(5, 0)).inferred,
            InferredValue::None
        );

        // `Pair` completes without solving 3-clue `1.1 / ... / @1@`, so `solve_depth(Pair)`
        // returns `true`, `solve_until_safe_depth(Pair)` returns `false`, and
        // `inference_stats().total()` == 0.
        let mut non_pair = MineField::from_spec(
            "1.1@.1.
             ...@...
             @1@@@@@",
        );
        assert!(
            non_pair
                .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair))
                .is_complete()
        );
        assert!(
            !non_pair
                .solve_with_options(
                    SolveOptions::new()
                        .with_solve_depth(SolveDepth::Pair)
                        .with_return_early(true),
                )
                .has_safe_cell()
        );
        assert_eq!(non_pair.inference_stats().total(), 0);

        // 3. `solve()` solves logically (including `1.1 / ... / @1@`) WITHOUT computing unforced
        //    probabilities (`cell_probability` remains `NotCalculated` on `.1.`), then a subsequent
        //    `calculate_probabilities()` reuses cached tallies (`PartitionCacheHits`).
        assert!(non_pair.solve());
        assert_eq!(
            non_pair.cell(Point::new(1, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Complex)
        );
        assert_eq!(
            non_pair.cell(Point::new(0, 1)).inferred,
            InferredValue::Safe(DifficultyLevel::Complex)
        );
        assert_eq!(
            non_pair.cell(Point::new(1, 1)).inferred,
            InferredValue::Mine(DifficultyLevel::Complex)
        );
        // Forced cells already report Exact(0.0)/Exact(1.0); unforced `.1.` cell stays
        // NotCalculated.
        assert_eq!(
            non_pair.cell_probability(Point::new(1, 0)),
            CellProbability::Exact(0.0)
        );
        assert_eq!(
            non_pair.cell_probability(Point::new(1, 1)),
            CellProbability::Exact(1.0)
        );
        assert_eq!(
            non_pair.cell_probability(Point::new(4, 0)),
            CellProbability::NotCalculated
        );
        assert_eq!(
            non_pair
                .metrics
                .activity(Activity::ProbabilityCalculation)
                .count(),
            0
        );

        let dfs_steps = non_pair.metrics.counter(Counter::PartitionSolveSteps);
        assert!(dfs_steps > 0);
        // Re-calling `solve()` is idempotent without re-running DFS.
        assert!(non_pair.solve());
        assert_eq!(
            non_pair.metrics.counter(Counter::PartitionSolveSteps),
            dfs_steps
        );

        // `calculate_probabilities()` populates probabilities and hits the cached partition stats.
        assert!(non_pair.calculate_probabilities());
        assert_eq!(
            non_pair.metrics.counter(Counter::PartitionSolveSteps),
            dfs_steps
        );
        assert!(non_pair.metrics.counter(Counter::PartitionCacheHits) >= 1);
        assert_eq!(
            non_pair.cell_probability(Point::new(4, 0)),
            CellProbability::Exact(0.2)
        );
    }

    #[test]
    fn test_solve_until_safe_level_caps_and_inference_stats_accounting() {
        // Basic-solvable opened cell `(0,0)=0` next to a `Complex` `1.1 / ... / @1@` partition:
        // `solve_until_safe_depth(SolveDepth::Basic)` stops after finding `Basic` safe cells and
        // leaves the right partition untouched.
        let mut capped = MineField::from_spec(
            "0.@1.1
             ..@...
             @@@@1@",
        );
        assert!(
            capped
                .solve_with_options(
                    SolveOptions::new()
                        .with_solve_depth(SolveDepth::Basic)
                        .with_return_early(true),
                )
                .has_safe_cell()
        );
        assert!(capped.partitions.is_empty());
        assert_eq!(capped.cell(Point::new(4, 0)).inferred, InferredValue::None);
        assert_eq!(
            capped.inference_stats().safe_count(DifficultyLevel::Basic),
            3
        );
        assert_eq!(capped.inference_stats().count(DifficultyLevel::Complex), 0);

        // Opening the Basic safe cells leaves only `1.1 / ... / @1@`. Both `Basic` and `Pair`
        // return `false`; `solve_until_safe()` solves it as `Complex` under `Fast` granularity.
        capped.update_with_spec("00\n00");
        assert!(
            !capped
                .solve_with_options(
                    SolveOptions::new()
                        .with_solve_depth(SolveDepth::Basic)
                        .with_return_early(true),
                )
                .has_safe_cell()
        );
        assert!(
            !capped
                .solve_with_options(
                    SolveOptions::new()
                        .with_solve_depth(SolveDepth::Pair)
                        .with_return_early(true),
                )
                .has_safe_cell()
        );
        // The 3 Basic-safe cells were confirmed as Opened(0), so stats stay at 3!
        assert_eq!(
            capped.inference_stats().safe_count(DifficultyLevel::Basic),
            3
        );

        assert!(capped.solve_until_safe());
        assert_eq!(
            capped.cell(Point::new(4, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Complex)
        );
        assert_eq!(
            capped.cell(Point::new(3, 1)).inferred,
            InferredValue::Safe(DifficultyLevel::Complex)
        );
        assert_eq!(
            capped.cell(Point::new(5, 1)).inferred,
            InferredValue::Safe(DifficultyLevel::Complex)
        );
        assert_eq!(
            capped.cell(Point::new(4, 1)).inferred,
            InferredValue::Mine(DifficultyLevel::Complex)
        );
        let stats = capped.inference_stats();
        assert_eq!(stats.safe_count(DifficultyLevel::Basic), 3);
        assert_eq!(stats.mine_count(DifficultyLevel::Basic), 0);
        assert_eq!(stats.safe_count(DifficultyLevel::Pair), 0);
        assert_eq!(stats.mine_count(DifficultyLevel::Pair), 0);
        assert_eq!(stats.safe_count(DifficultyLevel::Complex), 3);
        assert_eq!(stats.mine_count(DifficultyLevel::Complex), 1);
        assert_eq!(stats.total_safe(), 6);
        assert_eq!(stats.total_mines(), 1);
        assert_eq!(stats.total(), 7);

        // Confirming an inferred mine as `Mine` preserves its recorded stat.
        capped
            .set_cell(UserCell {
                point: Point::new(4, 1),
                value: UserCellValue::Mine,
            })
            .unwrap();
        assert_eq!(
            capped
                .inference_stats()
                .mine_count(DifficultyLevel::Complex),
            1
        );

        // Breaking edit reverting `(5,0)=1` to `Unknown` desolves `(4,1)=Complex Mine`
        // (confirmed as Mine) and `(4,0)/(3,1)/(5,1)=Complex Safe`, unrecording their stats!
        capped
            .set_cell(UserCell {
                point: Point::new(5, 0),
                value: UserCellValue::Unknown,
            })
            .unwrap();
        assert_eq!(
            capped
                .inference_stats()
                .safe_count(DifficultyLevel::Complex),
            0
        );
        assert_eq!(
            capped
                .inference_stats()
                .mine_count(DifficultyLevel::Complex),
            1
        );
        // Basic confirmations are still preserved.
        assert_eq!(
            capped.inference_stats().safe_count(DifficultyLevel::Basic),
            3
        );

        // `Pair` inferences are also accounted for in `InferenceStats`.
        let mut pair_stats = MineField::from_spec("121\n...");
        assert!(pair_stats.solve());
        assert!(
            pair_stats
                .inference_stats()
                .mine_count(DifficultyLevel::Pair)
                >= 1
        );
        assert_eq!(pair_stats.inference_stats().total(), 3);

        // Overwriting a Basic-inferred Mine consistently preserves it; overwriting it
        // inconsistently as Opened decrements its stat.
        let mut overwrite = MineField::from_spec("1.");
        assert!(overwrite.solve());
        assert_eq!(
            overwrite
                .inference_stats()
                .mine_count(DifficultyLevel::Basic),
            1
        );
        overwrite.update_with_spec(".0");
        assert_eq!(
            overwrite
                .inference_stats()
                .mine_count(DifficultyLevel::Basic),
            0
        );

        // Global deductions increment Global stats and unrecord cleanly when global_inferred is
        // cleared/reverted.
        let mut global = create_with_mine_count("..1\n..2\n12*", 2);
        assert!(global.solve_until_safe());
        assert_eq!(
            global
                .inference_stats()
                .safe_count(DifficultyLevel::MineCount),
            3
        );
        assert_eq!(
            global
                .inference_stats()
                .mine_count(DifficultyLevel::MineCount),
            1
        );
        global
            .set_cell(UserCell {
                point: Point::new(2, 0),
                value: UserCellValue::Unknown,
            })
            .unwrap();
        assert_eq!(global.inference_stats().total(), 0);

        // Reset clears InferenceStats completely.
        capped.reset(None).unwrap();
        assert_eq!(capped.inference_stats().total(), 0);
        assert_eq!(*capped.inference_stats(), InferenceStats::default());
    }

    #[test]
    fn test_solve_options_work_budget_timeout_and_reuse() {
        // 1. `Basic` respects `max_work`, stops cleanly between opened cells without dropping
        //    queued work, and prevents `Complete` from running until `basic_queue` finishes
        //    draining.
        let mut basic_chain = MineField::from_spec(
            "0...@121
             ....@...",
        );
        // (0,0)=0 pops (`1` work unit) and infers 3 neighbors (`3 * 2` work units) -> with
        // max_work = 1, the check immediately drops remaining_work to 0 while the cell finishes its
        // 3 neighbors, stopping cleanly before checking any additional cells or entering
        // `Complete`.
        let step1 = basic_chain.solve_with_options(
            SolveOptions::new()
                .with_solve_depth(SolveDepth::Basic)
                .with_max_work(1),
        );
        assert_eq!(step1.remaining_work(), Some(0));

        let mut blocked = MineField::from_spec(
            "0.@0.@1.1
             ..@..@...
             @@@@@@@1@",
        );
        // `max_work(0)` interrupts immediately before popping any `Basic` cell; `Complete` MUST
        // NOT enter `prepare_partition_solve` / `finish_partition_solve`, keeping `basic_queue`
        // intact so a subsequent call finishes cleanly!
        let halted = blocked.solve_with_options(SolveOptions::new().with_max_work(0));
        assert!(!halted.is_complete());
        assert!(halted.was_interrupted());
        assert!(!blocked.basic_queue.is_empty());
        assert!(blocked.partitions.is_empty());

        let finished = blocked.solve_with_options(SolveOptions::new().with_max_work(200));
        assert!(finished.is_complete());
        assert!(!finished.was_interrupted());
        assert!(finished.has_safe_cell());
        assert!(finished.remaining_work().unwrap() < 200);
        assert_eq!(
            blocked.cell(Point::new(7, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Complex)
        );

        // 2. Shared budget reuse across multiple calls via `remaining_options()`: `1.1/.../@1@` (7
        //    cells) solves before the larger `.1.1.` partition so `out1` exits early leaving
        //    `.1.1.` unsolved; `out2` (`calculate_probabilities`) then finishes the remaining
        //    partition using the remaining budget!
        let mut p1 = MineField::from_spec(
            "1.1@.1.1.
             ...@.....
             @1@@@@@@@",
        );
        let initial = SolveOptions::new()
            .with_max_work(2_000)
            .with_max_duration(Duration::from_secs(5))
            .with_return_early(true);
        let out1 = p1.solve_with_options(initial);
        assert!(out1.has_safe_cell());
        assert!(!out1.was_interrupted());
        let rem1 = out1.remaining_work().expect("max_work configured");
        assert!(rem1 < 2_000 && rem1 > 1_500);
        assert!(out1.remaining_duration().is_some());

        // Pass `out1.remaining_options()` to calculate probabilities on `p1` (solves `.1.1.`)!
        let out2 = p1.calculate_probabilities_with_options(out1.remaining_options());
        assert!(out2.is_complete());
        assert!(!out2.was_interrupted());
        let rem2 = out2.remaining_work().unwrap();
        assert!(rem2 < rem1);
        assert!(p1.cell_probability(Point::new(5, 0)).is_calculated());

        // Passing `out2.remaining_options()` (with `return_early` disabled for exhaustive solve) to
        // another board continues deducting from `rem2`.
        let mut p2 = MineField::from_spec("121\n...");
        let out3 = p2.solve_with_options(out2.remaining_options().with_return_early(false));
        assert!(out3.is_complete());
        assert!(out3.remaining_work().unwrap() < rem2);

        // 3. `_with_timeout` shortcuts with `Duration::ZERO` and ample duration:
        let mut timed = MineField::from_spec("121\n...");
        assert!(!timed.solve_until_safe_with_timeout(Duration::ZERO));
        assert!(!timed.solve_with_timeout(Duration::ZERO));
        assert!(!timed.calculate_probabilities_with_timeout(Duration::ZERO));
        assert!(timed.solve_until_safe_with_timeout(Duration::from_secs(5)));
        assert!(timed.calculate_probabilities_with_timeout(Duration::from_secs(5)));

        // 4. Multi-cell `Basic` interruption between opened cells preserves remaining cells in
        //    `basic_queue`.
        let mut two_zeros = MineField::from_spec(
            "0.@0.
             ..@..",
        );
        // Each `0` cell pops (1 work) and infers 3 neighbors (6 work) = 7 work total; with
        // `max_work(7)`, the first `0` finishes leaving remaining_work == 0, so the second `0`
        // waits in `basic_queue`.
        let partial = two_zeros.solve_with_options(
            SolveOptions::new()
                .with_solve_depth(SolveDepth::Basic)
                .with_max_work(7),
        );
        assert!(!partial.is_complete());
        assert!(partial.was_interrupted());
        assert!(partial.has_safe_cell());
        assert_eq!(partial.remaining_work(), Some(0));
        assert_eq!(
            two_zeros
                .inference_stats()
                .safe_count(DifficultyLevel::Basic),
            3
        );

        // Resuming `Basic` finishes the second `0` cell!
        let rest =
            two_zeros.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
        assert!(rest.is_complete());
        assert!(!rest.was_interrupted());
        assert_eq!(
            two_zeros
                .inference_stats()
                .safe_count(DifficultyLevel::Basic),
            6
        );

        // `Basic` never aborts early on safe cells under `solve_until_safe` / `return_early`:
        // it drains every Basic opened cell across the board while still stopping before
        // `Complete`.
        let mut full_basic_under_early = MineField::from_spec(
            "0.@0.@121
             ..@..@...",
        );
        let basic_wave = full_basic_under_early.solve_with_options(
            SolveOptions::new()
                .with_return_early(true)
                .with_max_work(500),
        );
        assert!(basic_wave.has_safe_cell());
        assert!(!basic_wave.is_complete());
        assert_eq!(
            full_basic_under_early
                .inference_stats()
                .safe_count(DifficultyLevel::Basic),
            6
        );
        assert_eq!(
            full_basic_under_early
                .inference_stats()
                .count(DifficultyLevel::Complex),
            0
        );
        // 5. `solve_until_safe_with_options` stops early without mutating `return_early()` in
        //    `remaining_options()`, and early exit during `Basic` when targeting `Pair` marks
        //    `is_complete() == false` until `Pair` actually completes.
        let mut early_pair = MineField::from_spec("0.@121\n..@...");
        let pair_early = early_pair.solve_with_options(
            SolveOptions::new()
                .with_solve_depth(SolveDepth::Pair)
                .with_return_early(true)
                .with_max_work(500),
        );
        assert!(pair_early.has_safe_cell());
        assert!(!pair_early.is_complete());
        assert!(pair_early.remaining_options().return_early());

        let chained =
            early_pair.solve_with_options(pair_early.remaining_options().with_return_early(false));
        assert!(chained.is_complete());
        let repeat_safe =
            early_pair.solve_with_options(chained.remaining_options().with_return_early(true));
        assert!(repeat_safe.has_safe_cell());
        assert!(repeat_safe.is_complete());

        let mut preserve_chain = MineField::from_spec(
            "0.@1.1@.1.
             ..@...@...
             @@@@1@@@@@",
        );
        let step_safe = preserve_chain.solve_with_options(
            SolveOptions::new()
                .with_return_early(true)
                .with_max_work(500),
        );
        assert!(step_safe.remaining_options().return_early());
        let exhaust = preserve_chain
            .solve_with_options(step_safe.remaining_options().with_return_early(false));
        assert!(exhaust.is_complete());
        assert_eq!(
            preserve_chain.cell(Point::new(4, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::Complex)
        );

        // 6. Zero-work / Duration::ZERO consistency: Uncached global deduction (`mines: 0`) and
        //    uncached probability calculation interrupt with `was_interrupted() == true` and 0 new
        //    inferences, while cached results return `was_interrupted() == false` and
        //    `is_complete() == true`.
        let mut ext_only = create_with_mine_count("...", 0);
        let ext_zero_work = ext_only.solve_with_options(SolveOptions::new().with_max_work(0));
        assert!(!ext_zero_work.is_complete());
        assert!(ext_zero_work.was_interrupted());
        assert!(!ext_zero_work.has_safe_cell());
        assert_eq!(ext_only.inference_stats().total(), 0);

        let mut blank = MineField::from_spec("...");
        let blank_zero_prob =
            blank.calculate_probabilities_with_options(SolveOptions::new().with_max_work(0));
        assert!(!blank_zero_prob.is_complete());
        assert!(blank_zero_prob.was_interrupted());
        assert_eq!(
            blank.cell_probability(Point::new(0, 0)),
            CellProbability::NotCalculated
        );

        // Cached logical solve (without cached probabilities) still interrupts uncached
        // `calculate_probabilities_with_options(with_max_work(0))`, then succeeds with zero budget
        // once `probabilities` are cached.
        let mut cached_field = MineField::from_spec("121\n...");
        assert!(cached_field.solve());
        let uncached_prob =
            cached_field.calculate_probabilities_with_options(SolveOptions::new().with_max_work(0));
        assert!(!uncached_prob.is_complete());
        assert!(uncached_prob.was_interrupted());
        let cached_logic =
            cached_field.solve_with_options(SolveOptions::new().with_max_duration(Duration::ZERO));
        assert!(cached_logic.is_complete());
        assert!(!cached_logic.was_interrupted());

        assert!(cached_field.calculate_probabilities());
        let cached_prob = cached_field.calculate_probabilities_with_options(
            SolveOptions::new()
                .with_max_work(0)
                .with_max_duration(Duration::ZERO),
        );
        assert!(cached_prob.is_complete());
        assert!(!cached_prob.was_interrupted());
    }

    #[test]
    fn test_pair_empty_cell_alone_checks_remaining_siblings() {
        // Pre-drain `S1=(2,1)=1` and `S2=(1,3)=1`, then open `C=(1,1)=1` whose unknowns
        // `{(1,2), (2,2)}` leave `cell_alone` empty against BOTH `S1` (`S1_alone={(3,2)}`) and
        // `S2` (`S2_alone={(2,3)}`). Neither inference changes `C`, so `solve_pair_pass` must
        // finish all siblings of `C` to deduce both `(3,2)` and `(2,3)`.
        let mut board = MineField::from_spec(
            "@@@@
             @.1@
             @...
             @1..",
        );
        // Before `C=(1,1)` opens, S1 touches (1,1),(1,2),(2,2),(3,2) and S2 touches
        // (1,2),(2,2),(2,3); Pair finds nothing and drains `subset_queue`.
        assert!(
            !board
                .solve_with_options(
                    SolveOptions::new()
                        .with_solve_depth(SolveDepth::Pair)
                        .with_return_early(true),
                )
                .has_safe_cell()
        );
        board.update_with_spec("@@@@\n@1");
        assert!(
            board
                .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair))
                .is_complete()
        );
        let mut safe: Vec<_> = board.inferred_safe_cells().collect();
        safe.sort();
        assert_eq!(safe, vec![Point::new(2, 3), Point::new(3, 2)]);
        assert_all_invariants(&board);
    }

    #[test]
    fn test_pair_ignores_identical_pairs_and_invalid_siblings() {
        // Identical unknown sets with diff == 0 make 0 inferences and must not report progress.
        let mut identical = MineField::from_spec("11\n..");
        assert!(
            !identical
                .solve_with_options(
                    SolveOptions::new()
                        .with_solve_depth(SolveDepth::Pair)
                        .with_return_early(true),
                )
                .has_safe_cell()
        );
        assert_eq!(identical.inference_stats().total(), 0);

        // If one sibling becomes locally invalid mid-pass after a safe/mine neighbor update,
        // `solve_pair_pass` skips that invalid sibling rather than computing bogus `diff`.
        let mut with_invalid = MineField::from_spec(
            "*11.
             *...",
        );
        // Run `solve_pair_pass` with only `(2,0)` queued (bypassing `Basic`, which would otherwise
        // clear `(1,0)`'s remaining <= 0 unknowns first).
        let c10 = with_invalid.cell_idx(Point::new(1, 0));
        let c20 = with_invalid.cell_idx(Point::new(2, 0));
        assert!(
            with_invalid.cells[c10]
                .value
                .is_invalid(with_invalid.cells[c10].neighbors)
        );
        with_invalid.subset_queue.push(&mut with_invalid.cells, c20);
        let outcome = with_invalid.solve_pair_pass(&mut SolveBudget::unlimited());
        assert!(!outcome.made_progress);
        assert_eq!(with_invalid.inference_stats().total(), 0);
        assert!(with_invalid.inferred_mine_cells().next().is_none());
    }

    #[test]
    fn test_pair_respects_work_and_duration_budgets() {
        let mut zero_work = MineField::from_spec("121\n...");
        assert!(
            zero_work
                .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic))
                .is_complete()
        );
        let halted = zero_work.solve_with_options(
            SolveOptions::new()
                .with_solve_depth(SolveDepth::Pair)
                .with_max_work(0),
        );
        assert!(!halted.is_complete());
        assert!(halted.was_interrupted());
        assert_eq!(zero_work.inference_stats().total(), 0);

        let resumed =
            zero_work.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        assert!(resumed.is_complete());
        assert!(!resumed.was_interrupted());
        assert_eq!(resumed.remaining_work(), None);
        assert_eq!(zero_work.inference_stats().total(), 3);

        let mut zero_dur = MineField::from_spec("121\n...");
        assert!(
            zero_dur
                .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic))
                .is_complete()
        );
        assert!(
            !zero_dur
                .solve_with_options(
                    SolveOptions::new()
                        .with_solve_depth(SolveDepth::Pair)
                        .with_max_duration(Duration::ZERO),
                )
                .is_complete()
        );
        assert_eq!(zero_dur.inference_stats().total(), 0);
    }

    #[test]
    fn test_pair_mines_reduction_and_corner_bounds() {
        // Pre-flagged mine `*` reduces `(1,0)=2` to `remaining_mines == 1` over `{(1,1),(2,1)}`,
        // matching `(2,0)=1` over `{(1,1),(2,1),(3,0),(3,1)}` so `Pair` clears `(3,0)` & `(3,1)`.
        let mut with_mine = MineField::from_spec(
            "*21.
             @...",
        );
        assert!(
            with_mine
                .solve_with_options(
                    SolveOptions::new()
                        .with_solve_depth(SolveDepth::Pair)
                        .with_return_early(true),
                )
                .has_safe_cell()
        );
        let mut safe: Vec<_> = with_mine.inferred_safe_cells().collect();
        safe.sort();
        assert_eq!(safe, vec![Point::new(3, 0), Point::new(3, 1)]);
        assert_all_invariants(&with_mine);

        // Corner/edge symmetric checks (top-left `(0,0)` & bottom-right `(3,1)` in `1221` +
        // rotated vertical `121`) exercise `cell_idx_from_center` negative & positive offsets near
        // grid borders without underflow/overflow.
        let mut h_1221 = MineField::from_spec("1221\n....");
        assert!(h_1221.solve());
        let mut mines: Vec<_> = h_1221.inferred_mine_cells().collect();
        mines.sort();
        assert_eq!(mines, vec![Point::new(1, 1), Point::new(2, 1)]);
        let mut h_safe: Vec<_> = h_1221.inferred_safe_cells().collect();
        h_safe.sort();
        assert_eq!(h_safe, vec![Point::new(0, 1), Point::new(3, 1)]);

        let mut br_vertical = MineField::from_spec(
            ".1
             .2
             .1",
        );
        assert!(br_vertical.solve());
        assert_eq!(
            br_vertical.inferred_safe_cells().collect::<Vec<_>>(),
            vec![Point::new(0, 1)]
        );
        let mut v_mines: Vec<_> = br_vertical.inferred_mine_cells().collect();
        v_mines.sort();
        assert_eq!(v_mines, vec![Point::new(0, 0), Point::new(0, 2)]);
        assert_all_invariants(&br_vertical);
    }

    #[test]
    fn test_triple_cell_constraint_solve() {
        let mut field = MineField::from_spec(
            "01.
             12.
             ...",
        );
        assert!(
            field
                .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair))
                .is_complete()
        );
        assert!(!field.has_inferred_cells());
        assert!(!field.has_inferred_safe_cells());
        assert!(!field.has_inferred_mine_cells());

        // Fast granularity groups 3-cell deductions under `Complex`.
        let mut fast = field.clone();
        assert!(fast.solve());
        assert_eq!(
            fast.cell(Point::new(2, 2)).inferred,
            InferredValue::Safe(DifficultyLevel::Complex)
        );

        // Detailed granularity classifies `C - S1 - S2` as `TripleLinear`.
        let outcome = field.solve_with_options(
            SolveOptions::new().with_level_granularity(LevelGranularity::Detailed),
        );
        assert!(outcome.is_complete());
        assert!(field.has_inferred_cells());
        assert!(field.has_inferred_safe_cells());
        assert!(!field.has_inferred_mine_cells());
        assert_eq!(
            field.cell(Point::new(2, 2)).inferred,
            InferredValue::Safe(DifficultyLevel::TripleLinear)
        );
        assert_eq!(
            field
                .inference_stats()
                .safe_count(DifficultyLevel::TripleLinear),
            1
        );
        assert_all_invariants(&field);

        // `TripleLinear` Role 2 (`C - S1 - S2` deducing safe cells in `S1 \ C` outside hub `C`):
        // Hub `C=(0,1)=3` covers `{(0,0), (1,0), (1,1), (0,2), (1,2)}`; `S1=(2,0)=1` covers
        // `{(1,0), (1,1), (3,0), (3,1)}` and `S2=(0,3)=1` covers `{(0,2), (1,2)}`, so `C - S1 - S2`
        // = `(0,0) - {(3,0),(3,1)} = 1`, forcing `(0,0)=Mine` and `{(3,0),(3,1)}=Safe`.
        let mut role2 = MineField::from_spec(
            "..1.
             3.@.
             ..@@
             1@@@",
        );
        assert!(
            role2
                .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair))
                .is_complete()
        );
        assert!(!role2.has_inferred_cells());
        assert!(
            role2
                .solve_with_options(
                    SolveOptions::new().with_level_granularity(LevelGranularity::Detailed)
                )
                .is_complete()
        );
        // `(0,0)` is Mine (touching hub C) while `(3,0)` & `(3,1)` are Safe (outside hub C,
        // deduced via `S1=(2,0)` Role 2!).
        assert_eq!(
            role2.cell(Point::new(0, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::TripleLinear)
        );
        assert_eq!(
            role2.cell(Point::new(3, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::TripleLinear)
        );
        assert_eq!(
            role2.cell(Point::new(3, 1)).inferred,
            InferredValue::Safe(DifficultyLevel::TripleLinear)
        );
        assert_all_invariants(&role2);

        // Coupled 3-cycle (`TripleCoupled`): pairwise 1-cell overlaps only, parity deduction not
        // solvable by `Pair` or `C - S1 - S2`:
        //   E2=(0,1)=1: {u=(1,0), x=(0,2)}
        //   E3=(2,1)=1: {u=(1,0), y=(2,2)}
        //   E1=(1,3)=2: {x=(0,2), y=(2,2), z=(1,4)}
        //   => E1 - E2 - E3 gives `z - 2*u = 0`, forcing u=Safe, z=Safe, x=Mine, y=Mine.
        let mut coupled_cycle = MineField::from_spec(
            "@.@
             1@1
             .@.
             @2@
             @.@",
        );
        assert!(
            coupled_cycle
                .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair))
                .is_complete()
        );
        assert!(!coupled_cycle.has_inferred_cells());
        assert!(
            coupled_cycle
                .solve_with_options(
                    SolveOptions::new().with_level_granularity(LevelGranularity::Detailed)
                )
                .is_complete()
        );
        assert_eq!(
            coupled_cycle.cell(Point::new(1, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::TripleCoupled)
        );
        assert_eq!(
            coupled_cycle.cell(Point::new(1, 4)).inferred,
            InferredValue::Safe(DifficultyLevel::TripleCoupled)
        );
        assert_eq!(
            coupled_cycle.cell(Point::new(0, 2)).inferred,
            InferredValue::Mine(DifficultyLevel::TripleCoupled)
        );
        assert_eq!(
            coupled_cycle.cell(Point::new(2, 2)).inferred,
            InferredValue::Mine(DifficultyLevel::TripleCoupled)
        );
        assert_all_invariants(&coupled_cycle);

        // Cascade inside Detailed: `TripleLinear` deduces `(2,2)=Safe`, which immediately reduces
        // `(3,3)=1` to deduce `(4,3)=Mine` at `DifficultyLevel::Basic`!
        let mut cascade = MineField::from_spec(
            "01.@@
             12.@@
             ...@@
             @@@1.",
        );
        assert!(
            cascade
                .solve_with_options(
                    SolveOptions::new().with_level_granularity(LevelGranularity::Detailed)
                )
                .is_complete()
        );
        assert_eq!(
            cascade.cell(Point::new(2, 2)).inferred,
            InferredValue::Safe(DifficultyLevel::TripleLinear)
        );
        assert_eq!(
            cascade.cell(Point::new(4, 3)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );
        assert_all_invariants(&cascade);
        assert!(
            cascade
                .inference_stats()
                .wave_count(DifficultyLevel::TripleLinear)
                >= 1
        );
        assert!(cascade.inference_stats().wave_count(DifficultyLevel::Basic) >= 1);
        assert!(cascade.inference_stats().total_waves() >= 2);
        assert_eq!(
            cascade.inference_stats().peak_level(),
            Some(DifficultyLevel::TripleLinear)
        );
        assert!(cascade.inference_stats().difficulty_score(12) > 0.0);

        // 1-step `Contradiction` under `LevelGranularity::Detailed`:
        // 4 clues that cannot be solved by Pair, TripleLinear, or TripleCoupled, yet assuming
        // `(2,0)=Safe` triggers a `Basic` contradiction across the 4-clue chain.
        let mut contradiction = MineField::from_spec(
            "@@.@@
             @.2.@
             1@@@1
             @.1.@",
        );
        assert!(
            contradiction
                .solve_with_options(
                    SolveOptions::new().with_level_granularity(LevelGranularity::Detailed)
                )
                .is_complete()
        );
        assert_eq!(
            contradiction.cell(Point::new(2, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Contradiction)
        );
        assert_eq!(
            contradiction
                .inference_stats()
                .wave_count(DifficultyLevel::Contradiction),
            1
        );
        assert_eq!(
            contradiction.inference_stats().peak_level(),
            Some(DifficultyLevel::Contradiction)
        );
        assert_all_invariants(&contradiction);

        // True 4-clue deduction (`Complex` even under `LevelGranularity::Detailed`):
        // Hub `(2,1)=3` covers three disjoint `1`-pairs plus `(3,2)`, forcing `(3,2)=Safe`.
        let mut quad = MineField::from_spec(
            "1.@.1
             @.3.@
             @...@
             @1@.@",
        );
        assert!(
            quad.solve_with_options(
                SolveOptions::new().with_level_granularity(LevelGranularity::Detailed)
            )
            .is_complete()
        );
        assert_eq!(
            quad.cell(Point::new(3, 2)).inferred,
            InferredValue::Safe(DifficultyLevel::Complex)
        );
        assert_all_invariants(&quad);
    }

    #[test]
    fn test_has_inferred_cells_queries() {
        // Unsolved ambiguous board reports no inferences.
        let mut ambiguous = MineField::from_spec("1.\n..");
        assert!(ambiguous.solve());
        assert!(!ambiguous.has_inferred_safe_cells());
        assert!(!ambiguous.has_inferred_mine_cells());
        assert!(!ambiguous.has_inferred_cells());

        // Mine-only deduction sets `has_inferred_mine_cells` and `has_inferred_cells` only.
        let mut mine_only = MineField::from_spec("1.\n@@");
        assert!(mine_only.solve());
        assert!(!mine_only.has_inferred_safe_cells());
        assert!(mine_only.has_inferred_mine_cells());
        assert!(mine_only.has_inferred_cells());
        // Confirming the flagged mine clears pending inferred mine queries.
        mine_only
            .set_cell(crate::Cell {
                point: Point::new(1, 0),
                value: UserCellValue::Mine,
            })
            .unwrap();
        assert!(!mine_only.has_inferred_mine_cells());
        assert!(!mine_only.has_inferred_cells());
        assert_all_invariants(&mine_only);

        // Safe-only deduction sets `has_inferred_safe_cells` and `has_inferred_cells` only.
        let mut safe_only = MineField::from_spec("0.");
        assert!(safe_only.solve());
        assert!(safe_only.has_inferred_safe_cells());
        assert!(!safe_only.has_inferred_mine_cells());
        assert!(safe_only.has_inferred_cells());
        // Opening the deduced safe cell clears pending inferred safe queries.
        safe_only
            .set_cell(crate::Cell {
                point: Point::new(1, 0),
                value: UserCellValue::Opened(0),
            })
            .unwrap();
        assert!(!safe_only.has_inferred_safe_cells());
        assert!(!safe_only.has_inferred_cells());
        assert_all_invariants(&safe_only);

        // Both safe and mine inferences (including Pair deductions) are reported and reverted
        // cleanly on conflicting edits.
        let mut both = MineField::from_spec("121\n...");
        assert!(both.solve());
        assert!(both.has_inferred_safe_cells());
        assert!(both.has_inferred_mine_cells());
        assert!(both.has_inferred_cells());
        both.set_cell(crate::Cell {
            point: Point::new(0, 0),
            value: UserCellValue::Unknown,
        })
        .unwrap();
        assert!(!both.has_inferred_safe_cells());
        assert!(both.solve());
        assert!(!both.has_inferred_cells());
        assert_all_invariants(&both);
    }

    #[test]
    fn test_solve_options_with_solve_depth() {
        // Multi-tier board separated by walls:
        // - Top-left (x=0..2): `1.` with `@` below infers (1,0) Mine at `Basic` only (no safe
        //   cell).
        // - Middle (x=3..6): `121 / ...` requires `Pair` (none at `Basic`).
        // - Right (x=7..10): `1.1 / ... / @1@` requires `Complete` (none at `Basic`/`Pair`).
        let mut field = MineField::from_spec(
            "1.@121@1.1\n\
             @@@...@...\n\
             @@@@@@@@1@",
        );
        // Step 1: `Basic` deduces (1,0) Mine and stops before touching `121` or `1.1`.
        let step_basic = field.solve_with_options(
            SolveOptions::new()
                .with_solve_depth(SolveDepth::Basic)
                .with_max_work(10_000),
        );
        assert!(step_basic.is_complete());
        assert!(!step_basic.has_safe_cell());
        assert_eq!(
            step_basic.remaining_options().solve_depth(),
            SolveDepth::Basic
        );
        assert!(field.has_inferred_mine_cells());
        assert!(!field.has_inferred_safe_cells());
        assert_eq!(
            field.cell(Point::new(1, 0)).inferred,
            InferredValue::Mine(DifficultyLevel::Basic)
        );
        assert_eq!(field.cell(Point::new(4, 1)).inferred, InferredValue::None);

        // Even `solve_until_safe_with_options` respects `SolveDepth::Pair` and stops before
        // `Complete` solves `1.1`.
        let mut pair_capped = MineField::from_spec("1.1\n...\n@1@");
        let pair_out = pair_capped.solve_with_options(
            SolveOptions::new()
                .with_solve_depth(SolveDepth::Pair)
                .with_return_early(true),
        );
        assert!(pair_out.is_complete());
        assert!(!pair_out.has_safe_cell());
        assert!(!pair_capped.has_inferred_cells());

        // Advancing with `solve_until_safe_with_options` at `Pair` stops early once `121` yields
        // a safe cell (before exhausting remaining `Pair` checks and before `Complete` touches
        // `1.1`); finishing with `solve_with_options` at `Pair` completes `Pair` across the board.
        let step_pair_until_safe = field.solve_with_options(
            SolveOptions::new()
                .with_solve_depth(SolveDepth::Pair)
                .with_return_early(true),
        );
        assert!(!step_pair_until_safe.is_complete());
        assert!(step_pair_until_safe.has_safe_cell());
        let step_pair_complete =
            field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
        assert!(step_pair_complete.is_complete());
        assert!(step_pair_complete.has_safe_cell());
        assert_eq!(
            field.cell(Point::new(4, 1)).inferred,
            InferredValue::Safe(DifficultyLevel::Basic)
        );
        assert_eq!(field.cell(Point::new(8, 0)).inferred, InferredValue::None);

        // `Complete` with `Detailed` finishes `1.1` as well.
        let step_complete = field.solve_with_options(
            SolveOptions::new()
                .with_solve_depth(SolveDepth::Complete)
                .with_level_granularity(LevelGranularity::Detailed),
        );
        assert!(step_complete.is_complete());
        assert_eq!(
            field.cell(Point::new(8, 0)).inferred,
            InferredValue::Safe(DifficultyLevel::TripleCoupled)
        );
        assert_all_invariants(&field);

        // `calculate_probabilities_with_options` ignores `with_solve_depth(Basic)`.
        let mut prob_field = MineField::from_spec("121\n...");
        let prob_out = prob_field.calculate_probabilities_with_options(
            SolveOptions::new().with_solve_depth(SolveDepth::Basic),
        );
        assert!(prob_out.is_complete());
        assert!(prob_field.has_inferred_safe_cells());
        assert_eq!(
            prob_field.cell_probability(Point::new(1, 1)),
            CellProbability::Exact(0.0)
        );
    }

    #[test]
    fn test_global_excess_mines_and_detailed_vs_fast_randomized_soundness() {
        // 1. Excess user-flagged mines (`known_mine_count > total_mines`, `remaining_mines < 0`)
        //    leaves uncertain probabilities as `NotCalculated` without panicking.
        let mut excess = create_with_mine_count("*.*.\n.1..", 1);
        assert!(excess.solve());
        assert!(excess.calculate_probabilities());
        assert_eq!(
            excess.cell_probability(Point::new(3, 0)),
            CellProbability::NotCalculated
        );
        assert_eq!(
            excess.exterior_probability(),
            CellProbability::NotCalculated
        );
        assert_all_invariants(&excess);

        // 2. Differential property check across 60 seeded boards: `Detailed` and `Fast` deduce the
        //    exact same safe and mine sets, and every deduction is 100% sound against ground truth.
        let mut game = Game::empty(Dimensions::new(12, 8));
        for seed in 0..60u64 {
            let start = Point::new((seed as u32) % 12, ((seed >> 4) as u32) % 8);
            game.reset_random(20, StartConstraint::ZeroRegion(start), seed)
                .unwrap();
            game.expand_points([start]);
            for _ in 0..10 {
                let mut fast = game.mine_field().clone();
                let mut detailed = game.mine_field().clone();
                assert!(fast.solve());
                assert!(
                    detailed
                        .solve_with_options(
                            SolveOptions::new().with_level_granularity(LevelGranularity::Detailed),
                        )
                        .is_complete()
                );

                let mut fast_safe: Vec<_> = fast.inferred_safe_cells().collect();
                let mut det_safe: Vec<_> = detailed.inferred_safe_cells().collect();
                fast_safe.sort_unstable();
                det_safe.sort_unstable();
                assert_eq!(fast_safe, det_safe);

                let mut fast_mines: Vec<_> = fast.inferred_mine_cells().collect();
                let mut det_mines: Vec<_> = detailed.inferred_mine_cells().collect();
                fast_mines.sort_unstable();
                det_mines.sort_unstable();
                assert_eq!(fast_mines, det_mines);
                assert_eq!(
                    fast.inference_stats().total(),
                    detailed.inference_stats().total()
                );

                for &pt in &det_safe {
                    assert!(!game.board().is_mine(pt));
                }
                for &pt in &det_mines {
                    assert!(game.board().is_mine(pt));
                }
                assert_all_invariants(&fast);
                assert_all_invariants(&detailed);

                if det_safe.is_empty() {
                    break;
                }
                game.expand_points(det_safe);
            }
        }
    }
    #[test]
    fn test_hint_probabilistic_and_inferred_safe() {
        let mut field = MineField::from_spec(
            "mines: 2
             ...
             ..1",
        );

        // With max_work(0), best_guess_fast falls back to row-major frontier.
        let zero_work = field
            .hint_with_options(
                HintOptions::easiest().with_solve_options(SolveOptions::new().with_max_work(0)),
            )
            .expect("should fall back to guess");
        assert_eq!(zero_work.point(), Point { x: 1, y: 0 });
        assert!(!zero_work.is_logical());

        // Default hint() calculates probabilities on ambiguous board and picks safer cell.
        let mut field = MineField::from_spec(
            "mines: 2
             ....
             ...1",
        );
        let best = field.hint().expect("a cell to be hinted");
        assert_eq!(best.point(), Point { x: 0, y: 0 });
        assert!(!best.is_logical());
        assert_eq!(
            best.probability(),
            Some(field.cell_probability(best.point()))
        );

        let mut solved = MineField::from_spec(
            "mines: 1
             0...",
        );
        assert!(solved.solve_until_safe());
        assert_eq!(
            solved.best_guess_fast_with_predicate(|_| true),
            Some(Point { x: 1, y: 0 })
        );
        assert_eq!(
            solved.best_guess_fast_with_predicate(|pt| pt.x > 1),
            Some(Point { x: 2, y: 0 })
        );
    }

    #[test]
    fn test_hint_handles_cascades_multi_partition_levels_and_options() {
        // 1. Pair -> Basic cascade: `1-2-1` on `(0,0)-(2,0)` infers mines at `(0,1)` and `(2,1)` at
        //    Pair, which unlocks `(3,1)` via Basic on `(3,0)=1`. Even after `solve()` caches
        //    `Safe(Basic)` on `(3,1)`, `hint()` reports `Pair` as the unlocking level.
        let mut cascade = MineField::from_spec(
            "1211
             ....",
        );
        assert!(cascade.solve());
        let hint = cascade.hint().expect("cascade safe cell");
        assert_eq!(hint.level(), Some(DifficultyLevel::Pair));

        // 2. Two independent components: Pair vs Basic. Basic always wins under `None`/`Local`.
        let mut mixed = MineField::from_spec(
            "121@*1.
             ...@...",
        );
        assert!(mixed.solve());
        let hint = mixed.hint().expect("basic deduction exists");
        assert_eq!(hint.level(), Some(DifficultyLevel::Basic));
        assert_eq!(hint.point(), Point::new(6, 0));

        // 3. Ambiguous board falls back to `Probabilistic`.
        let mut ambiguous = MineField::from_spec("1.\n..");
        let guess = ambiguous.hint().expect("probabilistic fallback");
        assert!(!guess.is_logical());
        assert!(guess.mines().is_empty());

        // 4. `hint_with_options` and `hint_with_timeout`.
        let mut field = MineField::from_spec("*1.");
        let work_zero = field
            .hint_with_options(
                HintOptions::easiest().with_solve_options(SolveOptions::new().with_max_work(0)),
            )
            .expect("fallback on max_work(0)");
        assert!(!work_zero.is_logical());
        assert_eq!(
            field.hint_with_timeout(Duration::from_secs(1)),
            Some(Hint::Open {
                point: Point::new(2, 0),
                mines: Vec::new(),
                kind: HintKind::Logical(DifficultyLevel::Basic),
            })
        );
    }

    #[test]
    fn test_sample_board_exact_uniform_and_constraints() {
        let mut field = MineField::from_spec(
            "mines: 3
             1@..
             *...
             ...1",
        );
        let mut distinct = std::collections::HashSet::new();
        for seed in 1..=64u64 {
            let board = field.sample_board(seed).unwrap();
            assert_eq!(board.dimensions(), field.dimensions());
            assert_eq!(board.mine_count(), 3);
            assert!(board.is_wall(Point::new(1, 0)));
            assert!(board.is_mine(Point::new(0, 1)));
            assert_eq!(board.cell_value(Point::new(0, 0)), UserCellValue::Opened(1));
            assert_eq!(board.cell_value(Point::new(3, 2)), UserCellValue::Opened(1));
            let mines: Vec<Point> = board.mines().collect();
            distinct.insert(mines);
        }
        assert!(distinct.len() > 5);

        // Without global mine_count, still produces valid boards honoring clues and density.
        let mut open_field = MineField::from_spec(
            "1..
             ...",
        );
        let board = open_field
            .sample_board_with_options(
                SolveOptions::new()
                    .with_max_duration(Duration::from_secs(1))
                    .with_fallback_density(0.25),
                42u64,
            )
            .unwrap();
        assert_eq!(board.cell_value(Point::new(0, 0)), UserCellValue::Opened(1));
    }

    #[test]
    fn test_sample_board_errors_and_oversized_heuristic_fallback() {
        let mut invalid = MineField::from_spec("*1*");
        assert_eq!(invalid.sample_board(1u64), Err(SolverError::Unsatisfiable));

        let mut impossible_count = MineField::from_spec(
            "mines: 0
             1.",
        );
        assert_eq!(
            impossible_count.sample_board(1u64),
            Err(SolverError::Unsatisfiable)
        );

        let mut timed_out = MineField::from_spec("1..\n...");
        assert_eq!(
            timed_out.sample_board_with_options(SolveOptions::new().with_max_work(0), 1u64),
            Err(SolverError::BudgetExhausted)
        );

        // Oversized (>128 cell) partition falls back to randomized heuristic backtracking.
        let width = 131usize;
        let spec = format!("mines: 44\n{}\n{}", "1".repeat(width), ".".repeat(width));
        let mut big = MineField::from_spec(&spec);
        let board = big
            .sample_board_with_timeout(Duration::from_secs(2), 99u64)
            .unwrap();
        assert_eq!(board.mine_count(), 44);
        for x in 0..width as u32 {
            assert_eq!(board.cell_value(Point::new(x, 0)), UserCellValue::Opened(1));
        }

        // Runaway 4-4-4 lattice interrupts exact partition solving at 70% of work budget,
        // yet the reserved 30% allows heuristic fallback to succeed cleanly.
        let mut runaway = MineField::from_spec(
            ".......
             .4.4.4.
             .......
             .4.4.4.
             .......",
        );
        let runaway_board = runaway
            .sample_board_with_options(SolveOptions::new().with_max_work(5_000), 17u64)
            .unwrap();
        for (x, y) in [(1, 1), (3, 1), (5, 1), (1, 3), (3, 3), (5, 3)] {
            assert_eq!(
                runaway_board.cell_value(Point::new(x, y)),
                UserCellValue::Opened(4)
            );
        }
    }

    #[test]
    fn test_sample_board_with_partition_forced_mines() {
        let mut field = MineField::from_spec(
            "mines: 99
             12..101.......................
             .3331013......................
             12.11112......................
             01111.12......................
             00012211.2....................
             1111.10113....................
             2.222312.3....................
             ...1..........................
             ..21122.......................
             ..1001........................
             ..1112........................
             ..............................
             ..............................
             ..............................
             ..............................
             ..............................",
        );
        let board = field
            .sample_board_with_timeout(Duration::from_millis(150), 1u64)
            .unwrap();
        assert_eq!(board.mine_count(), 99);
        for pt in field.dimensions().points() {
            if let UserCellValue::Opened(n) = field.cell(pt).value {
                assert_eq!(board.cell_value(pt), UserCellValue::Opened(n));
            }
        }
    }

    #[test]
    fn test_pattern_difficulty_scoring_nuances() {
        let solve_effort = |spec: &str| {
            let mut field = MineField::from_spec(spec);
            let outcome = field.solve_with_options(
                SolveOptions::new().with_level_granularity(LevelGranularity::Detailed),
            );
            assert!(outcome.is_complete());
            (
                field.inference_stats().total_effort_hundredths() as f64 / 100.0,
                *field.inference_stats(),
            )
        };

        // Pair sub-patterns: straight unreduced (1.00) < corner (1.35) == reduced (1.35)
        // < triangle (1.55) < hole (1.65) < reduced triangle T4 (1.90).
        let (straight_score, _) = solve_effort(
            "@121@
             .....",
        );
        let (corner_score, _) = solve_effort(
            "11.
             ...",
        );
        let (reduced_score, _) = solve_effort(
            "@*22@
             .....",
        );
        let (triangle_score, _) = solve_effort(
            "1..
             .1.
             ...",
        );
        let (hole_score, _) = solve_effort(
            "1.1
             @..",
        );
        let (t4_score, _) = solve_effort(
            "1.*
             .2.
             ...",
        );

        assert_eq!(straight_score, 1.00);
        assert_eq!(corner_score, 1.35);
        assert_eq!(reduced_score, 1.35);
        assert_eq!(triangle_score, 1.55);
        assert_eq!(hole_score, 1.65);
        assert_eq!(t4_score, 1.90);
        assert!(straight_score < corner_score);
        assert!(corner_score < triangle_score);
        assert!(triangle_score < hole_score);
        assert!(hole_score < t4_score);

        // TripleLinear sub-patterns: collinear (3.50) < non-collinear T-shape (5.50)
        // < reduced non-collinear T-shape (6.75).
        let (triple_linear_collinear, linear_stats) = solve_effort(
            "1.3.1
             .....",
        );
        let (triple_linear_t, t_stats) = solve_effort(
            "01.
             12.
             ...",
        );
        let (triple_linear_t_reduced, t_reduced_stats) = solve_effort(
            "*2.
             23.
             ...",
        );
        assert!(linear_stats.safe_count(DifficultyLevel::TripleLinear) > 0);
        assert!(t_stats.safe_count(DifficultyLevel::TripleLinear) > 0);
        assert!(t_reduced_stats.safe_count(DifficultyLevel::TripleLinear) > 0);
        assert!(triple_linear_collinear < triple_linear_t);
        assert_eq!(triple_linear_t, 5.5);
        assert_eq!(triple_linear_t_reduced, 6.75);

        // Complex waves: a multi-cell dependency chain scores strictly higher than a short
        // 1-2 cell Complex wave due to the committed-cell chain bonus.
        let (short_complex_score, short_complex_stats) = solve_effort(
            "1.@.1
             @.3.@
             @...@
             @1@.@",
        );
        let (chain_complex_score, chain_complex_stats) = solve_effort(
            "1...1@@@@@
             @.3.@@@@@@
             @...@@@@@@
             @1@@1@@1@@
             @@@@....@@
             @@@@@.3.@@
             @@@@1...1@
             @@@@@@@@@@",
        );
        assert!(short_complex_stats.safe_count(DifficultyLevel::Complex) > 0);
        assert!(
            chain_complex_stats.safe_count(DifficultyLevel::Complex)
                + chain_complex_stats.mine_count(DifficultyLevel::Complex)
                > 2
        );
        assert!(short_complex_score < chain_complex_score);
    }

    #[test]
    fn test_solve_until_safe_detailed_level_ordered_across_partitions() {
        // Smaller partition requires `Complex`, while larger partition yields a `TripleLinear`
        // safe cell. Under `Detailed` + `return_early`, the solver must find the `TripleLinear`
        // safe cell first without prematurely recording or committing `Complex`.
        let mut field = MineField::from_spec(
            "1.@.1@1.3.1
             @.3.@@.....
             @...@
             @1@.@",
        );
        let outcome = field.solve_with_options(
            SolveOptions::new()
                .with_return_early(true)
                .with_level_granularity(LevelGranularity::Detailed),
        );
        assert!(outcome.has_safe_cell());
        assert!(
            field
                .inference_stats()
                .safe_count(DifficultyLevel::TripleLinear)
                > 0
        );
        assert_eq!(field.inference_stats().count(DifficultyLevel::Complex), 0);
    }
}
