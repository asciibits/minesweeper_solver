//! Core Minesweeper solver state and partition orchestration.
use cell::{UserCell, UserCellValue};
use grid::Point;
use std::{
    cmp::max,
    error::Error,
    fmt::{self, Display},
};

#[cfg(test)]
use std::collections::HashMap;

#[cfg(test)]
use crate::solver::cell::{CellFlags, NeighborSets};
use crate::{
    InferredValue,
    solver::{
        cell::{
            BoardCell, Cell, CellIdx, CellValue, FlagMask, GuardedQueue, IndexedCell,
            IndexedCellValue, cell_idx, coordinates, create_grid_with_border,
            reset_grid_with_border,
        },
        metrics::{Activity, Counter, Extremum, Metrics},
        partition::{Partition, PartitionId, PartitionMap, PartitionSolveOutcome},
        probability::populate_exact_probabilities,
    },
};

mod bitset;
pub(crate) mod board;
pub(crate) mod cell;
#[cfg(any(test, feature = "debug"))]
mod display;
pub(crate) mod game;
pub(crate) mod grid;
mod hunt;
mod metrics;
mod partition;
mod priority_queue;
mod probability;
mod utils;

pub use board::Board;
pub use hunt::{BoardHunter, HuntConfig, HuntCriteria, HuntedBoard};
pub use probability::{CellProbability, FrontierCell};

/// Represents the current visible state of an in-progress Minesweeper game, along with deduced
/// safe/mine cells and calculated probabilities.
///
/// # Optimal Usage
///
/// Updating cells via [`MineField::set_cell`], [`MineField::set_cells`], or [`MineField::update`]
/// immediately performs fast single-clue deductions, populating [`MineField::inferred_safe_cells`]
/// and [`MineField::inferred_mine_cells`].
///
/// - **When probabilities are not needed:** Drain [`MineField::inferred_safe_cells`] first; only
///   call [`MineField::solve_until_safe`] when empty. It stops as soon as a frontier region yields
///   a safe move and skips computing probability distributions.
/// - **When probabilities are needed (e.g., to pick the safest guess):** Call [`MineField::solve`]
///   (or [`MineField::solve_with_step_limit`] to bound search work), then read
///   [`MineField::frontier_cells`] (sorted safest-first), [`MineField::exterior_probability`], or
///   [`MineField::cell_probability`].
///
/// ```
/// use minesweeper_solver::MineField;
///
/// let mut field = MineField::with_mine_count(3, 2, 1).unwrap();
/// field.update("1..\n...");
///
/// // 1. Try fast deductions without probabilities first:
/// if field.inferred_safe_cells().next().is_none() && !field.solve_until_safe() {
///     // 2. Stuck: compute probabilities to rank uncertain frontier and exterior cells:
///     field.solve();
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
/// reverting cells back to [`CellValue::Unknown`](crate::CellValue::Unknown)), recomputing affected
/// deductions automatically while preserving unrelated regions. However, it is optimized for normal
/// progressive gameplay where [`CellValue::Unknown`](crate::CellValue::Unknown) cells transition
/// consistently with current inferences (`InferredValue::Safe` → `Opened`, `InferredValue::Mine` →
/// `Mine`); editing opened clues or setting values inconsistent with existing inferences clears
/// cached deductions in that connected component and performs extra recomputation.
///
/// # Invalid Boards
///
/// Contradictory clues or unsatisfiable mine counts do not error or panic: locally impossible clues
/// are recorded in [`MineField::invalid_cells`] (causing [`MineField::is_won`] to return `false`),
/// and globally unsatisfiable boards leave uncertain cell probabilities as
/// [`CellProbability::NotCalculated`]. Later edits that resolve the contradiction automatically
/// clear those entries from [`MineField::invalid_cells`].
///
/// # Mine Count
///
/// - **When `mine_count` is provided** (via [`MineField::with_mine_count`] or
///   [`MineField::reset`]): The solver uses the remaining global mine count to deduce forced safe
///   or mine cells across disjoint frontier and exterior regions (e.g. endgames), computes exact
///   probabilities ([`CellProbability::Exact`]) when all regions finish within solver limits (or
///   falls back to remaining mine density as [`CellProbability::Estimated`] otherwise), and treats
///   opening every non-mine cell as won ([`MineField::is_won`]).
/// - **When `mine_count` is omitted (`None`)** (via [`MineField::new`] or [`MineField::create`]):
///   Deductions rely only on local/connected clue regions, exterior unknowns cannot be deduced, and
///   probabilities requiring mine-count weighting are returned as [`CellProbability::Estimated`]
///   using a fallback mine density prior (`0.20` by default, or the density passed to
///   [`MineField::solve_with_step_limit_and_density`]). [`MineField::is_won`] requires all unknown
///   cells to be resolved (and no pending safe inferences remaining).
#[derive(Debug, Clone)]
pub struct MineField {
    /// Width of the board in cells, including the shared border column of `WALL` cells (`width +
    /// 1`).
    width_with_border: u32,
    /// Height of the board in cells, including the top and bottom border rows of `WALL` cells
    /// (`height + 2`).
    height_with_border: u32,
    /// Precomputed signed index offsets for all 8 compass neighbors (`NW..SE`).
    neighbor_offsets: [i32; 8],
    /// Total number of mines on the board.
    mine_count: Option<u32>,
    /// Row-major contiguous array of packed 8-byte per-cell state (neighbor masks, partition ID,
    /// value, flags).
    cells: Box<[Cell]>,
    /// Number of interior cells currently in an opened (`0..=8`) state.
    opened_count: u32,
    /// Number of interior cells currently in [`CellValue::UNKNOWN`] state.
    unknown_count: u32,
    /// Number of interior cells currently in `MINE` or `FLAGGED` state.
    known_mine_count: u32,
    /// Number of interior cells currently set to `WALL`.
    wall_count: u32,
    /// Active board partitions keyed by [`PartitionId`].
    partitions: PartitionMap,
    /// Next unique ID to assign to a newly walked partition.
    next_partition_id: PartitionId,
    /// User-supplied cell updates waiting to be applied by [`MineField::index_pending`].
    pending: Vec<IndexedCellValue>,
    /// Queue of opened (or formerly opened) cells whose breaking changes require inferences in
    /// their connected components to be reset.
    desolved_queue: GuardedQueue<{ FlagMask::DESOLVE_FLAG.mask() }>,
    /// Reusable scratch buffer used by [`MineField::process_desolved`] (lazily allocated on first
    /// desolve).
    desolve_buf: Vec<CellIdx>,
    /// Reusable BFS buffers used by [`MineField::partition`] to collect partition members.
    partition_opened_buf: Vec<CellIdx>,
    partition_unknown_buf: Vec<CellIdx>,
    /// Reusable buffer for ordering partitions by size without per-solve heap allocations.
    partition_order_buf: Vec<(u16, PartitionId)>,
    /// Queue of cells (typically satisfying [`CellValue::is_opened`]) whose neighbors may have
    /// become trivially solvable; non-open cells forwarded from `desolved_queue` are skipped for
    /// solving and forwarded to `pending_partition_queue`.
    solved_queue: GuardedQueue<{ FlagMask::SOLVED_QUEUE.mask() }>,
    /// Queue of opened or unknown cells whose connected frontier needs to be partitioned,
    /// repartitioned, or reset to unpartitioned.
    pending_partition_queue: GuardedQueue<{ FlagMask::PENDING_PARTITION.mask() }>,
    /// Performance and step counters recorded during solving.
    metrics: Metrics,
    /// Deduced safe (`CLEARED`) cell indices kept up to date across solve passes.
    cleared_cells: Vec<CellIdx>,
    /// Deduced mine (`FLAGGED`) cell indices kept up to date across solve passes.
    flagged_cells: Vec<CellIdx>,
    /// Whether `cleared_cells` / `flagged_cells` contain stale entries awaiting compaction.
    dirty_cleared: bool,
    dirty_flagged: bool,
    /// Subset of inferred cells deduced via global `mine_count` rather than local/partition rules.
    global_inferred: Vec<CellIdx>,
    /// Memoized calculated probabilities and frontier ordering for the current board state.
    ///
    /// Acts as the authoritative validity gate for per-partition [`Partition::probabilities`]
    /// caches: when `None`, queries return `NotCalculated` even if surviving partitions still hold
    /// older boxed slices from a prior solve.
    probabilities: Option<ProbabilityCache>,
    /// Contradictory opened clue cells currently present on the board.
    invalid_cells: Vec<CellIdx>,
    /// Monotonic bordered-grid cursor pointing to the first row-major exterior `UNKNOWN` cell
    /// (or `interior_end()` when none remain).
    exterior_cursor: CellIdx,
}

#[derive(Debug, Clone)]
struct ProbabilityCache {
    summary: PartitionSolveSummary,
    fallback_density_bits: Option<u64>,
    exterior_probability: CellProbability,
    frontier: Vec<FrontierCell>,
}

const MAX_SIZE: u32 = u32::MAX >> 9;
const DEFAULT_MINE_DENSITY: f64 = 0.20;

fn normalize_fallback_density(density: f64) -> f64 {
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
    /// All cells are initialized to [`crate::CellValue::Unknown`].
    ///
    /// # Errors
    ///
    /// * Returns [`SolverError::AreaTooSmall`] if `width == 0` or `height == 0`.
    /// * Returns [`SolverError::AreaTooLarge`] if the bordered cell count exceeds the solver's
    ///   supported grid limit.
    pub fn new(width: u32, height: u32) -> Result<MineField, SolverError> {
        Self::new_helper(width, height, None)
    }

    /// Creates a new [`MineField`] with the given dimensions and total `mine_count`.
    ///
    /// All cells are initialized to [`crate::CellValue::Unknown`].
    ///
    /// # Errors
    ///
    /// * Returns [`SolverError::AreaTooSmall`] if `width == 0` or `height == 0`.
    /// * Returns [`SolverError::AreaTooLarge`] if the bordered cell count exceeds the solver's
    ///   supported grid limit.
    /// * Returns [`SolverError::MineCountTooLarge`] if `mine_count > width * height`.
    pub fn with_mine_count(
        width: u32,
        height: u32,
        mine_count: u32,
    ) -> Result<MineField, SolverError> {
        Self::new_helper(width, height, Some(mine_count))
    }
    /// Validates board dimensions (accounting for border `WALL` padding) and optional `mine_count`.
    pub(super) fn validate_config(
        width: u32,
        height: u32,
        mine_count: Option<u32>,
    ) -> Result<(), SolverError> {
        let area = (width as usize).saturating_mul(height as usize);
        // Area with room for WALL cells on the top, bottom, left, plus 1 extra for last cell's SE
        let border_area = ((width as usize) + 1)
            .saturating_mul((height as usize) + 2)
            .saturating_add(1);
        if border_area > MAX_SIZE as usize {
            return Err(SolverError::AreaTooLarge { width, height });
        }
        if area == 0 {
            return Err(SolverError::AreaTooSmall);
        }
        if let Some(mine_count) = mine_count
            && mine_count as usize > area
        {
            return Err(SolverError::MineCountTooLarge {
                mine_count,
                width,
                height,
            });
        }
        Ok(())
    }

    fn new_helper(
        width: u32,
        height: u32,
        mine_count: Option<u32>,
    ) -> Result<MineField, SolverError> {
        Self::validate_config(width, height, mine_count)?;
        let area = (width as usize) * (height as usize);
        let perimeter = (width as usize + height as usize) * 2;

        let cells = create_grid_with_border(width, height);

        let width_with_border = width + 1;
        let field = MineField {
            // make room for a set of WALL cells between rows
            width_with_border,
            // make room for a set of WALL cells above and below the interior cells
            height_with_border: height + 2,
            neighbor_offsets: CellIdx::neighbor_offsets(width_with_border),
            mine_count,
            cells,
            opened_count: 0,
            unknown_count: area as u32,
            known_mine_count: 0,
            wall_count: 0,
            partitions: PartitionMap::with_capacity(16),
            next_partition_id: PartitionId::ONE,
            pending: Vec::with_capacity(area / 4),
            desolved_queue: GuardedQueue::with_capacity(0),
            desolve_buf: Vec::new(),
            partition_opened_buf: Vec::new(),
            partition_unknown_buf: Vec::new(),
            partition_order_buf: Vec::new(),
            solved_queue: GuardedQueue::with_capacity(perimeter),
            pending_partition_queue: GuardedQueue::with_capacity(area / 4),
            metrics: Metrics::default(),
            cleared_cells: Vec::with_capacity(perimeter / 2),
            flagged_cells: Vec::new(),
            dirty_cleared: false,
            dirty_flagged: false,
            global_inferred: Vec::new(),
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
        let width = self.width();
        let height = self.height();
        let area = (width as usize) * (height as usize);
        if let Some(mine_count) = mine_count
            && mine_count as usize > area
        {
            return Err(SolverError::MineCountTooLarge {
                mine_count,
                width,
                height,
            });
        }

        reset_grid_with_border(&mut self.cells, width, height);
        self.mine_count = mine_count;
        self.opened_count = 0;
        self.unknown_count = area as u32;
        self.known_mine_count = 0;
        self.wall_count = 0;
        self.partitions.clear();
        self.next_partition_id = PartitionId::ONE;
        self.pending.clear();
        self.desolved_queue.clear();
        self.desolve_buf.clear();
        self.partition_opened_buf.clear();
        self.partition_unknown_buf.clear();
        self.partition_order_buf.clear();
        self.solved_queue.clear();
        self.pending_partition_queue.clear();
        self.metrics = Metrics::default();
        self.cleared_cells.clear();
        self.flagged_cells.clear();
        self.dirty_cleared = false;
        self.dirty_flagged = false;
        self.global_inferred.clear();
        self.probabilities = None;
        self.invalid_cells.clear();
        self.exterior_cursor = CellIdx::from(self.width_with_border + 1);
        Ok(())
    }

    /// Creates a new [`MineField`] with dimensions inferred from `field_spec` and populates its
    /// initial cells (see the [specification format](crate#specification-format)).
    ///
    /// Dimensions are determined by the maximum `x + 1` and `y + 1` coordinates encountered across
    /// all grid rows in `field_spec` (including `'.'` and `' '`). If the first non-empty line is
    /// `mines: <N>`, the field is configured with total mine count `N`.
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
    /// let field = MineField::create(
    ///     ".1*.
    ///      ...1",
    /// );
    /// assert_eq!(field.width(), 4);
    /// assert_eq!(field.height(), 2);
    /// assert_eq!(field.mine_count(), None);
    /// assert_eq!(field.cell(Point { x: 1, y: 0 }).value, CellValue::Opened(1));
    /// assert_eq!(field.cell(Point { x: 2, y: 0 }).value, CellValue::Mine);
    /// assert_eq!(field.cell(Point { x: 3, y: 1 }).value, CellValue::Opened(1));
    ///
    /// // Specify total board mines with a `mines: <N>` header line:
    /// let counted = MineField::create(
    ///     "mines: 2
    ///      .1..
    ///      ....",
    /// );
    /// assert_eq!(counted.mine_count(), Some(2));
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if:
    /// - A `mines:` header cannot be parsed as a `u32`.
    /// - `field_spec` contains any character outside `'0'..='8'`, `'*'`, `'x'`, `'#'`, `'_'`,
    ///   `'@'`, `'.'`, `' '`, or `'\n'`.
    /// - The parsed board dimensions or `mines:` count fail [`MineField::new`] /
    ///   [`MineField::with_mine_count`] validation (e.g., an empty grid or `mine_count > width *
    ///   height`).
    #[track_caller]
    pub fn create(field_spec: &str) -> MineField {
        let (mine_count, grid_spec) = Self::split_spec_mine_count(field_spec);
        Self::create_helper(mine_count, grid_spec)
    }

    #[track_caller]
    fn create_helper(mine_count: Option<u32>, grid_spec: &str) -> MineField {
        let (width, height, cell_iter) = Self::cells_and_size_from_spec(grid_spec);

        let mut field = MineField::new_helper(width, height, mine_count).unwrap();
        for cell in cell_iter {
            field.pending.push(IndexedCellValue {
                idx: field.cell_idx(cell.point),
                value: cell.value.into(),
            });
        }
        field.basic_solve();

        field
    }

    /// Returns the width of the board in cells.
    #[inline]
    pub fn width(&self) -> u32 {
        self.width_with_border - 1
    }

    /// Returns the height of the board in cells.
    #[inline]
    pub fn height(&self) -> u32 {
        self.height_with_border - 2
    }

    /// Returns the total number of mines on the board.
    #[inline]
    pub fn mine_count(&self) -> Option<u32> {
        self.mine_count
    }

    /// Returns the number of currently opened clue cells on the board.
    #[inline]
    pub fn opened_count(&self) -> u32 {
        self.opened_count
    }

    /// Returns the number of remaining unresolved [`CellValue::Unknown`](crate::CellValue::Unknown)
    /// cells on the board (excluding cells already inferred safe or mine).
    #[inline]
    pub fn unknown_count(&self) -> u32 {
        self.unknown_count
    }

    /// Returns `true` if the board has no invalid clues and every safe cell has been opened (or,
    /// when [`MineField::mine_count`] is unset, no unknown or un-opened safe cells remain).
    #[inline]
    pub fn is_won(&self) -> bool {
        if !self.invalid_cells.is_empty() {
            return false;
        }
        match self.mine_count {
            Some(mines) => {
                self.opened_count + mines + self.wall_count == self.width() * self.height()
            }
            None => self.unknown_count == 0 && self.cleared_cells.is_empty(),
        }
    }

    /// Returns the [`crate::BoardCell`] at the given coordinate `p`.
    ///
    /// # Panics
    ///
    /// Panics if `p.x >= self.width()` or `p.y >= self.height()`.
    #[track_caller]
    pub fn cell(&self, p: Point) -> BoardCell {
        assert!(p.x < self.width());
        assert!(p.y < self.height());
        BoardCell::from_cell_value(p, self.cells[self.cell_idx(p)].value)
    }

    /// Applies a batch of cell updates to an existing [`MineField`] using an ASCII `field_spec`
    /// (see the [specification format](crate#specification-format)).
    ///
    /// Cells marked `'.'` or `' '` are left untouched, while `'_'`, `'x'`, and `'#'` reset cells to
    /// [`crate::CellValue::Unknown`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{MineField, Point, CellValue};
    /// let mut field = MineField::create(
    ///     "1..1
    ///      ....",
    /// );
    ///
    /// // Reveal (1, 0) as Opened(2) and flag (2, 1) as a Mine, leaving all '.' cells untouched:
    /// field.update(
    ///     ".2
    ///      ..*",
    /// );
    /// assert_eq!(field.cell(Point { x: 0, y: 0 }).value, CellValue::Opened(1));
    /// assert_eq!(field.cell(Point { x: 1, y: 0 }).value, CellValue::Opened(2));
    /// assert_eq!(field.cell(Point { x: 2, y: 1 }).value, CellValue::Mine);
    ///
    /// // Revert (1, 0) back to CellValue::Unknown using '_':
    /// field.update("._");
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
    pub fn update(&mut self, field_spec: &str) {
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
                cell.point.x < self.width() && cell.point.y < self.height(),
                "Coordinates ({}, {}) out of bounds for {}x{} field",
                cell.point.x,
                cell.point.y,
                self.width(),
                self.height()
            );
            self.pending.push(IndexedCellValue {
                idx: self.cell_idx(cell.point),
                value: cell.value.into(),
            });
        }
        self.basic_solve();
    }

    /// Updates the board with the given [`crate::Cell`] and triggers a solver pass.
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

    /// Updates a batch of [`crate::Cell`]s and runs a single solver pass after all updates are
    /// applied.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{Cell, CellValue, InferredValue, MineField, Point};
    /// let mut field = MineField::new(3, 1).unwrap();
    /// field
    ///     .set_cells([
    ///         Cell { point: Point::new(0, 0), value: CellValue::Mine },
    ///         Cell { point: Point::new(1, 0), value: CellValue::Opened(1) },
    ///     ])
    ///     .unwrap();
    /// assert_eq!(field.cell(Point::new(2, 0)).inferred, InferredValue::Safe);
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
            if cell.point.x >= self.width() || cell.point.y >= self.height() {
                self.pending.truncate(prev_len);
                return Err(SolverError::CoordinatesOutOfBounds {
                    p: cell.point,
                    width: self.width(),
                    height: self.height(),
                });
            }
            if let UserCellValue::Opened(count) = cell.value
                && count > 8
            {
                self.pending.truncate(prev_len);
                return Err(SolverError::InvalidOpenedCount {
                    p: cell.point,
                    count,
                });
            }
            self.pending.push(IndexedCellValue {
                idx: self.cell_idx(cell.point),
                value: cell.value.into(),
            });
        }

        self.basic_solve();
        Ok(())
    }

    /// Iterates over every cell in row-major order as a [`crate::BoardCell`]. For fast access to
    /// deduced or contradictory cells, refer to [`MineField::inferred_safe_cells`],
    /// [`MineField::inferred_mine_cells`], and [`MineField::invalid_cells`].
    pub fn cells(&self) -> impl Iterator<Item = BoardCell> + use<'_> {
        (0..self.height()).flat_map(move |y| {
            (0..self.width()).map(move |x| {
                let point = Point { x, y };
                let idx = self.cell_idx(point);
                BoardCell::from_cell_value(point, self.cells[idx].value)
            })
        })
    }

    /// Returns an iterator over unknown [`Point`] coordinates currently deduced as safe
    /// ([`InferredValue::Safe`]).
    pub fn inferred_safe_cells(&self) -> impl Iterator<Item = Point> + use<'_> {
        self.cleared_cells
            .iter()
            .filter(|&&idx| self.cells[idx].value == CellValue::CLEARED)
            .map(|&idx| self.coordinates(idx))
    }

    /// Returns an iterator over unknown [`Point`] coordinates currently deduced as mines
    /// ([`InferredValue::Mine`]).
    pub fn inferred_mine_cells(&self) -> impl Iterator<Item = Point> + use<'_> {
        self.flagged_cells
            .iter()
            .filter(|&&idx| self.cells[idx].value == CellValue::FLAGGED)
            .map(|&idx| self.coordinates(idx))
    }

    /// Returns an iterator over contradictory opened clue [`Point`] coordinates currently on the
    /// board.
    pub fn invalid_cells(&self) -> impl Iterator<Item = Point> + use<'_> {
        self.invalid_cells
            .iter()
            .filter(|&&idx| {
                let cell = self.cells[idx];
                cell.value.is_opened() && cell.value.is_invalid(cell.neighbors)
            })
            .map(|&idx| self.coordinates(idx))
    }

    /// Returns the calculated or trivial mine probability for the cell at `p`.
    ///
    /// - Known or inferred mines (`CellValue::Mine` / [`InferredValue::Mine`]) return `Exact(1.0)`.
    /// - Opened clues, inferred safe cells ([`InferredValue::Safe`]), and walls return
    ///   `Exact(0.0)`.
    /// - Un-inferred `Unknown` cells return `NotCalculated` until [`MineField::solve`] (or
    ///   [`MineField::solve_with_step_limit`]) is called, and return to `NotCalculated` after any
    ///   board-modifying update.
    ///
    /// # Panics
    ///
    /// Panics if `p` is outside `0..self.width()` or `0..self.height()`.
    #[track_caller]
    pub fn cell_probability(&self, p: Point) -> CellProbability {
        assert!(p.x < self.width());
        assert!(p.y < self.height());
        let idx = self.cell_idx(p);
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
        if cell.partition_id == PartitionId::ZERO {
            return prob_cache.exterior_probability;
        }
        self.partitions
            .get(&cell.partition_id)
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
    /// (cells not adjacent to any opened clue).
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
    /// adjacent to any opened clue). All yielded cells share [`MineField::exterior_probability`].
    pub fn exterior_cells(&self) -> impl Iterator<Item = Point> + use<'_> {
        InteriorUnknownIter {
            field: self,
            offset: self.exterior_cursor,
            end: self.interior_end(),
            wants_frontier: false,
        }
    }

    /// Returns an iterator over all currently `Unknown` frontier cells (cells adjacent to at least
    /// one opened clue).
    ///
    /// When probabilities have been calculated via [`MineField::solve`] (or
    /// [`MineField::solve_with_step_limit`]), entries are yielded in ascending mine probability
    /// order (safest first, with ties broken deterministically by grid position). Before solving or
    /// after a board update, entries are yielded in row-major order carrying
    /// [`CellProbability::NotCalculated`].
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

    /// Incrementally searches unresolved frontier regions (smallest first) until at least one safe
    /// cell is deduced (accessible via [`MineField::inferred_safe_cells`]), without computing
    /// probabilities. Falls back to exact global [`MineField::mine_count`] deductions if needed.
    ///
    /// Returns `true` if at least one safe cell inference is available after solving.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{InferredValue, MineField, Point};
    /// // Coupled 1-2 pattern requires multi-cell constraint solving to deduce (1, 1) as safe:
    /// let mut field = MineField::create("121\n...");
    /// assert!(field.solve_until_safe());
    /// assert_eq!(field.cell(Point::new(1, 1)).inferred, InferredValue::Safe);
    /// ```
    pub fn solve_until_safe(&mut self) -> bool {
        if self.inferred_safe_cells().next().is_some() {
            return true;
        }
        if let Some(cache) = &self.probabilities
            && self.pending_partition_queue.is_empty()
            && cache.summary.interrupted == 0
        {
            return false;
        }

        self.invalidate_probabilities();
        self.prepare_partition_solve();

        let mut ordered = std::mem::take(&mut self.partition_order_buf);
        ordered.clear();
        ordered.extend(
            self.partitions
                .iter()
                .filter(|(_, p)| !p.stats().is_some_and(|s| s.is_complete()))
                .map(|(pid, p)| (p.len(), pid)),
        );
        ordered.sort_unstable();

        let mut partitions = std::mem::take(&mut self.partitions);
        let mut remaining_steps = u64::MAX;
        let mut summary = PartitionSolveSummary::default();
        let mut found_cleared = false;

        for &(_, pid) in &ordered {
            let p = partitions.get_mut(&pid).unwrap();
            found_cleared |= self.solve_partition_entry(p, &mut remaining_steps, &mut summary);
            if found_cleared {
                break;
            }
        }

        self.partitions = partitions;
        ordered.clear();
        self.partition_order_buf = ordered;

        if !found_cleared && let Some(total_mines) = self.mine_count {
            let part_unknowns: usize = self
                .partitions
                .values()
                .map(|p| p.unknown_count(&self.cells))
                .sum();
            let ext_unknowns = (self.unknown_count as usize).saturating_sub(part_unknowns);
            let rem = total_mines as i64 - self.known_mine_count as i64;
            let global_impossible = rem > part_unknowns as i64 && rem < ext_unknowns as i64;
            if !global_impossible {
                let t_global = self.metrics.start_timer();
                found_cleared = self.populate_global_outcome(DEFAULT_MINE_DENSITY, None);
                self.metrics
                    .record_duration(Activity::GlobalDeduction, t_global);
            }
        }

        self.finish_partition_solve();
        found_cleared || self.inferred_safe_cells().next().is_some()
    }

    /// Exhaustively solves all remaining unknown frontier regions, marks forced safe/mine cells,
    /// and populates cell mine probabilities.
    ///
    /// Returns `true` if every region completed exhaustively, or `false` if any exceeded the
    /// solver's component size limit (`128` members).
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{CellProbability, MineField, Point};
    /// let mut field = MineField::create(".1.");
    /// assert!(field.solve());
    /// assert_eq!(field.cell_probability(Point::new(0, 0)), CellProbability::Exact(0.5));
    /// assert_eq!(field.cell_probability(Point::new(2, 0)), CellProbability::Exact(0.5));
    /// ```
    pub fn solve(&mut self) -> bool {
        self.solve_with_step_limit_and_density(u64::MAX, DEFAULT_MINE_DENSITY)
    }

    /// Like [`MineField::solve`], but bounds search work to a total `max_steps` budget, using the
    /// default 20% density prior if density fallback is needed without a known
    /// [`MineField::mine_count`].
    ///
    /// Returns `true` when every region completed exhaustively, or `false` if the step limit or
    /// size limit prevented an exhaustive solve.
    pub fn solve_with_step_limit(&mut self, max_steps: u64) -> bool {
        self.solve_with_step_limit_and_density(max_steps, DEFAULT_MINE_DENSITY)
    }

    /// Like [`MineField::solve_with_step_limit`], using `fallback_density` (clamped to
    /// `0.0..=1.0`, defaulting to `0.20` if `NaN`) when [`MineField::mine_count`] is `None`.
    pub fn solve_with_step_limit_and_density(
        &mut self,
        max_steps: u64,
        fallback_density: f64,
    ) -> bool {
        self.solve_with_step_limit_and_density_summary(max_steps, fallback_density)
            .is_complete()
    }

    #[cfg(test)]
    fn solve_with_step_limit_summary(&mut self, max_steps: u64) -> PartitionSolveSummary {
        self.solve_with_step_limit_and_density_summary(max_steps, DEFAULT_MINE_DENSITY)
    }

    fn invalidate_probabilities(&mut self) {
        self.probabilities = None;
    }

    fn prepare_partition_solve(&mut self) {
        if !self.global_inferred.is_empty() {
            self.clear_global_inferred();
            self.process_desolved();
            self.process_solved();
        }
        if !self.pending_partition_queue.is_empty() {
            let t = self.metrics.start_timer();
            self.partition();
            self.metrics.record_duration(Activity::Partition, t);
        }
    }

    fn finish_partition_solve(&mut self) {
        // Brute-force and global deductions have already settled all frontier/global inferences;
        // clear any opened cells pushed onto `solved_queue` during deductions.
        while let Some(idx) = self.solved_queue.pop_keep_mask() {
            self.solved_queue.clear_mask(&mut self.cells, idx);
        }
        self.compact_inferred_lists();
        self.advance_exterior_cursor();
    }

    fn solve_with_step_limit_and_density_summary(
        &mut self,
        max_steps: u64,
        fallback_density: f64,
    ) -> PartitionSolveSummary {
        let normalized_density = normalize_fallback_density(fallback_density);
        if let Some(cache) = &self.probabilities
            && self.pending_partition_queue.is_empty()
            && cache.summary.interrupted == 0
            && cache
                .fallback_density_bits
                .is_none_or(|bits| bits == normalized_density.to_bits())
        {
            self.metrics.inc(Counter::ProbabilityCacheHits);
            return cache.summary;
        }

        self.prepare_partition_solve();

        let mut remaining_steps = max_steps;
        let mut summary = PartitionSolveSummary::default();

        if max_steps < u64::MAX && self.partitions.len() > 1 {
            let mut ordered = std::mem::take(&mut self.partition_order_buf);
            ordered.clear();
            ordered.extend(self.partitions.iter().map(|(pid, p)| (p.len(), pid)));
            ordered.sort_unstable();

            let mut partitions = std::mem::take(&mut self.partitions);
            for &(_, pid) in &ordered {
                let p = partitions.get_mut(&pid).unwrap();
                self.solve_partition_entry(p, &mut remaining_steps, &mut summary);
            }
            self.partitions = partitions;
            ordered.clear();
            self.partition_order_buf = ordered;
        } else {
            let mut partitions = std::mem::take(&mut self.partitions);
            for p in partitions.values_mut() {
                self.solve_partition_entry(p, &mut remaining_steps, &mut summary);
            }
            self.partitions = partitions;
        }

        let t_prob = self.metrics.start_timer();
        self.populate_global_outcome(normalized_density, Some(summary));
        self.metrics
            .record_duration(Activity::ProbabilityCalculation, t_prob);
        self.finish_partition_solve();
        summary
    }

    /// Solves partition `p` within `remaining_steps`, decrementing `remaining_steps`, applying any
    /// forced cells to the board, and updating `summary` on interruption/size skip. Returns `true`
    /// if a cell transitioned to `CLEARED`.
    fn solve_partition_entry(
        &mut self,
        p: &mut Partition,
        remaining_steps: &mut u64,
        summary: &mut PartitionSolveSummary,
    ) -> bool {
        let was_cached = p.stats().is_some_and(|s| s.is_complete());
        let part_len = p.len();
        let t = (!was_cached && *remaining_steps > 0).then(|| self.metrics.start_timer());
        let (outcome, steps_used) = p.solve_with_step_limit(
            &self.cells,
            &self.neighbor_offsets,
            self.width_with_border,
            *remaining_steps,
        );
        if was_cached {
            self.metrics.inc(Counter::PartitionCacheHits);
        } else if matches!(outcome, PartitionSolveOutcome::TooLarge) {
            self.metrics.inc(Counter::PartitionsSkippedTooLarge);
        } else if let Some(timer) = t {
            self.metrics.record_partition_solve(
                part_len,
                timer,
                steps_used,
                matches!(outcome, PartitionSolveOutcome::Solved(_)),
            );
        }

        *remaining_steps = remaining_steps.saturating_sub(steps_used);

        match outcome {
            PartitionSolveOutcome::Solved(solve) => {
                let mut found_cleared = false;
                solve.visit_forced_cells(|idx, value| {
                    if self.change_cell_value(idx, value) && value == CellValue::CLEARED {
                        found_cleared = true;
                    }
                });
                found_cleared
            }
            PartitionSolveOutcome::Interrupted => {
                summary.interrupted += 1;
                false
            }
            PartitionSolveOutcome::TooLarge => {
                summary.skipped_too_large += 1;
                false
            }
        }
    }

    /// Applies global mine-count deductions and (when `cache_summary` is `Some`) populates exact
    /// or density-estimated marginal probabilities using `fallback_density` if `mine_count` is
    /// unset or partitions are incomplete. Returns `true` if any cell transitioned to `CLEARED`.
    fn populate_global_outcome(
        &mut self,
        fallback_density: f64,
        cache_summary: Option<PartitionSolveSummary>,
    ) -> bool {
        let calculate_probabilities = cache_summary.is_some();
        let mut found_cleared = false;
        let normalized_fallback = normalize_fallback_density(fallback_density);

        let (estimated_density, fallback_density_bits) = if let Some(total_mines) = self.mine_count
        {
            let border_pad = self.width_with_border as usize + 1;
            let total_unknowns = self.unknown_count as usize;
            let total_known_mines = self.known_mine_count as usize;

            let all_complete = self
                .partitions
                .values()
                .all(|p| p.stats().is_some_and(|s| s.is_complete()));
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
                                Some(CellValue::FLAGGED)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        Some(crate::solver::probability::ExactGlobalOutcome {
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
                    for (idx, value) in exact.forced_partition_cells {
                        found_cleared |= value == CellValue::CLEARED;
                        self.apply_global_deduction(idx, value);
                    }
                    if let Some(ext_val) = exact.forced_exterior_value {
                        found_cleared |= ext_val == CellValue::CLEARED;
                        for idx in (border_pad as u32..self.interior_end().val()).map(CellIdx::from)
                        {
                            let cell = self.cells[idx];
                            if cell.value.is_unknown() && cell.partition_id == PartitionId::ZERO {
                                self.apply_global_deduction(idx, ext_val);
                            }
                        }
                    }
                    if let Some(summary) = cache_summary {
                        let frontier = self.build_cached_frontier(exact.exterior_probability);
                        self.probabilities = Some(ProbabilityCache {
                            summary,
                            fallback_density_bits: None,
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
                return found_cleared;
            }

            if !calculate_probabilities {
                return false;
            }
            if total_unknowns > 0 {
                let est = ((total_mines as f64 - total_known_mines as f64) / total_unknowns as f64)
                    .clamp(0.0, 1.0);
                (normalize_fallback_density(est), None)
            } else {
                (normalized_fallback, Some(normalized_fallback.to_bits()))
            }
        } else {
            if !calculate_probabilities {
                return false;
            }
            (normalized_fallback, Some(normalized_fallback.to_bits()))
        };

        let Some(summary) = cache_summary else {
            return found_cleared;
        };
        for partition in self.partitions.values_mut() {
            partition.cache_density_probabilities(&self.cells, estimated_density);
        }
        let exterior_probability = CellProbability::Estimated(estimated_density);
        let frontier = self.build_cached_frontier(exterior_probability);
        self.probabilities = Some(ProbabilityCache {
            summary,
            fallback_density_bits,
            exterior_probability,
            frontier,
        });
        found_cleared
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

    /// Updates `self.cells[idx].value` to `new_value`, synchronizes neighbor direction bitmasks,
    /// and queues affected cells onto `desolved_queue` and `solved_queue`. Returns `false` if the
    /// cell already held `new_value`.
    fn change_cell_value(&mut self, idx: CellIdx, new_value: CellValue) -> bool {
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
        } else if prev_value == CellValue::FLAGGED {
            self.dirty_flagged = true;
        }
        if new_value == CellValue::CLEARED {
            if self.cells[idx].flags.mark_mask(FlagMask::IN_CLEARED.mask()) {
                self.cleared_cells.push(idx);
            }
        } else if new_value == CellValue::FLAGGED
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

        // If `idx` was previously opened, any partition/solved state recorded under it may be
        // stale.
        if prev_value.is_opened() {
            self.desolved_queue.push(&mut self.cells, idx);
        }
        if new_value.is_opened() {
            self.solved_queue.push(&mut self.cells, idx);
        }

        let neighbors = self.cells[idx].neighbors;
        let mine_changed = prev_value.is_mine() != new_value.is_mine();
        // Queue neighbor desolves if we changed our neighbors' known mine count, cleared an
        // opened/mine cell, or explicitly overwrote a globally-inferred cell; whenever
        // `desolve_neighbors` holds (or when unknown/mine visibility changed), queue neighbors onto
        // `solved_queue` in the same pass.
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
                    self.desolved_queue.push(&mut self.cells, n_idx);
                }
                self.solved_queue.push(&mut self.cells, n_idx);
            }
        }
        true
    }

    fn apply_global_deduction(&mut self, idx: CellIdx, value: CellValue) {
        if self.cells[idx].value.is_unknown() {
            self.change_cell_value(idx, value);
            if self.cells[idx]
                .flags
                .mark_mask(FlagMask::GLOBAL_INFERRED.mask())
            {
                self.global_inferred.push(idx);
            }
        }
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
                if prev_value == CellValue::CLEARED {
                    self.dirty_cleared = true;
                } else if prev_value == CellValue::FLAGGED {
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
                let keep = self.cells[idx].value == CellValue::FLAGGED;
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
            use crate::solver::display::ColoredMineField;

            eprintln!(
                "\nBoard validation failure (source idx: {source_idx}, neighbor idx: {n_idx}, infer idx: {infer_idx}, new_value: {new_value}.\nPost-change:"
            );
            ColoredMineField::eprintln(&field);
            DetailMineField::eprintln(&field);
            eprintln!("Pre-change:\n");
            ColoredMineField::eprintln(&pre_change);
            DetailMineField::eprintln(&pre_change);
            panic!();
        }
        use crate::solver::display::DetailMineField;
        for (idx, cell) in self.cells.iter().copied().enumerate() {
            use crate::solver::grid::DirectionSet;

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

    pub(super) fn compact_partition(&mut self) {
        let mut id_map = vec![PartitionId::ZERO; self.partitions.slots_len()];
        let mut new_partitions = PartitionMap::with_capacity(self.partitions.len() + 1);
        let mut new_pid = PartitionId::ONE;
        for (old_pid, partition) in self.partitions.drain() {
            id_map[old_pid.val() as usize] = new_pid;
            new_partitions.insert(new_pid, partition);
            new_pid = new_pid.inc();
        }
        self.partitions = new_partitions;
        for cell in self.cells.iter_mut() {
            if cell.partition_id > PartitionId::ZERO {
                cell.partition_id = id_map
                    .get(cell.partition_id.val() as usize)
                    .copied()
                    .unwrap_or(PartitionId::ZERO);
            }
        }
        self.next_partition_id = new_pid;
    }

    fn basic_solve(&mut self) {
        #[cfg(feature = "debug")]
        use crate::solver::display::{ColoredMineField, DetailMineField};

        #[cfg(feature = "debug")]
        let debug = true;

        if self.next_partition_id > PartitionId::COMPACT_THRESHOLD {
            // in reality this should never happen, but just in case...
            self.compact_partition();
        }

        // index the new pending changes
        #[cfg(feature = "debug")]
        if debug {
            eprintln!(
                "New Solve Pass ({})",
                self.metrics.activity(Activity::BasicSolve).count() + 1
            );
            eprintln!("Pre indexing:");
            DetailMineField::eprintln(self);
            ColoredMineField::eprintln(self);
        }
        let t = self.metrics.start_timer();
        if self.index_pending() {
            self.invalidate_probabilities();
            self.clear_global_inferred();
        }
        let d_index = self.metrics.record_duration(Activity::Indexing, t);

        // process the "desolved" queue - i.e. reset all inferences attached to the provided cells
        #[cfg(feature = "debug")]
        if debug {
            eprintln!("Post indexing, Pre desolved:");
            DetailMineField::eprintln(self);
            ColoredMineField::eprintln(self);
        }
        let t = self.metrics.start_timer();
        self.process_desolved();
        let d_desolve = self.metrics.record_duration(Activity::Desolve, t);

        // process the "solved" queue - i.e. find solved cells and mark their neighbors inferred
        #[cfg(feature = "debug")]
        if debug {
            eprintln!("Post desolved, Pre solved:");
            DetailMineField::eprintln(self);
            ColoredMineField::eprintln(self);
        }
        let t = self.metrics.start_timer();
        self.process_solved();
        self.compact_inferred_lists();
        let d_basic = self
            .metrics
            .record_duration(Activity::BasicSolveInferences, t);

        self.metrics
            .record_elapsed(Activity::BasicSolve, d_index + d_desolve + d_basic);
        self.advance_exterior_cursor();

        #[cfg(feature = "debug")]
        if debug {
            eprintln!("Post solved, Pre partition:");
            DetailMineField::eprintln(self);
            ColoredMineField::eprintln(self);
        }

        #[cfg(feature = "debug")]
        if debug {
            eprintln!("Post partition:");
            DetailMineField::eprintln(self);
            ColoredMineField::eprintln(self);
        }
    }

    fn index_pending(&mut self) -> bool {
        let mut changed = false;
        for i in 0..self.pending.len() {
            let IndexedCellValue { idx, value } = self.pending[i];
            changed |= self.change_cell_value(idx, value);
        }
        self.pending.clear();
        changed
    }

    /// Iteratively resets inferences rooted at `desolved_queue` cells across connected components,
    /// tagging visited cells with `next_partition_id` to prevent revisits and queueing neighbors
    /// onto `solved_queue` and `pending_partition_queue`.
    fn process_desolved(&mut self) {
        if !self.desolved_queue.is_empty() {
            let mut queue = std::mem::take(&mut self.desolve_buf);
            queue.clear();
            let est_cap = 2 * (self.width_with_border + self.height_with_border) as usize;
            if queue.capacity() < est_cap {
                queue.reserve(est_cap);
            }
            while let Some(IndexedCell { idx, cell }) = self.desolved_queue.pop(&mut self.cells) {
                if cell.partition_id != self.next_partition_id {
                    self.enqueue_desolve(&mut queue, idx, cell.partition_id);
                    while let Some(idx) = queue.pop() {
                        self.desolve_opened(idx, &mut queue);
                    }
                }
            }
            self.desolve_buf = queue;
            self.next_partition_id = self.next_partition_id.inc();
        }
    }

    #[inline]
    fn enqueue_desolve(&mut self, queue: &mut Vec<CellIdx>, idx: CellIdx, pid: PartitionId) {
        if pid != PartitionId::ZERO {
            self.partitions.remove(&pid);
        }
        self.cells[idx].partition_id = self.next_partition_id;
        queue.push(idx);
    }

    /// Reverts all inferred neighbors of opened cell `idx`, pushing impacted boundary cells to
    /// `pending_partition_queue` and newly exposed opened neighbors onto `queue` for further
    /// desolving.
    fn desolve_opened(&mut self, idx: CellIdx, queue: &mut Vec<CellIdx>) {
        let neighbors = self.cells[idx].neighbors;
        let offsets = self.neighbor_offsets;
        #[cfg(feature = "debug")]
        {
            eprintln!("Desolving {idx} (inferred: {})", neighbors.inferred());
        }

        self.solved_queue.push(&mut self.cells, idx);

        self.metrics.add(
            Counter::NeighborVisits,
            u64::from(neighbors.unknown().len()),
        );
        for n_idx in idx.neighbor_iter(&offsets, neighbors.unknown()) {
            self.pending_partition_queue.push(&mut self.cells, n_idx);
        }

        // reset all inferred neighbors
        self.metrics.add(
            Counter::NeighborVisits,
            u64::from(neighbors.inferred().len()),
        );
        for inferred_idx in idx.neighbor_iter(&offsets, neighbors.inferred()) {
            let inferred_cell = self.cells[inferred_idx];
            if inferred_cell.partition_id != self.next_partition_id {
                self.cells[inferred_idx].partition_id = self.next_partition_id;
                let inferred_neighbors = inferred_cell.neighbors;
                #[cfg(feature = "debug")]
                {
                    eprintln!(
                        "Resetting inferred {inferred_idx} (opened: {})",
                        inferred_neighbors.opened()
                    );
                }

                self.pending_partition_queue
                    .push(&mut self.cells, inferred_idx);

                // reset inferred to unknown
                self.change_cell_value(inferred_idx, CellValue::UNKNOWN);

                // walk all opened neighbors
                self.metrics.add(
                    Counter::NeighborVisits,
                    u64::from(inferred_neighbors.opened().len()),
                );
                for opened_idx in inferred_idx.neighbor_iter(&offsets, inferred_neighbors.opened())
                {
                    let opened_cell = self.cells[opened_idx];
                    if opened_cell.partition_id != self.next_partition_id {
                        self.enqueue_desolve(queue, opened_idx, opened_cell.partition_id);
                    }
                }
            }
        }
    }

    /// Drains `solved_queue`, applying single-cell neighbor inferences (`all mines` / `all safe`),
    /// recording contradictory clues in `invalid_cells`, and forwarding frontier cells to
    /// `pending_partition_queue`.
    fn process_solved(&mut self) {
        let offsets = self.neighbor_offsets;
        while let Some(idx) = self.solved_queue.pop_keep_mask() {
            let cell = self.cells[idx];
            if cell.value.is_opened() {
                let unknown_neighbors = cell.neighbors.unknown();
                if !unknown_neighbors.is_empty()
                    && let Some(value) = cell.value.infer_neighbors(cell.neighbors)
                {
                    self.metrics
                        .add(Counter::NeighborVisits, u64::from(unknown_neighbors.len()));
                    for n_idx in idx.neighbor_iter(&offsets, unknown_neighbors) {
                        self.change_cell_value(n_idx, value);
                    }
                }
                let updated = self.cells[idx];
                if !updated.neighbors.unknown().is_empty()
                    || updated.partition_id != PartitionId::ZERO
                {
                    self.pending_partition_queue.push(&mut self.cells, idx);
                }
                if updated.value.is_invalid(updated.neighbors)
                    && self.cells[idx].flags.mark_mask(FlagMask::IN_INVALID.mask())
                {
                    self.invalid_cells.push(idx);
                }
            } else if cell.partition_id != PartitionId::ZERO
                || (cell.value.is_unknown() && !cell.neighbors.opened().is_empty())
            {
                self.pending_partition_queue.push(&mut self.cells, idx);
            }
            self.solved_queue.clear_mask(&mut self.cells, idx);
        }
    }

    /// Drains `pending_partition_queue`, dissolving obsolete partitions and walking connected
    /// `(Opened, Unknown)` frontier components via [`Self::build_partition`].
    fn partition(&mut self) {
        let start_partition_id = self.next_partition_id;
        if self.pending_partition_queue.is_empty() {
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

        while let Some(IndexedCell { idx, cell }) =
            self.pending_partition_queue.pop(&mut self.cells)
        {
            partition_steps += 1;
            let is_opened = if cell.value.is_opened() {
                if cell.neighbors.unknown().is_empty() {
                    if cell.partition_id != PartitionId::ZERO {
                        self.partitions.remove(&cell.partition_id);
                        self.cells[idx].partition_id = PartitionId::ZERO;
                    }
                    continue;
                }
                true
            } else if cell.value.is_unknown() {
                if cell.neighbors.opened().is_empty() {
                    if cell.partition_id != PartitionId::ZERO {
                        self.partitions.remove(&cell.partition_id);
                        self.cells[idx].partition_id = PartitionId::ZERO;
                    }
                    continue;
                }
                false
            } else {
                if cell.partition_id < start_partition_id {
                    self.cells[idx].partition_id = PartitionId::ZERO;
                }
                continue;
            };

            if cell.partition_id < start_partition_id {
                partition_steps += self.build_partition(
                    idx,
                    cell.partition_id,
                    is_opened,
                    &mut opened_buf,
                    &mut unknown_buf,
                );
            }
        }

        self.metrics.add(Counter::PartitionSteps, partition_steps);
        self.partition_opened_buf = opened_buf;
        self.partition_unknown_buf = unknown_buf;
    }

    /// BFS-walks the connected bipartite `(Opened, Unknown)` component starting from `root_idx`:
    /// - `root_pid`: prior partition ID at `root_idx` (removed if `is_opened` and nonzero).
    /// - `is_opened`: `true` if `root_idx` is an opened clue, `false` if unknown frontier.
    /// - `opened_buf` / `unknown_buf`: reusable scratch vectors cleared and filled with members.
    ///
    /// Returns the total component member count (discarding singleton components).
    fn build_partition(
        &mut self,
        root_idx: CellIdx,
        root_pid: PartitionId,
        is_opened: bool,
        opened_buf: &mut Vec<CellIdx>,
        unknown_buf: &mut Vec<CellIdx>,
    ) -> u64 {
        opened_buf.clear();
        unknown_buf.clear();

        let next_pid = self.next_partition_id;
        let offsets = self.neighbor_offsets;
        self.cells[root_idx].partition_id = next_pid;
        if is_opened {
            if root_pid != PartitionId::ZERO {
                self.partitions.remove(&root_pid);
            }
            opened_buf.push(root_idx);
        } else {
            unknown_buf.push(root_idx);
        }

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
                    if self.cells[n_idx].partition_id != next_pid {
                        self.cells[n_idx].partition_id = next_pid;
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
                    let pid = self.cells[n_idx].partition_id;
                    if pid != next_pid {
                        if pid != PartitionId::ZERO {
                            self.partitions.remove(&pid);
                        }
                        self.cells[n_idx].partition_id = next_pid;
                        opened_buf.push(n_idx);
                    }
                }
            }
        }

        let len = (opened_buf.len() + unknown_buf.len()) as u32;
        if len <= 1 {
            self.cells[root_idx].partition_id = PartitionId::ZERO;
        } else {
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
        }
        u64::from(len)
    }

    /// Get the cell index for the given x/y coordinates.
    fn cell_idx(&self, Point { x, y }: Point) -> CellIdx {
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
    #[track_caller]
    pub(super) fn split_spec_mine_count(spec: &str) -> (Option<u32>, &str) {
        let mut offset = 0;
        for line in spec.split_inclusive('\n') {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                if let Some(rest) = trimmed.strip_prefix("mines:") {
                    let count = rest.trim().parse::<u32>().unwrap_or_else(|e| {
                        panic!("Invalid mines count in spec header {trimmed:?}: {e}")
                    });
                    return (Some(count), &spec[offset + line.len()..]);
                }
                break;
            }
            offset += line.len();
        }
        (None, spec)
    }

    /// Parses `grid_spec` into trimmed non-empty `(Point, char)` pairs.
    pub(super) fn spec_coords(grid_spec: &str) -> impl Iterator<Item = (Point, char)> + '_ {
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

    /// Maps a single [`MineField`]/[`Board`] spec character to its [`UserCellValue`] (or `None`
    /// for skipped `'.'`/`' '`).
    #[track_caller]
    pub(super) fn spec_char_to_value(c: char) -> Option<UserCellValue> {
        match c {
            '*' => Some(UserCellValue::Mine),
            n @ '0'..='8' => Some(UserCellValue::Opened(n as u8 - b'0')),
            '_' | 'x' | '#' => Some(UserCellValue::Unknown),
            '@' => Some(UserCellValue::Wall),
            ' ' | '.' => None,
            _ => panic!("Invalid field character: {c:?}"),
        }
    }

    /// Parses `field_spec` into an iterator of [`Cell`] updates, omitting skipped (`'.'` and `' '`)
    /// positions.
    fn cells_from_spec(field_spec: &str) -> impl Iterator<Item = UserCell> + '_ {
        Self::to_cell_iter(Self::spec_to_iter(field_spec))
    }

    /// Parses `field_spec` and returns the inferred `(width, height)` board dimensions along with
    /// an iterator of [`Cell`] updates for all non-skipped positions.
    pub(self) fn cells_and_size_from_spec(
        field_spec: &str,
    ) -> (u32, u32, impl Iterator<Item = UserCell> + use<>) {
        let cells: Vec<_> = Self::spec_to_iter(field_spec).collect();

        let size = cells
            .iter()
            .map(|(Point { x, y }, _)| (x + 1, y + 1))
            .fold((0, 0), |acc, r| (max(acc.0, r.0), max(acc.1, r.1)));

        let cells = Self::to_cell_iter(cells);

        (size.0, size.1, cells)
    }

    /// Converts `(x, y, Option<CellValue>)` tuples into [`Cell`]s, filtering out `None` entries.
    fn to_cell_iter(
        iter: impl IntoIterator<Item = (Point, Option<UserCellValue>)>,
    ) -> impl Iterator<Item = UserCell> {
        iter.into_iter()
            .filter_map(move |(point, v)| v.map(|value| UserCell { point, value }))
    }

    /// Parses `field_spec` into `(x, y, Option<CellValue>)` tuples for every character position in
    /// the spec.
    fn spec_to_iter(field_spec: &str) -> impl Iterator<Item = (Point, Option<UserCellValue>)> + '_ {
        Self::spec_coords(field_spec).map(|(pt, ch)| (pt, Self::spec_char_to_value(ch)))
    }
}

impl Display for MineField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(mine_count) = self.mine_count {
            writeln!(f, "mines: {mine_count}")?;
        }
        for y in 0..self.height() {
            for x in 0..self.width() {
                let BoardCell {
                    value, inferred, ..
                } = self.cell(Point { x, y });
                let char = match (value, inferred) {
                    (UserCellValue::Mine, _) => '*',
                    (UserCellValue::Wall, _) => '@',
                    (UserCellValue::Opened(n), _) => char::from(b'0' + n),
                    (UserCellValue::Unknown, InferredValue::None) => '.',
                    (UserCellValue::Unknown, InferredValue::Safe) => '#',
                    (UserCellValue::Unknown, InferredValue::Mine) => 'x',
                };
                write!(f, "{char}")?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

impl MineField {
    /// Rebuilds a fresh [`MineField`] from the non-inferred known cells of this field and solves it
    /// from scratch.
    #[cfg(test)]
    pub(super) fn rebuild_from_scratch(&self) -> Self {
        let mut cells = self.cells.clone();
        let mut pending = Vec::with_capacity(self.pending.capacity());
        for y in 0..self.height() {
            for x in 0..self.width() {
                let idx = self.cell_idx(Point { x, y });
                let cell = cells[idx].value;
                if !cell.is_inferred() && cell != CellValue::UNKNOWN {
                    pending.push(IndexedCellValue { idx, value: cell });
                }
                cells[idx].value = CellValue::UNKNOWN;
            }
        }
        for cell in cells.iter_mut() {
            cell.neighbors.reset();
            cell.partition_id = PartitionId::ZERO;
            cell.flags = CellFlags::new();
        }

        let mut field = Self {
            width_with_border: self.width_with_border,
            height_with_border: self.height_with_border,
            neighbor_offsets: self.neighbor_offsets,
            mine_count: self.mine_count,
            cells,
            opened_count: 0,
            unknown_count: self.width() * self.height(),
            known_mine_count: 0,
            wall_count: 0,
            partitions: self.partitions.clone(),
            next_partition_id: PartitionId::ONE,
            pending,
            desolved_queue: self.desolved_queue.clone(),
            desolve_buf: Vec::new(),
            partition_opened_buf: Vec::new(),
            partition_unknown_buf: Vec::new(),
            partition_order_buf: Vec::new(),
            solved_queue: self.solved_queue.clone(),
            pending_partition_queue: self.pending_partition_queue.clone(),
            metrics: Metrics::default(),
            cleared_cells: Vec::new(),
            flagged_cells: Vec::new(),
            dirty_cleared: false,
            dirty_flagged: false,
            global_inferred: Vec::new(),
            probabilities: None,
            invalid_cells: Vec::new(),
            exterior_cursor: CellIdx::from(self.width_with_border + 1),
        };
        // clear the cloned collections for the new solve
        field.partitions.clear();
        field.desolved_queue.clear();
        field.solved_queue.clear();
        field.pending_partition_queue.clear();
        field.basic_solve();
        field
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct PartitionSolveSummary {
    interrupted: usize,
    skipped_too_large: usize,
}

impl PartitionSolveSummary {
    fn is_complete(&self) -> bool {
        self.interrupted == 0 && self.skipped_too_large == 0
    }
}

/// Errors that can occur when constructing, updating, or hunting a Minesweeper board.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SolverError {
    /// The requested board dimensions exceed the maximum supported cell count.
    AreaTooLarge { width: u32, height: u32 },
    /// The requested board dimensions include a zero width or height.
    AreaTooSmall,
    /// The requested mine count is greater than the total number of cells.
    MineCountTooLarge {
        mine_count: u32,
        width: u32,
        height: u32,
    },
    /// The requested mine count exceeds the cells available outside the reserved safe/zero region.
    TooManyMinesForReservedRegion {
        mine_count: u32,
        available: u32,
        width: u32,
        height: u32,
    },
    /// A cell coordinate lies outside the board's `width` and `height`.
    CoordinatesOutOfBounds { p: Point, width: u32, height: u32 },
    /// An opened cell count exceeds the maximum possible 8 neighbors.
    InvalidOpenedCount { p: Point, count: u8 },
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolverError::AreaTooLarge { width, height } => write!(
                f,
                "The mine field area ({width} x {height}) must be below {} (with a little padding for borders).",
                MAX_SIZE
            ),
            SolverError::AreaTooSmall => write!(f, "The width and height must both be >= 1"),
            SolverError::MineCountTooLarge {
                mine_count,
                width,
                height,
            } => {
                write!(
                    f,
                    "The mine count ({mine_count}) must be less than or equal to the area of the mine field ({width} x {height})."
                )
            }
            SolverError::TooManyMinesForReservedRegion {
                mine_count,
                available,
                width,
                height,
            } => write!(
                f,
                "The mine count ({mine_count}) exceeds the {available} cells available outside the reserved region on a {width} x {height} board."
            ),
            SolverError::CoordinatesOutOfBounds { p, width, height } => write!(
                f,
                "The provided coordinates {p} are outside the mine field ({width} x {height})."
            ),
            SolverError::InvalidOpenedCount { p, count } => write!(
                f,
                "The opened cell count ({count}) at {p} must be in 0..=8."
            ),
        }
    }
}

impl Error for SolverError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{
        cell::InferredValue,
        grid::{DirectionSet, E, NE, NW, S, SE, W},
    };

    /// Asserts structural invariants across the 4 neighbor bitmasks in [`CellNeighbors`]:
    /// - `unknown`, `opened`, `mines`, and `inferred` are subsets of `all()`.
    /// - `unknown`, `opened`, and `mines` are pairwise disjoint.
    /// - `inferred` cannot overlap with `unknown` or `opened` (only `Cleared` and `Flag` are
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
        for cell in &field.cells {
            if cell.partition_id != PartitionId::ZERO {
                assert!(cell.partition_id < field.next_partition_id);
                *partition_sizes.entry(cell.partition_id).or_insert(0) += 1;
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
        for y in 0..field.height() {
            for x in 0..field.width() {
                let v = field.cells[field.cell_idx(Point::new(x, y))].value;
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
        }
        assert_eq!(field.opened_count, opened);
        assert_eq!(field.unknown_count, unknown);
        assert_eq!(field.known_mine_count, known_mine);
        assert_eq!(field.wall_count, wall);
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
        field.cells.iter().filter(|c| c.partition_id == pid).count()
    }

    fn change_cell_value(field: &mut MineField, idx: CellIdx, value: CellValue) {
        field.change_cell_value(idx, value);
    }

    #[test]
    fn test_cell_change_value_updates_neighbor_masks() {
        // 3x1 strip, change the middle cell and watch both neighbors
        let mut field = MineField::new(3, 1).unwrap();
        let c0 = field.cell_idx(Point::new(0, 0));
        let c1 = field.cell_idx(Point::new(1, 0));
        let c2 = field.cell_idx(Point::new(2, 0));

        change_cell_value(&mut field, c1, CellValue::MINE);
        assert_eq!(field.cells[c1].value, CellValue::MINE);
        assert_eq!(field.cells[c0].neighbors.mines(), !!E);
        assert!(field.cells[c0].neighbors.opened().is_empty());
        assert!(field.cells[c0].neighbors.inferred().is_empty());
        assert_eq!(field.cells[c2].neighbors.mines(), !!W);
        assert!(field.cells[c2].neighbors.opened().is_empty());
        assert!(field.cells[c2].neighbors.inferred().is_empty());

        // Mine -> Safe(1): neighbors drop the mine but stay known (not unknown)
        change_cell_value(&mut field, c1, CellValue::for_mine_count(1));
        assert!(field.cells[c0].neighbors.mines().is_empty());
        assert!(field.cells[c0].neighbors.inferred().is_empty());
        assert_eq!(field.cells[c0].neighbors.opened(), !!E);

        // Safe(1) -> Unknown: neighbors regain an unknown neighbor
        change_cell_value(&mut field, c1, CellValue::UNKNOWN);
        assert!(field.cells[c0].neighbors.mines().is_empty());
        assert!(field.cells[c0].neighbors.opened().is_empty());
        assert!(field.cells[c2].neighbors.mines().is_empty());
        assert!(field.cells[c2].neighbors.opened().is_empty());
    }

    #[test]
    fn test_streamlined_cell_value_transitions() {
        // Grid 3x1: [0, 1, 2]
        let mut field = MineField::new(3, 1).unwrap();
        let c0 = field.cell_idx(Point::new(0, 0));
        let c1 = field.cell_idx(Point::new(1, 0));
        let c2 = field.cell_idx(Point::new(2, 0));

        // 1. Unknown -> Opened(1) on cell 0
        change_cell_value(&mut field, c0, CellValue::for_mine_count(1));
        assert_eq!(field.cells[c0].value, CellValue::for_mine_count(1));
        // Cell 0's `unknown` mask points to Cell 1 (E), and Cell 1's `opened` mask points to Cell 0
        // (W)
        assert_eq!(field.cells[c0].neighbors.unknown(), !!E);
        assert_eq!(field.cells[c1].neighbors.opened(), !!W);

        // 2. Unknown -> Cleared on cell 2
        change_cell_value(&mut field, c2, CellValue::CLEARED);
        assert_eq!(field.cells[c2].value, CellValue::CLEARED);
        // Cell 1's `inferred` mask points to Cell 2 (E)
        assert_eq!(field.cells[c1].neighbors.inferred(), !!E);

        // 3. Cleared -> Opened(0) on cell 2
        change_cell_value(&mut field, c2, CellValue::for_mine_count(0));
        assert_eq!(field.cells[c2].value, CellValue::for_mine_count(0));
        // Cell 1 drops Cell 2 from `inferred` and adds Cell 2 to `opened`
        assert!(field.cells[c1].neighbors.inferred().is_empty());
        assert_eq!(field.cells[c1].neighbors.opened(), W | E);

        // 4. Unknown -> Mine on cell 1
        change_cell_value(&mut field, c1, CellValue::MINE);
        assert_eq!(field.cells[c1].value, CellValue::MINE);
        // Both cell 0 and cell 2 drop cell 1 from `unknown` and set cell 1 in `mines`
        assert!(field.cells[c0].neighbors.unknown().is_empty());
        assert_eq!(field.cells[c0].neighbors.mines(), !!E);
        assert!(field.cells[c2].neighbors.unknown().is_empty());
        assert_eq!(field.cells[c2].neighbors.mines(), !!W);

        for cell in field.cells.iter() {
            assert_neighbor_invariants(cell.neighbors);
        }
    }

    #[test]
    fn test_wall_cells_creation_and_solving() {
        // 3x2 board:
        // 1 @ .
        // . * .
        // (0,0) has count 1.
        // Neighbors of (0,0) are (1,0)=Wall, (0,1)=Unknown, (1,1)=Mine.
        // Because (1,0) is a Wall, it is neither an unknown nor a mine neighbor.
        // The Mine at (1,1) satisfies the count 1 at (0,0), so (0,1) must be inferred CLEAR!
        let field = MineField::create(
            "1@.
             .*.",
        );
        assert_eq!(field.cell(Point { x: 1, y: 0 }).value, UserCellValue::Wall);
        assert_eq!(
            field.cells[field.cell_idx(Point { x: 1, y: 0 })].value,
            CellValue::WALL
        );
        assert!(
            field.cells[field.cell_idx(Point { x: 0, y: 1 })]
                .value
                .is_safe()
        );

        // 3x1 board:
        // 1 @ _
        // (0,0) is count 1. Neighbor (1,0) is Wall. (2,0) is Unknown but not adjacent to (0,0).
        // (0,0) needs 1 mine but has 0 available unknown neighbors -> invalid!
        let field = MineField::create("1@_");
        assert_eq!(field.invalid_cells().next(), Some(Point { x: 0, y: 0 }));
    }

    #[test]
    fn test_wall_cell_value_transitions() {
        let mut field = MineField::new(3, 1).unwrap();
        let c1 = field.cell_idx(Point::new(1, 0));

        // Unknown -> Wall is non-breaking
        change_cell_value(&mut field, c1, CellValue::WALL);
        assert_eq!(field.cells[c1].value, CellValue::WALL);

        // Wall -> Unknown is Breaking
        change_cell_value(&mut field, c1, CellValue::UNKNOWN);
        assert_eq!(field.cells[c1].value, CellValue::UNKNOWN);

        for cell in field.cells.iter() {
            assert_neighbor_invariants(cell.neighbors);
        }
    }

    #[test]
    fn test_create_minefield_basic_example() {
        // " 1* \n   1" -> 4x2 field with:
        // - Count(1) at (1, 0)
        // - Mine at (2, 0)
        // - Count(1) at (3, 1)
        let field = MineField::create(
            ".1* 
             .  1",
        );
        assert_eq!(field.width(), 4);
        assert_eq!(field.height(), 2);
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

        assert_eq!(
            field.cell(Point { x: 0, y: 1 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 1, y: 1 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 2, y: 1 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 3, y: 1 }).value,
            UserCellValue::Opened(1)
        );

        // Verify the solver ran on the populated cells:
        // Both (1, 0)=Count(1) and (3, 1)=Count(1) are satisfied by the Mine at (2, 0),
        // so all remaining unknown cells are inferred Safe!
        for pt in [
            Point { x: 0, y: 0 },
            Point { x: 3, y: 0 },
            Point { x: 0, y: 1 },
            Point { x: 1, y: 1 },
            Point { x: 2, y: 1 },
        ] {
            let idx = field.cell_idx(pt);
            assert!(field.cells[idx].value.is_safe());
        }
    }

    #[test]
    fn test_create_minefield_all_supported_characters() {
        // Test '0'..='8', '*', 'x', '#', ' ', '.', '_', and '@'
        //  ..***
        //  ..78*
        //  *.***
        //  @....
        let field = MineField::create(
            "01234
             5678*
             *x#._
             @....",
        );
        assert_eq!(field.width(), 5);
        assert_eq!(field.height(), 4);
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
    fn test_cells_from_spec_and_update_minefield() {
        // Verify ' ' and '.' are filtered out while '_', 'x', '#', '*', '@', and digits emit Cells.
        // Leading unspecified cell must use '.' because leading spaces are trimmed.
        let cells: Vec<UserCell> = MineField::cells_from_spec(". 1_x#*@").collect();
        assert_eq!(
            cells,
            vec![
                UserCell {
                    point: Point { x: 2, y: 0 },
                    value: UserCellValue::Opened(1)
                },
                UserCell {
                    point: Point { x: 3, y: 0 },
                    value: UserCellValue::Unknown
                },
                UserCell {
                    point: Point { x: 4, y: 0 },
                    value: UserCellValue::Unknown
                },
                UserCell {
                    point: Point { x: 5, y: 0 },
                    value: UserCellValue::Unknown
                },
                UserCell {
                    point: Point { x: 6, y: 0 },
                    value: UserCellValue::Mine
                },
                UserCell {
                    point: Point { x: 7, y: 0 },
                    value: UserCellValue::Wall
                },
            ]
        );

        // Start with a 4x2 field where (0, 0)=Count(1) and (2, 0)=Count(2)
        let mut field = MineField::create(
            "1.2.
             ....",
        );
        assert_eq!(
            field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).value,
            UserCellValue::Opened(2)
        );

        // Update with '.' at (0, 0) and (2, 0) (preserving their values),
        // '*' at (1, 0), '_' at (3, 1), and '1' at (0, 1)
        field.update(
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

        // Use '_' in `field.update` to explicitly revert (1, 0) and (2, 0) back to Unknown,
        // while '.' at (0, 0) preserves Count(1)
        field.update(".__");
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
        let ragged = MineField::create(
            "1*
             ....2",
        );
        assert_eq!(ragged.width(), 5);
        assert_eq!(ragged.height(), 2);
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
        let vertical = MineField::create(
            "1
             .
             *
             1",
        );
        assert_eq!(vertical.width(), 1);
        assert_eq!(vertical.height(), 4);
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
        MineField::create("19*");
    }

    #[test]
    #[should_panic(expected = "Invalid field character")]
    fn test_create_minefield_invalid_char_letter_panics() {
        MineField::create("1Z*");
    }

    #[test]
    #[should_panic]
    fn test_create_minefield_empty_spec_panics() {
        MineField::create("");
    }

    #[test]
    fn test_new_minefield_validation() {
        let field = MineField::new(10, 10).expect("valid field");
        assert_eq!(field.width(), 10);
        assert_eq!(field.height(), 10);
        assert_eq!(
            field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Unknown
        );
        for cell in field.cells.iter() {
            let neighbors = cell.neighbors;
            assert!(neighbors.opened().is_empty());
            assert!(neighbors.inferred().is_empty());
            assert!(neighbors.mines().is_empty());
            assert_neighbor_invariants(neighbors);
        }

        // AreaTooLarge
        let err = MineField::new(u32::MAX, u32::MAX).unwrap_err();
        assert!(matches!(err, SolverError::AreaTooLarge { .. }));
        assert!(err.to_string().contains("must be below"));

        // MineCountTooLarge
        let err = MineField::with_mine_count(4, 4, 17).unwrap_err();
        assert!(matches!(
            err,
            SolverError::MineCountTooLarge {
                mine_count: 17,
                width: 4,
                height: 4
            }
        ));
        assert!(err.to_string().contains("must be less than or equal to"));

        // 0x0 field rejected as AreaTooSmall
        assert!(matches!(
            MineField::new(0, 0),
            Err(SolverError::AreaTooSmall)
        ));
    }

    #[test]
    fn test_set_cell_out_of_bounds() {
        let mut field = MineField::new(3, 3).unwrap();
        let err = field
            .set_cell(UserCell {
                point: Point { x: 3, y: 0 },
                value: UserCellValue::Opened(1),
            })
            .unwrap_err();
        assert!(matches!(
            err,
            SolverError::CoordinatesOutOfBounds {
                p: Point { x: 3, y: 0 },
                width: 3,
                height: 3
            }
        ));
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
        let mut field = MineField::new(2, 2).unwrap();
        field.update("..1");
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_update_y_out_of_bounds_panics() {
        let mut field = MineField::new(2, 2).unwrap();
        field.update("..\n..\n1");
    }

    fn cell(field: &MineField, x: u32, y: u32) -> (CellValue, NeighborSets) {
        let idx = field.cell_idx(Point { x, y });
        (field.cells[idx].value, field.cells[idx].neighbors)
    }

    #[test]
    fn test_neighbor_sets_and_remaining_mines_tracking() {
        // Reveal (0, 0) as Count(2) on a 3x3 board
        let mut field = MineField::create(
            "2..
             ...
             ...",
        );
        let (c00, n00) = cell(&field, 0, 0);
        assert_eq!(c00.remaining_mines(n00), 2);
        assert_eq!(n00.unknown(), E | S | SE);
        assert!(n00.mines().is_empty());
        assert_neighbor_invariants(n00);

        // Neighbor (1, 0) is Unknown and moves W from unknown to opened
        let (_, n10) = cell(&field, 1, 0);
        assert_eq!(n10.opened(), !!W);
        assert!(n10.mines().is_empty());
        assert_neighbor_invariants(n10);

        // Mark (1, 0) as a Mine: (0, 0) moves E from unknown to
        // mines (remaining_mines == 1)
        field.update(".*");
        let (c00, n00) = cell(&field, 0, 0);
        assert_eq!(n00.mines(), !!E);
        assert_eq!(n00.unknown(), S | SE);
        assert_eq!(c00.remaining_mines(n00), 1);
        assert_neighbor_invariants(n00);

        // Change (1, 0) from Mine to Opened(1): (0, 0) moves E from mines to opened.
        // Because (0, 0) is Opened(2) and now has only 2 unknown neighbors left (S and SE),
        // process_solved infers both S and SE are mines, reducing remaining_mines() to 0.
        field.update(".1");
        let (c00, n00) = cell(&field, 0, 0);
        assert!(n00.unknown().is_empty());
        assert_eq!(n00.mines(), S | SE);
        assert_eq!(c00.remaining_mines(n00), 0);
        assert_neighbor_invariants(n00);

        // Revert (1, 0) back to Unknown (inference-breaking): (0, 0) moves E from opened
        // back to unknown, and the inferences on S and SE are cleared.
        field.update("._");
        let (c00, n00) = cell(&field, 0, 0);
        assert!(n00.mines().is_empty());
        assert_eq!(n00.unknown(), E | S | SE);
        assert_eq!(c00.remaining_mines(n00), 2);
        assert_neighbor_invariants(n00);
    }

    #[test]
    fn test_partitioning_and_repartitioning_across_updates() {
        // 5x2 board with Opened(1) at top-left (0, 0) and top-right (4, 0)
        // Each corner has 3 unknown neighbors (choose(3, 1) = 3 > 1), so neither is trivially
        // solved.
        let mut field = MineField::create(
            "1...1
             .....",
        );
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
        let p_left = field.cells[c00].partition_id;
        let p_right = field.cells[c40].partition_id;
        assert_ne!(p_left, PartitionId::ZERO);
        assert_ne!(p_right, PartitionId::ZERO);
        assert_ne!(p_left, p_right);
        assert_eq!(partition_cell_count(&field, p_left), 4);
        assert_eq!(partition_cell_count(&field, p_right), 4);
        assert_eq!(field.cells[c20].partition_id, PartitionId::ZERO);
        assert!(field.cells[c20].neighbors.opened().is_empty());
        assert!(field.cells[c20].neighbors.inferred().is_empty());
        assert_all_invariants(&field);

        // Reveal the middle top cell (2, 0) as Opened(2): now both components are bridged
        // into a single 10-cell partition!
        field.update("..2");
        field.partition();
        assert_eq!(field.partitions.len(), 1);
        let merged_pid = field.cells[c20].partition_id;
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
        let mut field = MineField::create(
            ".1.1.
             .....",
        );
        field.partition();
        let c00 = field.cell_idx(Point::new(0, 0));
        let c10 = field.cell_idx(Point::new(1, 0));
        let c20 = field.cell_idx(Point::new(2, 0));
        let c30 = field.cell_idx(Point::new(3, 0));
        let c40 = field.cell_idx(Point::new(4, 0));
        let c01 = field.cell_idx(Point::new(0, 1));
        let c41 = field.cell_idx(Point::new(4, 1));

        assert_eq!(field.partitions.len(), 1);
        let initial_pid = field.cells[c00].partition_id;
        assert_ne!(initial_pid, PartitionId::ZERO);
        for y in 0..field.height() {
            for x in 0..field.width() {
                assert_eq!(
                    field.cells[field.cell_idx(Point::new(x, y))].partition_id,
                    initial_pid
                );
            }
        }

        // Now reveal the bridge cell (2, 0) as Opened(0).
        // `process_solved` infers (1, 1), (2, 1), and (3, 1) as InferredValue::Safe,
        // and the subsequent partition pass splits the board into two 3-cell
        // partitions: {(0,0), (0,1), (1,0)} and {(3,0), (4,0), (4,1)}, while (2,0)
        // and its inferred-safe neighbors get partition_id == 0.
        field.update("..0");
        field.partition();

        assert_eq!(field.partitions.len(), 2);
        assert!(field.cells[c20].neighbors.unknown().is_empty());

        let left_pid = field.cells[c00].partition_id;
        let right_pid = field.cells[c40].partition_id;
        assert_ne!(left_pid, PartitionId::ZERO);
        assert_ne!(right_pid, PartitionId::ZERO);
        assert_ne!(left_pid, right_pid);
        assert_eq!(field.cells[c10].partition_id, left_pid);
        assert_eq!(field.cells[c01].partition_id, left_pid);
        assert_eq!(field.cells[c30].partition_id, right_pid);
        assert_eq!(field.cells[c41].partition_id, right_pid);
        assert_eq!(partition_cell_count(&field, left_pid), 3);
        assert_eq!(partition_cell_count(&field, right_pid), 3);

        // Verify all cells and partitions remain consistent
        assert_all_invariants(&field);
    }

    #[test]
    fn test_partition_complete_dissolution() {
        // 3x1 board: [(0,0) = Unknown, (1,0) = Opened(1), (2,0) = Unknown]
        // (1,0) has 2 unknown neighbors (choose(2, 1) = 2 > 1), so 1 partition of 3 cells remains.
        let mut field = MineField::create(".1.");
        field.partition();
        let c0 = field.cell_idx(Point::new(0, 0));
        let c1 = field.cell_idx(Point::new(1, 0));
        let c2 = field.cell_idx(Point::new(2, 0));

        assert_eq!(field.partitions.len(), 1);
        assert_eq!(field.cells[c1].neighbors.unknown(), W | E);
        assert_eq!(field.cells[c0].neighbors.opened(), !!E);
        assert_eq!(field.cells[c2].neighbors.opened(), !!W);

        // Flag (0, 0) as a Mine: basic_solve infers (2, 0) is Safe, and the repartition pass
        // dissolves the partition completely.
        field.update("*");
        field.partition();

        assert!(field.partitions.is_empty());
        assert!(field.cells[c2].value.is_safe());
        assert_eq!(
            field.cells[c1]
                .value
                .remaining_mines(field.cells[c1].neighbors),
            0
        );
        assert!(field.cells[c1].neighbors.unknown().is_empty());
        assert_eq!(field.cells[c1].neighbors.mines(), !!W);

        for cell in field.cells.iter() {
            assert_neighbor_invariants(cell.neighbors);
        }
    }

    #[test]
    fn test_batch_adjacent_cells_with_shared_opened_neighbor() {
        // 3x2 board: reveal (1, 0) as Opened(2) first
        let mut field = MineField::create(
            ".2.
             ...",
        );
        let c10 = field.cell_idx(Point::new(1, 0));
        assert_eq!(
            field.cells[c10]
                .value
                .remaining_mines(field.cells[c10].neighbors),
            2
        );

        // In one batch, set both (0, 0) and (2, 0) to Mine, and (1, 1) to Opened(2).
        // (1, 0) neighbors all three pending cells, so dedup keeps it queued at most once.
        field.update(
            "*.*
             .2.",
        );

        // Both (1, 0) and (1, 1) are adjacent to the two mines at (0, 0) and (2, 0),
        // so both have remaining_mines == 0, process_solved infers (0, 1) and (2, 1) as Safe,
        // and the post-process_solved partition pass dissolves the solved partition.
        let (c10, n10) = cell(&field, 1, 0);
        let (c11, n11) = cell(&field, 1, 1);
        assert_eq!(c10.remaining_mines(n10), 0);
        assert_eq!(c11.remaining_mines(n11), 0);

        assert_eq!(n10.mines(), W | E);
        assert!(n10.unknown().is_empty());

        assert_eq!(n11.mines(), NW | NE);
        assert!(n11.unknown().is_empty());

        assert!(field.partitions.is_empty());
        assert_all_invariants(&field);
    }

    #[test]
    fn test_repeated_and_reverted_staging_on_same_cell() {
        let mut field = MineField::create(".1.");
        let c1 = field.cell_idx(Point::new(1, 0));
        assert_eq!(
            field.cells[c1]
                .value
                .remaining_mines(field.cells[c1].neighbors),
            1
        );

        // Stage (0, 0) as Mine -> revert to Unknown -> stage again as Mine in one batch.
        // Neighbor (1, 0)'s mines and unknown masks must update cleanly.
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

        assert_eq!(field.cell(Point { x: 0, y: 0 }).value, UserCellValue::Mine);
        assert_eq!(field.cells[c1].neighbors.mines(), !!W);
        // process_solved now infers (2,0) is safe. Inferred cells are folded into the neighbor
        // masks, so it moves out of `unknown`.
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).inferred,
            InferredValue::Safe
        );
        assert!(field.cells[c1].neighbors.unknown().is_empty());
        assert_eq!(
            field.cells[c1]
                .value
                .remaining_mines(field.cells[c1].neighbors),
            0
        );
        assert_all_invariants(&field);
    }

    #[test]
    fn test_basic_solve_mine_and_safe_inferences_and_cascading() {
        // 4x1 strip: [(0,0)=Opened(1), (1,0)=Unknown, (2,0)=Opened(1), (3,0)=Unknown]
        // 1. (0,0)=Opened(1) has only 1 unknown neighbor (1,0) -> infers (1,0) is Mine.
        // 2. That satisfies (2,0)=Opened(1), which then infers (3,0) is Safe!
        let field = MineField::create("1.1.");
        let c0 = field.cell_idx(Point::new(0, 0));
        let c1 = field.cell_idx(Point::new(1, 0));
        let c2 = field.cell_idx(Point::new(2, 0));
        let c3 = field.cell_idx(Point::new(3, 0));

        assert!(field.cells[c1].value.is_mine());
        assert!(field.cells[c3].value.is_safe());

        // Verify inferred neighbor sets reflect the deductions
        assert_eq!(field.cells[c0].neighbors.mines(), !!E);
        assert!(field.cells[c0].neighbors.unknown().is_empty());
        assert_eq!(field.cells[c2].neighbors.mines(), !!W);
        assert!(field.cells[c2].neighbors.unknown().is_empty());

        assert_all_invariants(&field);
    }

    #[test]
    fn test_basic_solve_cascade_multi_step_chain() {
        // 6x1 strip: [(0,0)=1, (1,0)=., (2,0)=2, (3,0)=., (4,0)=1, (5,0)=.]
        // Hop 1: (0,0)=1 has 1 unknown neighbor (1,0) -> infers (1,0) is Mine.
        // Hop 2: (2,0)=2 now has 1 mine at (1,0), so 1 remaining mine for (3,0) -> infers (3,0) is
        // Mine. Hop 3: (4,0)=1 now has 1 mine at (3,0), so 0 remaining mines for (5,0) -> infers
        // (5,0) is Safe.
        let field = MineField::create("1.2.1.");
        let c1 = field.cell_idx(Point::new(1, 0));
        let c3 = field.cell_idx(Point::new(3, 0));
        let c5 = field.cell_idx(Point::new(5, 0));

        assert!(field.cells[c1].value.is_mine() && field.cells[c1].value.is_inferred());
        assert!(field.cells[c3].value.is_mine() && field.cells[c3].value.is_inferred());
        assert!(field.cells[c5].value.is_safe() && field.cells[c5].value.is_inferred());

        assert_all_invariants(&field);
    }

    #[test]
    fn test_basic_solve_detects_impossible_contradictory_clues() {
        // 3x1 strip: [(0,0)=Opened(0), (1,0)=Unknown, (2,0)=Opened(1)]
        // (0,0)=Opened(0) infers (1,0) is Safe, leaving (2,0)=Opened(1) with 0 available cells
        // and 1 remaining mine.
        let field = MineField::create("0.1");
        let c0 = field.cell_idx(Point::new(0, 0));
        let c2 = field.cell_idx(Point::new(2, 0));

        assert_ne!(
            field.cells[c0].value.is_invalid(field.cells[c0].neighbors),
            field.cells[c2].value.is_invalid(field.cells[c2].neighbors)
        );
        let invalid: Vec<_> = field.invalid_cells().collect();
        assert_eq!(invalid.len(), 1);
        assert_all_invariants(&field);
    }

    #[test]
    fn test_inference_compatible_update_preserves_inferences() {
        // 4x1 strip: [(0,0)=Opened(1), (1,0)=Unknown, (2,0)=Unknown, (3,0)=Unknown]
        // Round 1: Reveal (0,0)=Opened(1) -> infers (1,0) is Mine, and updates (2,0)'s
        // `mines` neighbor mask to include W.
        let mut field = MineField::create("1...");
        let c1 = field.cell_idx(Point::new(1, 0));
        let c2 = field.cell_idx(Point::new(2, 0));
        let c3 = field.cell_idx(Point::new(3, 0));
        assert!(field.cells[c1].value.is_mine());
        assert_eq!(field.cells[c2].neighbors.mines(), !!W);

        // Round 2 (inference-compatible): Reveal (2,0) as Opened(1).
        // Because (1,0)'s Mine inference is preserved, (2,0) immediately knows its 1 mine is at W
        // and infers (3,0) is Safe!
        field.update("..1");
        assert!(field.cells[c1].value.is_mine());
        assert!(field.cells[c3].value.is_safe());
        assert_all_invariants(&field);
    }

    #[test]
    fn test_inference_breaking_updates_clear_and_recompute_inferences() {
        // 3x1 strip: [(0,0), (1,0), (2,0)]
        // Round 1: Reveal (1,0) as Opened(2) -> both (0,0) and (2,0) are inferred as Mine.
        let mut field = MineField::create(".2.");
        let c0 = field.cell_idx(Point::new(0, 0));
        let c1 = field.cell_idx(Point::new(1, 0));
        let c2 = field.cell_idx(Point::new(2, 0));
        assert!(field.cells[c0].value.is_mine());
        assert!(field.cells[c2].value.is_mine());

        // Round 2 (Inference-breaking Case A): Change (1,0) from Opened(2) to Opened(1).
        // Neither (0,0) nor (2,0) can be inferred anymore; both reset to InferredValue::None.
        field.update(".1");
        assert!(!field.cells[c0].value.is_inferred());
        assert!(!field.cells[c2].value.is_inferred());
        assert_eq!(field.cells[c1].neighbors.unknown(), W | E);
        assert!(field.cells[c1].neighbors.mines().is_empty());
        assert_all_invariants(&field);

        // Round 3: Change (1,0) to Opened(0) -> both (0,0) and (2,0) are inferred as Safe.
        field.update(".0");
        assert!(field.cells[c0].value.is_safe());
        assert!(field.cells[c2].value.is_safe());

        // Round 4 (Inference-breaking Case B): Directly violate inference on (0,0) by setting it to
        // Mine, and simultaneously change (1,0) to Opened(1).
        // (2,0) must remain/be recomputed as Safe, and all neighbor/partition invariants must hold.
        field.update("*1");
        assert!(!field.cells[c0].value.is_inferred());
        assert!(field.cells[c2].value.is_safe());
        assert_all_invariants(&field);

        // Round 5 (Inference-breaking Case C): Dissolve the partition completely by resetting
        // (0,0) and (1,0) to Unknown. Verify (2,0)'s Safe inference is cleared even though no
        // new partition is created!
        field.update("__");
        assert!(field.partitions.is_empty());
        for cell in field.cells.iter() {
            assert!(!cell.value.is_inferred());
        }
        assert_all_invariants(&field);
    }

    #[test]
    fn test_inference_breaking_update_preserves_untouched_partitions() {
        // 5x1 strip: [(0,0)=Opened(1), (1,0)=Unknown, (2,0)=Unknown, (3,0)=Unknown,
        // (4,0)=Opened(1)] Two independent partitions:
        // - Left partition {(0,0), (1,0)} infers (1,0) is Mine.
        // - Right partition {(3,0), (4,0)} infers (3,0) is Mine.
        let mut field = MineField::create("1...1");
        let c1 = field.cell_idx(Point::new(1, 0));
        let c3 = field.cell_idx(Point::new(3, 0));
        let c4 = field.cell_idx(Point::new(4, 0));
        assert!(field.cells[c1].value.is_mine());
        assert!(field.cells[c3].value.is_mine());
        let right_pid = field.cells[c4].partition_id;

        // Trigger an inference-breaking update on the LEFT partition only:
        // change (0,0) from Opened(1) to Opened(0).
        // Left cell (1,0) must change from InferredValue::Mine to InferredValue::Safe,
        // while the untouched RIGHT partition (and cell (3,0)'s Mine inference) remains intact!
        field.update("0");
        assert!(field.cells[c1].value.is_safe());
        assert!(field.cells[c3].value.is_mine());
        assert_eq!(field.cells[c4].partition_id, right_pid);
        assert_eq!(
            field
                .cells()
                .filter_map(|v| (v.inferred == InferredValue::Safe).then_some(v.point))
                .collect::<Vec<_>>(),
            vec![Point { x: 1, y: 0 }]
        );
        assert_eq!(
            field
                .cells()
                .filter_map(|v| (v.inferred == InferredValue::Mine).then_some(v.point))
                .collect::<Vec<_>>(),
            vec![Point { x: 3, y: 0 }]
        );
        assert_all_invariants(&field);
    }

    #[test]
    fn test_invalid_resolved_by_editing_other_cell_or_invalid_cell_itself() {
        // 3x1 strip: [(0,0)=Opened(0), (1,0)=Unknown, (2,0)=Opened(1)]
        // One of (0,0) or (2,0) infers (1,0) first, leaving the other in `invalid_cells`.
        let mut field = MineField::create("0.1");
        let c1 = field.cell_idx(Point::new(1, 0));
        let invalid: Vec<_> = field.invalid_cells().collect();
        // Solver is free to infer the center cell from either clue first.
        if field.cells[c1].value.is_mine() {
            assert_eq!(invalid, vec![(0, 0).into()]);
        } else {
            assert_eq!(invalid, vec![(2, 0).into()]);
        }

        // Case A: Resolve the inconsistency by editing (0,0) (NOT (2,0))
        // from Opened(0) to Opened(1). `invalid_cells` is now empty and (1,0) is Mine.
        field.update("1");
        assert!(field.invalid_cells().next().is_none());
        assert!(field.cells[c1].value.is_mine());
        assert_all_invariants(&field);

        // Re-introduce the inconsistency sequentially: set (0,0) back to Opened(0).
        // One of the conflicting clues is again recorded in `invalid_cells`.
        field.update("0");
        let invalid: Vec<_> = field.invalid_cells().collect();
        if field.cells[c1].value.is_mine() {
            assert_eq!(invalid, vec![(0, 0).into()]);
        } else {
            assert_eq!(invalid, vec![(2, 0).into()]);
            assert!(field.cells[c1].value.is_safe());
        }

        // Case B: Resolve the inconsistency by editing (2,0) itself from Opened(1) to Opened(0).
        field.update("..0");
        assert!(field.invalid_cells().next().is_none());
        assert!(field.cells[c1].value.is_safe());
        assert_all_invariants(&field);
    }

    #[test]
    fn test_invalid_sequential_discovery_and_untouched_partition_preservation() {
        // 7x1 strip with two independent contradictory regions:
        // Left:  [(0,0), (1,0), (2,0)]
        // Right: [(4,0), (5,0), (6,0)]
        // Step 1: Set (2,0) = Opened(1) (infers (1,0) = Mine),
        // and set (4,0) = Opened(0), (6,0) = Opened(1) (invalidates one of (4,0)/(6,0)).
        let mut field = MineField::create("..1.0.1");
        let c1 = field.cell_idx(Point::new(1, 0));
        let c4 = field.cell_idx(Point::new(4, 0));
        let c6 = field.cell_idx(Point::new(6, 0));
        assert!(field.cells[c1].value.is_mine());
        assert_ne!(
            field.cells[c4].value.is_invalid(field.cells[c4].neighbors),
            field.cells[c6].value.is_invalid(field.cells[c6].neighbors)
        );
        assert_eq!(field.invalid_cells().count(), 1);

        // Step 2: Reveal (0,0) = Opened(0) on the left side.
        // Its Opened(0) conflicts with (2,0)=Opened(1), so `invalid_cells` now tracks both the
        // new left-side invalid clue and the untouched right-side contradiction.
        field.update("0");
        assert_eq!(field.invalid_cells().count(), 2);
        assert_ne!(
            field.cells[c4].value.is_invalid(field.cells[c4].neighbors),
            field.cells[c6].value.is_invalid(field.cells[c6].neighbors)
        );

        // Step 3: Resolve ONLY the left side by setting (0,0) = Opened(1) and (1,0) = Mine.
        // Because `invalid_cells` is persistent across updates, resolving the left side drops the
        // left clue from `invalid_cells` while continuing to report the untouched right-side
        // contradiction.
        field.update("1*");
        let invalid: Vec<_> = field.invalid_cells().collect();
        assert_eq!(invalid.len(), 1);
        assert!(invalid[0].x == 4 || invalid[0].x == 6);
        assert_ne!(
            field.cells[c4].value.is_invalid(field.cells[c4].neighbors),
            field.cells[c6].value.is_invalid(field.cells[c6].neighbors)
        );
        assert_all_invariants(&field);
    }

    #[test]
    fn test_repartition_after_basic_solve_splits_via_inferred_mine() {
        // 5x2 board where a bridge is inferred as Mine during process_solved,
        // splitting a single 10-cell partition into two independent 3-cell partitions:
        // - (2,0)=Opened(3) has only 3 unknown neighbors: (1,1), (2,1), (3,1) -> all 3 inferred as
        //   Mine!
        // - (1,0)=Opened(3) now has 2 inferred mines at (1,1) and (2,1), leaving 1 mine among
        //   {(0,0), (0,1)}!
        // - (3,0)=Opened(3) now has 2 inferred mines at (2,1) and (3,1), leaving 1 mine among
        //   {(4,0), (4,1)}!
        let mut field = MineField::create(
            ".333.
             .....",
        );
        field.partition();

        // (1,1), (2,1), (3,1) are inferred as Mine and removed from partitions (partition_id == 0).
        // (2,0) has no remaining unknown neighbors and gets partition_id == 0.
        // The board splits into two 3-cell partitions:
        // Left:  {(0,0), (0,1), (1,0)}
        // Right: {(3,0), (4,0), (4,1)}
        assert_eq!(field.partitions.len(), 2);
        let c20 = field.cell_idx(Point::new(2, 0));
        assert_eq!(field.cells[c20].partition_id, PartitionId::ZERO);
        for x in 1..=3 {
            let idx = field.cell_idx(Point { x, y: 1 });
            assert!(field.cells[idx].value.is_mine());
            assert_eq!(field.cells[idx].partition_id, PartitionId::ZERO);
        }

        let c00 = field.cell_idx(Point::new(0, 0));
        let c40 = field.cell_idx(Point::new(4, 0));
        let left_pid = field.cells[c00].partition_id;
        let right_pid = field.cells[c40].partition_id;
        assert_ne!(left_pid, PartitionId::ZERO);
        assert_ne!(right_pid, PartitionId::ZERO);
        assert_ne!(left_pid, right_pid);
        assert_eq!(partition_cell_count(&field, left_pid), 3);
        assert_eq!(partition_cell_count(&field, right_pid), 3);
        assert_all_invariants(&field);
    }

    #[test]
    fn test_index_pending_updates_masks_and_logs_neighbors() {
        let mut field = MineField::new(3, 1).unwrap();
        let c0 = field.cell_idx(Point::new(0, 0));
        let c1 = field.cell_idx(Point::new(1, 0));
        let c2 = field.cell_idx(Point::new(2, 0));
        field.pending.push(IndexedCellValue {
            idx: c1,
            value: CellValue::for_mine_count(1),
        });

        field.index_pending();

        // pending is drained and the neighbors' masks reflect the new known cell
        assert!(field.pending.is_empty());
        assert_eq!(field.cells[c1].value, CellValue::for_mine_count(1));
        assert_eq!(field.cells[c0].neighbors.opened(), !!E);
        assert_eq!(field.cells[c2].neighbors.opened(), !!W);
        assert_eq!(field.cells[c1].neighbors.unknown(), W | E);

        // only the changed cell is queued for solving
        let queued: Vec<CellIdx> = field.solved_queue.iter().collect();
        assert_eq!(queued, vec![c1]);
    }

    #[test]
    fn test_partition_invariants_hold_after_merge() {
        let mut field = MineField::create(
            "1...1
             .....",
        );
        field.partition();
        assert_all_invariants(&field);
        field.update("..2");
        field.partition();
        assert_eq!(field.partitions.len(), 1);
        assert_all_invariants(&field);
        // pending/desolved queues are fully drained after a solve pass
        assert!(field.pending.is_empty());
        assert!(field.pending_partition_queue.is_empty());
        assert!(field.desolved_queue.is_empty());
        assert!(field.solved_queue.is_empty());
    }

    #[test]
    fn test_partition_split_leaves_no_stale_partition_ids() {
        // Initially one partition {0..=4} bridged through cell 2.
        let mut field = MineField::create(".1.1.");
        field.partition();
        assert_eq!(field.partitions.len(), 1);

        // Reverting cell 1 to Unknown leaves only {2, 3, 4} connected.
        field.update("._");
        field.partition();
        assert_eq!(field.partitions.len(), 1);
        let c1 = field.cell_idx(Point::new(1, 0));
        assert_eq!(field.cells[c1].partition_id, PartitionId::ZERO);
        assert_all_invariants(&field);
    }

    #[test]
    fn test_partition_dissolution_leaves_no_stale_partition_ids() {
        let mut field = MineField::create(".1.");
        field.partition();
        assert_eq!(field.partitions.len(), 1);

        field.update("._");
        field.partition();
        assert!(field.partitions.is_empty());
        for cell in field.cells.iter() {
            assert_eq!(cell.partition_id, PartitionId::ZERO);
        }
        assert_all_invariants(&field);
    }

    #[test]
    fn test_unchanged_update_does_not_rebuild_partitions() {
        let mut field = MineField::create(
            "1...1
             .....",
        );
        let before: Vec<_> = field.cells.iter().map(|c| c.partition_id).collect();

        field.update("1...1");
        let after: Vec<_> = field.cells.iter().map(|c| c.partition_id).collect();
        assert_eq!(before, after);
        assert_all_invariants(&field);
    }

    #[test]
    fn test_solve_queue_with_duplicates() {
        let field = MineField::create(
            "2.13
             2.1.",
        );
        assert!(field.invalid_cells().next().is_some());
        assert_all_invariants(&field);
    }

    #[test]
    fn test_partition_create_connected_bipartite_component() {
        // 3x1 board: [Opened(1), Unknown, Opened(2)]
        let mut field = MineField::new(3, 1).unwrap();
        let c0 = field.cell_idx(Point::new(0, 0));
        let c1 = field.cell_idx(Point::new(1, 0));
        let c2 = field.cell_idx(Point::new(2, 0));
        field.cells[c0].value = CellValue::for_mine_count(1);

        field.cells[c1].value = CellValue::UNKNOWN;
        field.cells[c1].neighbors.set_opened(W | E);
        field.cells[c1].neighbors.set_unknown(DirectionSet::EMPTY);

        field.cells[c2].value = CellValue::for_mine_count(2);

        field.pending_partition_queue.push(&mut field.cells, c0);
        field.partition();
        let id = field.cells[c0].partition_id;
        assert_ne!(id, PartitionId::ZERO);
        assert_eq!(field.cells[c1].partition_id, id);
        assert_eq!(field.cells[c2].partition_id, id);

        let mut members = field.partitions[&id].members().collect::<Vec<_>>();
        members.sort();
        assert_eq!(members, vec![c0, c1, c2]);
    }

    #[test]
    fn test_minefield_clone_and_rebuild_from_scratch() {
        let spec = "111\n1*1\n111";
        let field = MineField::create(spec);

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
    fn test_queue_draining_and_solved_queue_flag_lifecycle() {
        let mut field = MineField::create("1.1\n...\n1.1");
        field.partition();
        assert!(field.pending.is_empty());
        assert!(field.desolved_queue.is_empty());
        assert!(field.solved_queue.is_empty());
        assert!(field.pending_partition_queue.is_empty());
        for cell in field.cells.iter() {
            assert!(!cell.flags.is_marked(FlagMask::DESOLVE_FLAG));
            assert!(!cell.flags.is_marked(FlagMask::SOLVED_QUEUE));
            assert!(!cell.flags.is_marked(FlagMask::PENDING_PARTITION));
        }

        // Before `process_solved` runs, `index_pending` queues opened cells on `solved_queue`.
        let c00 = field.cell_idx(Point::new(0, 0));
        field.pending.push(IndexedCellValue {
            idx: c00,
            value: CellValue::UNKNOWN,
        });
        field.index_pending();
        assert!(!field.desolved_queue.is_empty());
        for idx in field.solved_queue.iter() {
            assert!(field.cells[idx].value.is_opened());
            assert!(field.cells[idx].flags.is_marked(FlagMask::SOLVED_QUEUE));
        }

        field.process_desolved();
        field.process_solved();
        assert!(field.solved_queue.is_empty());
        assert!(!field.cells[c00].flags.is_marked(FlagMask::SOLVED_QUEUE));
        field.partition();
        assert!(field.pending_partition_queue.is_empty());
        assert_all_invariants(&field);
    }

    #[test]
    fn test_process_desolved_multiple_partitions_avoids_redundant_walks() {
        // Two independent partitions: left (0,0) and right (4,0)
        let mut field = MineField::create("1...1\n.....");
        field.partition();
        assert_eq!(field.partitions.len(), 2);
        let pid_before = field.next_partition_id;

        // Break both partitions in the same cycle by reverting both back to unknown
        field.update("_..._\n.....");
        assert!(field.desolved_queue.is_empty());
        // next_partition_id should not experience runaway increments
        assert!(field.next_partition_id <= pid_before.inc());
        assert_all_invariants(&field);
    }

    #[test]
    fn test_non_count_on_solved_queue() {
        let mut field = MineField::create(".11.");
        // Reset both `1` cells to Unknown. Processing the first puts both into `desolved_queue`
        // and cell #2 into `solved_queue`; resetting the second leaves a non-opened cell in
        // `solved_queue`.
        field.update(".__");
        field.partition();
        assert!(field.partitions.is_empty());
        for cell in field.cells() {
            assert_eq!(cell.value, UserCellValue::Unknown);
            assert_eq!(cell.inferred, InferredValue::None);
        }
        assert_all_invariants(&field);

        let mut field = MineField::create(".111.\n.....");
        field.update(".__");
        field.partition();
        assert_eq!(field.partitions.len(), 1);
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
        assert_all_invariants(&field);
    }

    #[test]
    fn test_adjacent_walls_solve_isolation_and_reversion() {
        let mut field = MineField::new(3, 1).unwrap();
        let c0 = field.cell_idx((0, 0).into());
        let c1 = field.cell_idx((1, 0).into());
        change_cell_value(&mut field, c0, CellValue::WALL);
        change_cell_value(&mut field, c1, CellValue::WALL);
        change_cell_value(&mut field, c0, CellValue::UNKNOWN);

        // Solving an open cell adjacent to a wall must not overwrite the wall
        change_cell_value(&mut field, c0, CellValue::for_mine_count(0));
        field.solve();
        assert_eq!(
            field.cells[c1].value,
            CellValue::WALL,
            "Wall at (1, 0) was overwritten by solver!"
        );

        // Reverting the second wall restores bidirectional connections between playable cells
        change_cell_value(&mut field, c1, CellValue::UNKNOWN);
        assert!(
            !(field.cells[c0].neighbors.unknown() & crate::solver::grid::E).is_empty(),
            "Cell (0, 0) should see (1, 0) as Unknown (E)"
        );
        assert!(
            !(field.cells[c1].neighbors.opened() & crate::solver::grid::W).is_empty(),
            "Cell (1, 0) should see (0, 0) as Opened (W)"
        );
        for cell in field.cells.iter() {
            assert_neighbor_invariants(cell.neighbors);
        }
    }

    #[test]
    fn test_revert_cleared_neighbor_reinfers_from_other_clue() {
        // (0,0)=0 infers (1,0) as Cleared; (2,0)=1 has Mine at (3,0) so remaining_mines == 0.
        let mut field = MineField::create("0.1*");
        let p1 = Point::new(1, 0);
        assert_eq!(field.cell(p1).inferred, InferredValue::Safe);

        // Reverting (0,0) to Unknown runs desolve on (1,0) (Cleared -> Unknown).
        // (2,0)=1 must be re-queued on solved_queue and re-infer (1,0) as Safe!
        field.update("_");
        assert_eq!(field.cell(p1).inferred, InferredValue::Safe);
        for cell in field.cells.iter() {
            assert_neighbor_invariants(cell.neighbors);
        }
    }

    #[test]
    fn test_revert_opened_to_unknown_triggers_neighbor_solve() {
        // Both cells opened: (0,0)=0 and (1,0)=1
        let mut field = MineField::create("01");
        let p1 = Point::new(1, 0);
        assert_eq!(field.cell(p1).value, UserCellValue::Opened(1));

        // Reverting (1,0) to Unknown gives (0,0)=0 an Unknown neighbor, so (0,0) must
        // solve (1,0) as Safe.
        field.update("._");
        assert_eq!(field.cell(p1).value, UserCellValue::Unknown);
        assert_eq!(field.cell(p1).inferred, InferredValue::Safe);
        for cell in field.cells.iter() {
            assert_neighbor_invariants(cell.neighbors);
        }
    }

    #[test]
    fn test_1x1_and_zero_dimension_boards() {
        assert!(matches!(
            MineField::new(5, 0),
            Err(SolverError::AreaTooSmall)
        ));
        assert!(matches!(
            MineField::new(0, 5),
            Err(SolverError::AreaTooSmall)
        ));

        let single_mine = MineField::with_mine_count(1, 1, 1).unwrap();
        assert_eq!(single_mine.mine_count(), Some(1));
        assert_eq!(single_mine.width(), 1);
        assert_eq!(single_mine.height(), 1);

        let f_zero = MineField::create("0");
        assert_eq!(
            f_zero.cell(Point::new(0, 0)).value,
            UserCellValue::Opened(0)
        );
        assert!(f_zero.partitions.is_empty());

        let f_unknown = MineField::create(".");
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
        let mut field = MineField::create("1...");
        let flagged_1: Vec<_> = field.inferred_mine_cells().collect();
        assert_eq!(flagged_1, vec![Point::new(1, 0)]);
        assert!(field.inferred_safe_cells().next().is_none());

        // Confirming the inferred mine directly updates `inferred_mine_cells` to no longer include
        // it.
        field.update(".*..");
        assert!(field.inferred_mine_cells().next().is_none());

        // Revealing (2, 0)=1 uses confirmed mine at (1, 0) and newly infers (3, 0) as CLEARED.
        field.update("..1.");
        let cleared_3: Vec<_> = field.inferred_safe_cells().collect();
        assert_eq!(cleared_3, vec![Point::new(3, 0)]);

        // Unrelated updates preserve previously discovered `inferred_mine_cells` across basic
        // solves.
        let mut field2 = MineField::create("1..@...");
        assert_eq!(
            field2.inferred_mine_cells().collect::<Vec<_>>(),
            vec![(1, 0).into()]
        );
        field2.update("......0");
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
        assert_eq!(all_cells[3].inferred, InferredValue::Safe);
    }

    #[test]
    fn test_confirming_inferred_cells_is_non_breaking() {
        // 1.1.. -> (1,0)=Flagged, (3,0)=Cleared
        let mut field = MineField::create("1.1..");
        let c1 = field.cell_idx(Point::new(1, 0));
        let c3 = field.cell_idx(Point::new(3, 0));
        assert_eq!(field.cells[c1].value, CellValue::FLAGGED);
        assert_eq!(field.cells[c3].value, CellValue::CLEARED);

        // Confirming Flagged -> Mine and Cleared -> Opened(1) are both NonBreaking.
        // Because (3,0)=1 now has 1 unknown neighbor (4,0) and 0 mines, (4,0) is inferred as Mine.
        change_cell_value(&mut field, c1, CellValue::MINE);
        change_cell_value(&mut field, c3, CellValue::for_mine_count(1));
        field.basic_solve();
        assert_eq!(field.cell(Point::new(4, 0)).inferred, InferredValue::Mine);
    }

    #[test]
    fn test_wall_partition_split_and_rebridge() {
        // Two '1' clues bridged across (2,0)=2 into one 10-cell partition
        let mut field = MineField::create(
            "1...1
             .....",
        );
        field.update("..2");
        field.partition();
        assert_eq!(field.partitions.len(), 1);

        // Replacing the bridge (2,0) with an interior wall splits into two 4-cell partitions
        field.update("..@");
        field.partition();
        assert_eq!(field.partitions.len(), 2);
        let c00 = field.cell_idx(Point::new(0, 0));
        let c40 = field.cell_idx(Point::new(4, 0));
        assert_ne!(field.cells[c00].partition_id, field.cells[c40].partition_id);

        // Restoring (2,0) as Opened(2) bridges the two partitions back into one
        field.update("..2");
        field.partition();
        assert_eq!(field.partitions.len(), 1);
        assert_eq!(field.cells[c00].partition_id, field.cells[c40].partition_id);
        assert_all_invariants(&field);
    }

    #[test]
    fn test_set_cell_updates_board_and_infers() {
        let mut field = MineField::new(3, 1).unwrap();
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
        assert_eq!(
            field.cell(Point { x: 1, y: 0 }).inferred,
            InferredValue::Mine
        );
        assert_all_invariants(&field);
    }

    #[test]
    fn test_set_cells_out_of_bounds_returns_error_without_solving() {
        let mut field = MineField::create("1..\n...");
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
                p: Point { x: 1, y: 1 },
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
        let field = MineField::new(2, 2).unwrap();
        assert!(std::panic::catch_unwind(|| field.cell(Point { x: 2, y: 0 })).is_err());
        assert!(std::panic::catch_unwind(|| field.cell(Point { x: 0, y: 2 })).is_err());
    }

    #[test]
    fn test_minefield_display_formatting() {
        // 6x2 board exercising Opened ('1', '0'), Inferred Mine ('x'), Wall ('@'), Mine ('*'),
        // Inferred Safe ('#'), and Unknown ('.')
        let field = MineField::create("1.@*..\n@@...0");
        let expected = "\
            1x@*##\n\
            @@..#0\n";
        assert_eq!(field.to_string(), expected);
    }

    #[test]
    fn test_minefield_create_and_display_with_mines_header() {
        let mut field = MineField::create(
            "mines: 1
             1..
             ...",
        );
        assert_eq!(field.mine_count(), Some(1));
        assert!(field.solve_until_safe());
        let displayed = field.to_string();
        assert_eq!(displayed, "mines: 1\n1.#\n..#\n");
        let reparsed = MineField::create(&displayed);
        assert_eq!(reparsed.mine_count(), Some(1));

        field.update("mines: 1\n10.\n...");
        assert_eq!(field.cell(Point::new(1, 0)).value, UserCellValue::Opened(0));

        assert!(std::panic::catch_unwind(|| MineField::create("mines: nope\n..")).is_err());
        assert!(std::panic::catch_unwind(|| MineField::create("mines: 5\n..")).is_err());
        assert!(std::panic::catch_unwind(|| MineField::create("+.")).is_err());
        let mut mismatch = field.clone();
        assert!(std::panic::catch_unwind(move || mismatch.update("mines: 2\n...")).is_err());
    }

    #[test]
    fn test_singleton_partition_cleanup_resets_nonzero_partition_id() {
        // (0,0)=1 and (1,0)=1 share 2 unknown cells {(0,1), (1,1)} in a 4-cell partition
        let mut field = MineField::create("11.\n...");
        field.partition();
        let c10 = field.cell_idx(Point::new(1, 0));
        let pid = field.cells[c10].partition_id;
        assert_ne!(pid, PartitionId::ZERO);

        // Reveal (2,0)=0 -> infers (1,1) Safe. Now (1,0)=1 has only 1 unknown neighbor (0,1),
        // which infers (0,1) Mine, dissolving the entire partition and resetting partition_ids.
        field.update("..0");
        field.partition();
        assert!(field.partitions.is_empty());
        assert_eq!(field.cells[c10].partition_id, PartitionId::ZERO);
        assert_all_invariants(&field);
    }

    #[test]
    fn test_solve_with_step_limit_interrupts_runaway_and_estimates_probabilities() {
        // Degenerate lattice of '4' clues surrounded by unknowns has huge branching with little
        // pruning; also include a small tractable 1-2-1 partition separated by a wall column.
        let mut field = MineField::create(
            ".......@...
             .4.4.4.@121
             .......@@@@
             .4.4.4.@@@@
             .......@@@@",
        );

        let summary = field.solve_with_step_limit_summary(500);
        assert!(!summary.is_complete());
        // The small 1-2-1 partition runs first and finishes completely, forcing its safe/mine
        // cells.
        assert_eq!(summary.interrupted, 1);
        assert_eq!(summary.skipped_too_large, 0);
        assert_eq!(field.metrics.counter(Counter::PartitionsSolved), 1);
        assert_eq!(field.metrics.counter(Counter::PartitionSolveSteps), 500);

        // Forced cells from the solved 1-2-1 partition were marked CLEARED / FLAGGED; the
        // interrupted 4-4-4 partition emitted NO forced inferences even if some cells happened to
        // stay 0 or 1 across sampled leaves.
        let inferred: Vec<_> = field
            .inferred_safe_cells()
            .chain(field.inferred_mine_cells())
            .collect();
        assert_eq!(inferred.len(), 3);
        for pt in inferred {
            assert!(pt.x >= 8 && pt.y == 0);
        }

        // Partial tallies from the interrupted 4-4-4 partition still produce bounded best-guess
        // probabilities marked `Estimated`.
        let frontier: Vec<_> = field.frontier_cells().collect();
        assert!(!frontier.is_empty());
        assert!(frontier.iter().all(|f| {
            matches!(f.probability, CellProbability::Estimated(p) if (0.0..=1.0).contains(&p))
                && f.point.x < 7
        }));
    }

    #[test]
    fn test_solve_with_step_limit_completes_when_re_run_with_unlimited_budget() {
        let mut field = MineField::create(
            "1.1
             ...
             1.1",
        );
        // Step limit of 1 interrupts before finishing, leaving no forced cells
        let interrupted = field.solve_with_step_limit_summary(1);
        assert_eq!(interrupted.interrupted, 1);
        assert_eq!(field.metrics.counter(Counter::PartitionsSolved), 0);
        assert!(field.inferred_safe_cells().next().is_none());
        assert!(field.inferred_mine_cells().next().is_none());

        // Re-running with a full budget overwrites the incomplete cache and finishes cleanly.
        assert!(field.solve());
        assert_eq!(field.metrics.counter(Counter::PartitionsSolved), 1);
    }

    #[test]
    fn test_solve_with_step_limit_skips_oversized_partitions() {
        let width = 130usize;
        let spec = format!("{}\n{}", "1".repeat(width), ".".repeat(width));
        let mut field = MineField::create(&spec);

        let summary = field.solve_with_step_limit_summary(10_000);
        assert!(!summary.is_complete());
        assert_eq!(summary.interrupted, 0);
        assert_eq!(summary.skipped_too_large, 1);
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
        // Opened(1) at (1,0) already touches two Mines -> remaining_mines == -1
        let mut field = MineField::create("*1*");
        let c1 = field.cell_idx(Point::new(1, 0));
        assert_eq!(
            field.cells[c1]
                .value
                .remaining_mines(field.cells[c1].neighbors),
            -1
        );
        assert_eq!(
            field.invalid_cells().collect::<Vec<_>>(),
            vec![Point { x: 1, y: 0 }]
        );

        // Removing one mine brings (1,0) back to valid and satisfies it cleanly
        field.update("_");
        assert!(field.invalid_cells().next().is_none());
        assert_eq!(
            field.cells[c1]
                .value
                .remaining_mines(field.cells[c1].neighbors),
            0
        );
        assert_all_invariants(&field);
    }

    fn create_with_mine_count(spec: &str, mine_count: u32) -> MineField {
        MineField::create_helper(Some(mine_count), spec)
    }

    #[test]
    fn test_deferred_partitioning_and_probability_lifecycle() {
        // 1-2-1 is brute-force solvable (not basic-solvable), `.1.` stays 50/50, and `*` / `.`
        // at the far right are separated by walls.
        let mut field = MineField::create(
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

        // Explicit solve() builds partitions, marks CLEARED/FLAGGED, and populates probabilities.
        assert!(field.solve());
        assert!(!field.partitions.is_empty());
        assert_eq!(
            field.inferred_safe_cells().collect::<Vec<_>>(),
            vec![Point::new(1, 1)]
        );
        assert_eq!(
            field.inferred_mine_cells().collect::<Vec<_>>(),
            vec![Point::new(0, 1), Point::new(2, 1)]
        );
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
        field.update("1");
        assert!(field.cell_probability(Point::new(4, 0)).is_calculated());
        field.update("........0");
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
        let mut field = MineField::create(".1.1.");
        field.solve();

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
        let mut field = MineField::create(".1.1.");
        field.solve();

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

        field.solve_with_step_limit_and_density(u64::MAX, 0.5);
        assert!(
            matches!(field.cell_probability(Point::new(2, 0)), CellProbability::Estimated(p) if (p - 0.5).abs() < 1e-12)
        );
        assert!(
            matches!(field.cell_probability(Point::new(0, 0)), CellProbability::Estimated(p) if (p - 0.5).abs() < 1e-12)
        );

        field.solve_with_step_limit_and_density(u64::MAX, 0.0);
        assert!(
            matches!(field.cell_probability(Point::new(2, 0)), CellProbability::Estimated(p) if (p - 1.0).abs() < 1e-12)
        );
        assert!(
            matches!(field.cell_probability(Point::new(0, 0)), CellProbability::Estimated(p) if p.abs() < 1e-12)
        );

        field.solve_with_step_limit_and_density(u64::MAX, 1.0);
        assert!(
            matches!(field.cell_probability(Point::new(2, 0)), CellProbability::Estimated(p) if p.abs() < 1e-12)
        );
        assert!(
            matches!(field.cell_probability(Point::new(0, 0)), CellProbability::Estimated(p) if (p - 1.0).abs() < 1e-12)
        );

        // Single mine-count partition doesn't depend on density, so probabilities are Exact.
        let mut exact_single = MineField::create(".1.");
        exact_single.solve();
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
        field_m1.solve();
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
        field_m2.solve();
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
        multi.solve();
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
        field.solve();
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
        let mut field = MineField::with_mine_count(100, 100, 1806).unwrap();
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
        field.solve();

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
        let summary_low = low_density.solve_with_step_limit_summary(500);
        assert_eq!(summary_low.interrupted, 1);
        assert_eq!(low_density.metrics.counter(Counter::PartitionsSolved), 1);

        let mut high_density = create_with_mine_count(spec, 28);
        let summary_high = high_density.solve_with_step_limit_summary(500);
        assert_eq!(summary_high.interrupted, 1);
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
        assert!(f_rem1.solve());
        assert_eq!(f_rem1.cell((1, 1).into()).inferred, InferredValue::Mine);
        for pt in [(0, 0), (1, 0), (0, 1)] {
            assert_eq!(f_rem1.cell(pt.into()).inferred, InferredValue::Safe);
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
        assert!(f_rem2.solve());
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
        assert!(f_rem3.solve());
        assert_eq!(f_rem3.cell((1, 1).into()).inferred, InferredValue::Safe);
        assert_eq!(
            f_rem3.cell_probability((1, 1).into()),
            CellProbability::Exact(0.0)
        );
        for pt in [(0, 0), (1, 0), (0, 1)] {
            assert_eq!(f_rem3.cell(pt.into()).inferred, InferredValue::Mine);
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
        assert!(field.solve());
        // Calling solve() again stays idempotent.
        assert!(field.solve());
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
        assert!(empty.solve());
        assert_eq!(empty.inferred_safe_cells().count(), 3);
        for pt in [(1, 0), (0, 1), (1, 1)] {
            assert_eq!(empty.cell(pt.into()).inferred, InferredValue::Safe);
            assert_eq!(
                empty.cell_probability(pt.into()),
                CellProbability::Exact(0.0)
            );
        }
    }

    #[test]
    fn test_solve_until_safe_solves_smallest_first_without_probabilities() {
        // Three disconnected components separated by walls:
        // - Small (x=0..1, 3 cells): `1.` (ambiguous -> yields 0 CLEARED cells)
        // - Medium (x=3..5, 6 cells): 1-2-1 (`121 / ...` -> yields CLEARED at (4,1))
        // - Large (x=7..11, 10 cells): 1-1-2-1-1 (`11211 / .....` -> stays unsolved!)
        let mut field = MineField::create(
            "1.@121@11211
             ..@...@.....",
        );

        assert!(field.solve_until_safe());
        assert_eq!(
            field.inferred_safe_cells().collect::<Vec<_>>(),
            vec![(4, 1).into()]
        );
        assert_eq!(
            field.inferred_mine_cells().collect::<Vec<_>>(),
            vec![(3, 1).into(), (5, 1).into()]
        );

        // Largest partition was not solved yet; small and medium were solved.
        let largest_pid = field.cells[field.cell_idx((7, 0).into())].partition_id;
        assert_ne!(largest_pid, PartitionId::ZERO);
        assert!(field.partitions[&largest_pid].stats().is_none());

        let small_pid = field.cells[field.cell_idx((0, 0).into())].partition_id;
        assert!(field.partitions[&small_pid].stats().is_some());

        // Probabilities are not calculated until full solve().
        assert_eq!(
            field.cell_probability((1, 0).into()),
            CellProbability::NotCalculated
        );
        assert!(
            field
                .frontier_cells()
                .all(|f| f.probability == CellProbability::NotCalculated)
        );

        // Accessing probabilities requires solve(), which completes the skipped large partition.
        assert!(field.solve());
        assert!(field.partitions[&largest_pid].stats().is_some());
        assert!(field.cell_probability((1, 0).into()).is_calculated());
        assert!(
            field
                .frontier_cells()
                .all(|f| f.probability.is_calculated())
        );

        // Calling solve_until_safe() when no CLEARED cells exist and full solve is cached
        // preserves calculated probabilities and returns false.
        let mut stuck = MineField::create(".1.");
        assert!(!stuck.solve_until_safe());
        assert_eq!(
            stuck.cell_probability((0, 0).into()),
            CellProbability::NotCalculated
        );
        assert!(stuck.solve());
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
        assert!(solved_by_global.solve());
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
        assert!(ambiguous.solve());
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
        let mut field = MineField::create(".1.1.");
        assert!(field.solve_with_step_limit_and_density(10_000, 0.20));
        let first_steps = field.metrics.counter(Counter::PartitionSolveSteps);
        assert!(first_steps > 0);
        let partitions_created = field.metrics.counter(Counter::PartitionsCreated);
        assert_eq!(field.metrics.counter(Counter::PartitionsSolved), 1);
        assert_eq!(field.metrics.partition_profile().bucket_count(5), 1);
        assert!(matches!(
            field.cell_probability((2, 0).into()),
            CellProbability::Estimated(p) if (p - 0.8).abs() < 1e-12
        ));

        // Repeat solve with the same density is memoized completely.
        assert!(field.solve_with_step_limit_and_density(10_000, 0.20));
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
        assert!(field.solve_with_step_limit_and_density(10_000, 0.50));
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
        let mut field = MineField::with_mine_count(3, 1, 1).unwrap();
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
        assert_eq!(field.opened_count(), 2);
        // Cell (2, 0) was inferred FLAGGED by basic_solve via the adjacent `1` clue.
        assert_eq!(field.unknown_count(), 0);
        assert!(field.is_won());
        assert_all_invariants(&field);

        // Even with an isolated exterior mine that has never been inferred/flagged, opening all
        // safe cells wins (`4x1` with 2 mines: `(2, 0)` is flagged by clue `1`, while `(3, 0)`
        // stays `UNKNOWN`).
        let mut with_unflagged_mine = MineField::with_mine_count(4, 1, 2).unwrap();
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
        assert_eq!(with_unflagged_mine.opened_count(), 2);
        assert_eq!(with_unflagged_mine.unknown_count(), 1);
        assert!(with_unflagged_mine.is_won());
        assert_all_invariants(&with_unflagged_mine);

        // Un-opened CLEARED cells do not count as won until opened.
        let mut pending_cleared = MineField::with_mine_count(3, 1, 1).unwrap();
        pending_cleared
            .set_cells([UserCell {
                point: Point::new(0, 0),
                value: UserCellValue::Opened(0),
            }])
            .unwrap();
        // (1, 0) was inferred CLEARED by basic_solve via the adjacent `0` clue, not opened yet.
        assert_eq!(pending_cleared.opened_count(), 1);
        assert_eq!(pending_cleared.unknown_count(), 1);
        assert!(!pending_cleared.is_won());

        // Without mine_count: won only when no Unknown or un-opened CLEARED cells remain.
        let mut unbounded = MineField::create("1..\n");
        assert!(!unbounded.is_won());
        unbounded.update("*10");
        assert!(unbounded.is_won());
        assert_all_invariants(&unbounded);

        // Interior walls reduce playable non-mine cells accurately.
        let mut walled = MineField::with_mine_count(3, 1, 1).unwrap();
        walled.update("0@.");
        assert_eq!(walled.opened_count(), 1);
        assert_eq!(walled.unknown_count(), 1);
        assert_eq!(walled.wall_count, 1);
        assert!(walled.is_won());
        assert_all_invariants(&walled);

        // Contradictory clues never report is_won.
        let mut invalid = MineField::with_mine_count(2, 1, 1).unwrap();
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
        // 4x2 board with clue `1` at (0, 0) and 3 total mines:
        // Frontier unknowns touching (0, 0): {(1, 0), (0, 1), (1, 1)} (partition has 1 mine).
        // Exterior unknowns: {(2, 0), (3, 0), (2, 1), (3, 1)} (4 cells sharing 2 mines => 0.5).
        let mut field = MineField::with_mine_count(4, 2, 3).unwrap();
        field.update("1");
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

        assert!(field.solve());
        assert_eq!(field.exterior_probability(), CellProbability::Exact(0.5));
        assert_all_invariants(&field);

        // Revealing an opened clue covering the remaining exterior cells leaves zero exterior
        // cells, so exterior_cells() is empty and exterior_probability() returns NotCalculated even
        // after solving.
        field.update("...2");
        assert_eq!(field.exterior_cells().next(), None);
        assert_eq!(field.exterior_probability(), CellProbability::NotCalculated);
        assert!(field.solve());
        assert_eq!(field.exterior_cells().next(), None);
        assert_eq!(field.exterior_probability(), CellProbability::NotCalculated);
        assert_all_invariants(&field);

        // Reverting (3, 0) back to Unknown rolls back `exterior_cursor` so exterior cells reappear.
        field.update("..._");
        assert_eq!(
            field.exterior_cells().collect::<Vec<_>>(),
            vec![
                Point::new(2, 0),
                Point::new(3, 0),
                Point::new(2, 1),
                Point::new(3, 1)
            ]
        );
        assert!(field.solve());
        assert_eq!(field.exterior_probability(), CellProbability::Exact(0.5));
        assert_all_invariants(&field);

        // When no exterior cells exist on an exact-solved board from the start,
        // exterior_probability is NotCalculated rather than Exact(0.0).
        let mut no_ext = create_with_mine_count(".1.", 1);
        assert!(no_ext.solve());
        assert_eq!(no_ext.exterior_cells().next(), None);
        assert_eq!(
            no_ext.exterior_probability(),
            CellProbability::NotCalculated
        );
    }
}
