//! Playable Minesweeper [`Game`] utilities for stepping a [`MineField`] through a ground-truth
//! [`Board`] or constructing scenarios from compact ASCII specs (see
//! [`crate#specification-format`]).

use std::fmt::{self, Display, Formatter};
use std::time::Duration;

use crate::{
    BoardConfig, DifficultyLevel, Dimensions, EntropySource, Hint, HintKind, HintOptions,
    InferredValue, MineField, Point, SolveOptions, StartConstraint,
    board::Board,
    cell::{CellIdx, CellValue, IndexedCellValue, UserCell, UserCellValue, cell_idx},
    options::{SolveBudget, SolverError},
};

/// Reason [`Game::advance_to_level`] stopped advancing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdvanceStop {
    /// Stopped right before a logical move with `level >= target_level`.
    ReachedTarget,
    /// Board was completely solved before reaching `target_level`.
    Won,
    /// Logical solving stalled and a guess is required before reaching `target_level`.
    NeedsGuess,
    /// Search timed out or exhausted its work budget before reaching a stopping condition.
    Interrupted,
}

/// Result of advancing a [`Game`] by opening the simplest logical move at each step (no
/// chording) toward a target [`DifficultyLevel`].
#[derive(Debug, Clone, PartialEq)]
pub struct AdvanceResult {
    /// Why advancement stopped.
    pub stop: AdvanceStop,
    /// Next logical hint when `stop == AdvanceStop::ReachedTarget` (otherwise `None`).
    pub next_hint: Option<Hint>,
    /// Number of single-cell moves expanded before stopping.
    pub steps: u32,
}

#[derive(Debug, Clone, Default)]
struct ExpandScratch {
    visited_epoch: Vec<u32>,
    epoch: u32,
    zero_queue: Vec<Point>,
}

impl ExpandScratch {
    fn prepare(&mut self, area: usize) {
        if self.visited_epoch.len() != area {
            self.visited_epoch.resize(area, 0);
            self.epoch = 1;
        } else {
            self.epoch = self.epoch.wrapping_add(1);
            if self.epoch == 0 {
                self.visited_epoch.fill(0);
                self.epoch = 1;
            }
        }
        self.zero_queue.clear();
    }
}

/// Pairs a ground-truth [`Board`] with a live [`MineField`] for incremental play, zero-region
/// expansion, and replay testing.
///
/// Unlike [`MineField::from_spec`], which directly sets visible cell states without requiring a
/// full mine layout, `Game` holds a complete [`Board`] while keeping playable
/// [`MineField`] cells [`crate::CellValue::Unknown`] (and pre-populating any [`Board`] interior
/// walls as [`crate::CellValue::Wall`]) until [`Self::expose_points`] or [`Self::expand_points`]
/// is called.
///
/// # Examples
///
/// ```
/// # use minesweeper_solver::{CellValue, Game, Point};
/// // Start a 3x3 game with a single mine at the bottom-right corner (2, 2):
/// let mut game = Game::from_points(minesweeper_solver::Dimensions::new(3, 3), [Point::new(2, 2)]);
///
/// // Flood-fill from top-left (0, 0), which has Opened(0), automatically exposing
/// // the connected zero region and its numbered boundary:
/// game.expand_points([Point::new(0, 0)]);
///
/// let field = game.into_mine_field();
/// assert_eq!(field.cell(Point::new(0, 0)).value, CellValue::Opened(0));
/// assert_eq!(field.cell(Point::new(1, 1)).value, CellValue::Opened(1));
/// assert_eq!(field.cell(Point::new(2, 2)).value, CellValue::Unknown);
/// ```
#[derive(Debug, Clone)]
pub struct Game {
    board: Board,
    field: MineField,
    expand: ExpandScratch,
}

impl From<Board> for Game {
    fn from(board: Board) -> Self {
        Self::from_board(board)
    }
}

impl Game {
    /// Creates an empty [`Game`] of `dimensions` with zero mines and all
    /// [`MineField`] cells initialized to [`crate::CellValue::Unknown`], suitable as reusable
    /// scratch before calling `reset_random*`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::AreaTooSmall`] or [`SolverError::AreaTooLarge`] if `dimensions`
    /// fails board dimension validation.
    pub fn try_empty(dimensions: Dimensions) -> Result<Self, SolverError> {
        Board::try_empty(dimensions).map(Self::from_board)
    }

    /// Creates an empty [`Game`] of `dimensions` with zero mines and all [`MineField`] cells
    /// initialized to [`crate::CellValue::Unknown`].
    ///
    /// # Panics
    ///
    /// Panics if `dimensions` fails [`Self::try_empty`] validation.
    pub fn empty(dimensions: Dimensions) -> Self {
        Self::try_empty(dimensions).unwrap()
    }

    /// Creates a [`Game`] wrapping an existing ground-truth [`Board`] with playable cells
    /// initialized to [`crate::CellValue::Unknown`] and any walls pre-populated as
    /// [`crate::CellValue::Wall`].
    pub fn from_board(board: Board) -> Self {
        let mut field = MineField::with_mine_count(BoardConfig::new(
            board.width(),
            board.height(),
            board.mine_count(),
        ));
        if board.wall_count() > 0 {
            field
                .set_cells(board.walls().map(|point| UserCell {
                    point,
                    value: UserCellValue::Wall,
                }))
                .unwrap();
        }
        Self {
            board,
            field,
            expand: ExpandScratch::default(),
        }
    }

    /// Creates a [`Game`] from an existing [`MineField`] by sampling a consistent backing
    /// [`Board`] via [`MineField::sample_board`] and preserving all currently opened/known cells.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{CellValue, Game, MineField, Point};
    /// let field = MineField::from_spec("mines: 1\n1..\n...");
    /// let game = Game::from_mine_field(field, 1u64).unwrap();
    /// assert_eq!(game.board().mine_count(), 1);
    /// assert_eq!(game.mine_field().cell(Point::new(0, 0)).value, CellValue::Opened(1));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Unsatisfiable`] if no valid board satisfies `field`.
    pub fn from_mine_field(
        field: MineField,
        entropy: impl EntropySource,
    ) -> Result<Self, SolverError> {
        Self::from_mine_field_with_options(field, SolveOptions::new(), entropy)
    }

    /// Like [`Game::from_mine_field`], bounding board sampling to `timeout`.
    pub fn from_mine_field_with_timeout(
        field: MineField,
        timeout: Duration,
        entropy: impl EntropySource,
    ) -> Result<Self, SolverError> {
        Self::from_mine_field_with_options(
            field,
            SolveOptions::new().with_max_duration(timeout),
            entropy,
        )
    }

    /// Like [`Game::from_mine_field`], governed by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Unsatisfiable`] if no valid board satisfies `field`, or
    /// [`SolverError::BudgetExhausted`] if `options` stops sampling before a board is found.
    pub fn from_mine_field_with_options(
        mut field: MineField,
        options: SolveOptions,
        entropy: impl EntropySource,
    ) -> Result<Self, SolverError> {
        let board = field.sample_board_with_options(options, entropy)?;
        let mut game = Self::from_board(board);
        let revealed: Vec<Point> = field
            .dimensions()
            .points()
            .filter(|&pt| {
                matches!(
                    field.cell(pt).value,
                    UserCellValue::Opened(_) | UserCellValue::Mine
                )
            })
            .collect();
        game.expose_points(revealed);
        Ok(game)
    }

    /// Creates a [`Game`] of dimensions `width` × `height` with mines placed at `mines`.
    ///
    /// All cells in the underlying [`MineField`] start as [`crate::CellValue::Unknown`].
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::try_from_points`].
    pub fn try_from_points(
        dimensions: Dimensions,
        mines: impl IntoIterator<Item = Point>,
    ) -> Result<Self, SolverError> {
        Board::try_from_points(dimensions, mines).map(Self::from_board)
    }

    /// Creates a [`Game`] of `dimensions` with mines placed at `mines`.
    ///
    /// # Panics
    ///
    /// Panics if `dimensions` or any point fails [`Self::try_from_points`] validation.
    pub fn from_points(dimensions: Dimensions, mines: impl IntoIterator<Item = Point>) -> Self {
        Self::try_from_points(dimensions, mines).unwrap()
    }

    /// Creates a [`Game`] of dimensions `dimensions` with mines placed at `mines`
    /// and interior walls placed at `walls`. If a coordinate appears in both iterators, `walls`
    /// takes precedence.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::try_from_points_with_walls`].
    pub fn try_from_points_with_walls(
        dimensions: Dimensions,
        mines: impl IntoIterator<Item = Point>,
        walls: impl IntoIterator<Item = Point>,
    ) -> Result<Self, SolverError> {
        Board::try_from_points_with_walls(dimensions, mines, walls).map(Self::from_board)
    }

    /// Creates a [`Game`] of `dimensions` with mines placed at `mines` and interior walls placed at
    /// `walls`.
    ///
    /// # Panics
    ///
    /// Panics if `dimensions` or any point fails [`Self::try_from_points_with_walls`] validation.
    pub fn from_points_with_walls(
        dimensions: Dimensions,
        mines: impl IntoIterator<Item = Point>,
        walls: impl IntoIterator<Item = Point>,
    ) -> Self {
        Self::try_from_points_with_walls(dimensions, mines, walls).unwrap()
    }

    /// Parses an ASCII `spec` into a [`Game`] (see [`crate#specification-format`]), returning an
    /// error instead of panicking on malformed input.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `spec` contains invalid characters, mismatched mine counts or
    /// `mines:` headers, out-of-bounds visible-field coordinates, or invalid board dimensions.
    pub fn try_from_spec(spec: &str) -> Result<Self, SolverError> {
        let mut offset = 0;
        let mut sep_range = None;
        for line in spec.split_inclusive('\n') {
            let trimmed = line.trim();
            if !trimmed.is_empty() && trimmed.chars().all(|c| c == '=') {
                sep_range = Some((offset, offset + line.len()));
                break;
            }
            offset += line.len();
        }

        let (mine_spec, field_spec) = match sep_range {
            Some((start, end)) => (&spec[..start], &spec[end..]),
            None => (spec, ""),
        };

        let board = Board::try_from_spec(mine_spec)?;
        let mut game = Self::from_board(board);
        if !field_spec.trim().is_empty() {
            let (header_mines, grid_spec) = MineField::try_split_spec_mine_count(field_spec)?;
            if let Some(n) = header_mines
                && game.board.mine_count() != n
            {
                return Err(SolverError::InvalidSpec {
                    message: format!(
                        "Spec mine count ({n}) does not match board mine count ({})",
                        game.board.mine_count()
                    ),
                });
            }
            let dimensions = game.board.dimensions();
            let mut updates = Vec::new();
            for (point, ch) in MineField::spec_coords(grid_spec) {
                if !dimensions.contains(point) {
                    return Err(SolverError::CoordinatesOutOfBounds { point, dimensions });
                }
                let value = match ch {
                    '+' => {
                        let idx = dimensions.cell_idx(point) as usize;
                        Some(game.board.cell_at_mut(idx).into())
                    }
                    _ => MineField::try_spec_char_to_value(ch)?,
                };
                if let Some(value) = value {
                    updates.push(UserCell { point, value });
                }
            }
            game.field.set_cells(updates)?;
        }
        Ok(game)
    }

    /// Creates a [`Game`] from a single ground-truth `spec` or a two-part spec separated by
    /// a line of `'='` characters (`<board spec>\n===\n<visible MineField spec>`), matching
    /// [`Display::fmt`](Self#impl-Display-for-Game).
    ///
    /// In the second (`MineField`) section, `'+'` reveals the ground-truth value computed from the
    /// [`Board`] without having to manually specify the count digit. Note that `'#'` and `'x'`
    /// markers emitted by `Display` parse back as [`crate::CellValue::Unknown`] for re-inference.
    /// See the [specification format](crate#specification-format) for all supported characters.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{CellValue, Game, Point};
    /// let mut game = Game::from_spec(
    ///     "*..
    ///      ...
    ///      ===
    ///      .+.
    ///      ...",
    /// );
    ///
    /// assert_eq!(game.mine_field().dimensions().width(), 3);
    /// assert_eq!(game.mine_field().dimensions().height(), 2);
    /// assert_eq!(
    ///     game.mine_field().cell(Point::new(1, 0)).value,
    ///     CellValue::Opened(1)
    /// );
    /// assert_eq!(
    ///     game.mine_field().cell(Point::new(0, 0)).value,
    ///     CellValue::Unknown
    /// );
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if [`Game::try_from_spec`] returns an error.
    #[track_caller]
    pub fn from_spec(spec: &str) -> Self {
        Self::try_from_spec(spec).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Creates a [`Game`] of dimensions `width` × `height` with `mine_count` randomly
    /// placed mines drawn from `entropy` and respecting `start`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{CellValue, Game, Point, StartConstraint};
    /// let start = Point::new(2, 2);
    /// let mut game = Game::random(minesweeper_solver::BoardConfig::new(5, 5, 3), StartConstraint::ZeroRegion(start), 1u64);
    /// game.expand_points([start]);
    /// assert_eq!(game.into_mine_field().cell(start).value, CellValue::Opened(0));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::try_random`].
    pub fn try_random(
        config: BoardConfig,
        start: StartConstraint,
        entropy: impl EntropySource,
    ) -> Result<Self, SolverError> {
        Board::try_random(config, start, entropy).map(Self::from_board)
    }

    /// Generates a random [`Game`] of `config` using `entropy`.
    ///
    /// # Panics
    ///
    /// Panics if `config` or `start` fails [`Self::try_random`] validation.
    pub fn random(
        config: BoardConfig,
        start: StartConstraint,
        entropy: impl EntropySource,
    ) -> Self {
        Self::try_random(config, start, entropy).unwrap()
    }

    pub(crate) fn reset_board_only(
        &mut self,
        mine_count: u32,
        start: StartConstraint,
        next_u64: impl FnMut() -> u64,
    ) -> Result<(), SolverError> {
        self.board.reset_random(mine_count, start, next_u64)
    }

    pub(crate) fn reset_field_to_board(&mut self) -> Result<(), SolverError> {
        self.field.reset(Some(self.board.mine_count()))
    }

    fn reset_board_with(
        &mut self,
        reset_board: impl FnOnce(&mut Board) -> Result<(), SolverError>,
    ) -> Result<(), SolverError> {
        reset_board(&mut self.board)?;
        let mine_count = self.board.mine_count();
        self.field.reset(Some(mine_count))?;
        Ok(())
    }

    /// Reinitializes `self` in place at its current dimensions with `mine_count` random mines drawn
    /// from `entropy` and respecting `start`, reusing internal allocations.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::reset_random`]. If validation fails, `self`
    /// is left unchanged.
    pub fn reset_random(
        &mut self,
        mine_count: u32,
        start: StartConstraint,
        entropy: impl EntropySource,
    ) -> Result<(), SolverError> {
        self.reset_board_with(|board| board.reset_random(mine_count, start, entropy))
    }

    /// Returns a reference to the underlying ground-truth [`Board`].
    #[inline]
    pub fn board(&self) -> &Board {
        &self.board
    }

    /// Consumes `self` and returns the ground-truth [`Board`].
    #[inline]
    pub fn into_board(self) -> Board {
        self.board
    }

    /// Returns a shared reference to the underlying [`MineField`].
    #[inline]
    pub fn mine_field(&self) -> &MineField {
        &self.field
    }

    /// Returns a mutable reference to the underlying [`MineField`].
    #[inline]
    pub fn mine_field_mut(&mut self) -> &mut MineField {
        &mut self.field
    }

    /// Consumes `self` and returns the underlying [`MineField`].
    #[inline]
    pub fn into_mine_field(self) -> MineField {
        self.field
    }

    /// Consumes `self` and returns both the ground-truth [`Board`] and the [`MineField`].
    #[inline]
    pub fn into_parts(self) -> (Board, MineField) {
        (self.board, self.field)
    }

    /// Returns the ground-truth [`crate::CellValue`] at `point`.
    ///
    /// # Panics
    ///
    /// Panics if `point` lies outside `width` × `height`.
    #[track_caller]
    #[inline]
    pub fn cell_value(&self, point: Point) -> crate::CellValue {
        self.board.cell_value(point)
    }

    /// Reveals the ground-truth values at `points` on the underlying [`MineField`] without running
    /// solver deductions (call [`MineField::solve`] or [`MineField::solve_until_safe`] to compute
    /// inferences).
    ///
    /// # Panics
    ///
    /// Panics if any point in `points` lies outside `width` × `height`.
    #[track_caller]
    pub fn expose_points(&mut self, points: impl IntoIterator<Item = Point>) -> &mut Self {
        let width = self.board.width();
        let height = self.board.height();
        let Self { board, field, .. } = self;
        field
            .set_cells(points.into_iter().map(|point| {
                assert!(
                    point.x < width && point.y < height,
                    "point ({}, {}) is out of bounds for {}x{}",
                    point.x,
                    point.y,
                    width,
                    height
                );
                let idx = cell_idx(point, width) as usize;
                UserCell {
                    point,
                    value: board.cell_at_mut(idx).into(),
                }
            }))
            .unwrap();
        self
    }

    /// Reverts `points` on the underlying [`MineField`] back to [`crate::CellValue::Unknown`],
    /// triggering any necessary desolving of dependent solver inferences.
    ///
    /// # Panics
    ///
    /// Panics if any point in `points` lies outside `width` × `height`.
    #[track_caller]
    pub fn hide_points(&mut self, points: impl IntoIterator<Item = Point>) -> &mut Self {
        let width = self.board.width();
        let height = self.board.height();
        self.field
            .set_cells(points.into_iter().map(|point| {
                assert!(
                    point.x < width && point.y < height,
                    "point ({}, {}) is out of bounds for {}x{}",
                    point.x,
                    point.y,
                    width,
                    height
                );
                UserCell {
                    point,
                    value: UserCellValue::Unknown,
                }
            }))
            .unwrap();
        self
    }

    /// Reveals `points` on the underlying [`MineField`] and recursively flood-fills any revealed
    /// `0`-count cells to expose their entire connected zero-region and its adjacent count
    /// boundary.
    ///
    /// # Panics
    ///
    /// Panics if any point in `points` lies outside `width` × `height`.
    #[track_caller]
    pub fn expand_points(&mut self, points: impl IntoIterator<Item = Point>) -> &mut Self {
        let width = self.board.width();
        let height = self.board.height();
        let stride = self.field.width_with_border;
        let area = width as usize * height as usize;
        self.expand.prepare(area);
        let epoch = self.expand.epoch;

        for pt in points {
            assert!(
                pt.x < width && pt.y < height,
                "point ({}, {}) is out of bounds for {}x{}",
                pt.x,
                pt.y,
                width,
                height
            );
            let b_idx = cell_idx(pt, width) as usize;
            if self.expand.visited_epoch[b_idx] != epoch {
                self.expand.visited_epoch[b_idx] = epoch;
                let val = self.board.cell_at_pt_mut(pt, b_idx);
                if !val.is_wall() {
                    let f_idx = CellIdx::from((pt.y + 1) * stride + (pt.x + 1));
                    let new_val: CellValue = val.into();
                    if self.field.cells[f_idx].value != new_val {
                        self.field.pending.push(IndexedCellValue {
                            idx: f_idx,
                            value: new_val,
                        });
                    }
                    if val.count() == 0 {
                        self.expand.zero_queue.push(pt);
                    }
                }
            }
        }
        self.finish_zero_flood_fill();
        self
    }

    /// Reveals all currently inferred safe cells on the underlying [`MineField`] and recursively
    /// flood-fills any revealed `0`-count cells, without allocating an intermediate coordinate
    /// buffer.
    ///
    /// Returns `true` if at least one inferred safe cell was expanded.
    ///
    /// # Examples
    ///
    /// ```
    /// use minesweeper_solver::{Game, Point};
    ///
    /// let mut game = Game::from_spec(
    ///     "*.*
    ///      ...",
    /// );
    /// game.expose_points([Point::new(0, 1), Point::new(1, 1), Point::new(2, 1)]);
    /// assert!(game.mine_field_mut().solve_until_safe());
    /// assert!(game.expand_inferred_safe());
    /// assert!(game.mine_field().is_won());
    /// ```
    pub fn expand_inferred_safe(&mut self) -> bool {
        if self.field.cleared_cells.is_empty() {
            return false;
        }
        let width = self.board.width();
        let stride = self.field.width_with_border;
        let area = (width * self.board.height()) as usize;
        self.expand.prepare(area);
        let epoch = self.expand.epoch;
        let mut any = false;

        for i in 0..self.field.cleared_cells.len() {
            let f_idx = self.field.cleared_cells[i];
            if self.field.cells[f_idx].value != CellValue::CLEARED {
                continue;
            }
            any = true;
            let raw = f_idx.val();
            let y_b = raw / stride;
            let x_b = raw - y_b * stride;
            let pt = Point {
                x: x_b - 1,
                y: y_b - 1,
            };
            let b_idx = (pt.y * width + pt.x) as usize;
            if self.expand.visited_epoch[b_idx] != epoch {
                self.expand.visited_epoch[b_idx] = epoch;
                let val = self.board.cell_at_pt_mut(pt, b_idx);
                if !val.is_wall() {
                    self.field.pending.push(IndexedCellValue {
                        idx: f_idx,
                        value: val.into(),
                    });
                    if val.count() == 0 {
                        self.expand.zero_queue.push(pt);
                    }
                }
            }
        }
        if any {
            self.finish_zero_flood_fill();
        }
        any
    }

    fn finish_zero_flood_fill(&mut self) {
        let width = self.board.width();
        let height = self.board.height();
        let stride = self.field.width_with_border;
        let epoch = self.expand.epoch;

        while let Some(pt) = self.expand.zero_queue.pop() {
            let x_lo = pt.x.saturating_sub(1);
            let x_hi = (pt.x + 1).min(width - 1);
            let y_lo = pt.y.saturating_sub(1);
            let y_hi = (pt.y + 1).min(height - 1);
            for ny in y_lo..=y_hi {
                let b_row = (ny * width) as usize;
                let f_row = (ny + 1) * stride + 1;
                for nx in x_lo..=x_hi {
                    let b_idx = b_row + nx as usize;
                    if self.expand.visited_epoch[b_idx] == epoch {
                        continue;
                    }
                    self.expand.visited_epoch[b_idx] = epoch;
                    let f_idx = CellIdx::from(f_row + nx);
                    let cur_val = self.field.cells[f_idx].value;
                    if cur_val.is_opened() && cur_val.mine_count() != 0 {
                        continue;
                    }
                    let n_pt = Point { x: nx, y: ny };
                    let val = self.board.cell_at_pt_mut(n_pt, b_idx);
                    if !val.is_wall() {
                        let new_val: CellValue = val.into();
                        if cur_val != new_val {
                            self.field.pending.push(IndexedCellValue {
                                idx: f_idx,
                                value: new_val,
                            });
                        }
                        if val.count() == 0 {
                            self.expand.zero_queue.push(n_pt);
                        }
                    }
                }
            }
        }

        if !self.field.pending.is_empty() {
            self.field.apply_updates();
        }
    }

    pub(crate) fn fast_safe_guess(&self) -> Option<Point> {
        self.field
            .best_guess_fast_with_predicate(|fc| !self.board.is_mine(fc))
    }

    /// Returns all currently unflagged mines directly forced by `Basic` logic on visible clues
    /// (forwarded from [`MineField::direct_basic_mines`]).
    pub fn direct_basic_mines(&self) -> Vec<Point> {
        self.field.direct_basic_mines()
    }

    /// Returns the next recommended [`Hint`] on the underlying [`MineField`] using
    /// [`HintOptions::default`] (forwarded from [`MineField::hint`]).
    pub fn hint(&mut self) -> Option<Hint> {
        self.field.hint()
    }

    /// Like [`Game::hint`], bounding search and probabilistic fallback to `timeout`.
    pub fn hint_with_timeout(&mut self, timeout: Duration) -> Option<Hint> {
        self.field.hint_with_timeout(timeout)
    }

    /// Like [`Game::hint`], governed by `options`.
    pub fn hint_with_options(&mut self, options: HintOptions) -> Option<Hint> {
        self.field.hint_with_options(options)
    }

    /// Advances this [`Game`] by opening the simplest logical cell at each step (no chording)
    /// until the next logical move has `level >= target_level`, the board is won, or a guess is
    /// required.
    ///
    /// Leaves the game positioned right **before** the `>= target_level` move so the bottleneck
    /// deduction remains unspoiled.
    pub fn advance_to_level(&mut self, target_level: DifficultyLevel) -> AdvanceResult {
        self.advance_to_level_with_options(target_level, SolveOptions::new())
    }

    /// Like [`Game::advance_to_level`], bounding total search to `timeout`.
    pub fn advance_to_level_with_timeout(
        &mut self,
        target_level: DifficultyLevel,
        timeout: Duration,
    ) -> AdvanceResult {
        self.advance_to_level_with_options(
            target_level,
            SolveOptions::new().with_max_duration(timeout),
        )
    }

    /// Like [`Game::advance_to_level`], governed by `options`.
    pub fn advance_to_level_with_options(
        &mut self,
        target_level: DifficultyLevel,
        options: SolveOptions,
    ) -> AdvanceResult {
        let mut budget = SolveBudget::from_options(options);
        let mut scratch = MineField::with_mine_count(BoardConfig::from_dimensions(
            self.board.dimensions(),
            self.board.mine_count(),
        ));
        let max_rounds = self.board.dimensions().area() as usize;
        let mut steps = 0u32;

        for _ in 0..max_rounds {
            if self.field.is_won() {
                return AdvanceResult {
                    stop: AdvanceStop::Won,
                    next_hint: None,
                    steps,
                };
            }
            if budget.check_exhausted() {
                return AdvanceResult {
                    stop: AdvanceStop::Interrupted,
                    next_hint: None,
                    steps,
                };
            }

            let (hint_opt, _) = self.field.easiest_hint_with_scratch_effort_and_budget(
                &mut scratch,
                &mut budget,
                |pt| !self.board.is_mine(pt),
            );
            match hint_opt {
                Some(hint) => match hint.kind {
                    HintKind::Logical(level) if level >= target_level => {
                        return AdvanceResult {
                            stop: AdvanceStop::ReachedTarget,
                            next_hint: Some(Hint::Open {
                                point: hint.point,
                                kind: hint.kind,
                                mines: Vec::new(),
                            }),
                            steps,
                        };
                    }
                    HintKind::Logical(_) => {
                        self.expand_points([hint.point]);
                        steps += 1;
                    }
                    HintKind::Probabilistic(_) => unreachable!(
                        "easiest_hint_with_scratch_effort_and_budget only returns Logical hints"
                    ),
                },
                None => {
                    return AdvanceResult {
                        stop: if budget.check_exhausted() {
                            AdvanceStop::Interrupted
                        } else {
                            AdvanceStop::NeedsGuess
                        },
                        next_hint: None,
                        steps,
                    };
                }
            }
        }

        AdvanceResult {
            stop: AdvanceStop::NeedsGuess,
            next_hint: None,
            steps,
        }
    }

    /// Verifies that advancing this [`Game`] to `target_level` stops at a clean handover state
    /// where the next move requires exactly `target_level`, and that continuing along the
    /// canonical simplest-move path stays within `{Basic, Pair, target_level}`.
    ///
    /// Note: this checks the single canonical simplest-move ordering, not arbitrary alternate
    /// safe-cell choices a player might click after handover.
    ///
    /// Does not mutate `self`.
    pub fn verify_practice_level(&self, target_level: DifficultyLevel) -> bool {
        self.verify_practice_level_with_options(target_level, SolveOptions::new())
    }

    /// Like [`Game::verify_practice_level`], bounding search to `timeout`.
    pub fn verify_practice_level_with_timeout(
        &self,
        target_level: DifficultyLevel,
        timeout: Duration,
    ) -> bool {
        self.verify_practice_level_with_options(
            target_level,
            SolveOptions::new().with_max_duration(timeout),
        )
    }

    /// Like [`Game::verify_practice_level`], governed by `options`.
    pub fn verify_practice_level_with_options(
        &self,
        target_level: DifficultyLevel,
        options: SolveOptions,
    ) -> bool {
        let mut budget = SolveBudget::from_options(options);
        let mut game = self.clone();
        let adv =
            game.advance_to_level_with_options(target_level, budget.remaining_options_for(options));
        if adv.stop != AdvanceStop::ReachedTarget {
            return false;
        }
        let Some(next) = adv.next_hint else {
            return false;
        };
        if next.level() != Some(target_level) {
            return false;
        }

        // Verify post-handover play stays strictly within {Basic, Pair, target_level}.
        let mut scratch = MineField::with_mine_count(BoardConfig::from_dimensions(
            game.board.dimensions(),
            game.board.mine_count(),
        ));
        let max_rounds = game.board.dimensions().area() as usize;
        for _ in 0..max_rounds {
            if game.field.is_won() {
                return true;
            }
            if budget.check_exhausted() {
                return false;
            }
            let (hint_opt, _) = game.field.easiest_hint_with_scratch_effort_and_budget(
                &mut scratch,
                &mut budget,
                |pt| !game.board.is_mine(pt),
            );
            let Some(hint) = hint_opt else {
                return false;
            };
            match hint.kind {
                HintKind::Logical(level)
                    if matches!(level, DifficultyLevel::Basic | DifficultyLevel::Pair)
                        || level == target_level =>
                {
                    game.expand_points([hint.point]);
                }
                _ => return false,
            }
        }
        false
    }

    /// Ensures `point` is safe (not a mine) on the backing [`Board`], resampling a consistent
    /// replacement [`Board`] if `point` currently contains a mine.
    ///
    /// Returns `Ok(())` immediately if `point` is already opened or already safe on the backing
    /// board.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{Game, Point};
    /// let mut game = Game::from_spec(".*.\n...");
    /// game.expand_points([Point::new(0, 0)]);
    /// game.ensure_safe(Point::new(1, 0), 1u64).unwrap();
    /// assert!(!game.board().is_mine(Point::new(1, 0)));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::CoordinatesOutOfBounds`] if `point` is outside the board, or
    /// [`SolverError::Unsatisfiable`] if `point` is a wall, a known/inferred mine, or logically
    /// forced to be a mine.
    pub fn ensure_safe(
        &mut self,
        point: Point,
        entropy: impl EntropySource,
    ) -> Result<(), SolverError> {
        self.ensure_safe_with_options(point, SolveOptions::new(), entropy)
    }

    /// Like [`Game::ensure_safe`], bounding resampling to `timeout`.
    pub fn ensure_safe_with_timeout(
        &mut self,
        point: Point,
        timeout: Duration,
        entropy: impl EntropySource,
    ) -> Result<(), SolverError> {
        self.ensure_safe_with_options(
            point,
            SolveOptions::new().with_max_duration(timeout),
            entropy,
        )
    }

    /// Like [`Game::ensure_safe`], governed by `options`.
    pub fn ensure_safe_with_options(
        &mut self,
        point: Point,
        options: SolveOptions,
        entropy: impl EntropySource,
    ) -> Result<(), SolverError> {
        self.ensure_cell_state(point, false, options, entropy)
    }

    /// Ensures `point` contains a mine on the backing [`Board`], resampling a consistent
    /// replacement [`Board`] if `point` is currently safe.
    ///
    /// Returns `Ok(())` immediately if `point` is already a mine on the backing board or field.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{Game, Point};
    /// let mut game = Game::from_spec(".*.\n...");
    /// game.expand_points([Point::new(0, 0)]);
    /// game.ensure_mine(Point::new(0, 1), 1u64).unwrap();
    /// assert!(game.board().is_mine(Point::new(0, 1)));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::CoordinatesOutOfBounds`] if `point` is outside the board, or
    /// [`SolverError::Unsatisfiable`] if `point` is a wall, an opened/inferred-safe cell, or
    /// logically forced to be safe.
    pub fn ensure_mine(
        &mut self,
        point: Point,
        entropy: impl EntropySource,
    ) -> Result<(), SolverError> {
        self.ensure_mine_with_options(point, SolveOptions::new(), entropy)
    }

    /// Like [`Game::ensure_mine`], bounding resampling to `timeout`.
    pub fn ensure_mine_with_timeout(
        &mut self,
        point: Point,
        timeout: Duration,
        entropy: impl EntropySource,
    ) -> Result<(), SolverError> {
        self.ensure_mine_with_options(
            point,
            SolveOptions::new().with_max_duration(timeout),
            entropy,
        )
    }

    /// Like [`Game::ensure_mine`], governed by `options`.
    pub fn ensure_mine_with_options(
        &mut self,
        point: Point,
        options: SolveOptions,
        entropy: impl EntropySource,
    ) -> Result<(), SolverError> {
        self.ensure_cell_state(point, true, options, entropy)
    }

    fn ensure_cell_state(
        &mut self,
        point: Point,
        want_mine: bool,
        options: SolveOptions,
        entropy: impl EntropySource,
    ) -> Result<(), SolverError> {
        let dims = self.board.dimensions();
        if !dims.contains(point) {
            return Err(SolverError::CoordinatesOutOfBounds {
                point,
                dimensions: dims,
            });
        }

        let cell = self.field.cell(point);
        match cell.value {
            UserCellValue::Wall => return Err(SolverError::Unsatisfiable),
            UserCellValue::Mine => {
                return if want_mine {
                    Ok(())
                } else {
                    Err(SolverError::Unsatisfiable)
                };
            }
            UserCellValue::Opened(_) => {
                return if want_mine {
                    Err(SolverError::Unsatisfiable)
                } else {
                    Ok(())
                };
            }
            UserCellValue::Unknown => {
                if self.board.is_mine(point) == want_mine {
                    return Ok(());
                }
                match cell.inferred {
                    InferredValue::Safe(_) if want_mine => return Err(SolverError::Unsatisfiable),
                    InferredValue::Mine(_) if !want_mine => return Err(SolverError::Unsatisfiable),
                    _ => {}
                }
            }
        }

        let mut cloned = self.field.clone();
        let constraint = if want_mine {
            crate::Cell::mine(point)
        } else {
            crate::Cell {
                point,
                value: UserCellValue::Wall,
            }
        };
        cloned.set_cell(constraint)?;
        let sampled = cloned.sample_board_with_options(options, entropy)?;
        self.board = if want_mine {
            sampled
        } else {
            Board::try_from_points_with_walls(dims, sampled.mines(), self.board.walls())?
        };
        Ok(())
    }
}

impl std::str::FromStr for Game {
    type Err = SolverError;

    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_from_spec(s)
    }
}

impl Display for Game {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.board)?;
        for _ in 0..self.board.width() {
            write!(f, "=")?;
        }
        writeln!(f)?;

        let mut last_y = 0;
        for pt in self.field.dimensions().points() {
            if pt.y != last_y {
                writeln!(f)?;
                last_y = pt.y;
            }
            let cell = self.field.cell(pt);
            let ch = match (cell.value, cell.inferred) {
                (UserCellValue::Mine, _) => '*',
                (UserCellValue::Wall, _) => '@',
                (UserCellValue::Opened(_), _) => '+',
                (UserCellValue::Unknown, InferredValue::None) => '.',
                (UserCellValue::Unknown, InferredValue::Safe(_)) => '#',
                (UserCellValue::Unknown, InferredValue::Mine(_)) => 'x',
            };
            write!(f, "{ch}")?;
        }
        writeln!(f)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::{FlagMask, IndexedCell};
    use crate::grid::DirectionSet;
    use crate::metrics::AggregatedMetrics;
    use crate::{Dimensions, SolveDepth, SolveOptions};
    use rand::{Rng, RngExt, SeedableRng, rng, rngs::StdRng};

    #[test]
    fn test_game_from_points_and_expose_cells() {
        // 3x2 board with mines at (0, 0) and (2, 1)
        let mut game = Game::from_points(
            Dimensions::new(3, 2),
            [Point { x: 0, y: 0 }, Point { x: 2, y: 1 }],
        );
        assert_eq!(game.mine_field().dimensions(), Dimensions::new(3, 2));
        assert_eq!(game.mine_field().mine_count(), Some(2));

        // Initially all cells on the MineField are Unknown
        for y in 0..2 {
            for x in 0..3 {
                assert_eq!(
                    game.mine_field().cell(Point { x, y }).value,
                    UserCellValue::Unknown
                );
            }
        }

        // Expose (1, 0) (adjacent to both mines -> Count(2)) and (0, 0) (Mine)
        game.expose_points([Point { x: 1, y: 0 }, Point { x: 0, y: 0 }]);
        let field = game.into_mine_field();
        assert_eq!(field.cell(Point { x: 0, y: 0 }).value, UserCellValue::Mine);
        assert_eq!(
            field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Opened(2)
        );
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            Game::try_from_points(Dimensions::new(2, 2), [Point::new(2, 0)]).unwrap_err(),
            SolverError::CoordinatesOutOfBounds {
                point: Point::new(2, 0),
                dimensions: Dimensions::new(2, 2),
            }
        );
        assert_eq!(
            Game::try_from_points_with_walls(Dimensions::new(2, 2), [], [Point::new(0, 2)])
                .unwrap_err(),
            SolverError::CoordinatesOutOfBounds {
                point: Point::new(0, 2),
                dimensions: Dimensions::new(2, 2)
            }
        );
    }

    #[test]
    fn test_game_from_spec_and_high_counts() {
        // 3x3 board with 8 mines surrounding center (1, 1), verifying '8' and mine specifier '*'
        let mut game = Game::from_spec(
            "***
             *8*
             ***",
        );
        assert_eq!(game.mine_field().dimensions(), Dimensions::new(3, 3));
        assert_eq!(game.mine_field().mine_count(), Some(8));

        game.expose_points([Point { x: 1, y: 1 }]);
        assert_eq!(
            game.mine_field().cell(Point { x: 1, y: 1 }).value,
            UserCellValue::Opened(8)
        );

        // Also test a valid spec with mixed counts (0, 1, 2, 7) and '_'
        let mut game7 = Game::from_spec(
            "***
             *7*
             *_*
             121
             000",
        );
        game7.expose_points([
            Point { x: 1, y: 1 },
            Point { x: 1, y: 2 },
            Point { x: 1, y: 3 },
            Point { x: 1, y: 4 },
        ]);
        let field7 = game7.into_mine_field();
        assert_eq!(
            field7.cell(Point { x: 1, y: 1 }).value,
            UserCellValue::Opened(7)
        );
        assert_eq!(
            field7.cell(Point { x: 1, y: 2 }).value,
            UserCellValue::Opened(4)
        );
        assert_eq!(
            field7.cell(Point { x: 1, y: 3 }).value,
            UserCellValue::Opened(2)
        );
        assert_eq!(
            field7.cell(Point { x: 1, y: 4 }).value,
            UserCellValue::Opened(0)
        );
    }

    #[test]
    #[should_panic(expected = "Invalid user provided value: 2 at coordinates (0, 0)")]
    fn test_game_from_spec_mismatched_count_panics() {
        // (0, 0) only has 1 adjacent mine at (1, 0), so specifying '2' must panic
        Game::from_spec("2*.");
    }

    #[test]
    fn test_game_expand_cells_flood_fill() {
        // 4x3 board with a single mine at bottom-right (3, 2):
        // Ground-truth counts:
        // (0,0)=0  (1,0)=0  (2,0)=0  (3,0)=0
        // (0,1)=0  (1,1)=0  (2,1)=1  (3,1)=1
        // (0,2)=0  (1,2)=0  (2,2)=1  (3,2)=*
        let mut game = Game::from_spec(
            "....
             ..11
             ..1*",
        );

        // Expanding from a non-zero cell (2, 1) only exposes that single cell
        game.expand_points([Point { x: 2, y: 1 }]);
        assert_eq!(
            game.mine_field().cell(Point { x: 2, y: 1 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            game.mine_field().cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Unknown
        );

        // Expanding from (0, 0) flood-fills all 0-cells and their adjacent count boundary,
        // leaving only (3, 2) unexposed (and inferred as Mine once the Basic solver runs!)
        game.expand_points([Point { x: 0, y: 0 }]);
        let mut field = game.into_mine_field();
        field.solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
        for y in 0..3 {
            for x in 0..4 {
                let pt = Point { x, y };
                if pt == (Point { x: 3, y: 2 }) {
                    assert_eq!(field.cell(pt).value, UserCellValue::Unknown);
                    assert_eq!(
                        field.inferred_mine_cells().collect::<Vec<Point>>(),
                        vec![pt]
                    );
                } else {
                    assert!(matches!(field.cell(pt).value, UserCellValue::Opened(_)));
                }
            }
        }
    }

    #[test]
    fn test_game_random_and_zero_region() {
        let mut r = rng();
        let random_game = Game::random(
            BoardConfig::new(6, 5, 7),
            StartConstraint::Unconstrained,
            || r.next_u64(),
        );
        assert_eq!(random_game.board().width(), 6);
        assert_eq!(random_game.board().height(), 5);
        assert_eq!(random_game.board().mines().count(), 7);
        assert_eq!(random_game.mine_field().mine_count(), Some(7));

        let zero_pt = Point { x: 2, y: 2 };
        let mut zero_game = Game::random(
            BoardConfig::new(6, 5, 10),
            StartConstraint::ZeroRegion(zero_pt),
            || r.next_u64(),
        );
        zero_game.expand_points([zero_pt]);
        let field = zero_game.into_mine_field();
        assert_eq!(field.cell(zero_pt).value, UserCellValue::Opened(0));
        for dir in DirectionSet::all_neighbors(zero_pt, Dimensions::new(6, 5)) {
            assert!(matches!(
                field.cell(zero_pt.neighbor(dir)).value,
                UserCellValue::Opened(_)
            ));
        }
    }

    #[test]
    fn test_game_from_spec_two_part() {
        let mut game = Game::from_spec(
            "*...
             ....
             ...*
             ====
             .1..
             ....
             ..1.",
        );

        assert_eq!(game.board().width(), 4);
        assert_eq!(game.board().height(), 3);
        assert!(game.board().is_mine(Point::new(0, 0)));
        assert_eq!(
            game.board().cell_value(Point::new(1, 0)),
            crate::CellValue::Opened(1)
        );
        assert!(game.board().is_mine(Point::new(3, 2)));
        assert_eq!(
            game.board().cell_value(Point::new(2, 2)),
            crate::CellValue::Opened(1)
        );

        let field = game.mine_field();
        assert_eq!(field.mine_count(), Some(2));
        // Underlying MineField state check: pre-revealed cells from lower spec
        assert_eq!(
            field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            field.cell(Point { x: 2, y: 2 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            field.cell(Point { x: 3, y: 2 }).value,
            UserCellValue::Unknown
        );

        // Exposing remaining cells verifies ground-truth consistency
        game.expose_points([Point { x: 1, y: 1 }]);
        assert_eq!(
            game.mine_field().cell(Point { x: 1, y: 1 }).value,
            UserCellValue::Opened(1)
        );
    }

    #[test]
    fn test_game_from_spec_display_round_trip() {
        let mut game = Game::from_spec(
            "*..
             ...
             ..*
             ===
             .1.
             ...
             ...",
        );
        // Expose a zero-region to create a partially opened board state
        game.expand_points([Point { x: 0, y: 1 }]);

        let displayed = game.to_string();
        // The display output should contain ground-truth mines, the '===' separator, and '+'
        // placeholders for opened cells rather than mine count digits.
        let (_, lower) = displayed.split_once("===\n").unwrap();
        assert!(lower.contains('+'));
        assert!(!lower.chars().any(|c| ('0'..='8').contains(&c)));

        let round_tripped = Game::from_spec(&displayed);
        assert_eq!(round_tripped.board(), game.board());
        assert_eq!(round_tripped.to_string(), displayed);

        let width = game.board().width();
        let height = game.board().height();
        let expected_mine_count = game.mine_field().mine_count();
        let expected_cells: Vec<_> = (0..height)
            .flat_map(|y| (0..width).map(move |x| Point { x, y }))
            .map(|pt| (pt, game.mine_field().cell(pt)))
            .collect();
        let rt_field = round_tripped.mine_field();
        assert_eq!(rt_field.mine_count(), expected_mine_count);
        for (pt, expected) in expected_cells {
            assert_eq!(rt_field.cell(pt), expected);
        }
    }

    #[test]
    fn test_game_from_spec_various_separators_and_inferred_markers() {
        // Test with different separator lengths (e.g. single '=' or long '========')
        let game_short_sep = Game::from_spec(
            "*.*
             ...
             =
             .2.
             ...",
        );
        let short_field = game_short_sep.mine_field();
        assert_eq!(short_field.mine_count(), Some(2));
        assert_eq!(
            short_field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Opened(2)
        );

        // Test with inferred display characters ('x' and '#') in the lower spec
        let game_inferred = Game::from_spec(
            "*..
             ...
             ==========
             x#.
             ...",
        );
        let inferred_field = game_inferred.mine_field();
        assert_eq!(inferred_field.mine_count(), Some(1));
        // 'x' and '#' are parsed as Unknown, leaving them available for solver re-inference
        assert_eq!(
            inferred_field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            inferred_field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Unknown
        );
    }

    #[test]
    fn test_game_from_spec_plus_reveal_and_mines_header() {
        let game = Game::from_spec(
            "mines: 2
             *..
             ..@
             ..*
             ===
             mines: 2
             .+.
             +@.
             .+.",
        );
        assert_eq!(game.board().mine_count(), 2);
        assert_eq!(game.cell_value(Point::new(1, 0)), UserCellValue::Opened(1));
        assert_eq!(game.cell_value(Point::new(0, 1)), UserCellValue::Opened(1));
        assert_eq!(game.cell_value(Point::new(1, 2)), UserCellValue::Opened(1));
        assert_eq!(game.to_string(), "*..\n..@\n..*\n===\n.+.\n+@@\n.+.\n");
        assert_eq!(
            Game::from_spec(&game.to_string()).to_string(),
            game.to_string()
        );
        assert!(
            std::panic::catch_unwind(|| Game::from_spec("*..\n...\n===\nmines: 2\n.+.\n..."))
                .is_err()
        );
    }

    #[test]
    fn test_game_from_spec_single_part_preserves_unrevealed() {
        // Without an '=' separator line, all cells in the underlying MineField remain Unknown
        let game = Game::from_spec(
            "*..
             .*.
             ..*",
        );
        let field = game.mine_field();
        assert_eq!(field.dimensions(), Dimensions::new(3, 3));
        assert_eq!(field.mine_count(), Some(3));
        for y in 0..3 {
            for x in 0..3 {
                assert_eq!(field.cell(Point { x, y }).value, UserCellValue::Unknown);
            }
        }
    }

    fn validate_incremental_field(
        inc_field: &MineField,
        validation_metrics: &mut AggregatedMetrics,
    ) {
        fn partition_after_basic(field: &mut MineField) {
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

        let mut inc_partitioned = inc_field.clone();
        partition_after_basic(&mut inc_partitioned);
        let mut fresh_field = inc_field.rebuild_from_scratch();
        partition_after_basic(&mut fresh_field);
        validation_metrics.apply_metrics(&fresh_field.metrics);

        if inc_partitioned.partitions.len() != fresh_field.partitions.len() {
            #[cfg(debug_assertions)]
            {
                eprintln!("Incremental:");
                // ColoredMineField::eprintln(&inc_partitioned);
                eprintln!("Fresh:");
                // ColoredMineField::eprintln(&fresh_field);
            }
            panic!(
                "Partition counts don't match: \n{:?}\nvs\n{:?}",
                inc_partitioned.partitions, fresh_field.partitions
            );
        }

        // validate cells are identical, aside from a partition_id remapping
        for (idx, (&inc_cell, &fresh_cell)) in inc_partitioned
            .cells
            .iter()
            .zip(fresh_field.cells.iter())
            .enumerate()
        {
            if inc_cell.value != fresh_cell.value
                || inc_cell.neighbors != fresh_cell.neighbors
                || inc_cell.flags != fresh_cell.flags
            {
                #[cfg(debug_assertions)]
                {
                    eprintln!("Incremental:");
                    // ColoredMineField::eprintln(&inc_partitioned);
                    eprintln!("Fresh:");
                    // ColoredMineField::eprintln(&fresh_field);
                }
                panic!("Cells [{idx}] don't match: {inc_cell}, {fresh_cell}");
            }
        }
    }

    #[test]
    fn test_fast_safe_guess_prefers_safest_frontier_or_exterior() {
        // 1) Inferred-safe cell takes precedence over unresolved frontier/exterior cells.
        let mut frontier_only = MineField::with_mine_count(BoardConfig::new(4, 2, 3));
        frontier_only.update_with_spec(".21.\n....");
        assert!(frontier_only.calculate_probabilities());
        assert_eq!(frontier_only.exterior_cells().next(), None);
        assert_ne!(
            frontier_only.frontier_cells().next().map(|f| f.point),
            Some(Point::new(0, 0))
        );
        assert_eq!(
            frontier_only.best_guess_fast_with_predicate(|_| true),
            Some(Point::new(1, 1))
        );

        // 2) Exterior beats frontier: 4x2 with `2` at (0,0) and 3 mines:
        // Frontier touching (0,0)=2 has 2/3 ≈ 0.67 probability; exterior has 1/4 = 0.25.
        let mut ext_safer = MineField::with_mine_count(BoardConfig::new(4, 2, 3));
        ext_safer.update_with_spec("2");
        assert!(ext_safer.calculate_probabilities());
        assert_eq!(
            ext_safer.best_guess_fast_with_predicate(|_| true),
            Some(Point::new(2, 0))
        );

        // 3) Frontier beats exterior: 4x2 with `1` at (0,0) and 4 mines:
        // Frontier has 1/3 ≈ 0.33 probability; exterior has 3/4 = 0.75.
        let mut frontier_safer = MineField::with_mine_count(BoardConfig::new(4, 2, 4));
        frontier_safer.update_with_spec("1");
        assert!(frontier_safer.calculate_probabilities());
        assert_eq!(
            frontier_safer.best_guess_fast_with_predicate(|_| true),
            Some(Point::new(1, 0))
        );

        // 4) Empty frontier with exterior remaining: picks first exterior cell.
        let mut empty_frontier = MineField::with_mine_count(BoardConfig::new(3, 1, 1));
        assert!(empty_frontier.calculate_probabilities());
        assert_eq!(
            empty_frontier.best_guess_fast_with_predicate(|_| true),
            Some(Point::new(0, 0))
        );
    }

    #[test]
    fn test_game_random_zero_and_max_mines() {
        let zero_mines = Game::random(
            BoardConfig::new(4, 4, 0),
            StartConstraint::Unconstrained,
            1u64,
        );
        assert_eq!(zero_mines.board().mine_count(), 0);
        assert_eq!(zero_mines.board().mines().count(), 0);
        assert_eq!(zero_mines.mine_field().mine_count(), Some(0));

        let max_mines = Game::random(
            BoardConfig::new(4, 4, 16 - 9),
            StartConstraint::ZeroRegion(Point::new(1, 1)),
            2u64,
        );
        assert_eq!(max_mines.mine_field().mine_count(), Some(7));
    }

    #[test]
    fn test_deterministic_incremental_matches_fresh_rebuild() {
        let mut validation_metrics = AggregatedMetrics::default();
        let (width, height) = (12, 10);
        let mut game = Game::empty(Dimensions::new(width, height));
        for seed in 0..10u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let start_pt = Point {
                x: rng.random_range(0..width),
                y: rng.random_range(0..height),
            };
            game.reset_random(22, StartConstraint::ZeroRegion(start_pt), || rng.next_u64())
                .unwrap();
            game.expand_points([start_pt]);
            game.field
                .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
            validate_incremental_field(&game.field, &mut validation_metrics);

            // Step through incremental playthrough, validating against rebuild_from_scratch at each
            // step
            for _ in 0..40 {
                let inferred: Vec<_> = game.field.inferred_safe_cells().collect();
                if !inferred.is_empty() {
                    game.expand_points(inferred);
                } else if let Some(pt) = game.fast_safe_guess() {
                    game.expand_points([pt]);
                } else {
                    break;
                }
                game.field
                    .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
                validate_incremental_field(&game.field, &mut validation_metrics);
            }

            // Also test breaking reversion updates against rebuild_from_scratch
            let revert_pts: Vec<_> = game
                .field
                .cells()
                .filter(|c| c.value != UserCellValue::Unknown)
                .take(4)
                .map(|c| UserCell {
                    point: c.point,
                    value: UserCellValue::Unknown,
                })
                .collect();
            if !revert_pts.is_empty() {
                game.field.set_cells(revert_pts).unwrap();
                game.field
                    .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
                validate_incremental_field(&game.field, &mut validation_metrics);
            }
        }
    }

    #[test]
    fn test_fast_safe_guess_returns_safe_unknown_on_board() {
        // 3x2 board with mine at (2, 1), safe unknown frontier at {(0, 1), (1, 1), (2, 0)}
        let mut game = Game::from_spec(
            "...
             ..*",
        );
        game.expose_points([Point { x: 0, y: 0 }, Point { x: 1, y: 0 }]);

        let hint = game
            .fast_safe_guess()
            .expect("fast_safe_guess yields remaining frontier unknown cells");
        assert_ne!(hint, Point { x: 2, y: 1 });
        let field = game.mine_field();
        assert!(field.frontier_cells().next().is_some());
        assert_eq!(field.cell(hint).value, UserCellValue::Unknown);

        // Once Basic solve infers (1, 0) as safe, fast_safe_guess() returns the inferred-safe cell
        // first.
        let mut solved_game = Game::from_spec("...");
        solved_game.expose_points([Point { x: 0, y: 0 }]);
        solved_game
            .mine_field_mut()
            .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Basic));
        let hint = solved_game
            .fast_safe_guess()
            .expect("fast_safe_guess yields inferred-safe cell first");
        assert_eq!(hint, Point { x: 1, y: 0 });
    }

    #[test]
    fn test_reset_random_with_zero_region_and_mine_field_reset() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut game = Game::random(
            BoardConfig::new(10, 8, 15),
            StartConstraint::ZeroRegion(Point { x: 0, y: 0 }),
            || rng.next_u64(),
        );
        game.expand_points([Point { x: 0, y: 0 }]);
        assert!(game.mine_field().opened_count() > 0);

        // Reset with different mine count and interior start point; verify zero region and fresh
        // solve.
        let start = Point { x: 5, y: 4 };
        game.reset_random(20, StartConstraint::ZeroRegion(start), || rng.next_u64())
            .unwrap();
        assert_eq!(game.mine_field().opened_count(), 0);
        assert_eq!(game.mine_field().mine_count(), Some(20));
        assert_eq!(game.cell_value(start), UserCellValue::Opened(0));

        game.expand_points([start]);
        assert!(game.mine_field().opened_count() > 0);

        let mut fresh = MineField::with_mine_count(BoardConfig::new(10, 8, 20));
        let revealed: Vec<_> = game
            .mine_field()
            .cells()
            .filter(|c| c.value != UserCellValue::Unknown)
            .map(UserCell::from)
            .collect();
        fresh.set_cells(revealed).unwrap();
        fresh.solve_until_safe();
        game.mine_field_mut().solve_until_safe();

        let mut actual_cleared: Vec<_> = game.mine_field().inferred_safe_cells().collect();
        let mut expected_cleared: Vec<_> = fresh.inferred_safe_cells().collect();
        actual_cleared.sort_unstable();
        expected_cleared.sort_unstable();
        assert_eq!(actual_cleared, expected_cleared);

        game.reset_random(4, StartConstraint::Unconstrained, 11u64)
            .unwrap();
        assert_eq!(game.mine_field().dimensions().width, 10);
        assert_eq!(game.mine_field().mine_count(), Some(4));
        game.reset_random(79, StartConstraint::SafeCell(Point::new(2, 2)), 17u64)
            .unwrap();
        assert_ne!(game.cell_value(Point::new(2, 2)), UserCellValue::Mine);
        let (board_part, field_part) = game.into_parts();
        assert_eq!(board_part.width(), 10);
        assert_eq!(field_part.mine_count(), Some(79));
    }

    #[test]
    fn test_game_walls_prepopulated_and_expand_respects_walls() {
        let mut game = Game::from_spec(
            ".@.
             .@*
             ...",
        );
        assert_eq!(game.board().wall_count(), 2);
        assert_eq!(
            game.mine_field().cell(Point::new(1, 0)).value,
            UserCellValue::Wall
        );
        assert_eq!(
            game.mine_field().cell(Point::new(1, 1)).value,
            UserCellValue::Wall
        );

        // Expanding (0, 0) opens the zero region and boundary counts on the left side, leaving the
        // right side unknown and preserving walls without counting them as mines or opened cells.
        game.expand_points([Point::new(0, 0)]);
        assert_eq!(
            game.mine_field().cell(Point::new(1, 0)).value,
            UserCellValue::Wall
        );
        assert_eq!(
            game.mine_field().cell(Point::new(2, 0)).value,
            UserCellValue::Unknown
        );

        // Walls block winning until all non-mine, non-wall cells are opened.
        assert!(!game.mine_field().is_won());
        game.expand_points([Point::new(2, 0), Point::new(2, 2)]);
        assert!(game.mine_field().is_won());

        // Clicking a wall directly in expand_points is a no-op that preserves Wall state.
        let mut walled = Game::from_points_with_walls(
            Dimensions::new(3, 1),
            [Point::new(2, 0)],
            [Point::new(1, 0)],
        );
        walled.expand_points([Point::new(1, 0)]);
        assert_eq!(
            walled.mine_field().cell(Point::new(1, 0)).value,
            UserCellValue::Wall
        );
        assert_eq!(walled.mine_field().opened_count(), 0);
        walled.expand_points([Point::new(0, 0)]);
        assert!(walled.mine_field().is_won());
    }

    #[test]
    fn test_game_reset_error_preservation_conversions_and_bounds_panics() {
        let board = Board::from_spec("*..\n...");
        let mut game = Game::from(board.clone());
        assert_eq!(game.board(), &board);
        game.expose_points([Point::new(1, 0)]);

        let mut game_4x4 = Game::random(
            BoardConfig::new(4, 4, 2),
            StartConstraint::Unconstrained,
            1u64,
        );
        let saved_4x4 = game_4x4.to_string();
        assert_eq!(
            game_4x4.reset_random(17, StartConstraint::Unconstrained, 1u64),
            Err(SolverError::MineCountTooLarge {
                board_config: BoardConfig::new(4, 4, 17)
            })
        );
        assert_eq!(
            game_4x4.reset_random(8, StartConstraint::ZeroRegion(Point::new(1, 1)), 1u64),
            Err(SolverError::TooManyMinesForReservedRegion {
                available: 7,
                dimensions: Dimensions::new(4, 4),
                mine_count: 8,
            })
        );
        assert_eq!(
            game_4x4.reset_random(1, StartConstraint::SafeCell(Point::new(4, 0)), 1u64),
            Err(SolverError::CoordinatesOutOfBounds {
                point: Point::new(4, 0),
                dimensions: Dimensions::new(4, 4),
            })
        );
        assert_eq!(game_4x4.to_string(), saved_4x4);

        let (parts_board, parts_field) = game.into_parts();
        assert_eq!(parts_board, board);
        assert_eq!(parts_field.opened_count(), 1);
        assert_eq!(Game::from_board(board.clone()).into_board(), board);

        // Out-of-bounds panics on Game queries/mutations and mismatched lower-spec row/col counts
        let mut g = Game::from_spec("...\n.*.");
        assert!(std::panic::catch_unwind(|| g.cell_value(Point::new(3, 0))).is_err());
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                g.expose_points([Point::new(0, 2)]);
            }))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                g.expand_points([Point::new(3, 1)]);
            }))
            .is_err()
        );
        assert!(std::panic::catch_unwind(|| Game::from_spec("*.\n..\n===\n..\n...\n")).is_err());
        assert!(std::panic::catch_unwind(|| Game::from_spec("*.\n..\n===\n..\n..\n..")).is_err());

        // `Game::empty` and `Game::hide_points`:
        let mut empty_game = Game::empty(Dimensions::new(4, 3));
        assert_eq!(empty_game.board().mine_count(), 0);
        assert_eq!(empty_game.mine_field().mine_count(), Some(0));
        assert_eq!(empty_game.mine_field().opened_count(), 0);
        assert_eq!(
            empty_game.mine_field().cell(Point::new(0, 0)).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            Game::try_empty(Dimensions::new(0, 4)).unwrap_err(),
            SolverError::AreaTooSmall
        );

        empty_game
            .reset_random(2, StartConstraint::ZeroRegion(Point::new(0, 0)), 5u64)
            .unwrap();
        empty_game.expand_points([Point::new(0, 0)]);
        assert!(empty_game.mine_field().opened_count() > 0);
        empty_game.hide_points([Point::new(0, 0)]);
        assert_eq!(
            empty_game.mine_field().cell(Point::new(0, 0)).value,
            UserCellValue::Unknown
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                empty_game.hide_points([Point::new(4, 0)]);
            }))
            .is_err()
        );
    }

    #[test]
    fn test_game_hint_with_options_respects_work_budget_and_fallback_density() {
        let mut game = Game::from_spec("*..\n...\n...");
        game.expand_points([Point::new(0, 1)]);
        let hint = game
            .hint_with_options(
                HintOptions::easiest().with_solve_options(
                    crate::SolveOptions::new()
                        .with_max_work(0)
                        .with_fallback_density(0.35),
                ),
            )
            .expect("should fall back to probabilistic guess");
        assert_eq!(
            hint.kind(),
            crate::HintKind::Probabilistic(crate::CellProbability::NotCalculated)
        );
    }

    #[test]
    fn test_game_ensure_safe_and_ensure_mine() {
        // Mine at (1, 0), wall at (2, 0), opened (0, 0)=1:
        // (0, 1) and (1, 1) are currently safe unknowns; (1, 0) is an ambiguous mine unknown.
        let mut game = Game::from_spec(".*@.\n....\n....");
        game.expand_points([Point::new(0, 0)]);
        assert_eq!(
            game.mine_field().cell(Point::new(0, 0)).value,
            UserCellValue::Opened(1)
        );
        assert!(game.board().is_mine(Point::new(1, 0)));

        // Already opened cell is a no-op success for ensure_safe, error for ensure_mine.
        assert_eq!(game.ensure_safe(Point::new(0, 0), 1u64), Ok(()));
        assert_eq!(
            game.ensure_mine(Point::new(0, 0), 1u64),
            Err(SolverError::Unsatisfiable)
        );

        // Wall is unsatisfiable for both.
        assert_eq!(
            game.ensure_safe(Point::new(2, 0), 1u64),
            Err(SolverError::Unsatisfiable)
        );
        assert_eq!(
            game.ensure_mine(Point::new(2, 0), 1u64),
            Err(SolverError::Unsatisfiable)
        );

        // Out of bounds errors cleanly.
        assert!(matches!(
            game.ensure_safe(Point::new(9, 0), 1u64),
            Err(SolverError::CoordinatesOutOfBounds { .. })
        ));

        // Force (1, 0) (currently a mine) to become safe without turning it into a Wall.
        assert_eq!(
            game.ensure_safe_with_timeout(Point::new(1, 0), Duration::from_secs(1), 7u64),
            Ok(())
        );
        assert!(!game.board().is_mine(Point::new(1, 0)));
        assert!(!game.board().is_wall(Point::new(1, 0)));
        assert!(game.board().is_wall(Point::new(2, 0)));
        assert_eq!(game.board().mine_count(), 1);
        assert_eq!(
            game.board().cell_value(Point::new(0, 0)),
            UserCellValue::Opened(1)
        );

        // Force whichever of (0, 1) or (1, 1) is currently safe to become a mine.
        let target_safe = if game.board().is_mine(Point::new(0, 1)) {
            Point::new(1, 1)
        } else {
            Point::new(0, 1)
        };
        assert_eq!(game.ensure_mine(target_safe, 11u64), Ok(()));
        assert!(game.board().is_mine(target_safe));
        assert_eq!(game.board().mine_count(), 1);
        assert_eq!(
            game.board().cell_value(Point::new(0, 0)),
            UserCellValue::Opened(1)
        );

        // Logically forced mine cannot be made safe even before calling `solve()`.
        let mut forced_game = Game::from_spec(".*.\n...");
        forced_game.expand_points([Point::new(0, 0), Point::new(0, 1), Point::new(1, 1)]);
        // (1, 0) is the only unknown neighbor of (0, 0)=1, so it is forced to be a mine.
        assert_eq!(
            forced_game.ensure_safe(Point::new(1, 0), 1u64),
            Err(SolverError::Unsatisfiable)
        );
        assert!(forced_game.board().is_mine(Point::new(1, 0)));
    }

    #[test]
    fn test_game_from_mine_field() {
        let field = MineField::from_spec(
            "mines: 2
             1@..
             *...",
        );
        let game = Game::from_mine_field_with_timeout(field, Duration::from_secs(1), 5u64).unwrap();
        assert_eq!(game.board().mine_count(), 2);
        assert!(game.board().is_wall(Point::new(1, 0)));
        assert!(game.board().is_mine(Point::new(0, 1)));
        assert_eq!(
            game.mine_field().cell(Point::new(0, 0)).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            game.mine_field().cell(Point::new(0, 1)).value,
            UserCellValue::Mine
        );
        assert_eq!(
            game.mine_field().cell(Point::new(2, 0)).value,
            UserCellValue::Unknown
        );

        let invalid = MineField::from_spec("*1*");
        assert!(matches!(
            Game::from_mine_field(invalid, 1u64),
            Err(SolverError::Unsatisfiable)
        ));
    }

    #[test]
    fn test_game_hint_with_timeout_no_global_ping_pong_hang() {
        let spec = "..*....*........\n..*.**..........\n*........*...***\n*.....*..*......\n*...............\n*....*...*......\n*.......*..*.**.\n.****...**...*..\n...*....**.*....\n......*.**...**.\n......***..*....\n.........*......\n......**........\n................\n*....*.........*\n..*...*.........\n================\n++.++++.++++++++\n++.+..++++++++++\n.++++++++.+++...\n.+++++.++.++++++\n.+++++++++++++++\n.++++.+++.++++++\n.+++++++.++.+..+\n+....+++...+..++\n+++.++++......++\n++++++.+...++..+\n++++++...++.++++\n+++++++++.++++++\n++++++..++++++++\n++++++++++++++++\n.++++.+++++++++.\n++.+++.++++++++.\n";
        let mut game = Game::from_spec(spec);
        let h1 = game
            .hint_with_timeout(Duration::from_millis(150))
            .expect("first hint");
        game.expand_points([h1.point()]);
        let h2 = game.hint_with_timeout(Duration::from_millis(150));
        assert!(h2.is_some());
    }

    #[test]
    fn test_game_hint_rule1_and_rule2_tie_breakers() {
        // Rule 1: two ready chords both opening 2 unknowns; lowest mine_count (1 < 2) wins.
        let mut rule1_mine_count = Game::from_spec(
            "\
*..@..*
*2@.@1@
=======
*..@..*
*2@.@1@",
        );
        assert_eq!(
            rule1_mine_count.hint_with_options(HintOptions::skilled()),
            Some(Hint::Chord {
                target: Point::new(5, 1),
                mines: Vec::new(),
                level: crate::DifficultyLevel::Basic,
            })
        );

        // Rule 1: more opened neighbors (3 > 2) beats lower mine_count.
        let mut rule1_most_opened = Game::from_spec(
            "\
*..@..*
@1@.*2.
=======
*..@..*
@1@.*2.",
        );
        assert_eq!(
            rule1_most_opened.hint_with_options(HintOptions::skilled()),
            Some(Hint::Chord {
                target: Point::new(5, 1),
                mines: Vec::new(),
                level: crate::DifficultyLevel::Basic,
            })
        );

        // Rule 2: Direct Basic flag+chord.
        let mut rule2_saves = Game::from_spec(
            "\
1@@@1@..
*1.@*1..
@@.@.@..
========
1@@@1@..
.1.@.1..
@@.@.@..",
        );
        assert_eq!(
            rule2_saves.direct_basic_mines(),
            vec![Point::new(0, 1), Point::new(4, 1)]
        );
        assert_eq!(
            rule2_saves.hint_with_options(HintOptions::skilled()),
            Some(Hint::Chord {
                target: Point::new(5, 1),
                mines: vec![Point::new(4, 1)],
                level: crate::DifficultyLevel::Basic,
            })
        );

        // Same board under `HintOptions::easiest()` returns Basic open (no mines, no chord).
        let easiest = rule2_saves
            .hint_with_options(HintOptions::easiest())
            .expect("basic open");
        assert!(!easiest.is_chord());
        assert_eq!(easiest.level(), Some(crate::DifficultyLevel::Basic));
        assert!(easiest.mines().is_empty());

        // Under `HintOptions::default()` (`fully_flagged()`), returns Open + forcing Basic mine.
        let flagged = rule2_saves.hint().expect("flagged basic open");
        assert!(!flagged.is_chord());
        assert_eq!(flagged.level(), Some(crate::DifficultyLevel::Basic));
        assert!(!flagged.mines().is_empty());

        // Rule 2 tie on clicks saved (both save 0): fewest clicks (2 < 3) wins.
        let mut rule2_fewest_clicks = Game::from_spec(
            "\
1@1@1@@.
*2*@*1..
...@.@..
========
1@1@1@@.
.2.@.1..
...@@@..",
        );
        assert_eq!(
            rule2_fewest_clicks.hint_with_options(HintOptions::skilled()),
            Some(Hint::Chord {
                target: Point::new(5, 1),
                mines: vec![Point::new(4, 1)],
                level: crate::DifficultyLevel::Basic,
            })
        );

        // Rule 2: Direct Basic only (cascaded Basic mines unlocked via unrevealed safe cells do not
        // trigger Rule 2).
        let mut cascaded_basic = Game::from_spec(
            "\
1.1*...
*@@1...
=======
1.1....
*@@1...",
        );
        assert_eq!(cascaded_basic.direct_basic_mines(), Vec::<Point>::new());
        assert_eq!(
            cascaded_basic.hint_with_options(HintOptions::skilled()),
            Some(Hint::Open {
                point: Point::new(1, 0),
                mines: Vec::new(),
                kind: crate::HintKind::Logical(crate::DifficultyLevel::Basic),
            })
        );
    }

    #[test]
    fn test_game_hint_strategies_local_skilled_aggressive_and_fallback() {
        // Pair chord vs Basic open:
        let mut pair_chord_vs_basic_open = Game::from_spec(
            "\
*@*...@
132..@*
.@*....
=======
.@....@
132..@*
.@....1",
        );
        // `Local` stays in strict level order: Basic open first!
        assert_eq!(
            pair_chord_vs_basic_open.hint_with_options(HintOptions::local_chords()),
            Some(Hint::Open {
                point: Point::new(5, 2),
                mines: Vec::new(),
                kind: crate::HintKind::Logical(crate::DifficultyLevel::Basic),
            })
        );
        // `Skilled` promotes Pair flag+chord ahead of Basic open.
        assert_eq!(
            pair_chord_vs_basic_open.hint_with_options(HintOptions::skilled()),
            Some(Hint::Chord {
                target: Point::new(2, 1),
                mines: vec![Point::new(2, 0), Point::new(2, 2)],
                level: crate::DifficultyLevel::Pair,
            })
        );

        // Pair open with `include_mines = true` includes mines deduced by the winning pair.
        let mut pair_with_mines = Game::from_spec(
            "\
..**
@12@
@@@@
====
....
@12@
@@@@",
        );
        assert_eq!(
            pair_with_mines.hint(),
            Some(Hint::Open {
                point: Point::new(0, 0),
                mines: vec![Point::new(3, 0)],
                kind: crate::HintKind::Logical(crate::DifficultyLevel::Pair),
            })
        );
        assert_eq!(
            pair_with_mines.hint_with_options(HintOptions::easiest()),
            Some(Hint::Open {
                point: Point::new(0, 0),
                mines: Vec::new(),
                kind: crate::HintKind::Logical(crate::DifficultyLevel::Pair),
            })
        );

        // Rule 4: fewest unknown neighbors on forcing cell beats lower mine_count.
        let mut rule4_unk_first = Game::from_spec(
            "\
*2*@@1.
@.@@@*@
@@@@1@@
=======
*2*@@1.
@.@@@.@
@@@@1@@",
        );
        assert_eq!(
            rule4_unk_first.hint_with_options(HintOptions::easiest()),
            Some(Hint::Open {
                point: Point::new(1, 1),
                mines: Vec::new(),
                kind: crate::HintKind::Logical(crate::DifficultyLevel::Basic),
            })
        );

        // Rule 5: Pair safe cell tie-breaker uses max(remaining_mines) first, then max(raw
        // mine_count).
        let mut rule5_rem_vs_raw = Game::from_spec(
            "\
*@*@.*..
13.@22@@
.@*@*@@@
========
.@*@....
13.@22@@
.@*@.@@@",
        );
        assert_eq!(
            rule5_rem_vs_raw.hint(),
            Some(Hint::Open {
                point: Point::new(2, 1),
                mines: Vec::new(),
                kind: crate::HintKind::Logical(crate::DifficultyLevel::Pair),
            })
        );

        let mut rule5_raw_tiebreak = Game::from_spec(
            "\
*@*@....
13.@12@@
.@*@*@*@
========
.@*@....
13.@12@@
.@*@.@*@",
        );
        assert_eq!(
            rule5_raw_tiebreak.hint_with_options(HintOptions::easiest()),
            Some(Hint::Open {
                point: Point::new(6, 0),
                mines: Vec::new(),
                kind: crate::HintKind::Logical(crate::DifficultyLevel::Pair),
            })
        );

        // Aggressive chording deepens past Basic open to find a MineCount chord.
        let mut aggressive_vs_skilled = Game::from_spec(
            "\
*1.@1.@
@@@*.1*
=======
*1.@1.@
@@@..1.",
        );
        assert_eq!(
            aggressive_vs_skilled.hint_with_options(HintOptions::skilled()),
            Some(Hint::Open {
                point: Point::new(2, 0),
                mines: Vec::new(),
                kind: crate::HintKind::Logical(crate::DifficultyLevel::Basic),
            })
        );
        assert_eq!(
            aggressive_vs_skilled.hint_with_options(HintOptions::aggressive()),
            Some(Hint::Chord {
                target: Point::new(4, 0),
                mines: vec![Point::new(3, 1)],
                level: crate::DifficultyLevel::MineCount,
            })
        );

        // Probabilistic fallback returns Open with empty mines and calculated probability.
        let mut guess_game = Game::from_spec("1.\n.*\n==\n1.\n..");
        let guess = guess_game.hint().expect("expected probabilistic guess");
        assert!(!guess.is_chord());
        assert!(!guess.is_logical());
        assert_eq!(guess.level(), None);
        assert!(guess.probability().is_some());
        assert!(guess.mines().is_empty());
    }

    #[test]
    fn test_game_advance_to_level() {
        // Reaches Pair bottleneck before expanding it.
        let mut pair_game = Game::from_spec("*.*\n121\n===\n...\n121");
        let res = pair_game.advance_to_level(DifficultyLevel::Pair);
        assert_eq!(res.stop, AdvanceStop::ReachedTarget);
        assert_eq!(res.steps, 0);
        assert_eq!(
            res.next_hint,
            Some(Hint::Open {
                point: Point::new(1, 0),
                kind: HintKind::Logical(DifficultyLevel::Pair),
                mines: Vec::new(),
            })
        );

        // Solves a Basic-only game completely before reaching Pair.
        let mut basic_game = Game::from_spec("1*\n1.\n==\n1*\n..");
        let won_res = basic_game.advance_to_level(DifficultyLevel::Pair);
        assert_eq!(won_res.stop, AdvanceStop::Won);
        assert_eq!(won_res.next_hint, None);
        assert_eq!(won_res.steps, 2);

        // Stops with NeedsGuess when logic stalls before target level.
        let mut guess_game = Game::from_spec("1.\n.*\n==\n1.\n..");
        let guess_res = guess_game.advance_to_level(DifficultyLevel::Pair);
        assert_eq!(guess_res.stop, AdvanceStop::NeedsGuess);
        assert_eq!(guess_res.next_hint, None);

        // verify_practice_level passes for Pair board and fails for Basic-only / guess boards.
        assert!(pair_game.verify_practice_level(DifficultyLevel::Pair));
        assert!(!basic_game.verify_practice_level(DifficultyLevel::Pair));
        assert!(!guess_game.verify_practice_level(DifficultyLevel::Pair));
    }
}
