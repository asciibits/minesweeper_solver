//! Playable Minesweeper [`Game`] utilities for stepping a [`MineField`] through a ground-truth
//! [`Board`] or constructing scenarios from compact ASCII specs (see
//! [`crate#specification-format`]).

use std::fmt::{self, Display, Formatter};

use crate::{
    InferredValue, MineField, Point,
    solver::{
        Board, SolverError,
        cell::{UserCell, UserCellValue},
        cell_idx,
        grid::DirectionSet,
    },
};

#[derive(Debug, Clone, Default)]
struct ExpandScratch {
    visited_epoch: Vec<u32>,
    epoch: u32,
    all_pts: Vec<Point>,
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
        self.all_pts.clear();
        self.zero_queue.clear();
    }
}

/// Pairs a ground-truth [`Board`] with a live [`MineField`] for incremental play, zero-region
/// expansion, and replay testing.
///
/// Unlike [`MineField::create`], which directly sets visible cell states without requiring a full
/// mine layout, `Game` holds a complete [`Board`] while keeping playable
/// [`MineField`] cells [`crate::CellValue::Unknown`] (and pre-populating any [`Board`] interior
/// walls as [`crate::CellValue::Wall`]) until [`Self::expose_points`] or [`Self::expand_points`]
/// is called.
///
/// # Examples
///
/// ```
/// # use minesweeper_solver::{CellValue, Game, Point};
/// // Start a 3x3 game with a single mine at the bottom-right corner (2, 2):
/// let mut game = Game::from_points(3, 3, [Point::new(2, 2)]).unwrap();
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
    /// Creates an empty [`Game`] of dimensions `width` × `height` with zero mines and all
    /// [`MineField`] cells initialized to [`crate::CellValue::Unknown`], suitable as reusable
    /// scratch before calling `reset_random*`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::AreaTooSmall`] or [`SolverError::AreaTooLarge`] if `width` ×
    /// `height` fails board dimension validation.
    pub fn empty(width: u32, height: u32) -> Result<Self, SolverError> {
        Board::empty(width, height).map(Self::from_board)
    }

    /// Creates a [`Game`] wrapping an existing ground-truth [`Board`] with playable cells
    /// initialized to [`crate::CellValue::Unknown`] and any walls pre-populated as
    /// [`crate::CellValue::Wall`].
    pub fn from_board(board: Board) -> Self {
        let mut field =
            MineField::with_mine_count(board.width(), board.height(), board.mine_count()).unwrap();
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

    /// Creates a [`Game`] of dimensions `width` × `height` with mines placed at `mines`.
    ///
    /// All cells in the underlying [`MineField`] start as [`crate::CellValue::Unknown`].
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::from_points`].
    pub fn from_points(
        width: u32,
        height: u32,
        mines: impl IntoIterator<Item = Point>,
    ) -> Result<Self, SolverError> {
        Board::from_points(width, height, mines).map(Self::from_board)
    }

    /// Creates a [`Game`] of dimensions `width` × `height` with mines placed at `mines`
    /// and interior walls placed at `walls`. If a coordinate appears in both iterators, `walls`
    /// takes precedence.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::from_points_with_walls`].
    pub fn from_points_with_walls(
        width: u32,
        height: u32,
        mines: impl IntoIterator<Item = Point>,
        walls: impl IntoIterator<Item = Point>,
    ) -> Result<Self, SolverError> {
        Board::from_points_with_walls(width, height, mines, walls).map(Self::from_board)
    }

    /// Creates a [`Game`] from a single ground-truth `spec` or a two-part spec separated by
    /// a line of `'='` characters (`<board spec>\n===\n<visible MineField spec>`), matching
    /// [`Display::fmt`](Self#impl-Display-for-Game).
    ///
    /// In the second (`MineField`) section, `'+'` reveals the ground-truth value computed from the
    /// [`Board`] without having to manually specify the count digit. See the
    /// [specification format](crate#specification-format) for all supported characters.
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
    /// assert_eq!(game.mine_field().width(), 3);
    /// assert_eq!(game.mine_field().height(), 2);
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
    /// Panics if `spec` contains invalid characters, mismatched mine counts or `mines:` headers,
    /// or invalid board dimensions.
    #[track_caller]
    pub fn from_spec(spec: &str) -> Self {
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

        let board = Board::from_spec(mine_spec);
        let mut game = Self::from_board(board);
        if !field_spec.trim().is_empty() {
            let (header_mines, grid_spec) = MineField::split_spec_mine_count(field_spec);
            if let Some(n) = header_mines {
                assert_eq!(
                    game.board.mine_count(),
                    n,
                    "Spec mine count ({n}) does not match board mine count ({})",
                    game.board.mine_count()
                );
            }
            let width = game.board.width();
            let height = game.board.height();
            let mut updates = Vec::new();
            for (point, ch) in MineField::spec_coords(grid_spec) {
                assert!(
                    point.x < width && point.y < height,
                    "Coordinates ({}, {}) out of bounds for {}x{} field",
                    point.x,
                    point.y,
                    width,
                    height
                );
                let value = match ch {
                    '+' => {
                        let idx = cell_idx(point, width) as usize;
                        Some(game.board.cell_at_mut(idx).into())
                    }
                    _ => MineField::spec_char_to_value(ch),
                };
                if let Some(value) = value {
                    updates.push(UserCell { point, value });
                }
            }
            game.field.set_cells(updates).unwrap();
        }
        game
    }

    /// Creates a [`Game`] of dimensions `width` × `height` with `mine_count` randomly
    /// placed mines drawn from `next_u64`.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::random`].
    pub fn random(
        width: u32,
        height: u32,
        mine_count: u32,
        next_u64: impl FnMut() -> u64,
    ) -> Result<Self, SolverError> {
        Board::random(width, height, mine_count, next_u64).map(Self::from_board)
    }

    /// Deterministic variant of [`Game::random`] seeded by `seed`.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::random`].
    pub fn random_with_seed(
        width: u32,
        height: u32,
        mine_count: u32,
        seed: u64,
    ) -> Result<Self, SolverError> {
        Board::random_with_seed(width, height, mine_count, seed).map(Self::from_board)
    }

    /// Creates a [`Game`] of dimensions `width` × `height` with `mine_count` randomly
    /// placed mines drawn from `next_u64`, keeping `start` and all of its neighbors mine-free so
    /// expanding `start` opens a zero-region.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::random_with_zero_region`].
    pub fn random_with_zero_region(
        width: u32,
        height: u32,
        mine_count: u32,
        start: Point,
        next_u64: impl FnMut() -> u64,
    ) -> Result<Self, SolverError> {
        Board::random_with_zero_region(width, height, mine_count, start, next_u64)
            .map(Self::from_board)
    }

    /// Deterministic variant of [`Game::random_with_zero_region`] seeded by `seed`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{CellValue, Game, Point};
    /// let start = Point::new(2, 2);
    /// let mut game = Game::random_with_zero_region_seed(5, 5, 3, start, 1).unwrap();
    /// game.expand_points([start]);
    /// assert_eq!(game.into_mine_field().cell(start).value, CellValue::Opened(0));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::random_with_zero_region`].
    pub fn random_with_zero_region_seed(
        width: u32,
        height: u32,
        mine_count: u32,
        start: Point,
        seed: u64,
    ) -> Result<Self, SolverError> {
        Board::random_with_zero_region_seed(width, height, mine_count, start, seed)
            .map(Self::from_board)
    }

    /// Creates a [`Game`] of dimensions `width` × `height` with `mine_count` randomly
    /// placed mines drawn from `next_u64`, keeping `safe_cell` mine-free.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::random_with_safe_cell`].
    pub fn random_with_safe_cell(
        width: u32,
        height: u32,
        mine_count: u32,
        safe_cell: Point,
        next_u64: impl FnMut() -> u64,
    ) -> Result<Self, SolverError> {
        Board::random_with_safe_cell(width, height, mine_count, safe_cell, next_u64)
            .map(Self::from_board)
    }

    /// Deterministic variant of [`Game::random_with_safe_cell`] seeded by `seed`.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::random_with_safe_cell`].
    pub fn random_with_safe_cell_seed(
        width: u32,
        height: u32,
        mine_count: u32,
        safe_cell: Point,
        seed: u64,
    ) -> Result<Self, SolverError> {
        Board::random_with_safe_cell_seed(width, height, mine_count, safe_cell, seed)
            .map(Self::from_board)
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
    /// from `next_u64`, reusing internal allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::MineCountTooLarge`] if `mine_count` exceeds board area. If validation
    /// fails, `self` is left unchanged.
    pub fn reset_random(
        &mut self,
        mine_count: u32,
        next_u64: impl FnMut() -> u64,
    ) -> Result<(), SolverError> {
        self.reset_board_with(|board| board.reset_random(mine_count, next_u64))
    }

    /// Deterministic variant of [`Game::reset_random`] seeded by `seed`.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Game::reset_random`], leaving `self` unchanged.
    pub fn reset_random_with_seed(
        &mut self,
        mine_count: u32,
        seed: u64,
    ) -> Result<(), SolverError> {
        self.reset_board_with(|board| board.reset_random_with_seed(mine_count, seed))
    }

    /// Reinitializes `self` in place at its current dimensions with `mine_count` random mines and a
    /// mine-free 3×3 neighborhood around `start`, reusing internal allocations.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::reset_random_with_zero_region`]. If
    /// validation fails, `self` is left unchanged.
    pub fn reset_random_with_zero_region(
        &mut self,
        mine_count: u32,
        start: Point,
        next_u64: impl FnMut() -> u64,
    ) -> Result<(), SolverError> {
        self.reset_board_with(|board| {
            board.reset_random_with_zero_region(mine_count, start, next_u64)
        })
    }

    /// Deterministic variant of [`Game::reset_random_with_zero_region`] seeded by `seed`.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Game::reset_random_with_zero_region`], leaving
    /// `self` unchanged.
    pub fn reset_random_with_zero_region_seed(
        &mut self,
        mine_count: u32,
        start: Point,
        seed: u64,
    ) -> Result<(), SolverError> {
        self.reset_board_with(|board| {
            board.reset_random_with_zero_region_seed(mine_count, start, seed)
        })
    }

    /// Reinitializes `self` in place at its current dimensions with `mine_count` random mines while
    /// keeping `safe_cell` mine-free, reusing internal allocations.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Board::reset_random_with_safe_cell`]. If validation
    /// fails, `self` is left unchanged.
    pub fn reset_random_with_safe_cell(
        &mut self,
        mine_count: u32,
        safe_cell: Point,
        next_u64: impl FnMut() -> u64,
    ) -> Result<(), SolverError> {
        self.reset_board_with(|board| {
            board.reset_random_with_safe_cell(mine_count, safe_cell, next_u64)
        })
    }

    /// Deterministic variant of [`Game::reset_random_with_safe_cell`] seeded by `seed`.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Game::reset_random_with_safe_cell`], leaving `self`
    /// unchanged.
    pub fn reset_random_with_safe_cell_seed(
        &mut self,
        mine_count: u32,
        safe_cell: Point,
        seed: u64,
    ) -> Result<(), SolverError> {
        self.reset_board_with(|board| {
            board.reset_random_with_safe_cell_seed(mine_count, safe_cell, seed)
        })
    }

    /// Returns a reference to the underlying ground-truth [`Board`].
    #[inline]
    pub fn board(&self) -> &Board {
        &self.board
    }

    /// Consumes the builder and returns the ground-truth [`Board`].
    #[inline]
    pub fn into_board(self) -> Board {
        self.board
    }

    /// Returns a mutable reference to the underlying [`MineField`].
    #[inline]
    pub fn mine_field(&mut self) -> &mut MineField {
        &mut self.field
    }

    /// Consumes the builder and returns the underlying [`MineField`].
    #[inline]
    pub fn into_mine_field(self) -> MineField {
        self.field
    }

    /// Consumes the builder and returns both the ground-truth [`Board`] and the [`MineField`].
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

    /// Reverts `points` on the underlying [`MineField`] back to [`UserCellValue::Unknown`],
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
            let idx = cell_idx(pt, width) as usize;
            if self.expand.visited_epoch[idx] != epoch {
                self.expand.visited_epoch[idx] = epoch;
                let val = self.board.cell_at_mut(idx);
                if !val.is_wall() {
                    self.expand.all_pts.push(pt);
                    if val.count() == 0 {
                        self.expand.zero_queue.push(pt);
                    }
                }
            }
        }
        while let Some(pt) = self.expand.zero_queue.pop() {
            for dir in DirectionSet::all_neighbors(pt, width, height) {
                let n_pt = pt.neighbor(dir);
                let n_idx = cell_idx(n_pt, width) as usize;
                if self.expand.visited_epoch[n_idx] != epoch {
                    self.expand.visited_epoch[n_idx] = epoch;
                    let val = self.board.cell_at_mut(n_idx);
                    if !val.is_wall() {
                        self.expand.all_pts.push(n_pt);
                        if val.count() == 0 {
                            self.expand.zero_queue.push(n_pt);
                        }
                    }
                }
            }
        }

        let Self {
            board,
            field,
            expand,
        } = self;
        if !expand.all_pts.is_empty() {
            field
                .set_cells(expand.all_pts.iter().map(|&point| UserCell {
                    point,
                    value: board.cell_at(cell_idx(point, width) as usize).into(),
                }))
                .unwrap();
        }
        self
    }

    /// Returns the safest unknown, non-mine cell on the active frontier (lowest calculated mine
    /// probability first when [`MineField::calculate_probabilities`] has been run, or row-major
    /// order otherwise).
    ///
    /// Returns `None` if no active frontier cells remain.
    pub fn safe_frontier_hint(&self) -> Option<Point> {
        self.field
            .frontier_cells()
            .find(|fc| !self.board.is_mine(fc.point))
            .map(|fc| fc.point)
    }
}

impl Display for Game {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.board)?;
        for _ in 0..self.board.width() {
            write!(f, "=")?;
        }
        writeln!(f)?;

        for y in 0..self.field.height() {
            for x in 0..self.field.width() {
                let cell = self.field.cell(Point::new(x, y));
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
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::SolveDepth;
    use crate::solver::CellValue;
    #[cfg(any(debug_assertions, feature = "debug-playthrough"))]
    use crate::solver::display::ColoredMineField;
    use crate::solver::metrics::{AggregatedMetrics, Counter, GameOutcome};
    use rand::{Rng, RngExt, SeedableRng, rng, rngs::StdRng};

    #[test]
    fn test_game_from_points_and_expose_cells() {
        // 3x2 board with mines at (0, 0) and (2, 1)
        let mut builder =
            Game::from_points(3, 2, [Point { x: 0, y: 0 }, Point { x: 2, y: 1 }]).unwrap();
        assert_eq!(builder.mine_field().width(), 3);
        assert_eq!(builder.mine_field().height(), 2);
        assert_eq!(builder.mine_field().mine_count(), Some(2));

        // Initially all cells on the MineField are Unknown
        for y in 0..2 {
            for x in 0..3 {
                assert_eq!(
                    builder.mine_field().cell(Point { x, y }).value,
                    UserCellValue::Unknown
                );
            }
        }

        // Expose (1, 0) (adjacent to both mines -> Count(2)) and (0, 0) (Mine)
        builder.expose_points([Point { x: 1, y: 0 }, Point { x: 0, y: 0 }]);
        let field = builder.into_mine_field();
        assert_eq!(field.cell(Point { x: 0, y: 0 }).value, UserCellValue::Mine);
        assert_eq!(
            field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Opened(2)
        );
        assert_eq!(
            field.cell(Point { x: 2, y: 0 }).value,
            UserCellValue::Unknown
        );
    }

    #[test]
    fn test_game_from_spec_and_high_counts() {
        // 3x3 board with 8 mines surrounding center (1, 1), verifying '8' and mine specifier '*'
        let mut builder = Game::from_spec(
            "***
             *8*
             ***",
        );
        assert_eq!(builder.mine_field().width(), 3);
        assert_eq!(builder.mine_field().height(), 3);
        assert_eq!(builder.mine_field().mine_count(), Some(8));

        builder.expose_points([Point { x: 1, y: 1 }]);
        assert_eq!(
            builder.mine_field().cell(Point { x: 1, y: 1 }).value,
            UserCellValue::Opened(8)
        );

        // Also test a valid spec with mixed counts (0, 1, 2, 7) and '_'
        let mut builder7 = Game::from_spec(
            "***
             *7*
             *_*
             121
             000",
        );
        builder7.expose_points([
            Point { x: 1, y: 1 },
            Point { x: 1, y: 2 },
            Point { x: 1, y: 3 },
            Point { x: 1, y: 4 },
        ]);
        let field7 = builder7.into_mine_field();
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
        let mut builder = Game::from_spec(
            "....
             ..11
             ..1*",
        );

        // Expanding from a non-zero cell (2, 1) only exposes that single cell
        builder.expand_points([Point { x: 2, y: 1 }]);
        assert_eq!(
            builder.mine_field().cell(Point { x: 2, y: 1 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            builder.mine_field().cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Unknown
        );

        // Expanding from (0, 0) flood-fills all 0-cells and their adjacent count boundary,
        // leaving only (3, 2) unexposed (and inferred as Mine once the Basic solver runs!)
        builder.expand_points([Point { x: 0, y: 0 }]);
        let mut field = builder.into_mine_field();
        field.solve_with_options(crate::SolveOptions::new().with_solve_depth(SolveDepth::Basic));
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
        let mut random_builder = Game::random(6, 5, 7, || r.next_u64()).unwrap();
        assert_eq!(random_builder.board().width(), 6);
        assert_eq!(random_builder.board().height(), 5);
        assert_eq!(random_builder.board().mines().count(), 7);
        assert_eq!(random_builder.mine_field().mine_count(), Some(7));

        let zero_pt = Point { x: 2, y: 2 };
        let mut zero_builder =
            Game::random_with_zero_region(6, 5, 10, zero_pt, || r.next_u64()).unwrap();
        zero_builder.expand_points([zero_pt]);
        let field = zero_builder.into_mine_field();
        assert_eq!(field.cell(zero_pt).value, UserCellValue::Opened(0));
        for dir in DirectionSet::all_neighbors(zero_pt, 6, 5) {
            assert!(matches!(
                field.cell(zero_pt.neighbor(dir)).value,
                UserCellValue::Opened(_)
            ));
        }
    }

    #[test]
    fn test_game_from_spec_two_part() {
        let mut builder = Game::from_spec(
            "*...
             ....
             ...*
             ====
             .1..
             ....
             ..1.",
        );

        assert_eq!(builder.board().width(), 4);
        assert_eq!(builder.board().height(), 3);
        assert!(builder.board().is_mine(Point::new(0, 0)));
        assert_eq!(
            builder.board().cell_value(Point::new(1, 0)),
            crate::CellValue::Opened(1)
        );
        assert!(builder.board().is_mine(Point::new(3, 2)));
        assert_eq!(
            builder.board().cell_value(Point::new(2, 2)),
            crate::CellValue::Opened(1)
        );

        let field = builder.mine_field();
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
        builder.expose_points([Point { x: 1, y: 1 }]);
        assert_eq!(
            builder.mine_field().cell(Point { x: 1, y: 1 }).value,
            UserCellValue::Opened(1)
        );
    }

    #[test]
    fn test_game_from_spec_display_round_trip() {
        let mut builder = Game::from_spec(
            "*..
             ...
             ..*
             ===
             .1.
             ...
             ...",
        );
        // Expose a zero-region to create a partially opened board state
        builder.expand_points([Point { x: 0, y: 1 }]);

        let displayed = builder.to_string();
        // The display output should contain ground-truth mines, the '===' separator, and '+'
        // placeholders for opened cells rather than mine count digits.
        let (_, lower) = displayed.split_once("===\n").unwrap();
        assert!(lower.contains('+'));
        assert!(!lower.chars().any(|c| ('0'..='8').contains(&c)));

        let mut round_tripped = Game::from_spec(&displayed);
        assert_eq!(round_tripped.board(), builder.board());
        assert_eq!(round_tripped.to_string(), displayed);

        let width = builder.board().width();
        let height = builder.board().height();
        let expected_mine_count = builder.mine_field().mine_count();
        let expected_cells: Vec<_> = (0..height)
            .flat_map(|y| (0..width).map(move |x| Point { x, y }))
            .map(|pt| (pt, builder.mine_field().cell(pt)))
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
        let mut builder_short_sep = Game::from_spec(
            "*.*
             ...
             =
             .2.
             ...",
        );
        let short_field = builder_short_sep.mine_field();
        assert_eq!(short_field.mine_count(), Some(2));
        assert_eq!(
            short_field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Opened(2)
        );

        // Test with inferred display characters ('x' and '#') in the lower spec
        let mut builder_inferred = Game::from_spec(
            "*..
             ...
             ==========
             x#.
             ...",
        );
        let inferred_field = builder_inferred.mine_field();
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
        let mut builder = Game::from_spec(
            "*..
             .*.
             ..*",
        );
        let field = builder.mine_field();
        assert_eq!(field.width(), 3);
        assert_eq!(field.height(), 3);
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
            while let Some(crate::solver::IndexedCell { idx, cell }) =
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

        let mut inc_partitioned = inc_field.clone();
        partition_after_basic(&mut inc_partitioned);
        let mut fresh_field = inc_field.rebuild_from_scratch();
        partition_after_basic(&mut fresh_field);
        validation_metrics.apply_metrics(&fresh_field.metrics);

        if inc_partitioned.partitions.len() != fresh_field.partitions.len() {
            #[cfg(debug_assertions)]
            {
                eprintln!("Incremental:");
                ColoredMineField::eprintln(&inc_partitioned);
                eprintln!("Fresh:");
                ColoredMineField::eprintln(&fresh_field);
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
                    ColoredMineField::eprintln(&inc_partitioned);
                    eprintln!("Fresh:");
                    ColoredMineField::eprintln(&fresh_field);
                }
                panic!("Cells [{idx}] don't match: {inc_cell}, {fresh_cell}");
            }
        }
    }

    fn pick_unknown(field: &MineField, mut predicate: impl FnMut(Point) -> bool) -> Option<Point> {
        let best_frontier = field
            .frontier_cells()
            .find(|fc| predicate(fc.point))
            .map(|fc| (fc.point, fc.probability.value().unwrap_or(1.0)));

        let best_exterior = field.exterior_cells().find(|&pt| predicate(pt)).map(|pt| {
            let ext_prob = field.exterior_probability().value().unwrap_or(1.0);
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

    fn best_guess(field: &MineField) -> Option<Point> {
        pick_unknown(field, |_| true)
    }

    fn safe_hint(builder: &Game) -> Option<Point> {
        pick_unknown(&builder.field, |pt| {
            builder.cell_value(pt) != UserCellValue::Mine
        })
    }

    #[test]
    fn test_best_guess_prefers_safest_frontier_or_exterior() {
        // 1) No exterior cells remaining: must pick best frontier cell, not row-major first
        //    unknown.
        let mut frontier_only = MineField::with_mine_count(4, 2, 3).unwrap();
        frontier_only.update(".21.\n....");
        assert!(frontier_only.calculate_probabilities());
        assert_eq!(frontier_only.exterior_cells().next(), None);
        assert_ne!(
            frontier_only.frontier_cells().next().map(|f| f.point),
            Some(Point::new(0, 0))
        );
        assert_eq!(
            best_guess(&frontier_only),
            frontier_only.frontier_cells().next().map(|f| f.point)
        );

        // 2) Exterior beats frontier: 4x2 with `2` at (0,0) and 3 mines:
        // Frontier touching (0,0)=2 has 2/3 ≈ 0.67 probability; exterior has 1/4 = 0.25.
        let mut ext_safer = MineField::with_mine_count(4, 2, 3).unwrap();
        ext_safer.update("2");
        assert!(ext_safer.calculate_probabilities());
        assert_eq!(best_guess(&ext_safer), Some(Point::new(2, 0)));

        // 3) Frontier beats exterior: 4x2 with `1` at (0,0) and 4 mines:
        // Frontier has 1/3 ≈ 0.33 probability; exterior has 3/4 = 0.75.
        let mut frontier_safer = MineField::with_mine_count(4, 2, 4).unwrap();
        frontier_safer.update("1");
        assert!(frontier_safer.calculate_probabilities());
        assert_eq!(best_guess(&frontier_safer), Some(Point::new(1, 0)));

        // 4) Empty frontier with exterior remaining: picks first exterior cell.
        let mut empty_frontier = MineField::with_mine_count(3, 1, 1).unwrap();
        assert!(empty_frontier.calculate_probabilities());
        assert_eq!(best_guess(&empty_frontier), Some(Point::new(0, 0)));
    }

    #[test]
    fn test_game_random_zero_and_max_mines() {
        let mut zero_mines = Game::random_with_seed(4, 4, 0, 1).unwrap();
        assert_eq!(zero_mines.board().mine_count(), 0);
        assert_eq!(zero_mines.board().mines().count(), 0);
        assert_eq!(zero_mines.mine_field().mine_count(), Some(0));

        let mut max_mines =
            Game::random_with_zero_region_seed(4, 4, 16 - 9, Point::new(1, 1), 2).unwrap();
        assert_eq!(max_mines.mine_field().mine_count(), Some(7));
    }

    #[test]
    fn test_deterministic_incremental_matches_fresh_rebuild() {
        let mut validation_metrics = AggregatedMetrics::default();
        let (width, height) = (12, 10);
        let mut builder = Game::empty(width, height).unwrap();
        for seed in 0..10u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let start_pt = Point {
                x: rng.random_range(0..width),
                y: rng.random_range(0..height),
            };
            builder
                .reset_random_with_zero_region(22, start_pt, || rng.next_u64())
                .unwrap();
            builder.expand_points([start_pt]);
            builder.field.solve_with_options(
                crate::SolveOptions::new().with_solve_depth(SolveDepth::Basic),
            );
            validate_incremental_field(&builder.field, &mut validation_metrics);

            // Step through incremental playthrough, validating against rebuild_from_scratch at each
            // step
            for _ in 0..40 {
                let inferred: Vec<_> = builder.field.inferred_safe_cells().collect();
                if !inferred.is_empty() {
                    builder.expand_points(inferred);
                } else if let Some(pt) = builder.safe_frontier_hint() {
                    builder.expand_points([pt]);
                } else {
                    break;
                }
                builder.field.solve_with_options(
                crate::SolveOptions::new().with_solve_depth(SolveDepth::Basic),
            );
                validate_incremental_field(&builder.field, &mut validation_metrics);
            }

            // Also test breaking reversion updates against rebuild_from_scratch
            let revert_pts: Vec<_> = builder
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
                builder.field.set_cells(revert_pts).unwrap();
                builder.field.solve_with_options(
                crate::SolveOptions::new().with_solve_depth(SolveDepth::Basic),
            );
                validate_incremental_field(&builder.field, &mut validation_metrics);
            }
        }
    }

    #[test]
    fn test_from_points_out_of_bounds_returns_error() {
        assert_eq!(
            Game::from_points(2, 2, [Point::new(2, 0)]).unwrap_err(),
            SolverError::CoordinatesOutOfBounds {
                p: Point::new(2, 0),
                width: 2,
                height: 2,
            }
        );
        assert_eq!(
            Game::from_points(2, 2, [Point::new(0, 2)]).unwrap_err(),
            SolverError::CoordinatesOutOfBounds {
                p: Point::new(0, 2),
                width: 2,
                height: 2,
            }
        );
    }

    #[test]
    fn test_safe_frontier_hint_returns_safe_unknown_in_partition() {
        // 3x2 board with mine at (2, 1), safe unknown frontier at {(0, 1), (1, 1), (2, 0)}
        let mut builder = Game::from_spec(
            "...
             ..*",
        );
        builder.expose_points([Point { x: 0, y: 0 }, Point { x: 1, y: 0 }]);

        let hint = builder
            .safe_frontier_hint()
            .expect("frontier has safe unknown cells");
        assert_ne!(hint, Point { x: 2, y: 1 });
        let field = builder.mine_field();
        assert!(field.frontier_cells().next().is_some());
        assert_eq!(field.cell(hint).value, UserCellValue::Unknown);

        // Once Basic solve infers all adjacent unknowns and no partitions remain,
        // safe_frontier_hint returns None
        let mut solved_builder = Game::from_spec("...");
        solved_builder.expose_points([Point { x: 0, y: 0 }]);
        solved_builder.mine_field().solve_with_options(
            crate::SolveOptions::new().with_solve_depth(SolveDepth::Basic),
        );
        assert_eq!(solved_builder.safe_frontier_hint(), None);
    }

    #[derive(Clone, Copy)]
    enum StartMode {
        /// Picks a random cell and guarantees its 3×3 neighborhood is mine-free so the first click
        /// expands a zero region.
        RandomZeroRegion,
        /// Opens the top-left corner `(0, 0)` with only that cell guaranteed mine-free.
        SafeCorner,
        /// Picks a random cell with only that cell guaranteed mine-free.
        RandomSafeCell,
    }

    #[derive(Clone, Copy)]
    struct PlaythroughConfig {
        width: u32,
        height: u32,
        mine_count: u32,
        start_mode: StartMode,
        continue_after_loss: bool,
    }

    fn test_single_random_incremental_play_through(
        game: &mut Game,
        config: PlaythroughConfig,
        metrics: &mut AggregatedMetrics,
        _validation_metrics: &mut AggregatedMetrics,
        rng: &mut impl Rng,
    ) {
        let PlaythroughConfig {
            width,
            height,
            mine_count,
            start_mode,
            continue_after_loss,
        } = config;
        let start_pt = match start_mode {
            StartMode::SafeCorner => Point { x: 0, y: 0 },
            StartMode::RandomZeroRegion | StartMode::RandomSafeCell => Point {
                x: rng.random_range(0..width),
                y: rng.random_range(0..height),
            },
        };
        match start_mode {
            StartMode::RandomZeroRegion => {
                game.reset_random_with_zero_region(mine_count, start_pt, || rng.next_u64())
                    .unwrap();
            }
            StartMode::SafeCorner | StartMode::RandomSafeCell => {
                game.reset_random_with_safe_cell(mine_count, start_pt, || rng.next_u64())
                    .unwrap();
            }
        }
        game.expand_points([start_pt]);

        let mut lost = false;
        let mut loop_count = 0;
        loop {
            if game.field.is_won() {
                if !lost {
                    game.field.metrics.set_outcome(GameOutcome::Won);
                }
                break;
            }
            #[cfg(feature = "debug-playthrough")]
            {
                // DetailMineField::eprintln(&builder.field);
                ColoredMineField::eprintln(&game.field);
            }
            let mut inferred: Vec<_> = game.field.inferred_safe_cells().collect();
            if inferred.is_empty() {
                if game.field.solve_until_safe() {
                    inferred = game.field.inferred_safe_cells().collect();
                } else {
                    game.field.calculate_probabilities();
                    inferred = game.field.inferred_safe_cells().collect();
                }
                #[cfg(feature = "debug-playthrough")]
                if !inferred.is_empty() {
                    // DetailMineField::eprintln(&builder.field);
                    ColoredMineField::eprintln(&game.field);
                }
            }
            if inferred.is_empty() {
                if let Some(mut pt) = best_guess(&game.field) {
                    game.field.metrics.inc(Counter::HintsNeeded);
                    if game.cell_value(pt) == UserCellValue::Mine {
                        lost = true;
                        game.field.metrics.set_outcome(GameOutcome::Lost);
                        if !continue_after_loss {
                            break;
                        }
                        let Some(hint_pt) = safe_hint(game) else {
                            break;
                        };
                        pt = hint_pt;
                    }
                    let idx = game.field.cell_idx(pt);
                    assert_eq!(game.field.cells[idx].value, CellValue::UNKNOWN);
                    game.expand_points([pt]);
                    assert_ne!(game.field.cells[idx].value, CellValue::UNKNOWN);
                } else {
                    if !lost {
                        game.field.metrics.set_outcome(GameOutcome::Won);
                    }
                    break;
                }
            } else {
                for &p in inferred.iter() {
                    assert_eq!(
                        game.field.cells[game.field.cell_idx(p)].value,
                        CellValue::CLEARED
                    );
                }
                game.expand_points(inferred);
            }

            // compare against a fresh (non incremental) MineField
            // validate_incremental_field(&builder.field, _validation_metrics);

            loop_count += 1;
            if loop_count >= width * height {
                panic!("Loop count exceeded limit: {loop_count}");
            }
        }
        metrics.apply_metrics(&game.field.metrics);
    }

    #[test]
    fn test_playthrough_start_modes() {
        for mode in [
            StartMode::RandomZeroRegion,
            StartMode::SafeCorner,
            StartMode::RandomSafeCell,
        ] {
            let mut metrics = AggregatedMetrics::default();
            let mut validation = AggregatedMetrics::default();
            let config = PlaythroughConfig {
                width: 9,
                height: 9,
                mine_count: 10,
                start_mode: mode,
                continue_after_loss: false,
            };
            let mut game = Game::empty(config.width, config.height).unwrap();
            for seed in 0..10u64 {
                test_single_random_incremental_play_through(
                    &mut game,
                    config,
                    &mut metrics,
                    &mut validation,
                    &mut StdRng::seed_from_u64(seed),
                );
            }
            assert_eq!(metrics.games(), 10);
            assert_eq!(metrics.wins() + metrics.losses(), 10);
        }

        // Verify `continue_after_loss = true` still records losses while continuing with hints.
        let mut stop_on_loss = AggregatedMetrics::default();
        let mut keep_playing = AggregatedMetrics::default();
        let mut validation = AggregatedMetrics::default();
        let stop_cfg = PlaythroughConfig {
            width: 9,
            height: 9,
            mine_count: 20,
            start_mode: StartMode::SafeCorner,
            continue_after_loss: false,
        };
        let cont_cfg = PlaythroughConfig {
            continue_after_loss: true,
            ..stop_cfg
        };
        let mut stop_game = Game::empty(stop_cfg.width, stop_cfg.height).unwrap();
        let mut cont_game = Game::empty(cont_cfg.width, cont_cfg.height).unwrap();
        for seed in 0..25u64 {
            test_single_random_incremental_play_through(
                &mut stop_game,
                stop_cfg,
                &mut stop_on_loss,
                &mut validation,
                &mut StdRng::seed_from_u64(seed),
            );
            test_single_random_incremental_play_through(
                &mut cont_game,
                cont_cfg,
                &mut keep_playing,
                &mut validation,
                &mut StdRng::seed_from_u64(seed),
            );
        }
        assert_eq!(keep_playing.wins(), stop_on_loss.wins());
        assert_eq!(keep_playing.losses(), stop_on_loss.losses());
        assert!(keep_playing.losses() > 0);

        // Verify `random_with_safe_cell` never places a mine at `safe_cell`, even at max density.
        let safe_corner = Point { x: 0, y: 0 };
        for seed in 0..10u64 {
            let builder = Game::random_with_safe_cell_seed(4, 4, 15, safe_corner, seed).unwrap();
            assert_ne!(builder.cell_value(safe_corner), UserCellValue::Mine);
        }
    }

    #[test]
    #[ignore]
    fn test_multiple_random_incremental_play_through() {
        let rng = &mut rng();

        let mut metrics = AggregatedMetrics::default();
        let mut validation_metrics = AggregatedMetrics::default();

        let config = PlaythroughConfig {
            width: 30,
            height: 16,
            mine_count: 99,
            start_mode: StartMode::SafeCorner,
            continue_after_loss: true,
        };

        let warmup_count = 200;
        let count = 1000;

        let mut warmup_metrics = AggregatedMetrics::default();
        let mut warmup_validation = AggregatedMetrics::default();
        let mut game = Game::empty(config.width, config.height).unwrap();
        for _ in 0..warmup_count {
            let seed = rng.next_u64();
            test_single_random_incremental_play_through(
                &mut game,
                config,
                &mut warmup_metrics,
                &mut warmup_validation,
                &mut StdRng::seed_from_u64(seed),
            );
        }
        std::hint::black_box(&warmup_metrics);

        for _seed in 0..count {
            // Uncomment below for some determinism
            let seed = rng.next_u64(); // use _seed for determinism
            // eprintln!("Using random seed: {seed}");
            test_single_random_incremental_play_through(
                &mut game,
                config,
                &mut metrics,
                &mut validation_metrics,
                &mut StdRng::seed_from_u64(seed),
            );
        }

        println!("For incremental:\n{metrics:#}");
        if !validation_metrics.is_empty() {
            println!("For validation:\n{validation_metrics:#}");
        }
    }

    fn hunt_single_no_guess_board(
        game: &mut Game,
        width: u32,
        height: u32,
        mine_count: u32,
        metrics: &mut AggregatedMetrics,
        rng: &mut impl Rng,
    ) -> bool {
        let start_pt = Point {
            x: rng.random_range(0..width),
            y: rng.random_range(0..height),
        };
        game.reset_random_with_zero_region(mine_count, start_pt, || rng.next_u64())
            .unwrap();
        game.expand_points([start_pt]);

        let max_steps = (width * height) as usize;
        for _ in 0..max_steps {
            if game.field.is_won() {
                game.field.metrics.set_outcome(GameOutcome::Won);
                metrics.apply_metrics(&game.field.metrics);
                return true;
            }

            let mut inferred: Vec<_> = game.field.inferred_safe_cells().collect();
            if inferred.is_empty() && game.field.solve_until_safe() {
                inferred = game.field.inferred_safe_cells().collect();
            }
            if inferred.is_empty() {
                game.field.metrics.inc(Counter::HintsNeeded);
                game.field.metrics.set_outcome(GameOutcome::Lost);
                metrics.apply_metrics(&game.field.metrics);
                return false;
            }

            game.expand_points(inferred);
        }

        unreachable!("no-guess playthrough exceeded board area")
    }

    #[test]
    #[ignore]
    fn hunt_test() {
        let rng = &mut rng();
        let (width, height, mine_count) = (30, 16, 99);

        let mut game = Game::empty(width, height).unwrap();
        let mut warmup_metrics = AggregatedMetrics::default();
        for _ in 0..200 {
            let seed = rng.next_u64();
            hunt_single_no_guess_board(
                &mut game,
                width,
                height,
                mine_count,
                &mut warmup_metrics,
                &mut StdRng::seed_from_u64(seed),
            );
        }
        std::hint::black_box(&warmup_metrics);

        let target_no_guess = 200;
        let mut found = 0usize;
        let mut metrics = AggregatedMetrics::default();
        while found < target_no_guess {
            let seed = rng.next_u64();
            if hunt_single_no_guess_board(
                &mut game,
                width,
                height,
                mine_count,
                &mut metrics,
                &mut StdRng::seed_from_u64(seed),
            ) {
                found += 1;
            }
        }

        println!(
            "For no-guess hunt ({found} found in {} attempts):\n{metrics:#}",
            metrics.games()
        );
    }

    #[test]
    fn test_reset_random_with_zero_region_and_mine_field_reset() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut builder =
            Game::random_with_zero_region(10, 8, 15, Point { x: 0, y: 0 }, || rng.next_u64())
                .unwrap();
        builder.expand_points([Point { x: 0, y: 0 }]);
        assert!(builder.mine_field().opened_count() > 0);

        // Reset with different mine count and interior start point; verify zero region and fresh
        // solve.
        let start = Point { x: 5, y: 4 };
        builder
            .reset_random_with_zero_region(20, start, || rng.next_u64())
            .unwrap();
        assert_eq!(builder.mine_field().opened_count(), 0);
        assert_eq!(builder.mine_field().mine_count(), Some(20));
        assert_eq!(builder.cell_value(start), UserCellValue::Opened(0));

        builder.expand_points([start]);
        assert!(builder.mine_field().opened_count() > 0);

        let mut fresh = MineField::with_mine_count(10, 8, 20).unwrap();
        let revealed: Vec<_> = builder
            .mine_field()
            .cells()
            .filter(|c| c.value != UserCellValue::Unknown)
            .map(UserCell::from)
            .collect();
        fresh.set_cells(revealed).unwrap();
        fresh.solve_until_safe();
        builder.mine_field().solve_until_safe();

        let mut actual_cleared: Vec<_> = builder.mine_field().inferred_safe_cells().collect();
        let mut expected_cleared: Vec<_> = fresh.inferred_safe_cells().collect();
        actual_cleared.sort_unstable();
        expected_cleared.sort_unstable();
        assert_eq!(actual_cleared, expected_cleared);

        builder.reset_random_with_seed(4, 11).unwrap();
        assert_eq!(builder.mine_field().width(), 10);
        assert_eq!(builder.mine_field().mine_count(), Some(4));
        builder
            .reset_random_with_safe_cell_seed(79, Point::new(2, 2), 17)
            .unwrap();
        assert_ne!(builder.cell_value(Point::new(2, 2)), UserCellValue::Mine);
        let (board_part, field_part) = builder.into_parts();
        assert_eq!(board_part.width(), 10);
        assert_eq!(field_part.mine_count(), Some(79));
    }

    #[test]
    fn test_game_walls_prepopulated_and_expand_respects_walls() {
        let mut builder = Game::from_spec(
            ".@.
             .@*
             ...",
        );
        assert_eq!(builder.board().wall_count(), 2);
        assert_eq!(
            builder.mine_field().cell(Point::new(1, 0)).value,
            UserCellValue::Wall
        );
        assert_eq!(
            builder.mine_field().cell(Point::new(1, 1)).value,
            UserCellValue::Wall
        );

        // Expanding (0, 0) opens the zero region and boundary counts on the left side, leaving the
        // right side unknown and preserving walls without counting them as mines or opened cells.
        builder.expand_points([Point::new(0, 0)]);
        assert_eq!(
            builder.mine_field().cell(Point::new(1, 0)).value,
            UserCellValue::Wall
        );
        assert_eq!(
            builder.mine_field().cell(Point::new(2, 0)).value,
            UserCellValue::Unknown
        );

        // Walls block winning until all non-mine, non-wall cells are opened.
        assert!(!builder.mine_field().is_won());
        builder.expand_points([Point::new(2, 0), Point::new(2, 2)]);
        assert!(builder.mine_field().is_won());

        // Clicking a wall directly in expand_points is a no-op that preserves Wall state.
        let mut walled =
            Game::from_points_with_walls(3, 1, [Point::new(2, 0)], [Point::new(1, 0)]).unwrap();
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

        let mut game_4x4 = Game::random_with_seed(4, 4, 2, 1).unwrap();
        let saved_4x4 = game_4x4.to_string();
        assert_eq!(
            game_4x4.reset_random_with_seed(17, 1),
            Err(SolverError::MineCountTooLarge {
                mine_count: 17,
                width: 4,
                height: 4,
            })
        );
        assert_eq!(
            game_4x4.reset_random_with_zero_region_seed(8, Point::new(1, 1), 1),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 8,
                available: 7,
                width: 4,
                height: 4,
            })
        );
        assert_eq!(
            game_4x4.reset_random_with_safe_cell_seed(1, Point::new(4, 0), 1),
            Err(SolverError::CoordinatesOutOfBounds {
                p: Point::new(4, 0),
                width: 4,
                height: 4,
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
        let mut empty_game = Game::empty(4, 3).unwrap();
        assert_eq!(empty_game.board().mine_count(), 0);
        assert_eq!(empty_game.mine_field().mine_count(), Some(0));
        assert_eq!(empty_game.mine_field().opened_count(), 0);
        assert_eq!(
            empty_game.mine_field().cell(Point::new(0, 0)).value,
            UserCellValue::Unknown
        );
        assert_eq!(Game::empty(0, 4).unwrap_err(), SolverError::AreaTooSmall);

        empty_game
            .reset_random_with_zero_region_seed(2, Point::new(0, 0), 5)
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
    #[ignore]
    fn hunt_games_missing_logic_solve() -> Result<(), SolverError> {
        let pt = Point::default();
        let mut game = Game::empty(30, 16)?;
        let mut inferred = Vec::with_capacity(48);

        'game: loop {
            let seed = rng().next_u64();
            game.reset_random_with_zero_region_seed(99, pt, seed)?;
            game.expand_points([pt]);
            loop {
                game.field.solve_with_options(
                    crate::SolveOptions::new().with_solve_depth(SolveDepth::Pair),
                );
                if game.field.is_won() {
                    // completed without finding candidate - keep searching
                    continue 'game;
                }
                inferred.clear();
                inferred.extend(game.field.inferred_safe_cells());
                if inferred.is_empty() {
                    // at a point where Pair solving is insufficient. Check complete
                    game.field.solve();
                    inferred.extend(game.field.inferred_safe_cells());
                    if inferred.is_empty() {
                        // not a no-guess board, abandon
                        continue 'game;
                    }
                    // got a viable cadidate. Print and exit
                    eprintln!("Seed: {seed}");
                    eprintln!("The game with the hard solve shown:");
                    ColoredMineField::eprintln(&game.field);
                    // now desolve the newly inferred and print
                    game.hide_points(inferred.drain(..));
                    eprintln!("The game without the hard solve shown:");
                    ColoredMineField::eprintln(&game.field);
                    break 'game;
                } else {
                    game.expand_points(inferred.drain(..));
                }
            }
        }
        Ok(())
    }
}
