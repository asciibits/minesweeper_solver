//! Ground-truth Minesweeper mine placements and adjacent mine count computation.

use std::fmt::{self, Display, Formatter};

use crate::{
    BoardConfig, Dimensions, EntropySource, MineField, Point, SolverError, StartConstraint,
    cell::{CellValue, UserCell, UserCellValue, cell_idx, coordinates},
    game::Game,
    grid::DirectionSet,
};

/// Internal per-cell ground-truth representation (`0..=8` computed adjacent mine counts,
/// `UNCOMPUTED_SAFE_VALUE` for lazy non-mine cells, `MINE_VALUE` for mines, or `WALL_VALUE` for
/// walls).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct MineOrCount(i8);

impl MineOrCount {
    pub(crate) const MINE_VALUE: i8 = -1;
    pub(crate) const UNCOMPUTED_SAFE_VALUE: i8 = 9;
    pub(crate) const WALL_VALUE: i8 = 10;
    pub(crate) const MINE: MineOrCount = MineOrCount(Self::MINE_VALUE);
    pub(crate) const ZERO: MineOrCount = MineOrCount(0);
    pub(crate) const UNCOMPUTED_SAFE: MineOrCount = MineOrCount(Self::UNCOMPUTED_SAFE_VALUE);
    pub(crate) const WALL: MineOrCount = MineOrCount(Self::WALL_VALUE);

    #[inline]
    pub(crate) fn is_mine(self) -> bool {
        self.0 < 0
    }

    #[inline]
    pub(crate) fn is_wall(self) -> bool {
        self.0 == Self::WALL_VALUE
    }

    #[inline]
    pub(crate) fn count(self) -> i8 {
        self.0
    }
}

impl From<MineOrCount> for CellValue {
    #[inline]
    fn from(value: MineOrCount) -> Self {
        match value.0 {
            n @ 0..=8 => CellValue::for_mine_count(n as u8),
            MineOrCount::MINE_VALUE => CellValue::MINE,
            MineOrCount::WALL_VALUE => CellValue::WALL,
            _ => unreachable!(),
        }
    }
}

impl From<MineOrCount> for UserCellValue {
    #[inline]
    fn from(value: MineOrCount) -> Self {
        match value.0 {
            n @ 0..=8 => UserCellValue::Opened(n as u8),
            MineOrCount::MINE_VALUE => UserCellValue::Mine,
            MineOrCount::WALL_VALUE => UserCellValue::Wall,
            _ => unreachable!(),
        }
    }
}

/// Complete ground-truth mine placements, interior walls, and adjacent mine counts for a
/// Minesweeper game.
///
/// Unlike [`MineField`], which tracks only the visible game state, `Board` represents the hidden
/// mine layout. Convert it to a [`Game`] to open cells onto a [`MineField`].
///
/// # Examples
///
/// ```
/// use minesweeper_solver::{Board, CellValue, Dimensions, Point};
///
/// let board = Board::from_points(Dimensions::new(3, 2), [Point::new(1, 0)]);
/// assert_eq!(board.mine_count(), 1);
/// assert_eq!(board.cell_value(Point::new(0, 0)), CellValue::Opened(1));
/// assert!(board.is_mine(Point::new(1, 0)));
/// ```
#[derive(Debug, Clone)]
pub struct Board {
    board_config: BoardConfig,
    wall_count: u32,
    cells: Vec<MineOrCount>,
}

impl PartialEq for Board {
    fn eq(&self, other: &Self) -> bool {
        self.board_config == other.board_config
            && self.wall_count == other.wall_count
            && self
                .cells
                .iter()
                .zip(other.cells.iter())
                .all(|(a, b)| (a.is_mine(), a.is_wall()) == (b.is_mine(), b.is_wall()))
    }
}

impl Eq for Board {}

impl Board {
    /// Creates an empty [`Board`] of dimensions `width` × `height` with zero mines and no walls
    /// (every cell initialized to `Opened(0)`), suitable as reusable scratch before calling
    /// `reset_random*`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::AreaTooSmall`] or [`SolverError::AreaTooLarge`] if `width` ×
    /// `height` fails board dimension validation.
    pub fn try_empty(dimensions: Dimensions) -> Result<Self, SolverError> {
        let (width, height) = (dimensions.width, dimensions.height);
        MineField::validate_config(dimensions, None)?;
        Ok(Self {
            board_config: BoardConfig {
                dimensions,
                mine_count: 0,
            },
            wall_count: 0,
            cells: vec![MineOrCount::ZERO; width as usize * height as usize],
        })
    }

    /// Creates an empty [`Board`] of `dimensions` with zero mines and zero walls.
    ///
    /// # Panics
    ///
    /// Panics if `dimensions` fails [`Self::try_empty`] validation.
    pub fn empty(dimensions: Dimensions) -> Self {
        Self::try_empty(dimensions).unwrap()
    }

    /// Creates a [`Board`] of dimensions `dimensions` with mines placed at `mines`
    /// (duplicates are counted once).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the dimensions are invalid or any point lies out of bounds.
    pub fn try_from_points(
        dimensions: Dimensions,
        mines: impl IntoIterator<Item = Point>,
    ) -> Result<Self, SolverError> {
        Self::try_from_points_with_walls(dimensions, mines, [])
    }

    /// Creates a [`Board`] of dimensions `dimensions` with mines placed at `mines`
    /// (duplicates are counted once).
    ///
    /// # Panics
    ///
    /// Panics if `dimensions` or any point fails [`Self::try_from_points`] validation.
    pub fn from_points(dimensions: Dimensions, mines: impl IntoIterator<Item = Point>) -> Self {
        Self::try_from_points(dimensions, mines).unwrap()
    }

    /// Creates a [`Board`] of dimensions `dimensions` with mines placed at `mines` and
    /// interior walls placed at `walls`. If a coordinate appears in both iterators, `walls` takes
    /// precedence.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the dimensions are invalid or any point lies out of bounds.
    pub fn try_from_points_with_walls(
        dimensions: Dimensions,
        mines: impl IntoIterator<Item = Point>,
        walls: impl IntoIterator<Item = Point>,
    ) -> Result<Self, SolverError> {
        let (width, height) = (dimensions.width, dimensions.height);
        MineField::validate_config(dimensions, None)?;
        let mut cells = vec![MineOrCount::ZERO; width as usize * height as usize];
        for p in mines {
            if p.x >= width || p.y >= height {
                return Err(SolverError::CoordinatesOutOfBounds {
                    point: p,
                    dimensions,
                });
            }
            cells[cell_idx(p, width) as usize] = MineOrCount::MINE;
        }
        for p in walls {
            if p.x >= width || p.y >= height {
                return Err(SolverError::CoordinatesOutOfBounds {
                    point: p,
                    dimensions,
                });
            }
            cells[cell_idx(p, width) as usize] = MineOrCount::WALL;
        }
        Ok(Self::from_vec(dimensions, cells))
    }

    /// Creates a [`Board`] from an ASCII `spec` (see the
    /// [specification format](crate#specification-format)).
    ///
    /// It is recommended to omit count digits—using only `'*'` (mines), `'@'` (interior walls), and
    /// `'.'` (safe cells)—and let [`Board`] calculate the adjacent mine counts automatically. Count
    /// digits `'0'..='8'` are still supported (and verified against the neighbor mine counts
    /// implied by `'*'` cells) so formatted output from [`MineField`]'s `Display` works as
    /// expected.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{Board, CellValue, Point};
    /// let board = Board::from_spec(
    ///     "*..
    ///      ..*
    ///      ...",
    /// );
    /// assert_eq!(board.mine_count(), 2);
    /// assert_eq!(board.cell_value(Point::new(1, 0)), CellValue::Opened(2));
    /// assert_eq!(board.cell_value(Point::new(2, 2)), CellValue::Opened(1));
    /// ```
    /// Parses an ASCII `spec` into a [`Board`], returning an error instead of panicking on
    /// malformed input or mismatched adjacent mine counts.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidSpec`] if `spec` contains an invalid character, a malformed
    /// `mines:` header, a `mines:` header that disagrees with the placed mines, or any digit
    /// `'0'..='8'` that does not match the actual adjacent mine count; or [`SolverError`] if the
    /// parsed dimensions fail [`MineField::new`] validation.
    /// Creates a [`Board`] of dimensions `dimensions` with mines placed at `mines` and
    /// interior walls placed at `walls`. If a coordinate appears in both iterators, `walls` takes
    /// precedence.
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

    /// Creates a [`Board`] from a compact ASCII `spec` (see [`crate#specification-format`]).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the specification is empty, ragged, contains invalid
    /// characters, or fails board dimension validation.
    pub fn try_from_spec(spec: &str) -> Result<Self, SolverError> {
        let (header_mines, grid_spec) = MineField::try_split_spec_mine_count(spec)?;
        let (dimensions, cell_iter) = MineField::try_cells_and_size_from_spec(grid_spec)?;
        MineField::validate_config(dimensions, None)?;

        let mut cells = vec![MineOrCount::ZERO; dimensions.area() as usize];
        let mut user_checks = Vec::new();
        for UserCell { point, value } in cell_iter {
            match value {
                UserCellValue::Mine => {
                    cells[dimensions.cell_idx(point) as usize] = MineOrCount::MINE;
                }
                UserCellValue::Wall => {
                    cells[dimensions.cell_idx(point) as usize] = MineOrCount::WALL;
                }
                UserCellValue::Opened(expected) => user_checks.push((point, expected)),
                UserCellValue::Unknown => {}
            }
        }

        let board = Self::from_vec(dimensions, cells);
        if let Some(expected_mines) = header_mines
            && board.mine_count() != expected_mines
        {
            return Err(SolverError::InvalidSpec {
                message: format!(
                    "Invalid mines header {expected_mines}: board has {} mines",
                    board.mine_count()
                ),
            });
        }
        for (pt, expected) in user_checks {
            let actual = board.cells[dimensions.cell_idx(pt) as usize];
            if actual.count() != expected as i8 {
                return Err(SolverError::InvalidSpec {
                    message: format!(
                        "Invalid user provided value: {expected} at coordinates {pt}. \
                         It does not reflect the actual mine count {}",
                        actual.count()
                    ),
                });
            }
        }
        Ok(board)
    }

    /// Parses an ASCII `spec` into a [`Board`] (see [`crate#specification-format`]).
    ///
    /// # Panics
    ///
    /// Panics if [`Board::try_from_spec`] returns an error.
    #[track_caller]
    pub fn from_spec(spec: &str) -> Self {
        Self::try_from_spec(spec).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Creates a [`Board`] of dimensions `width` × `height` with `mine_count` randomly placed
    /// mines drawn from `entropy`, respecting `start` (`Unconstrained`, `SafeCell`, or
    /// `ZeroRegion`).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `width`, `height`, `mine_count`, or `start` fail board
    /// validation.
    pub fn try_random(
        config: BoardConfig,
        start: StartConstraint,
        mut entropy: impl EntropySource,
    ) -> Result<Self, SolverError> {
        let BoardConfig {
            dimensions,
            mine_count,
        } = config;
        match start {
            StartConstraint::Unconstrained => {
                MineField::validate_config(dimensions, Some(mine_count))?;
                Ok(Self::random_with_reserved(config, &[], || {
                    entropy.next_u64()
                }))
            }
            StartConstraint::SafeCell(safe_cell) => {
                Self::validate_point_config(dimensions, mine_count, safe_cell)?;
                Self::validate_reserved_count(dimensions, mine_count, 1)?;
                Ok(Self::random_with_reserved(config, &[safe_cell], || {
                    entropy.next_u64()
                }))
            }
            StartConstraint::ZeroRegion(start_pt) => {
                let (reserved, len) = Self::validate_zero_region(dimensions, mine_count, start_pt)?;
                Ok(Self::random_with_reserved(config, &reserved[..len], || {
                    entropy.next_u64()
                }))
            }
        }
    }

    /// Generates a random [`Board`] of `config` using `entropy`, optionally reserving a safe
    /// starting cell (`StartConstraint::SafeCell`) or mine-free 3×3 neighborhood
    /// (`StartConstraint::ZeroRegion`).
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

    /// Width of the board in cells.
    #[inline]
    pub const fn dimensions(&self) -> Dimensions {
        self.board_config.dimensions
    }

    /// Width of the board in cells.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.board_config.width()
    }

    /// Height of the board in cells.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.board_config.height()
    }

    /// Total number of mines placed on this board.
    #[inline]
    pub const fn mine_count(&self) -> u32 {
        self.board_config.mine_count
    }

    /// Total number of interior wall cells on this board.
    #[inline]
    pub const fn wall_count(&self) -> u32 {
        self.wall_count
    }

    /// Computes the standard 3BV (Bechtel's Board Benchmark Value) for this board: the minimum
    /// number of left-clicks required to reveal all safe cells without flagging or chording.
    ///
    /// Each 8-connected component of `Opened(0)` cells counts as 1 click (revealing the zero-region
    /// and all adjacent non-mine, non-wall cells), and each remaining unrevealed safe cell counts
    /// as 1 click. Interior walls (`@`) are neither safe cells nor mines and block flood-fill.
    ///
    /// # Examples
    ///
    /// ```
    /// use minesweeper_solver::Board;
    ///
    /// // 4x3 board with one mine at (0, 0):
    /// // * 1 0 0
    /// // 1 1 0 0
    /// // 0 0 0 0
    /// // The single zero-region reveals every safe cell in 1 click.
    /// let board = Board::from_spec("*...\n....\n....");
    /// assert_eq!(board.bbbv(), 1);
    /// ```
    #[doc(alias = "3bv")]
    pub fn bbbv(&self) -> u32 {
        let w = self.width() as usize;
        let h = self.height() as usize;
        let area = w * h;
        if area == 0 {
            return 0;
        }

        let mut visited = vec![false; area];
        let mut queue = Vec::new();
        let mut clicks = 0u32;

        // 1. Count 8-connected zero-regions and mark them + their safe neighbors as visited.
        for idx in 0..area {
            if visited[idx] || self.cell_at(idx) != MineOrCount::ZERO {
                continue;
            }
            clicks += 1;
            visited[idx] = true;
            queue.push(idx);

            while let Some(cur) = queue.pop() {
                let cx = cur % w;
                let cy = cur / w;
                let x_lo = cx.saturating_sub(1);
                let x_hi = (cx + 1).min(w - 1);
                let y_lo = cy.saturating_sub(1);
                let y_hi = (cy + 1).min(h - 1);
                for ny in y_lo..=y_hi {
                    let row_off = ny * w;
                    for nx in x_lo..=x_hi {
                        let n_idx = row_off + nx;
                        if visited[n_idx] {
                            continue;
                        }
                        let n_val = self.cell_at(n_idx);
                        if !n_val.is_mine() && !n_val.is_wall() {
                            visited[n_idx] = true;
                            if n_val == MineOrCount::ZERO {
                                queue.push(n_idx);
                            }
                        }
                    }
                }
            }
        }

        // 2. Count each remaining non-mine, non-wall cell not adjacent to any zero-region.
        for idx in 0..area {
            if !visited[idx] {
                let cell = self.cells[idx];
                if !cell.is_mine() && !cell.is_wall() {
                    clicks += 1;
                }
            }
        }

        clicks
    }

    /// Returns the ground-truth [`crate::CellValue`] (`Mine`, `Wall`, or `Opened(0..=8)`) at
    /// `point`.
    ///
    /// # Panics
    ///
    /// Panics if `point` lies outside `width` × `height`.
    #[track_caller]
    pub fn cell_value(&self, point: Point) -> crate::CellValue {
        assert!(
            self.board_config.dimensions.contains(point),
            "point {} is out of bounds for {}",
            point,
            self.board_config.dimensions
        );
        self.cell_at(self.board_config.dimensions.cell_idx(point) as usize)
            .into()
    }

    /// Returns `true` if `point` contains a mine.
    ///
    /// # Panics
    ///
    /// Panics if `point` lies outside `width` × `height`.
    #[track_caller]
    #[inline]
    pub fn is_mine(&self, point: Point) -> bool {
        assert!(
            self.board_config.dimensions.contains(point),
            "point {} is out of bounds for {}",
            point,
            self.board_config.dimensions
        );
        self.cells[self.board_config.dimensions.cell_idx(point) as usize].is_mine()
    }

    /// Returns `true` if `point` is an interior wall cell.
    ///
    /// # Panics
    ///
    /// Panics if `point` lies outside `width` × `height`.
    #[track_caller]
    #[inline]
    pub fn is_wall(&self, point: Point) -> bool {
        assert!(
            self.board_config.dimensions.contains(point),
            "point {} is out of bounds for {}",
            point,
            self.board_config.dimensions
        );
        self.cells[self.board_config.dimensions.cell_idx(point) as usize].is_wall()
    }

    /// Iterates in row-major order over all mine [`Point`] coordinates on this board.
    pub fn mines(&self) -> impl Iterator<Item = Point> + '_ {
        let width = self.width();
        self.cells
            .iter()
            .enumerate()
            .filter(|&(_, m)| m.is_mine())
            .map(move |(idx, _)| coordinates(idx as u32, width))
    }

    /// Iterates in row-major order over all interior wall [`Point`] coordinates on this board.
    pub fn walls(&self) -> impl Iterator<Item = Point> + '_ {
        let width = self.width();
        self.cells
            .iter()
            .enumerate()
            .filter(|&(_, m)| m.is_wall())
            .map(move |(idx, _)| coordinates(idx as u32, width))
    }

    /// Creates a [`Game`] initialized with all playable cells hidden so `self` can be played
    /// against a fresh [`MineField`].
    pub fn to_game(&self) -> Game {
        Game::from_board(self.clone())
    }

    /// Converts `self` into a [`Game`] initialized with all playable cells hidden without cloning.
    pub fn into_game(self) -> Game {
        Game::from_board(self)
    }

    /// Returns the coordinates in `zero_cell`'s mine-free 3×3 neighborhood (up to 9 points) and
    /// the valid slice length.
    fn zero_region_points(dimensions: Dimensions, zero_cell: Point) -> ([Point; 9], usize) {
        let mut reserved = [zero_cell; 9];
        let mut len = 1;
        for dir in DirectionSet::all_neighbors(zero_cell, dimensions) {
            reserved[len] = zero_cell.neighbor(dir);
            len += 1;
        }
        (reserved, len)
    }

    pub(crate) fn validate_point_config(
        dimensions: Dimensions,
        mine_count: u32,
        pt: Point,
    ) -> Result<(), SolverError> {
        MineField::validate_config(dimensions, Some(mine_count))?;
        if !dimensions.contains(pt) {
            return Err(SolverError::CoordinatesOutOfBounds {
                point: pt,
                dimensions,
            });
        }
        Ok(())
    }

    pub(crate) fn validate_reserved_count(
        dimensions: Dimensions,
        mine_count: u32,
        reserved_len: usize,
    ) -> Result<(), SolverError> {
        let available = dimensions.area() - reserved_len as u32;
        if mine_count > available {
            return Err(SolverError::TooManyMinesForReservedRegion {
                available,
                mine_count,
                dimensions,
            });
        }
        Ok(())
    }

    pub(crate) fn swap_mine(&mut self, mine_pt: Point, safe_pt: Point) {
        let dims = self.dimensions();
        let mine_idx = dims.cell_idx(mine_pt) as usize;
        let safe_idx = dims.cell_idx(safe_pt) as usize;
        debug_assert!(self.cells[mine_idx].is_mine());
        debug_assert!(!self.cells[safe_idx].is_mine() && !self.cells[safe_idx].is_wall());

        self.cells[mine_idx] = MineOrCount::UNCOMPUTED_SAFE;
        self.cells[safe_idx] = MineOrCount::MINE;

        for pt in [mine_pt, safe_pt] {
            for dir in DirectionSet::all_neighbors(pt, dims) {
                let n_idx = dims.cell_idx(pt.neighbor(dir)) as usize;
                if !self.cells[n_idx].is_mine() && !self.cells[n_idx].is_wall() {
                    self.cells[n_idx] = MineOrCount::UNCOMPUTED_SAFE;
                }
            }
        }
    }

    pub(crate) fn validate_zero_region(
        dimensions: Dimensions,
        mine_count: u32,
        start: Point,
    ) -> Result<([Point; 9], usize), SolverError> {
        Self::validate_point_config(dimensions, mine_count, start)?;
        let (reserved, len) = Self::zero_region_points(dimensions, start);
        Self::validate_reserved_count(dimensions, mine_count, len)?;
        Ok((reserved, len))
    }

    fn random_with_reserved(
        board_config: BoardConfig,
        reserved_points: &[Point],
        next_u64: impl FnMut() -> u64,
    ) -> Self {
        let mut cells = vec![MineOrCount::UNCOMPUTED_SAFE; board_config.area() as usize];
        Self::populate_random_mines_rng(&mut cells, board_config, reserved_points, next_u64);
        Self {
            board_config,
            wall_count: 0,
            cells,
        }
    }

    fn reset_with_reserved(
        &mut self,
        mine_count: u32,
        reserved_points: &[Point],
        next_u64: impl FnMut() -> u64,
    ) {
        self.board_config.mine_count = mine_count;
        self.wall_count = 0;
        Self::populate_random_mines_rng(
            &mut self.cells,
            self.board_config,
            reserved_points,
            next_u64,
        );
    }

    /// Reinitializes `self` in place at its current dimensions with `mine_count` random mines drawn
    /// from `next_u64`, reusing the existing cell allocation.
    /// Reinitializes `self` in place at its current dimensions with `mine_count` random mines
    /// drawn from `entropy` and respecting `start`, reusing the existing cell allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `mine_count` or `start` are invalid for `self.width()` ×
    /// `self.height()`, leaving `self` unchanged.
    pub fn reset_random(
        &mut self,
        mine_count: u32,
        start: StartConstraint,
        mut entropy: impl EntropySource,
    ) -> Result<(), SolverError> {
        match start {
            StartConstraint::Unconstrained => {
                MineField::validate_config(self.board_config.dimensions, Some(mine_count))?;
                self.reset_with_reserved(mine_count, &[], || entropy.next_u64());
                Ok(())
            }
            StartConstraint::SafeCell(safe_cell) => {
                Self::validate_point_config(self.board_config.dimensions, mine_count, safe_cell)?;
                Self::validate_reserved_count(self.board_config.dimensions, mine_count, 1)?;
                self.reset_with_reserved(mine_count, &[safe_cell], || entropy.next_u64());
                Ok(())
            }
            StartConstraint::ZeroRegion(start_pt) => {
                let (reserved, len) =
                    Self::validate_zero_region(self.board_config.dimensions, mine_count, start_pt)?;
                self.reset_with_reserved(mine_count, &reserved[..len], || entropy.next_u64());
                Ok(())
            }
        }
    }

    fn from_vec(dimensions: Dimensions, mut cells: Vec<MineOrCount>) -> Self {
        assert_eq!(dimensions.area() as usize, cells.len());
        let mut mine_count = 0u32;
        let mut wall_count = 0u32;

        for (idx, pt) in dimensions.points().enumerate() {
            if cells[idx].is_mine() {
                mine_count += 1;
                for dir in DirectionSet::all_neighbors(pt, dimensions) {
                    let n_idx = dimensions.cell_idx(pt.neighbor(dir)) as usize;
                    if !cells[n_idx].is_mine() && !cells[n_idx].is_wall() {
                        cells[n_idx] = MineOrCount(cells[n_idx].count() + 1);
                    }
                }
            } else if cells[idx].is_wall() {
                wall_count += 1;
            }
        }

        Self {
            board_config: BoardConfig {
                dimensions,
                mine_count,
            },
            wall_count,
            cells,
        }
    }

    #[inline]
    pub(crate) fn cell_at_pt(&self, pt: Point, idx: usize) -> MineOrCount {
        let val = self.cells[idx];
        if val != MineOrCount::UNCOMPUTED_SAFE {
            return val;
        }
        let Dimensions { width, height } = self.board_config.dimensions;
        let x_lo = pt.x.saturating_sub(1) as usize;
        let x_hi = (pt.x + 1).min(width - 1) as usize;
        let y_lo = pt.y.saturating_sub(1);
        let y_hi = (pt.y + 1).min(height - 1);
        let width = width as usize;
        let mut count = 0i8;
        let mut row_off = y_lo as usize * width;
        for _ in y_lo..=y_hi {
            for &cell in &self.cells[row_off + x_lo..=row_off + x_hi] {
                count += cell.is_mine() as i8;
            }
            row_off += width;
        }
        MineOrCount(count)
    }

    #[inline]
    pub(crate) fn cell_at_pt_mut(&mut self, pt: Point, idx: usize) -> MineOrCount {
        let val = self.cells[idx];
        if val != MineOrCount::UNCOMPUTED_SAFE {
            return val;
        }
        let computed = self.cell_at_pt(pt, idx);
        self.cells[idx] = computed;
        computed
    }

    #[inline]
    pub(crate) fn cell_at(&self, idx: usize) -> MineOrCount {
        let val = self.cells[idx];
        if val != MineOrCount::UNCOMPUTED_SAFE {
            return val;
        }
        let pt = coordinates(idx as u32, self.width());
        self.cell_at_pt(pt, idx)
    }

    #[inline]
    pub(crate) fn cell_at_mut(&mut self, idx: usize) -> MineOrCount {
        let val = self.cells[idx];
        if val != MineOrCount::UNCOMPUTED_SAFE {
            return val;
        }
        let pt = coordinates(idx as u32, self.width());
        let computed = self.cell_at_pt(pt, idx);
        self.cells[idx] = computed;
        computed
    }

    /// Fast SWAR row-bitmask scan detecting local mine switcheroos that provably force a 50/50
    /// guess from any outside starting zero-region (even with global `mine_count` known):
    /// - 2×2 checkerboards (`* . / . *` or `. * / * .`) whose 4 outer corners are mines or
    ///   out-of-bounds.
    /// - 1×2 horizontal and 2×1 vertical `{*, .}` pairs whose 10 surrounding cells are all mines or
    ///   out-of-bounds.
    pub(crate) fn has_unavoidable_guess(&self) -> bool {
        let w = self.width() as usize;
        let h = self.height() as usize;
        if self.wall_count > 0 || w == 0 || w > 62 || h == 0 || h > 62 {
            return false;
        }

        let right_oob = !0u64 << (w + 1);
        let mut m = [u64::MAX; 64];
        for y in 0..h {
            let row = &self.cells[y * w..(y + 1) * w];
            let mut bits = 1u64 | right_oob;
            for (x, &cell) in row.iter().enumerate() {
                bits |= (cell.is_mine() as u64) << (x + 1);
            }
            m[y + 1] = bits;
        }

        let valid_pair_x = (1u64 << w) - 2;
        let valid_single_x = (1u64 << (w + 1)) - 2;

        if valid_pair_x != 0 {
            for r in 1..=h {
                let xor_h = m[r] ^ (m[r] >> 1);
                let adj = m[r - 1] & m[r + 1];
                let span4 = (adj << 1) & adj & (adj >> 1) & (adj >> 2);
                let ends = (m[r] << 1) & (m[r] >> 2);
                if (xor_h & span4 & ends & valid_pair_x) != 0 {
                    return true;
                }
            }
        }

        for r in 1..h {
            let xor_v = m[r] ^ m[r + 1];
            if valid_pair_x != 0 {
                let checker = (m[r] ^ (m[r] >> 1)) & (m[r + 1] ^ (m[r + 1] >> 1)) & xor_v;
                let corners = (m[r - 1] << 1) & (m[r - 1] >> 2) & (m[r + 2] << 1) & (m[r + 2] >> 2);
                if (checker & corners & valid_pair_x) != 0 {
                    return true;
                }
            }
            let ends_v = m[r - 1] & m[r + 2];
            let col4 = ends_v & m[r] & m[r + 1];
            let sides = (col4 << 1) & (col4 >> 1);
            if (xor_v & ends_v & sides & valid_single_x) != 0 {
                return true;
            }
        }

        false
    }

    /// Swaps any reserved coordinates inside `cells[..end_shuffle]` out into the trailing suffix
    /// `cells[end_shuffle..]` so reserved cells never end up containing mines after shuffling.
    ///
    /// Precondition: `end_shuffle == cells.len() - reserved_points.len()`.
    fn evacuate_reserved_points(
        cells: &mut [MineOrCount],
        dimensions: Dimensions,
        end_shuffle: usize,
        reserved_points: &[Point],
    ) {
        let mut slot = end_shuffle;
        for &reserve_pt in reserved_points {
            let idx = dimensions.cell_idx(reserve_pt) as usize;
            if idx < end_shuffle {
                while reserved_points
                    .iter()
                    .any(|&rp| dimensions.cell_idx(rp) as usize == slot)
                {
                    slot += 1;
                }
                cells.swap(slot, idx);
                slot += 1;
            }
        }
    }

    /// Uniformly samples an index in `0..bound` using Lemire's divisionless rejection method.
    #[inline]
    fn random_index(bound: usize, next_u64: &mut impl FnMut() -> u64) -> usize {
        let bound = bound as u64;
        let mut x = next_u64();
        let mut m = (x as u128) * (bound as u128);
        let mut l = m as u64;
        if l < bound {
            let t = bound.wrapping_neg() % bound;
            while l < t {
                x = next_u64();
                m = (x as u128) * (bound as u128);
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }

    /// Places `mine_count` mines uniformly across `cells` via partial Fisher-Yates (swapping
    /// `min(mine_count, available - mine_count)` elements), leaving `reserved_points` mine-free
    /// (`MineOrCount::UNCOMPUTED_SAFE`).
    fn populate_random_mines_rng(
        cells: &mut [MineOrCount],
        board_config: BoardConfig,
        reserved_points: &[Point],
        mut next_u64: impl FnMut() -> u64,
    ) {
        let len = cells.len();
        let end_shuffle = len - reserved_points.len();
        let m = board_config.mine_count as usize;
        assert!(m <= end_shuffle, "Too many mines for reserved region");
        cells[..m].fill(MineOrCount::MINE);
        cells[m..].fill(MineOrCount::UNCOMPUTED_SAFE);

        // Partial Fisher-Yates selects `min(m, end_shuffle - m)` elements uniformly without
        // shuffling the entire available region.
        if m <= end_shuffle / 2 {
            for i in 0..m {
                let j = i + Self::random_index(end_shuffle - i, &mut next_u64);
                cells.swap(i, j);
            }
        } else {
            for pos in (m..end_shuffle).rev() {
                let j = Self::random_index(pos + 1, &mut next_u64);
                cells.swap(pos, j);
            }
        }

        Self::evacuate_reserved_points(
            cells,
            board_config.dimensions,
            end_shuffle,
            reserved_points,
        );
    }
}

impl std::str::FromStr for Board {
    type Err = SolverError;

    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_from_spec(s)
    }
}

impl Display for Board {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for y in 0..self.height() {
            if y > 0 {
                writeln!(f)?;
            }
            let row_start = (y * self.width()) as usize;
            for &val in &self.cells[row_start..row_start + self.width() as usize] {
                if val.is_mine() {
                    write!(f, "*")?;
                } else if val.is_wall() {
                    write!(f, "@")?;
                } else {
                    write!(f, ".")?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_board_from_points_validation_and_accessors() {
        let board = Board::from_points(
            Dimensions::new(3, 2),
            [Point::new(0, 0), Point::new(2, 1), Point::new(0, 0)],
        );
        assert_eq!(board.width(), 3);
        assert_eq!(board.height(), 2);
        assert_eq!(board.mine_count(), 2);
        assert!(board.is_mine(Point::new(0, 0)));
        assert!(!board.is_mine(Point::new(1, 0)));
        assert_eq!(board.cell_value(Point::new(0, 0)), UserCellValue::Mine);
        assert_eq!(board.cell_value(Point::new(1, 0)), UserCellValue::Opened(2));
        assert_eq!(
            board.mines().collect::<Vec<_>>(),
            vec![Point::new(0, 0), Point::new(2, 1)]
        );

        assert_eq!(
            Board::try_from_points(Dimensions::new(0, 2), []),
            Err(SolverError::AreaTooSmall)
        );
        assert_eq!(
            Board::try_from_points(Dimensions::new(2, 2), [Point::new(2, 0)]),
            Err(SolverError::CoordinatesOutOfBounds {
                point: Point::new(2, 0),
                dimensions: Dimensions::new(2, 2),
            })
        );
        assert_eq!(
            Board::try_from_points(Dimensions::new(2, 2), [Point::new(0, 2)]),
            Err(SolverError::CoordinatesOutOfBounds {
                point: Point::new(0, 2),
                dimensions: Dimensions::new(2, 2),
            })
        );
    }

    #[test]
    fn test_board_walls_from_spec_and_points() {
        let board = Board::from_spec(
            "0@.
             0@*
             .1.",
        );
        assert_eq!(board.mine_count(), 1);
        assert_eq!(board.wall_count(), 2);
        assert!(board.is_wall(Point::new(1, 0)));
        assert!(board.is_wall(Point::new(1, 1)));
        assert!(!board.is_wall(Point::new(2, 1)));
        assert_eq!(board.cell_value(Point::new(1, 0)), UserCellValue::Wall);
        assert_eq!(board.cell_value(Point::new(0, 0)), UserCellValue::Opened(0));
        assert_eq!(board.cell_value(Point::new(0, 1)), UserCellValue::Opened(0));
        assert_eq!(board.cell_value(Point::new(2, 0)), UserCellValue::Opened(1));
        assert_eq!(
            board.walls().collect::<Vec<_>>(),
            vec![Point::new(1, 0), Point::new(1, 1)]
        );
        assert_eq!(board.to_string(), ".@.\n.@*\n...");
        assert_eq!(Board::from_spec(&board.to_string()), board);

        let by_points = Board::from_points_with_walls(
            Dimensions::new(3, 3),
            [Point::new(2, 1), Point::new(1, 0)],
            [Point::new(1, 0), Point::new(1, 1)],
        );
        assert_eq!(by_points, board);

        let no_walls = Board::from_points(Dimensions::new(3, 3), [Point::new(2, 1)]);
        assert_ne!(board, no_walls);
        assert_eq!(
            Board::try_from_points_with_walls(Dimensions::new(2, 2), [], [Point::new(2, 0)]),
            Err(SolverError::CoordinatesOutOfBounds {
                point: Point::new(2, 0),
                dimensions: Dimensions::new(2, 2),
            })
        );

        let with_header = Board::from_spec(
            "mines: 1
             0@.
             0@*
             .1.",
        );
        assert_eq!(with_header, board);
        assert!(std::panic::catch_unwind(|| Board::from_spec("mines: 2\n0@.\n0@*\n.1.")).is_err());
        assert!(std::panic::catch_unwind(|| Board::from_spec("+.")).is_err());
    }

    #[test]
    fn test_board_random_seeded_and_validation() {
        let b1 = Board::random(
            BoardConfig::new(6, 5, 10),
            StartConstraint::ZeroRegion(Point::new(2, 2)),
            99u64,
        );
        let b2 = Board::random(
            BoardConfig::new(6, 5, 10),
            StartConstraint::ZeroRegion(Point::new(2, 2)),
            99u64,
        );
        assert_eq!(b1, b2);
        assert_eq!(b1.cell_value(Point::new(2, 2)), UserCellValue::Opened(0));
        assert_eq!(b1.mines().count(), 10);

        let safe = Board::random(
            BoardConfig::new(4, 4, 15),
            StartConstraint::SafeCell(Point::new(0, 0)),
            7u64,
        );
        assert!(!safe.is_mine(Point::new(0, 0)));

        assert_eq!(
            Board::try_random(
                BoardConfig::new(4, 4, 8),
                StartConstraint::ZeroRegion(Point::new(1, 1)),
                1u64
            ),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 8,
                available: 7,
                dimensions: Dimensions::new(4, 4),
            })
        );
        assert_eq!(
            Board::try_random(
                BoardConfig::new(4, 4, 16),
                StartConstraint::SafeCell(Point::new(0, 0)),
                1u64
            ),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 16,
                available: 15,
                dimensions: Dimensions::new(4, 4),
            })
        );
        assert_eq!(
            Board::from_spec(&b1.to_string()),
            b1,
            "Display output should round-trip via Board::from_spec"
        );

        let empty_board = Board::empty(Dimensions::new(3, 2));
        assert_eq!(empty_board.width(), 3);
        assert_eq!(empty_board.height(), 2);
        assert_eq!(empty_board.mine_count(), 0);
        assert_eq!(empty_board.wall_count(), 0);
        assert_eq!(empty_board.mines().count(), 0);
        assert_eq!(
            empty_board.cell_value(Point::new(2, 1)),
            UserCellValue::Opened(0)
        );
        assert_eq!(
            Board::try_empty(Dimensions::new(0, 5)),
            Err(SolverError::AreaTooSmall)
        );

        let mut reusable = Board::empty(Dimensions::new(6, 5));
        reusable
            .reset_random(12, StartConstraint::Unconstrained, 42u64)
            .unwrap();
        assert_eq!(
            reusable,
            Board::random(
                BoardConfig::new(6, 5, 12),
                StartConstraint::Unconstrained,
                42u64
            )
        );
        reusable
            .reset_random(10, StartConstraint::ZeroRegion(Point::new(2, 2)), 99u64)
            .unwrap();
        assert_eq!(reusable, b1);

        let mut reusable_4x4 = Board::empty(Dimensions::new(4, 4));
        reusable_4x4
            .reset_random(15, StartConstraint::SafeCell(Point::new(0, 0)), 7u64)
            .unwrap();
        assert_eq!(reusable_4x4, safe);

        // Error paths on reset_random* leave the existing Board untouched.
        let before = reusable_4x4.clone();
        assert_eq!(
            reusable_4x4.reset_random(17, StartConstraint::Unconstrained, 1u64),
            Err(SolverError::MineCountTooLarge {
                board_config: BoardConfig {
                    mine_count: 17,
                    dimensions: Dimensions::new(4, 4)
                },
            })
        );
        assert_eq!(
            reusable_4x4.reset_random(8, StartConstraint::ZeroRegion(Point::new(1, 1)), 1u64),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 8,
                available: 7,
                dimensions: Dimensions::new(4, 4),
            })
        );
        assert_eq!(
            reusable_4x4.reset_random(1, StartConstraint::SafeCell(Point::new(4, 0)), 1u64),
            Err(SolverError::CoordinatesOutOfBounds {
                point: Point::new(4, 0),
                dimensions: Dimensions::new(4, 4),
            })
        );
        assert_eq!(reusable_4x4, before);
    }

    #[test]
    fn test_board_accessors_out_of_bounds_panic() {
        let board = Board::from_spec("*..\n...");
        assert!(std::panic::catch_unwind(|| board.cell_value(Point::new(3, 0))).is_err());
        assert!(std::panic::catch_unwind(|| board.cell_value(Point::new(0, 2))).is_err());
        assert!(std::panic::catch_unwind(|| board.is_mine(Point::new(3, 0))).is_err());
        assert!(std::panic::catch_unwind(|| board.is_wall(Point::new(0, 2))).is_err());
    }

    #[test]
    fn test_board_bbbv() {
        // 1 zero-region revealing all safe cells -> 3BV = 1
        let single_zero = Board::from_spec("*...\n....\n....");
        assert_eq!(single_zero.bbbv(), 1);

        // Zero mines on a connected board -> 3BV = 1
        let empty = Board::empty(Dimensions::new(4, 4));
        assert_eq!(empty.bbbv(), 1);

        // All mines -> 3BV = 0
        let all_mines = Board::from_spec("***\n***");
        assert_eq!(all_mines.bbbv(), 0);

        // No zeros anywhere: every safe cell requires its own click.
        // 3x3 with mine at center (1,1): 8 safe cells all Opened(1) -> 3BV = 8
        let no_zeros = Board::from_spec("...\n.*.\n...");
        assert_eq!(no_zeros.bbbv(), 8);

        // Two disconnected zero-regions separated by a line of mines, plus 1 isolated safe cell:
        // . . * . .   -> 0 2 * 1 0
        // . . * . .   -> 0 3 * 2 1
        // . . * . *   -> 0 2 * 2 *
        // Left zero-region covers cols 0..=1 (1 click).
        // Right zero-region at (4, 0) covers (3, 0), (3, 1), (4, 1) (1 click).
        // Isolated (3, 2) is not adjacent to any zero (1 click).
        // Total = 3.
        let two_regions = Board::from_spec("..*..\n..*..\n..*.*");
        assert_eq!(two_regions.bbbv(), 3);

        // Wall separating two zero-regions (walls are neither mines nor safe):
        // . @ .
        // . @ .
        let wall_split = Board::from_spec(".@.\n.@.");
        assert_eq!(wall_split.bbbv(), 2);
    }
}
