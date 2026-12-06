//! Ground-truth Minesweeper mine placements and adjacent mine count computation.

use std::fmt::{self, Display, Formatter};

use crate::solver::{
    CellValue, EntropySource, MineField, Point, SolverError, StartConstraint,
    cell::{UserCell, UserCellValue},
    cell_idx, coordinates,
    game::Game,
    grid::DirectionSet,
};

/// Internal per-cell ground-truth representation (`0..=8` computed adjacent mine counts,
/// `UNCOMPUTED_SAFE_VALUE` for lazy non-mine cells, `MINE_VALUE` for mines, or `WALL_VALUE` for
/// walls).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct MineOrCount(i8);

impl MineOrCount {
    pub(super) const MINE_VALUE: i8 = -1;
    pub(super) const UNCOMPUTED_SAFE_VALUE: i8 = 9;
    pub(super) const WALL_VALUE: i8 = 10;
    pub(super) const MINE: MineOrCount = MineOrCount(Self::MINE_VALUE);
    pub(super) const ZERO: MineOrCount = MineOrCount(0);
    pub(super) const UNCOMPUTED_SAFE: MineOrCount = MineOrCount(Self::UNCOMPUTED_SAFE_VALUE);
    pub(super) const WALL: MineOrCount = MineOrCount(Self::WALL_VALUE);

    #[inline]
    pub(super) fn is_mine(self) -> bool {
        self.0 < 0
    }

    #[inline]
    pub(super) fn is_wall(self) -> bool {
        self.0 == Self::WALL_VALUE
    }

    #[inline]
    pub(super) fn count(self) -> i8 {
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
/// use minesweeper_solver::{Board, CellValue, Point};
///
/// let board = Board::from_points(3, 2, [Point::new(1, 0)]).unwrap();
/// assert_eq!(board.mine_count(), 1);
/// assert_eq!(board.cell_value(Point::new(0, 0)), CellValue::Opened(1));
/// assert!(board.is_mine(Point::new(1, 0)));
/// ```
#[derive(Debug, Clone)]
pub struct Board {
    width: u32,
    height: u32,
    mine_count: u32,
    wall_count: u32,
    cells: Vec<MineOrCount>,
}

impl PartialEq for Board {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.mine_count == other.mine_count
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
    pub fn empty(width: u32, height: u32) -> Result<Self, SolverError> {
        MineField::validate_config(width, height, None)?;
        Ok(Self {
            width,
            height,
            mine_count: 0,
            wall_count: 0,
            cells: vec![MineOrCount::ZERO; width as usize * height as usize],
        })
    }

    /// Creates a [`Board`] of dimensions `width` × `height` with mines placed at `mines`
    /// (duplicates are counted once).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the dimensions are invalid or any point lies out of bounds.
    pub fn from_points(
        width: u32,
        height: u32,
        mines: impl IntoIterator<Item = Point>,
    ) -> Result<Self, SolverError> {
        Self::from_points_with_walls(width, height, mines, [])
    }

    /// Creates a [`Board`] of dimensions `width` × `height` with mines placed at `mines` and
    /// interior walls placed at `walls`. If a coordinate appears in both iterators, `walls` takes
    /// precedence.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the dimensions are invalid or any point lies out of bounds.
    pub fn from_points_with_walls(
        width: u32,
        height: u32,
        mines: impl IntoIterator<Item = Point>,
        walls: impl IntoIterator<Item = Point>,
    ) -> Result<Self, SolverError> {
        MineField::validate_config(width, height, None)?;
        let mut cells = vec![MineOrCount::ZERO; width as usize * height as usize];
        for p in mines {
            if p.x >= width || p.y >= height {
                return Err(SolverError::CoordinatesOutOfBounds {
                    point: p,
                    width,
                    height,
                });
            }
            cells[cell_idx(p, width) as usize] = MineOrCount::MINE;
        }
        for p in walls {
            if p.x >= width || p.y >= height {
                return Err(SolverError::CoordinatesOutOfBounds {
                    point: p,
                    width,
                    height,
                });
            }
            cells[cell_idx(p, width) as usize] = MineOrCount::WALL;
        }
        Ok(Self::from_vec(width, height, cells))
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
    pub fn try_from_spec(spec: &str) -> Result<Self, SolverError> {
        let (header_mines, grid_spec) = MineField::try_split_spec_mine_count(spec)?;
        let (width, height, cell_iter) = MineField::try_cells_and_size_from_spec(grid_spec)?;
        MineField::validate_config(width, height, None)?;

        let mut cells = vec![MineOrCount::ZERO; width as usize * height as usize];
        let mut user_checks = Vec::new();
        for UserCell { point, value } in cell_iter {
            match value {
                UserCellValue::Mine => {
                    cells[cell_idx(point, width) as usize] = MineOrCount::MINE;
                }
                UserCellValue::Wall => {
                    cells[cell_idx(point, width) as usize] = MineOrCount::WALL;
                }
                UserCellValue::Opened(expected) => user_checks.push((point, expected)),
                UserCellValue::Unknown => {}
            }
        }

        let board = Self::from_vec(width, height, cells);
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
            let actual = board.cells[cell_idx(pt, width) as usize];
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
    pub fn random(
        width: u32,
        height: u32,
        mine_count: u32,
        start: StartConstraint,
        mut entropy: impl EntropySource,
    ) -> Result<Self, SolverError> {
        match start {
            StartConstraint::Unconstrained => {
                MineField::validate_config(width, height, Some(mine_count))?;
                Ok(Self::random_with_reserved(
                    width,
                    height,
                    mine_count,
                    &[],
                    || entropy.next_u64(),
                ))
            }
            StartConstraint::SafeCell(safe_cell) => {
                Self::validate_point_config(width, height, mine_count, safe_cell)?;
                Self::validate_reserved_count(width, height, mine_count, 1)?;
                Ok(Self::random_with_reserved(
                    width,
                    height,
                    mine_count,
                    &[safe_cell],
                    || entropy.next_u64(),
                ))
            }
            StartConstraint::ZeroRegion(start_pt) => {
                let (reserved, len) =
                    Self::validate_zero_region(width, height, mine_count, start_pt)?;
                Ok(Self::random_with_reserved(
                    width,
                    height,
                    mine_count,
                    &reserved[..len],
                    || entropy.next_u64(),
                ))
            }
        }
    }

    /// Width of the board in cells.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Height of the board in cells.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Total number of mines placed on this board.
    #[inline]
    pub const fn mine_count(&self) -> u32 {
        self.mine_count
    }

    /// Total number of interior wall cells on this board.
    #[inline]
    pub const fn wall_count(&self) -> u32 {
        self.wall_count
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
            point.x < self.width && point.y < self.height,
            "point ({}, {}) is out of bounds for {}x{}",
            point.x,
            point.y,
            self.width,
            self.height
        );
        self.cell_at(cell_idx(point, self.width) as usize).into()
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
            point.x < self.width && point.y < self.height,
            "point ({}, {}) is out of bounds for {}x{}",
            point.x,
            point.y,
            self.width,
            self.height
        );
        self.cells[cell_idx(point, self.width) as usize].is_mine()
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
            point.x < self.width && point.y < self.height,
            "point ({}, {}) is out of bounds for {}x{}",
            point.x,
            point.y,
            self.width,
            self.height
        );
        self.cells[cell_idx(point, self.width) as usize].is_wall()
    }

    /// Iterates in row-major order over all mine [`Point`] coordinates on this board.
    pub fn mines(&self) -> impl Iterator<Item = Point> + '_ {
        let width = self.width;
        self.cells
            .iter()
            .enumerate()
            .filter(|&(_, m)| m.is_mine())
            .map(move |(idx, _)| coordinates(idx as u32, width))
    }

    /// Iterates in row-major order over all interior wall [`Point`] coordinates on this board.
    pub fn walls(&self) -> impl Iterator<Item = Point> + '_ {
        let width = self.width;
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
    fn zero_region_points(width: u32, height: u32, zero_cell: Point) -> ([Point; 9], usize) {
        let mut reserved = [zero_cell; 9];
        let mut len = 1;
        for dir in DirectionSet::all_neighbors(zero_cell, width, height) {
            reserved[len] = zero_cell.neighbor(dir);
            len += 1;
        }
        (reserved, len)
    }

    fn validate_point_config(
        width: u32,
        height: u32,
        mine_count: u32,
        pt: Point,
    ) -> Result<(), SolverError> {
        MineField::validate_config(width, height, Some(mine_count))?;
        if pt.x >= width || pt.y >= height {
            return Err(SolverError::CoordinatesOutOfBounds {
                point: pt,
                width,
                height,
            });
        }
        Ok(())
    }

    fn validate_reserved_count(
        width: u32,
        height: u32,
        mine_count: u32,
        reserved_len: usize,
    ) -> Result<(), SolverError> {
        let available = width * height - reserved_len as u32;
        if mine_count > available {
            return Err(SolverError::TooManyMinesForReservedRegion {
                mine_count,
                available,
                width,
                height,
            });
        }
        Ok(())
    }

    pub(super) fn validate_zero_region(
        width: u32,
        height: u32,
        mine_count: u32,
        start: Point,
    ) -> Result<([Point; 9], usize), SolverError> {
        Self::validate_point_config(width, height, mine_count, start)?;
        let (reserved, len) = Self::zero_region_points(width, height, start);
        Self::validate_reserved_count(width, height, mine_count, len)?;
        Ok((reserved, len))
    }

    fn random_with_reserved(
        width: u32,
        height: u32,
        mine_count: u32,
        reserved_points: &[Point],
        next_u64: impl FnMut() -> u64,
    ) -> Self {
        let len = width as usize * height as usize;
        let mut cells = vec![MineOrCount::UNCOMPUTED_SAFE; len];
        Self::populate_random_mines_rng(&mut cells, width, mine_count, reserved_points, next_u64);
        Self {
            width,
            height,
            mine_count,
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
        Self::populate_random_mines_rng(
            &mut self.cells,
            self.width,
            mine_count,
            reserved_points,
            next_u64,
        );
        self.mine_count = mine_count;
        self.wall_count = 0;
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
                MineField::validate_config(self.width, self.height, Some(mine_count))?;
                self.reset_with_reserved(mine_count, &[], || entropy.next_u64());
                Ok(())
            }
            StartConstraint::SafeCell(safe_cell) => {
                Self::validate_point_config(self.width, self.height, mine_count, safe_cell)?;
                Self::validate_reserved_count(self.width, self.height, mine_count, 1)?;
                self.reset_with_reserved(mine_count, &[safe_cell], || entropy.next_u64());
                Ok(())
            }
            StartConstraint::ZeroRegion(start_pt) => {
                let (reserved, len) =
                    Self::validate_zero_region(self.width, self.height, mine_count, start_pt)?;
                self.reset_with_reserved(mine_count, &reserved[..len], || entropy.next_u64());
                Ok(())
            }
        }
    }

    fn from_vec(width: u32, height: u32, mut cells: Vec<MineOrCount>) -> Self {
        assert_eq!(width as usize * height as usize, cells.len());
        let mut mine_count = 0u32;
        let mut wall_count = 0u32;

        for idx in 0..cells.len() {
            if cells[idx].is_mine() {
                mine_count += 1;
                let pt = coordinates(idx as u32, width);
                for dir in DirectionSet::all_neighbors(pt, width, height) {
                    let n_idx = cell_idx(pt.neighbor(dir), width) as usize;
                    if !cells[n_idx].is_mine() && !cells[n_idx].is_wall() {
                        cells[n_idx] = MineOrCount(cells[n_idx].count() + 1);
                    }
                }
            } else if cells[idx].is_wall() {
                wall_count += 1;
            }
        }

        Self {
            width,
            height,
            mine_count,
            wall_count,
            cells,
        }
    }

    #[inline]
    pub(super) fn cell_at_pt(&self, pt: Point, idx: usize) -> MineOrCount {
        let val = self.cells[idx];
        if val != MineOrCount::UNCOMPUTED_SAFE {
            return val;
        }
        let x_lo = pt.x.saturating_sub(1) as usize;
        let x_hi = (pt.x + 1).min(self.width - 1) as usize;
        let y_lo = pt.y.saturating_sub(1);
        let y_hi = (pt.y + 1).min(self.height - 1);
        let width = self.width as usize;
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
    pub(super) fn cell_at_pt_mut(&mut self, pt: Point, idx: usize) -> MineOrCount {
        let val = self.cells[idx];
        if val != MineOrCount::UNCOMPUTED_SAFE {
            return val;
        }
        let computed = self.cell_at_pt(pt, idx);
        self.cells[idx] = computed;
        computed
    }

    #[inline]
    pub(super) fn cell_at(&self, idx: usize) -> MineOrCount {
        let val = self.cells[idx];
        if val != MineOrCount::UNCOMPUTED_SAFE {
            return val;
        }
        let pt = coordinates(idx as u32, self.width);
        self.cell_at_pt(pt, idx)
    }

    #[inline]
    pub(super) fn cell_at_mut(&mut self, idx: usize) -> MineOrCount {
        let val = self.cells[idx];
        if val != MineOrCount::UNCOMPUTED_SAFE {
            return val;
        }
        let pt = coordinates(idx as u32, self.width);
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
    pub(super) fn has_unavoidable_guess(&self) -> bool {
        let w = self.width as usize;
        let h = self.height as usize;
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
        width: u32,
        end_shuffle: usize,
        reserved_points: &[Point],
    ) {
        let mut slot = end_shuffle;
        for &reserve_pt in reserved_points {
            let idx = cell_idx(reserve_pt, width) as usize;
            if idx < end_shuffle {
                while reserved_points
                    .iter()
                    .any(|&rp| cell_idx(rp, width) as usize == slot)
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
        width: u32,
        mine_count: u32,
        reserved_points: &[Point],
        mut next_u64: impl FnMut() -> u64,
    ) {
        let len = cells.len();
        let end_shuffle = len - reserved_points.len();
        let m = mine_count as usize;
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

        Self::evacuate_reserved_points(cells, width, end_shuffle, reserved_points);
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
        for y in 0..self.height {
            if y > 0 {
                writeln!(f)?;
            }
            let row_start = (y * self.width) as usize;
            for &val in &self.cells[row_start..row_start + self.width as usize] {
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
        let board =
            Board::from_points(3, 2, [Point::new(0, 0), Point::new(2, 1), Point::new(0, 0)])
                .unwrap();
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

        assert_eq!(Board::from_points(0, 2, []), Err(SolverError::AreaTooSmall));
        assert_eq!(
            Board::from_points(2, 2, [Point::new(2, 0)]),
            Err(SolverError::CoordinatesOutOfBounds {
                point: Point::new(2, 0),
                width: 2,
                height: 2,
            })
        );
        assert_eq!(
            Board::from_points(2, 2, [Point::new(0, 2)]),
            Err(SolverError::CoordinatesOutOfBounds {
                point: Point::new(0, 2),
                width: 2,
                height: 2,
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
            3,
            3,
            [Point::new(2, 1), Point::new(1, 0)],
            [Point::new(1, 0), Point::new(1, 1)],
        )
        .unwrap();
        assert_eq!(by_points, board);

        let no_walls = Board::from_points(3, 3, [Point::new(2, 1)]).unwrap();
        assert_ne!(board, no_walls);
        assert_eq!(
            Board::from_points_with_walls(2, 2, [], [Point::new(2, 0)]),
            Err(SolverError::CoordinatesOutOfBounds {
                point: Point::new(2, 0),
                width: 2,
                height: 2,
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
            6,
            5,
            10,
            StartConstraint::ZeroRegion(Point::new(2, 2)),
            99u64,
        )
        .unwrap();
        let b2 = Board::random(
            6,
            5,
            10,
            StartConstraint::ZeroRegion(Point::new(2, 2)),
            99u64,
        )
        .unwrap();
        assert_eq!(b1, b2);
        assert_eq!(b1.cell_value(Point::new(2, 2)), UserCellValue::Opened(0));
        assert_eq!(b1.mines().count(), 10);

        let safe =
            Board::random(4, 4, 15, StartConstraint::SafeCell(Point::new(0, 0)), 7u64).unwrap();
        assert!(!safe.is_mine(Point::new(0, 0)));

        assert_eq!(
            Board::random(4, 4, 8, StartConstraint::ZeroRegion(Point::new(1, 1)), 1u64),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 8,
                available: 7,
                width: 4,
                height: 4,
            })
        );
        assert_eq!(
            Board::random(4, 4, 16, StartConstraint::SafeCell(Point::new(0, 0)), 1u64),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 16,
                available: 15,
                width: 4,
                height: 4,
            })
        );
        assert_eq!(
            Board::from_spec(&b1.to_string()),
            b1,
            "Display output should round-trip via Board::from_spec"
        );

        let empty_board = Board::empty(3, 2).unwrap();
        assert_eq!(empty_board.width(), 3);
        assert_eq!(empty_board.height(), 2);
        assert_eq!(empty_board.mine_count(), 0);
        assert_eq!(empty_board.wall_count(), 0);
        assert_eq!(empty_board.mines().count(), 0);
        assert_eq!(
            empty_board.cell_value(Point::new(2, 1)),
            UserCellValue::Opened(0)
        );
        assert_eq!(Board::empty(0, 5), Err(SolverError::AreaTooSmall));

        let mut reusable = Board::empty(6, 5).unwrap();
        reusable
            .reset_random(12, StartConstraint::Unconstrained, 42u64)
            .unwrap();
        assert_eq!(
            reusable,
            Board::random(6, 5, 12, StartConstraint::Unconstrained, 42u64).unwrap()
        );
        reusable
            .reset_random(10, StartConstraint::ZeroRegion(Point::new(2, 2)), 99u64)
            .unwrap();
        assert_eq!(reusable, b1);

        let mut reusable_4x4 = Board::empty(4, 4).unwrap();
        reusable_4x4
            .reset_random(15, StartConstraint::SafeCell(Point::new(0, 0)), 7u64)
            .unwrap();
        assert_eq!(reusable_4x4, safe);

        // Error paths on reset_random* leave the existing Board untouched.
        let before = reusable_4x4.clone();
        assert_eq!(
            reusable_4x4.reset_random(17, StartConstraint::Unconstrained, 1u64),
            Err(SolverError::MineCountTooLarge {
                mine_count: 17,
                width: 4,
                height: 4,
            })
        );
        assert_eq!(
            reusable_4x4.reset_random(8, StartConstraint::ZeroRegion(Point::new(1, 1)), 1u64),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 8,
                available: 7,
                width: 4,
                height: 4,
            })
        );
        assert_eq!(
            reusable_4x4.reset_random(1, StartConstraint::SafeCell(Point::new(4, 0)), 1u64),
            Err(SolverError::CoordinatesOutOfBounds {
                point: Point::new(4, 0),
                width: 4,
                height: 4,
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
}
