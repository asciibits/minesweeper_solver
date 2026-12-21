#![allow(clippy::unusual_byte_groupings)]

//! 2D grid coordinates, compass directions, and bitset-backed neighbor iteration.

use std::{
    fmt::{self, Display, Formatter},
    ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Sub, SubAssign},
};

use crate::bitset::BitSetIterator;

/// Width and height of a Minesweeper grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dimensions {
    /// Grid width in cells.
    pub width: u32,
    /// Grid height in cells.
    pub height: u32,
}

impl Dimensions {
    /// Standard Beginner grid dimensions (`9×9`).
    pub const BEGINNER: Self = Self::new(9, 9);
    /// Standard Intermediate grid dimensions (`16×16`).
    pub const INTERMEDIATE: Self = Self::new(16, 16);
    /// Standard Expert grid dimensions (`30×16`).
    pub const EXPERT: Self = Self::new(30, 16);
    /// A generic "Large" board (`100x100`).
    pub const LARGE: Self = Self::new(100, 100);

    /// Creates a new [`Dimensions`] with the given `width` and `height`.
    #[inline]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Returns the grid width in cells.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns the grid height in cells.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns the total number of cells (`width * height`).
    #[inline]
    pub const fn area(&self) -> u32 {
        self.width * self.height
    }

    /// Returns the grid perimeter (`(width + height) * 2`).
    #[inline]
    pub const fn perimeter(&self) -> u32 {
        (self.width + self.height) * 2
    }

    /// Returns true if the point is within the bounds of this Dimensions instance.
    #[inline]
    pub const fn contains(&self, point: Point) -> bool {
        point.x < self.width && point.y < self.height
    }

    /// Returns the row-major cell index of `point` within these dimensions.
    #[inline]
    pub const fn cell_idx(&self, point: Point) -> u32 {
        point.to_index(self.width)
    }

    #[inline]
    /// Returns an iterator over all [`Point`] coordinates in row-major order.
    pub fn points(&self) -> impl ExactSizeIterator<Item = Point> + use<> {
        if self.width == 0 {
            DimensionPointIter::default()
        } else {
            DimensionPointIter {
                x: 0,
                y: 0,
                width_less_1: self.width - 1,
                height: self.height,
            }
        }
    }
}

impl Display for Dimensions {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{} x {}", self.width, self.height)
    }
}

#[derive(Debug, Default, Copy, Clone)]
struct DimensionPointIter {
    x: u32,
    y: u32,
    width_less_1: u32,
    height: u32,
}

impl Iterator for DimensionPointIter {
    type Item = Point;
    fn next(&mut self) -> Option<Self::Item> {
        if self.y >= self.height {
            return None;
        }
        let pt = Point::new(self.x, self.y);
        if self.x == self.width_less_1 {
            self.x = 0;
            self.y += 1;
        } else {
            self.x += 1;
        }
        Some(pt)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = ((self.height - self.y) * (self.width_less_1 + 1) - self.x) as usize;
        (len, Some(len))
    }
}

impl ExactSizeIterator for DimensionPointIter {}

/// Grid dimensions and total mine count for a Minesweeper board.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoardConfig {
    /// Grid dimensions.
    pub dimensions: Dimensions,
    /// Total number of mines on the board.
    pub mine_count: u32,
}

impl BoardConfig {
    /// Standard Beginner board (`9×9`, `10` mines).
    pub const BEGINNER: Self = Self::new(9, 9, 10);
    /// Standard Intermediate board (`16×16`, `40` mines).
    pub const INTERMEDIATE: Self = Self::new(16, 16, 40);
    /// Standard Expert board (`30×16`, `99` mines).
    pub const EXPERT: Self = Self::new(30, 16, 99);
    /// A generic "Large" board (`100×100`, `1700` mines) - the `1700` mines were chosen to give
    /// the `100×100` board a roughly 50% win rate when the safest cell is always chosen.
    pub const LARGE: Self = Self::new(100, 100, 1700);

    /// Creates a new [`BoardConfig`] from `width`, `height`, and `mine_count`.
    #[inline]
    pub const fn new(width: u32, height: u32, mine_count: u32) -> Self {
        Self {
            dimensions: Dimensions::new(width, height),
            mine_count,
        }
    }

    /// Creates a new [`BoardConfig`] from [`Dimensions`] and `mine_count`.
    #[inline]
    pub const fn from_dimensions(dimensions: Dimensions, mine_count: u32) -> Self {
        Self {
            dimensions,
            mine_count,
        }
    }

    /// Returns the grid dimensions.
    #[inline]
    pub const fn dimensions(self) -> Dimensions {
        self.dimensions
    }

    /// Returns the grid width in cells.
    #[inline]
    pub const fn width(self) -> u32 {
        self.dimensions.width
    }

    /// Returns the grid height in cells.
    #[inline]
    pub const fn height(self) -> u32 {
        self.dimensions.height
    }

    /// Returns the grid area.
    #[inline]
    pub const fn area(self) -> u32 {
        self.dimensions.area()
    }

    /// Returns the total number of mines.
    #[inline]
    pub const fn mine_count(self) -> u32 {
        self.mine_count
    }
}

impl Display for BoardConfig {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.dimensions, self.mine_count)
    }
}

/// A 2D coordinate (`x`, `y`) on the Minesweeper grid, with `(0, 0)` at the top-left corner.
#[derive(Debug, Clone, Copy, Default, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub struct Point {
    /// Zero-based column index from the left edge.
    pub x: u32,
    /// Zero-based row index from the top edge.
    pub y: u32,
}

impl Point {
    /// Creates a new [`Point`] with the given `x` (column) and `y` (row) coordinates.
    #[inline]
    pub const fn new(x: u32, y: u32) -> Point {
        Point { x, y }
    }

    /// Provide the `(x, y)` coordinates of the cell at `idx` in a grid of width `width`.
    /// This is the inverse of [`Point::to_index`].
    pub(crate) const fn from_index(idx: u32, width: u32) -> Point {
        let y = idx / width;
        let x = idx - y * width;
        Point { x, y }
    }

    /// Return the row-major cell index of `self` in a grid of width `width`.
    /// This is the inverse of [`Point::from_index`].
    #[inline]
    pub(crate) const fn to_index(self, width: u32) -> u32 {
        self.x + self.y * width
    }

    /// Returns the adjacent [`Point`] in direction `d`.
    ///
    /// Callers must ensure `self` does not lie on an edge where stepping in `d` would
    /// underflow `u32` (for north/west edges) or exceed grid bounds.
    #[inline]
    pub(crate) const fn neighbor(self, d: Direction) -> Point {
        let Point { x, y } = self;
        match d.index() {
            0 => Point { x: x - 1, y: y - 1 },
            1 => Point { x, y: y - 1 },
            2 => Point { x: x + 1, y: y - 1 },
            3 => Point { x: x - 1, y },
            4 => Point { x: x + 1, y },
            5 => Point { x: x - 1, y: y + 1 },
            6 => Point { x, y: y + 1 },
            7 => Point { x: x + 1, y: y + 1 },
            _ => unreachable!(),
        }
    }
}

impl Display for Point {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.x, self.y)
    }
}

impl From<(u32, u32)> for Point {
    fn from((x, y): (u32, u32)) -> Self {
        Point { x, y }
    }
}

impl From<Point> for (u32, u32) {
    fn from(Point { x, y }: Point) -> Self {
        (x, y)
    }
}

/// Human-readable compass abbreviations ordered by bit position (`0..8`).
const DIRECTION_NAMES: [&str; 8] = ["NW", "N", "NE", "W", "E", "SW", "S", "SE"];

/// All 8 compass directions ordered by bitmask position (`NW`, `N`, `NE`, `W`, `E`, `SW`, `S`,
/// `SE`).
///
/// Opposite directions lie at symmetric bit positions (`7 - dir_idx`), allowing O(1)
/// direction inversion when updating or aligning neighbor masks.
pub(crate) const ALL_DIRECTIONS: [Direction; 8] = [
    // NW
    Direction(0b000_00_001),
    // N
    Direction(0b000_00_010),
    // NE
    Direction(0b000_00_100),
    // W
    Direction(0b000_01_000),
    // E
    Direction(0b000_10_000),
    // SW
    Direction(0b001_00_000),
    // S
    Direction(0b010_00_000),
    // SE
    Direction(0b100_00_000),
];

/// North-West (`dx = -1, dy = -1`).
pub(crate) const NW: Direction = ALL_DIRECTIONS[0];
/// North (`dx = 0, dy = -1`).
pub(crate) const N: Direction = ALL_DIRECTIONS[1];
/// North-East (`dx = 1, dy = -1`).
pub(crate) const NE: Direction = ALL_DIRECTIONS[2];
/// West (`dx = -1, dy = 0`).
pub(crate) const W: Direction = ALL_DIRECTIONS[3];
/// East (`dx = 1, dy = 0`).
pub(crate) const E: Direction = ALL_DIRECTIONS[4];
/// South-West (`dx = -1, dy = 1`).
pub(crate) const SW: Direction = ALL_DIRECTIONS[5];
/// South (`dx = 0, dy = 1`).
pub(crate) const S: Direction = ALL_DIRECTIONS[6];
/// South-East (`dx = 1, dy = 1`).
pub(crate) const SE: Direction = ALL_DIRECTIONS[7];

/// A compact 8-bit set of [`Direction`]s representing a subset of a cell's 8 neighbors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct DirectionSet(u8);

impl DirectionSet {
    pub const EMPTY: DirectionSet = DirectionSet(0);
    pub const ALL: DirectionSet = DirectionSet(0xff);

    /// DirectionSet representing all Northern directions (`NW`, `N`, `NE`).
    pub const N_DIRECTIONS: DirectionSet = DirectionSet(NW.0 | N.0 | NE.0);
    /// DirectionSet representing all Southern directions (`SW`, `S`, `SE`).
    pub const S_DIRECTIONS: DirectionSet = DirectionSet(SW.0 | S.0 | SE.0);
    /// DirectionSet representing all Western directions (`NW`, `W`, `SW`).
    pub const W_DIRECTIONS: DirectionSet = DirectionSet(NW.0 | W.0 | SW.0);
    /// DirectionSet representing all Eastern directions (`NE`, `E`, `SE`).
    pub const E_DIRECTIONS: DirectionSet = DirectionSet(NE.0 | E.0 | SE.0);

    /// Creates an empty [`DirectionSet`].
    pub fn new() -> DirectionSet {
        DirectionSet(0)
    }

    pub const fn from_mask(mask: u8) -> DirectionSet {
        DirectionSet(mask)
    }

    /// Given a point in a fixed size field, return the set of neighbors, taking
    /// edges into consideration.
    pub fn all_neighbors(p: Point, dimensions: Dimensions) -> DirectionSet {
        let mut neighbors = Self::EMPTY;
        if p.x == 0 {
            neighbors |= Self::W_DIRECTIONS;
        }
        if p.x >= dimensions.width - 1 {
            neighbors |= Self::E_DIRECTIONS;
        }
        if p.y == 0 {
            neighbors |= Self::N_DIRECTIONS;
        }
        if p.y >= dimensions.height - 1 {
            neighbors |= Self::S_DIRECTIONS;
        }
        !neighbors
    }

    /// Returns the number of directions currently in the set (`0..=8`).
    #[inline]
    pub fn len(&self) -> u8 {
        self.0.count_ones() as u8
    }

    /// Returns the raw 8-bit bitmask of directions currently in the set.
    #[inline]
    pub fn mask(&self) -> u8 {
        self.0
    }

    /// Returns `true` if the set contains no directions.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0 == 0
    }

    /// A location in a grid with a DirectionSet "points" at 0 to 8 neighbors. That set of
    /// neighbors can sometimes also be captured by a different location, using a different
    /// DirectionSet.
    ///
    /// For example, a point at (1,0) with a DirectionSet SW|S|SE refers to the cells with
    /// coordinates [(0,1), (1,1), (2,1)].
    ///
    /// Those are the same coordinates pointed to by a point at (1,2) whose DirectionSet uses
    /// NW|N|NE.
    ///
    /// This function yields a transformation that when applied to a point, points to the same set
    /// of neighbors, but possibly from a different location. The first two values of the return
    /// type are the dx and dy values to apply to the initial starting point. The third value is
    /// the new DirectionSet to use from that location.
    ///
    /// For all point/DirectionSet pairs that point to the same set of cells, this function will
    /// return a transformation that, once applied, makes all such pairs the same.
    ///
    /// In short, this provides a way to compare two distinct point/DirectionSet pairs to see if
    /// they point at the same set of neighbors.
    pub fn normalize_in_grid(&self) -> (i8, i8, DirectionSet) {
        static NORMALIZE_TABLE: [(u8, DirectionSet); 256] = const {
            let mut table = [(0u8, DirectionSet::EMPTY); 256];
            // initialize 0 (i.e. DirectionSet::EMPTY) to have offsets 2x2, yielding a dx/dy of 0/0
            table[0] = (2u8 << 4 | 2u8, DirectionSet::EMPTY);

            let mut i = 1u32;
            'outer: while i <= u8::MAX as u32 {
                // put the direction set into a 6x5 grid at position (2,2)
                let cells = (i & 0b111) << 14
                    | (i & 0b1_000) << 17
                    | (i & 0b10_000) << 18
                    | (i & 0b111_00_000) << 21;
                let mut dy = 0u8;
                while dy <= 2 {
                    let mut dx = 0u8;
                    while dx <= 3 {
                        // create a 3x3 mask (with a hole) in a 6x5 grid, shifted into position
                        let mask = 0b111000101000111 << (dx + dy * 6);
                        if mask & cells == cells {
                            // new mask works
                            let shift = (dx << 4) | dy;
                            let cells = cells >> (dx + dy * 6);

                            let shifted_neighbors = cells & 0b111
                                | (cells & 0b1_000000) >> 3
                                | (cells & 0b100_000000) >> 4
                                | (cells & 0b111_000000_000000) >> 7;

                            table[i as usize] =
                                (shift, DirectionSet::from_mask(shifted_neighbors as u8));
                            i += 1;
                            continue 'outer;
                        }
                        dx += 1;
                    }

                    dy += 1;
                }
                unreachable!();
            }

            table
        };
        let (delta, new_neighbors) = NORMALIZE_TABLE[self.0 as usize];
        let dx = (delta >> 4) as i8 - 2;
        let dy = (delta & 0xf) as i8 - 2;

        (dx, dy, new_neighbors)
    }

    /// Returns an iterator over all [`Direction`]s in `self`.
    pub fn iter(&self) -> DirectionSetIterator {
        DirectionSetIterator(BitSetIterator(self.0))
    }
}

impl Not for DirectionSet {
    type Output = DirectionSet;

    fn not(self) -> Self::Output {
        DirectionSet(!self.0)
    }
}

impl BitOr for DirectionSet {
    type Output = DirectionSet;

    fn bitor(self, rhs: DirectionSet) -> Self::Output {
        DirectionSet(self.0 | rhs.0)
    }
}

impl BitOr<Direction> for DirectionSet {
    type Output = DirectionSet;

    fn bitor(self, rhs: Direction) -> Self::Output {
        DirectionSet(self.0 | rhs.0)
    }
}

impl BitOrAssign for DirectionSet {
    fn bitor_assign(&mut self, rhs: DirectionSet) {
        self.0 |= rhs.0;
    }
}

impl BitOrAssign<Direction> for DirectionSet {
    fn bitor_assign(&mut self, rhs: Direction) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for DirectionSet {
    type Output = DirectionSet;

    fn bitand(self, rhs: DirectionSet) -> Self::Output {
        DirectionSet(self.0 & rhs.0)
    }
}

impl BitAnd<Direction> for DirectionSet {
    type Output = DirectionSet;

    fn bitand(self, rhs: Direction) -> Self::Output {
        DirectionSet(self.0 & rhs.0)
    }
}

impl BitAndAssign for DirectionSet {
    fn bitand_assign(&mut self, rhs: DirectionSet) {
        self.0 &= rhs.0;
    }
}

impl BitAndAssign<Direction> for DirectionSet {
    fn bitand_assign(&mut self, rhs: Direction) {
        self.0 &= rhs.0;
    }
}

impl BitXor for DirectionSet {
    type Output = DirectionSet;

    fn bitxor(self, rhs: DirectionSet) -> Self::Output {
        DirectionSet(self.0 ^ rhs.0)
    }
}

impl BitXor<Direction> for DirectionSet {
    type Output = DirectionSet;

    fn bitxor(self, rhs: Direction) -> Self::Output {
        DirectionSet(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for DirectionSet {
    fn bitxor_assign(&mut self, rhs: DirectionSet) {
        self.0 ^= rhs.0;
    }
}

impl BitXorAssign<Direction> for DirectionSet {
    fn bitxor_assign(&mut self, rhs: Direction) {
        self.0 ^= rhs.0;
    }
}

impl Sub for DirectionSet {
    type Output = DirectionSet;

    fn sub(self, rhs: DirectionSet) -> Self::Output {
        DirectionSet(self.0 & !rhs.0)
    }
}

impl Sub<Direction> for DirectionSet {
    type Output = DirectionSet;

    fn sub(self, rhs: Direction) -> Self::Output {
        DirectionSet(self.0 & !rhs.0)
    }
}

impl SubAssign for DirectionSet {
    fn sub_assign(&mut self, rhs: DirectionSet) {
        self.0 &= !rhs.0;
    }
}

impl SubAssign<Direction> for DirectionSet {
    fn sub_assign(&mut self, rhs: Direction) {
        self.0 &= !rhs.0;
    }
}

impl From<Direction> for DirectionSet {
    fn from(d: Direction) -> Self {
        DirectionSet(d.0)
    }
}

impl FromIterator<Direction> for DirectionSet {
    fn from_iter<I: IntoIterator<Item = Direction>>(iter: I) -> DirectionSet {
        iter.into_iter().fold(DirectionSet::new(), |acc, d| acc | d)
    }
}

impl IntoIterator for DirectionSet {
    type Item = Direction;
    type IntoIter = DirectionSetIterator;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl Display for DirectionSet {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        let mut first = true;
        for d in self.iter() {
            if !first {
                write!(f, ", ")?;
            }
            write!(f, "{}", d)?;
            first = false;
        }
        write!(f, "]")
    }
}

/// An 8×8 bitboard window (`(0..8, 0..8)` row-major in `u64`, with `(3, 3)` as center), used as
/// scratch space to align [`DirectionSet`] neighborhoods and perform set operations in
/// [`DifficultyLevel::Pair`](super::DifficultyLevel::Pair) and 3-clue attribution.
#[derive(Debug, Default, Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) struct BitBoard(u64);

impl BitBoard {
    /// Empty 8×8 grid (`0`).
    pub const EMPTY: BitBoard = BitBoard(0);
    /// Single cell at the center coordinate `(3, 3)` (`BitBoardIdx(27)`).
    pub const CENTER: BitBoard = BitBoard(1 << 27);

    /// Single-cell `BitBoard` with only `idx` (`0..64`) set.
    #[inline]
    pub const fn from_bit(idx: BitBoardIdx) -> Self {
        debug_assert!(idx.0 < 64);
        BitBoard(1u64 << idx.0)
    }

    /// Returns `true` if all set cells lie in a single row or a single column.
    #[inline]
    pub fn is_axis_collinear(self) -> bool {
        let mut row_mask = 0u8;
        let mut col_mask = 0u8;
        for idx in self.iter() {
            row_mask |= 1u8 << (idx.0 >> 3);
            col_mask |= 1u8 << (idx.0 & 7);
        }
        row_mask.count_ones() <= 1 || col_mask.count_ones() <= 1
    }

    /// Expands an 8-bit `DirectionSet` (`NW..SE`) into the 3×3 neighborhood anchored with its
    /// top-left `(NW)` bit at `(0, 0)` (only bits `0..=18` can be set, so the LUT fits in `u32`).
    #[inline]
    fn to_8x8(directions: DirectionSet) -> u64 {
        static DIRECTION_GRID_LOOKUP: [u32; 256] = const {
            let mut grid = [0u32; 256];
            let mut i = 0u32;
            while i < 256 {
                grid[i as usize] = (i & 0b111)
                    | ((i & 0b1000) << 5)
                    | ((i & 0b10000) << 6)
                    | ((i & 0b11100000) << 11);
                i += 1;
            }
            grid
        };
        DIRECTION_GRID_LOOKUP[directions.mask() as usize] as u64
    }

    /// Places `directions` centered at `idx`.
    ///
    /// `idx` must lie in the interior `6×6` (`1..=6 × 1..=6`) so the shifted `3×3` neighborhood
    /// never wraps across 8-bit row boundaries.
    #[inline]
    pub fn centered_at(directions: DirectionSet, idx: BitBoardIdx) -> Self {
        // center position can't be on a border
        debug_assert!(idx.0 & 0x7 != 0 && idx.0 & 7 != 7 && idx.0 >= 8 && idx.0 < 56);
        Self(Self::to_8x8(directions) << (idx.0 - 9))
    }

    /// Places `directions` centered at [`BitBoard::CENTER`] `(3, 3)`.
    #[inline]
    pub fn at_center(directions: DirectionSet) -> Self {
        Self::centered_at(directions, BitBoardIdx(27))
    }

    /// Places `directions` centered on the neighbor at `direction_index` (`0..8`, `NW..SE`)
    /// relative to [`BitBoard::CENTER`] `(3, 3)`.
    #[inline]
    pub fn neighbor_from_center(directions: DirectionSet, direction_index: u8) -> Self {
        Self::centered_at(directions, BitBoardIdx::center_neighbor(direction_index))
    }

    /// Returns the number of set cells in the 8×8 window.
    #[inline]
    pub fn len(&self) -> u8 {
        self.0.count_ones() as u8
    }

    /// Returns `true` if no cells are set in the 8×8 window.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0 == 0
    }

    /// Iterates over all set [`BitBoardIdx`] positions in row-major order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = BitBoardIdx> {
        BitSetIterator(self.0).map(BitBoardIdx)
    }

    /// Returns `true` if `idx` (`0..64`) is set in the 8×8 window.
    #[inline]
    pub fn is_set(&self, idx: BitBoardIdx) -> bool {
        (self.0 >> idx.0) & 1 != 0
    }
}

impl BitAnd for BitBoard {
    type Output = BitBoard;
    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        BitBoard(self.0 & rhs.0)
    }
}

impl BitAndAssign for BitBoard {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitOr for BitBoard {
    type Output = BitBoard;
    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        BitBoard(self.0 | rhs.0)
    }
}

impl BitOrAssign for BitBoard {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl Sub for BitBoard {
    type Output = BitBoard;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        BitBoard(self.0 & !rhs.0)
    }
}

impl SubAssign for BitBoard {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 &= !rhs.0;
    }
}

impl Display for BitBoard {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for y in 0..8 {
            write!(f, "{:2} ", y * 8)?;
            for x in 0..8 {
                if self.is_set(BitBoardIdx(y * 8 + x)) {
                    write!(f, " X")?;
                } else {
                    write!(f, " .")?;
                }
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

/// Bit index (`0..64`, `y * 8 + x`) within a [`BitBoard`].
#[derive(Debug, Copy, Default, Hash, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct BitBoardIdx(u8);

impl BitBoardIdx {
    /// Returns the `BitBoardIdx` adjacent to [`BitBoard::CENTER`] `(3, 3)` in compass
    /// direction `direction_index` (`0..8`, `NW..SE`).
    #[inline]
    pub const fn center_neighbor(direction_index: u8) -> Self {
        const POSITION_FOR_DIRECTION: [BitBoardIdx; 8] = [
            BitBoardIdx(18),
            BitBoardIdx(19),
            BitBoardIdx(20),
            BitBoardIdx(26),
            BitBoardIdx(28),
            BitBoardIdx(34),
            BitBoardIdx(35),
            BitBoardIdx(36),
        ];
        POSITION_FOR_DIRECTION[direction_index as usize]
    }

    /// Returns the `BitBoardIdx` obtained by stepping one cell in compass direction
    /// `dir_idx` (`0..8`, `NW..SE`) inside the 8×8 `BitBoard`.
    #[inline]
    pub const fn step_dir(self, dir_idx: u8) -> Self {
        const DELTAS: [i8; 8] = [-9, -8, -7, -1, 1, 7, 8, 9];
        debug_assert!((self.0 as i8 + DELTAS[dir_idx as usize]) >= 0);
        debug_assert!((self.0 as i8 + DELTAS[dir_idx as usize]) < 64);
        BitBoardIdx((self.0 as i8 + DELTAS[dir_idx as usize]) as u8)
    }

    /// Given the index of sibling `B` when `A` is at `BitBoard::CENTER` `(3, 3)`, returns the
    /// symmetric index of `A` when `B` is placed at `BitBoard::CENTER` (`1..=5 × 1..=5`).
    #[inline]
    pub const fn inverse_around_center(self) -> Self {
        let x = self.0 & 7;
        let y = self.0 >> 3;
        debug_assert!(x >= 1 && x <= 5 && y >= 1 && y <= 5);
        // Reflecting (x, y) across (3, 3) maps to (6 - x) + 8 * (6 - y) = 54 - (x + 8 * y).
        BitBoardIdx(54 - self.0)
    }

    /// Returns `(dx, dy)` relative to [`BitBoard::CENTER`] `(3, 3)`.
    #[inline]
    pub const fn center_delta(self) -> (i32, i32) {
        ((self.0 & 7) as i32 - 3, (self.0 >> 3) as i32 - 3)
    }
}

impl From<BitBoardIdx> for Point {
    fn from(value: BitBoardIdx) -> Self {
        Point {
            x: value.0 as u32 & 0x7,
            y: value.0 as u32 >> 3,
        }
    }
}

impl Display for BitBoardIdx {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A single compass direction represented by a bitmask
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) struct Direction(u8);

impl Direction {
    #[inline]
    pub const fn index(&self) -> u8 {
        self.0.trailing_zeros() as u8
    }
}

impl Display for Direction {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}", DIRECTION_NAMES[self.index() as usize])
    }
}

impl Not for Direction {
    type Output = DirectionSet;

    fn not(self) -> Self::Output {
        DirectionSet(!self.0)
    }
}

impl BitOr for Direction {
    type Output = DirectionSet;

    fn bitor(self, rhs: Direction) -> Self::Output {
        DirectionSet(self.0 | rhs.0)
    }
}

impl BitOr<DirectionSet> for Direction {
    type Output = DirectionSet;

    fn bitor(self, rhs: DirectionSet) -> Self::Output {
        DirectionSet(self.0 | rhs.0)
    }
}

impl BitAnd for Direction {
    type Output = DirectionSet;

    fn bitand(self, rhs: Direction) -> Self::Output {
        DirectionSet(self.0 & rhs.0)
    }
}

impl BitAnd<DirectionSet> for Direction {
    type Output = DirectionSet;

    fn bitand(self, rhs: DirectionSet) -> Self::Output {
        DirectionSet(self.0 & rhs.0)
    }
}

impl BitXor for Direction {
    type Output = DirectionSet;

    fn bitxor(self, rhs: Direction) -> Self::Output {
        DirectionSet(self.0 ^ rhs.0)
    }
}

impl BitXor<DirectionSet> for Direction {
    type Output = DirectionSet;

    fn bitxor(self, rhs: DirectionSet) -> Self::Output {
        DirectionSet(self.0 ^ rhs.0)
    }
}

impl Sub for Direction {
    type Output = DirectionSet;

    fn sub(self, rhs: Direction) -> Self::Output {
        DirectionSet(self.0 & !rhs.0)
    }
}

impl Sub<DirectionSet> for Direction {
    type Output = DirectionSet;

    fn sub(self, rhs: DirectionSet) -> Self::Output {
        DirectionSet(self.0 & !rhs.0)
    }
}

/// An iterator over the [`Direction`]s contained in a [`DirectionSet`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct DirectionSetIterator(BitSetIterator<u8>);

impl Iterator for DirectionSetIterator {
    type Item = Direction;

    fn next(&mut self) -> Option<Self::Item> {
        let b = self.0.next()?;
        Some(ALL_DIRECTIONS[b as usize])
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}
impl ExactSizeIterator for DirectionSetIterator {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_point_index_round_trip_and_display() {
        let width = 10;
        let p = Point { x: 4, y: 7 };
        let idx = p.to_index(width);
        assert_eq!(idx, 74);
        assert_eq!(Point::from_index(idx, width), p);
        assert_eq!(p.to_string(), "(4, 7)");
    }

    #[test]
    fn test_display() {
        let expected_pairs = [
            (NW, SE, "NW", "SE"),
            (N, S, "N", "S"),
            (NE, SW, "NE", "SW"),
            (W, E, "W", "E"),
        ];
        for (d, rev, name, rev_name) in expected_pairs {
            assert_eq!(d.to_string(), name);
            assert_eq!(rev.to_string(), rev_name);
        }
    }

    #[test]
    fn test_all_neighbors_3x3_and_degenerate_grids() {
        // 3x3 grid corners, edges, and center
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 0, y: 0 }, Dimensions::new(3, 3)),
            E | S | SE
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 2, y: 0 }, Dimensions::new(3, 3)),
            W | SW | S
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 0, y: 2 }, Dimensions::new(3, 3)),
            N | NE | E
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 2, y: 2 }, Dimensions::new(3, 3)),
            NW | N | W
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 1, y: 0 }, Dimensions::new(3, 3)),
            W | E | SW | S | SE
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 1, y: 1 }, Dimensions::new(3, 3)).len(),
            8
        );

        // 1x1 grid has no valid neighbors
        assert!(
            DirectionSet::all_neighbors(Point { x: 0, y: 0 }, Dimensions::new(1, 1)).is_empty()
        );

        // 1x3 vertical strip (middle cell only has N and S)
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 0, y: 1 }, Dimensions::new(1, 3)),
            N | S
        );
    }

    #[test]
    fn test_direction_and_direction_set_bitwise_operators() {
        let a: DirectionSet = NW | N | E;
        let b: DirectionSet = N | E | SE;

        // Not (!) on DirectionSet and Direction
        assert_eq!(!DirectionSet::new(), DirectionSet::ALL);
        assert_eq!(!DirectionSet::ALL, DirectionSet::new());
        assert_eq!(!a, NE | W | SW | S | SE);
        assert_eq!(!NW, DirectionSet::ALL - NW);

        // BitOr (|) across (DirectionSet, DirectionSet), (DirectionSet, Direction),
        // (Direction, DirectionSet), and (Direction, Direction)
        assert_eq!(a | b, NW | N | E | SE);
        assert_eq!(a | S, NW | N | E | S);
        assert_eq!(S | a, NW | N | E | S);
        assert_eq!(NW | SE, [NW, SE].into_iter().collect());

        // BitAnd (&) across all 4 combinations
        assert_eq!(a & b, N | E);
        assert_eq!(a & N, !!N);
        assert_eq!(a & S, DirectionSet::new());
        assert_eq!(N & a, !!N);
        assert_eq!(S & a, DirectionSet::new());
        assert_eq!(NW & NW, !!NW);
        assert_eq!(NW & SE, DirectionSet::new());

        // BitXor (^) across all 4 combinations
        assert_eq!(a ^ b, NW | SE);
        assert_eq!(a ^ N, NW | E);
        assert_eq!(a ^ S, NW | N | E | S);
        assert_eq!(N ^ a, NW | E);
        assert_eq!(S ^ a, NW | N | E | S);
        assert_eq!(NW ^ SE, NW | SE);
        assert_eq!(NW ^ NW, DirectionSet::new());

        // Sub (-) across all 4 combinations
        assert_eq!(a - b, !!NW);
        assert_eq!(a - N, NW | E);
        assert_eq!(a - S, a);
        assert_eq!(N - a, DirectionSet::new());
        assert_eq!(S - a, !!S);
        assert_eq!(NW - SE, !!NW);
        assert_eq!(NW - NW, DirectionSet::new());
    }

    #[test]
    fn test_direction_set_bitwise_assign_operators() {
        let mut s = DirectionSet::new();

        // BitOrAssign (|=) with Direction and DirectionSet
        s |= NW;
        assert_eq!(s, !!NW);
        s |= E | SE;
        assert_eq!(s, NW | E | SE);

        // BitXorAssign (^=) with Direction and DirectionSet
        s ^= E; // removes E
        assert_eq!(s, NW | SE);
        s ^= N | SE; // adds N, removes SE
        assert_eq!(s, NW | N);

        // BitAndAssign (&=) with DirectionSet and Direction
        let mask_set: DirectionSet = N | E | S;
        s &= mask_set;
        assert_eq!(s, !!N);
        s |= S;
        s &= S;
        assert_eq!(s, !!S);

        // SubAssign (-=) with Direction and DirectionSet
        s |= NW | N | E;
        assert_eq!(s, NW | N | E | S);
        s -= N;
        assert_eq!(s, NW | E | S);
        s -= E | S;
        assert_eq!(s, !!NW);
        let from_dir: DirectionSet = DirectionSet::from(E);
        assert_eq!(from_dir, !!E);
    }

    #[test]
    fn test_point_into() {
        assert_eq!(Point { x: 3, y: 5 }, (3, 5).into());
        assert_eq!((3, 5), Point { x: 3, y: 5 }.into());
    }

    #[test]
    fn test_point_neighbor_all_directions() {
        let center = Point::new(2, 2);
        assert_eq!(center.neighbor(NW), Point::new(1, 1));
        assert_eq!(center.neighbor(N), Point::new(2, 1));
        assert_eq!(center.neighbor(NE), Point::new(3, 1));
        assert_eq!(center.neighbor(W), Point::new(1, 2));
        assert_eq!(center.neighbor(E), Point::new(3, 2));
        assert_eq!(center.neighbor(SW), Point::new(1, 3));
        assert_eq!(center.neighbor(S), Point::new(2, 3));
        assert_eq!(center.neighbor(SE), Point::new(3, 3));

        // Horizontal 3x1 strip neighbor bounds
        assert_eq!(
            DirectionSet::all_neighbors(Point::new(0, 0), Dimensions::new(3, 1)),
            !!E
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point::new(1, 0), Dimensions::new(3, 1)),
            W | E
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point::new(2, 0), Dimensions::new(3, 1)),
            !!W
        );
    }

    #[test]
    fn test_direction_set_display_and_iterator_size_hint() {
        assert_eq!(DirectionSet::EMPTY.to_string(), "[]");
        let set = N | E | SW;
        let disp = set.to_string();
        assert_eq!(disp, "[N, E, SW]");

        let mut iter = set.into_iter();
        assert_eq!(iter.len(), 3);
        assert_eq!(iter.size_hint(), (3, Some(3)));
        assert!(iter.next().is_some());
        assert_eq!(iter.len(), 2);
        assert_eq!(iter.size_hint(), (2, Some(2)));
        assert!(iter.next().is_some());
        assert!(iter.next().is_some());
        assert_eq!(iter.len(), 0);
        assert_eq!(iter.size_hint(), (0, Some(0)));
        assert_eq!(iter.next(), None);
    }

    #[test]
    fn test_normalize_in_grid() {
        assert_eq!(
            DirectionSet::EMPTY.normalize_in_grid(),
            (0, 0, DirectionSet::EMPTY)
        );
        assert_eq!((SW | S | SE).normalize_in_grid(), (0, 0, SW | S | SE));
        assert_eq!((NW | N | NE).normalize_in_grid(), (0, -2, SW | S | SE));
        assert_eq!((!!NW).normalize_in_grid(), (-2, -2, !!SE));

        // Verify all 255 non-empty masks preserve the exact set of neighbor coordinates.
        let origin = Point::new(5, 5);
        for raw in 1u8..=u8::MAX {
            let mask: DirectionSet = DirectionSet::ALL
                .iter()
                .enumerate()
                .filter(|&(i, _)| (raw >> i) & 1 != 0)
                .map(|(_, d)| d)
                .collect();
            let (dx, dy, normalized) = mask.normalize_in_grid();
            let shifted_origin = Point::new((5 + dx) as u32, (5 + dy) as u32);
            let mut orig_pts: Vec<_> = mask.iter().map(|d| origin.neighbor(d)).collect();
            let mut norm_pts: Vec<_> = normalized
                .iter()
                .map(|d| shifted_origin.neighbor(d))
                .collect();
            orig_pts.sort_unstable();
            norm_pts.sort_unstable();
            assert_eq!(norm_pts, orig_pts, "mismatch for mask {mask}");
        }
    }

    #[test]
    fn test_grid_8x8_alignment_and_set_ops() {
        assert!(BitBoard::EMPTY.is_empty());
        assert_eq!(BitBoard::EMPTY.len(), 0);
        assert!(BitBoard::CENTER.is_set(BitBoardIdx(27)));
        assert_eq!(Point::from(BitBoardIdx(27)), Point::new(3, 3));

        // Every direction placed via `at_center` matches `Point(3, 3).neighbor(d)`, and
        // `neighbor_from_center(ALL, dir_idx)` places the 8-ring around that stepped neighbor
        // (including `BitBoard::CENTER`).
        let center = Point::new(3, 3);
        for d in ALL_DIRECTIONS {
            let at_c = BitBoard::at_center(!!d);
            assert_eq!(at_c.len(), 1);
            let pt = Point::from(at_c.iter().next().unwrap());
            assert_eq!(pt, center.neighbor(d));

            let ring = BitBoard::neighbor_from_center(DirectionSet::ALL, d.index());
            assert_eq!(ring.len(), 8);
            assert!((ring & BitBoard::CENTER) == BitBoard::CENTER);
            let stepped = center.neighbor(d);
            let mut actual: Vec<_> = ring.iter().map(Point::from).collect();
            let mut expected: Vec<_> = DirectionSet::ALL
                .iter()
                .map(|n| stepped.neighbor(n))
                .collect();
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected);
        }

        // Verify all 256 `DirectionSet` masks preserve exact relative `(x, y)` coordinates under
        // `at_center` and set operations (`&`, `|`, `-`).
        for raw in 0u8..=u8::MAX {
            let dirs = DirectionSet::from_mask(raw);
            let grid = BitBoard::at_center(dirs);
            assert_eq!(grid.len(), dirs.len());
            let mut actual: Vec<_> = grid.iter().map(Point::from).collect();
            let mut expected: Vec<_> = dirs.iter().map(|d| center.neighbor(d)).collect();
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected);
        }

        let union = BitBoard::at_center(NW | N) | BitBoard::at_center(N | SE);
        assert_eq!(union, BitBoard::at_center(NW | N | SE));
        assert_eq!(
            union & BitBoard::at_center(N | SE),
            BitBoard::at_center(N | SE)
        );
        assert_eq!(
            union - BitBoard::at_center(!!N),
            BitBoard::at_center(NW | SE)
        );
    }

    #[test]
    fn test_dimensions_and_board_config() {
        assert_eq!(Dimensions::BEGINNER, Dimensions::new(9, 9));
        assert_eq!(Dimensions::INTERMEDIATE, Dimensions::new(16, 16));
        assert_eq!(Dimensions::EXPERT, Dimensions::new(30, 16));
        assert_eq!(Dimensions::LARGE, Dimensions::new(100, 100));

        let dims = Dimensions::new(3, 2);
        assert_eq!(dims.width(), 3);
        assert_eq!(dims.height(), 2);
        assert_eq!(dims.area(), 6);
        assert_eq!(dims.perimeter(), 10);
        assert!(dims.contains(Point::new(2, 1)));
        assert!(!dims.contains(Point::new(3, 1)));
        assert!(!dims.contains(Point::new(0, 2)));
        assert_eq!(dims.cell_idx(Point::new(2, 1)), 5);
        assert_eq!(dims.to_string(), "3 x 2");

        let pts: Vec<_> = dims.points().collect();
        assert_eq!(
            pts,
            vec![
                Point::new(0, 0),
                Point::new(1, 0),
                Point::new(2, 0),
                Point::new(0, 1),
                Point::new(1, 1),
                Point::new(2, 1),
            ]
        );
        assert_eq!(Dimensions::new(0, 5).points().len(), 0);
        assert_eq!(Dimensions::new(5, 0).points().len(), 0);

        assert_eq!(BoardConfig::BEGINNER, BoardConfig::new(9, 9, 10));
        assert_eq!(BoardConfig::INTERMEDIATE, BoardConfig::new(16, 16, 40));
        assert_eq!(BoardConfig::EXPERT, BoardConfig::new(30, 16, 99));
        assert_eq!(BoardConfig::LARGE, BoardConfig::new(100, 100, 1700));

        let cfg = BoardConfig::from_dimensions(dims, 2);
        assert_eq!(cfg.dimensions(), dims);
        assert_eq!(cfg.width(), 3);
        assert_eq!(cfg.height(), 2);
        assert_eq!(cfg.area(), 6);
        assert_eq!(cfg.mine_count(), 2);
        assert_eq!(cfg.to_string(), "3 x 2/2");
    }
}
