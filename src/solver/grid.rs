#![allow(clippy::unusual_byte_groupings)]

//! 2D grid coordinates, compass directions, and bitset-backed neighbor iteration.

use std::{
    fmt::{self, Display, Formatter},
    ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Sub, SubAssign},
};

/// A 2D coordinate (`x`, `y`) on the Minesweeper grid, with `(0, 0)` at the top-left corner.
#[derive(Debug, Clone, Copy, Default, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub struct Point {
    /// Zero-based column index from the left edge.
    pub x: u32,
    /// Zero-based row index from the top edge.
    pub y: u32,
}

impl Point {
    #[cfg(test)]
    pub(super) const fn new(x: u32, y: u32) -> Point {
        Point { x, y }
    }

    /// Provide the `(x, y)` coordinates of the cell at `idx` in a grid of width `width`.
    /// This is the inverse of [`Point::to_index`].
    pub(super) const fn from_index(idx: u32, width: u32) -> Point {
        let y = idx / width;
        let x = idx - y * width;
        Point { x, y }
    }

    /// Return the row-major cell index of `self` in a grid of width `width`.
    /// This is the inverse of [`Point::from_index`].
    #[inline]
    pub(super) const fn to_index(self, width: u32) -> u32 {
        self.x + self.y * width
    }

    /// Returns the adjacent [`Point`] in direction `d`.
    ///
    /// Callers must ensure `self` does not lie on an edge where stepping in `d` would
    /// underflow `u32` (for north/west edges) or exceed grid bounds.
    #[inline]
    pub(super) const fn neighbor(self, d: Direction) -> Point {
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
/// Opposite directions use bit-reversed masks (`mask.reverse_bits()`), allowing O(1)
/// reversal via [`Direction::reverse`].
pub const ALL_DIRECTIONS: [Direction; 8] = [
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
pub const NW: Direction = ALL_DIRECTIONS[0];
/// North (`dx = 0, dy = -1`).
pub const N: Direction = ALL_DIRECTIONS[1];
/// North-East (`dx = 1, dy = -1`).
pub const NE: Direction = ALL_DIRECTIONS[2];
/// West (`dx = -1, dy = 0`).
pub const W: Direction = ALL_DIRECTIONS[3];
/// East (`dx = 1, dy = 0`).
pub const E: Direction = ALL_DIRECTIONS[4];
/// South-West (`dx = -1, dy = 1`).
pub const SW: Direction = ALL_DIRECTIONS[5];
/// South (`dx = 0, dy = 1`).
pub const S: Direction = ALL_DIRECTIONS[6];
/// South-East (`dx = 1, dy = 1`).
pub const SE: Direction = ALL_DIRECTIONS[7];

/// A compact 8-bit set of [`Direction`]s representing a subset of a cell's 8 neighbors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct DirectionSet(u8);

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
    pub fn all_neighbors(p: Point, width: u32, height: u32) -> DirectionSet {
        let mut neighbors = Self::EMPTY;
        if p.x == 0 {
            neighbors |= Self::W_DIRECTIONS;
        }
        if p.x >= width - 1 {
            neighbors |= Self::E_DIRECTIONS;
        }
        if p.y == 0 {
            neighbors |= Self::N_DIRECTIONS;
        }
        if p.y >= height - 1 {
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
    pub(super) fn normalize_in_grid(&self) -> (i8, i8, DirectionSet) {
        const NORMALIZE_TABLE: [(u8, DirectionSet); 256] = const {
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
        DirectionSetIterator(BinaryIterator(self.0))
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

/// A single compass direction represented by a bitmask
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct Direction(u8);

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
pub struct DirectionSetIterator(BinaryIterator<u8>);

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

/// An iterator that yields the 0-based bit indices of all `1` bits in a binary number,
/// from least significant to most significant bit.
///
/// For example, `11` (`0b1011`) yields `0`, `1`, `3`.
#[derive(Debug, Clone, Copy)]
pub(super) struct BinaryIterator<T>(pub(super) T);

impl Iterator for BinaryIterator<u8> {
    type Item = u8;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.0 == 0 {
            return None;
        }
        let t = self.0;
        self.0 &= t - 1;
        Some(t.trailing_zeros() as u8)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.0.count_ones() as usize;
        (len, Some(len))
    }
}
impl ExactSizeIterator for BinaryIterator<u8> {}

impl Iterator for BinaryIterator<u64> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.0 == 0 {
            return None;
        }
        let t = self.0;
        self.0 &= t - 1;
        Some(t.trailing_zeros())
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.0.count_ones() as usize;
        (len, Some(len))
    }
}
impl ExactSizeIterator for BinaryIterator<u64> {}

impl Iterator for BinaryIterator<usize> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.0 == 0 {
            return None;
        }
        let t = self.0;
        self.0 &= t - 1;
        Some(t.trailing_zeros())
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.0.count_ones() as usize;
        (len, Some(len))
    }
}
impl ExactSizeIterator for BinaryIterator<usize> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_iterator_iterates() {
        let iter = BinaryIterator(0b1011001u8);
        assert_eq!(iter.len(), 4);
        assert_eq!(iter.collect::<Vec<u8>>(), vec![0, 3, 4, 6]);
        assert_eq!(BinaryIterator(0u8).collect::<Vec<u8>>(), vec![]);
    }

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
            DirectionSet::all_neighbors(Point { x: 0, y: 0 }, 3, 3),
            E | S | SE
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 2, y: 0 }, 3, 3),
            W | SW | S
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 0, y: 2 }, 3, 3),
            N | NE | E
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 2, y: 2 }, 3, 3),
            NW | N | W
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 1, y: 0 }, 3, 3),
            W | E | SW | S | SE
        );
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 1, y: 1 }, 3, 3).len(),
            8
        );

        // 1x1 grid has no valid neighbors
        assert!(DirectionSet::all_neighbors(Point { x: 0, y: 0 }, 1, 1).is_empty());

        // 1x3 vertical strip (middle cell only has N and S)
        assert_eq!(
            DirectionSet::all_neighbors(Point { x: 0, y: 1 }, 1, 3),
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
    }

    #[test]
    fn test_direction_set_directional_masks() {
        assert_eq!(DirectionSet::ALL & DirectionSet::N_DIRECTIONS, NW | N | NE);
        assert_eq!(DirectionSet::ALL & DirectionSet::S_DIRECTIONS, SW | S | SE);
        assert_eq!(DirectionSet::ALL & DirectionSet::W_DIRECTIONS, NW | W | SW);
        assert_eq!(DirectionSet::ALL & DirectionSet::E_DIRECTIONS, NE | E | SE);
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
    }

    #[test]
    fn test_direction_set_display_and_iterator_size_hint() {
        assert_eq!(DirectionSet::EMPTY.to_string(), "[]");
        let set = N | E | SW;
        let disp = set.to_string();
        assert_eq!(disp, "[N, E, SW]");

        let mut iter = set.iter();
        assert_eq!(iter.len(), 3);
        assert_eq!(iter.size_hint(), (3, Some(3)));
        assert!(iter.next().is_some());
        assert_eq!(iter.len(), 2);
        assert_eq!(iter.size_hint(), (2, Some(2)));
    }

    #[test]
    fn test_binary_iterator_usize() {
        let iter = BinaryIterator(0b1010_0101usize);
        assert_eq!(iter.len(), 4);
        assert_eq!(iter.size_hint(), (4, Some(4)));
        assert_eq!(iter.collect::<Vec<_>>(), vec![0, 2, 5, 7]);
        assert_eq!(BinaryIterator(0usize).next(), None);
    }

    #[test]
    fn test_normalize_in_grid() {
        // EMPTY is already in normalized form
        assert_eq!(
            DirectionSet::EMPTY.normalize_in_grid(),
            (0, 0, DirectionSet::EMPTY)
        );

        // The S_DIRECTIONS are already in normalized form
        assert_eq!((SW | S | SE).normalize_in_grid(), (0, 0, SW | S | SE));
        // The N_DIRECTIONS normalizes to S_DIRECTIONS
        assert_eq!((NW | N | NE).normalize_in_grid(), (0, -2, SW | S | SE));

        // NW gets normalized to SE
        assert_eq!((!!NW).normalize_in_grid(), (-2, -2, !!SE));

        assert_eq!((N | W).normalize_in_grid(), (-1, -1, E | S));

        assert_eq!((N | E).normalize_in_grid(), (1, -1, W | S));

        assert_eq!((NW | W | SW).normalize_in_grid(), (-2, 0, NE | E | SE));

        assert_eq!(
            (NW | N | SW | S).normalize_in_grid(),
            (-1, 0, N | NE | S | SE)
        );

        assert_eq!((N | NE).normalize_in_grid(), (0, -2, S | SE));
        assert_eq!((NW | N).normalize_in_grid(), (-1, -2, S | SE));
    }
}
