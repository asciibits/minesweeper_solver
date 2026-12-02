//! Test utilities for constructing and updating [`MineField`] instances from compact ASCII specs
//! or mine-placement builders.
//!
//! # Specification Format
//!
//! [`MineField::create`], [`MineField::update`], and [`FieldBuilder::from_spec`] accept an iterator
//! of string slices representing rows of the board (top-to-bottom, with `y = 0` first and `x = 0`
//! leftmost). Strings containing embedded newline (`\n`) characters are automatically split into
//! separate rows.
//!
//! Each character in a row maps to a coordinate `(x, y)` as follows:
//! - `'0'..='8'`: Sets the cell to [`crate::CellValue::Opened(n)`](crate::CellValue::Opened) (or,
//!   in [`FieldBuilder::from_spec`], asserts that the computed adjacent mine count equals `n`).
//! - `'*'`: Sets the cell to [`crate::CellValue::Mine`].
//! - `'_'`, `'x'`, or `'#'`: Explicitly sets the cell to [`crate::CellValue::Unknown`] (useful with
//!   [`MineField::update`] to revert a previously known cell back to unknown; `'x'` represents an
//!   inferred mine and `'#'` represents an inferred safe cell in text output).
//! - `'.'` or `' '`: Skips the cell ("do nothing"). During [`MineField::create`] and
//!   [`FieldBuilder::from_spec`], the coordinate still contributes to the board dimensions and
//!   defaults to [`crate::CellValue::Unknown`]; during [`MineField::update`], the existing cell
//!   value at `(x, y)` is left untouched. Note that leading whitespace is trimmed from each line,
//!   so use `'.'` for leading unspecified cells.
//! - Any other character panics with `"Invalid field character"`.

use crate::{
    MineField, Point,
    solver::{
        CellIdx, CellValue,
        cell::{UserCell, UserCellValue},
        cell_idx, coordinates,
        grid::DirectionSet,
    },
};

use core::slice;
use std::{
    fmt::{self, Debug, Display},
    ops::{Index, IndexMut},
};

/// Helper for building a consistent [`MineField`] from known or randomly generated mine locations
/// and selectively exposing or flood-filling cells during tests.
///
/// Unlike [`MineField::create`], which directly sets cell states on a [`MineField`] without
/// requiring all mines to be placed, `FieldBuilder` maintains the complete ground-truth board
/// (`mines`)—computing the exact adjacent mine count for every non-mine cell—while keeping
/// the underlying [`MineField`] cells unexposed ([`crate::CellValue::Unknown`]) until
/// `expose_points` or `expand_points` is called.
///
/// # Examples
///
/// ```
/// # use minesweeper_solver::{CellValue, FieldBuilder, Point};
/// // Build a 3x3 board with a single mine at the bottom-right corner (2, 2):
/// let mut builder = FieldBuilder::from_points(3, 3, [Point { x: 2, y: 2 }]);
///
/// // Flood-fill from top-left (0, 0), which has Opened(0), automatically exposing
/// // the connected zero region and its clue boundary:
/// builder.expand_points([Point { x: 0, y: 0 }]);
///
/// let field = builder.into_mine_field();
/// assert_eq!(field.cell(Point { x: 0, y: 0 }).value, CellValue::Opened(0));
/// assert_eq!(field.cell(Point { x: 1, y: 1 }).value, CellValue::Opened(1));
/// assert_eq!(field.cell(Point { x: 2, y: 2 }).value, CellValue::Unknown);
/// ```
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

#[derive(Debug, Clone)]
pub struct FieldBuilder {
    /// Ground-truth board values in row-major order: `0..=8` for computed clue counts,
    /// `MineOrCount::UNCOMPUTED_SAFE` for lazy non-mine cells, or `MineOrCount::MINE` for mines.
    mines: Vec<MineOrCount>,
    /// The solver's [`MineField`] instance whose cells are progressively revealed via
    /// [`Self::expose_points`] or [`Self::expand_points`].
    field: MineField,
    /// Reusable scratch buffers for [`Self::expand_points`].
    expand: ExpandScratch,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(transparent)]
struct MineOrCount(i8);

impl MineOrCount {
    const MINE_VALUE: i8 = -1;
    const UNCOMPUTED_SAFE_VALUE: i8 = 9;
    const MINE: MineOrCount = MineOrCount(Self::MINE_VALUE);
    const ZERO: MineOrCount = MineOrCount(0);
    const UNCOMPUTED_SAFE: MineOrCount = MineOrCount(Self::UNCOMPUTED_SAFE_VALUE);

    fn is_mine(&self) -> bool {
        self.0 < 0
    }

    fn count(&self) -> i8 {
        self.0
    }
}

impl From<MineOrCount> for CellValue {
    fn from(value: MineOrCount) -> Self {
        match value.0 {
            n @ 0..=8 => CellValue::for_mine_count(n as u8),
            MineOrCount::MINE_VALUE => CellValue::MINE,
            _ => unreachable!(),
        }
    }
}

impl From<MineOrCount> for UserCellValue {
    fn from(value: MineOrCount) -> Self {
        match value.0 {
            n @ 0..=8 => UserCellValue::Opened(n as u8),
            MineOrCount::MINE_VALUE => UserCellValue::Mine,
            _ => unreachable!(),
        }
    }
}

impl Index<CellIdx> for [MineOrCount] {
    type Output = MineOrCount;

    #[inline]
    fn index(&self, index: CellIdx) -> &Self::Output {
        &self[usize::from(index)]
    }
}

impl IndexMut<CellIdx> for [MineOrCount] {
    #[inline]
    fn index_mut(&mut self, index: CellIdx) -> &mut Self::Output {
        &mut self[usize::from(index)]
    }
}

impl Index<CellIdx> for Vec<MineOrCount> {
    type Output = MineOrCount;

    #[inline]
    fn index(&self, index: CellIdx) -> &Self::Output {
        &self[usize::from(index)]
    }
}

impl IndexMut<CellIdx> for Vec<MineOrCount> {
    #[inline]
    fn index_mut(&mut self, index: CellIdx) -> &mut Self::Output {
        &mut self[usize::from(index)]
    }
}

impl FieldBuilder {
    /// Creates a [`FieldBuilder`] of dimensions `width` × `height` with mines placed at `mines`.
    ///
    /// All cells in the underlying [`MineField`] start as [`crate::CellValue::Unknown`].
    ///
    /// # Panics
    ///
    /// Panics if any point in `mines` lies outside `width` × `height`, or if [`MineField::new`]
    /// fails validation (e.g., all cells are mines).
    pub fn from_points(width: u32, height: u32, mines: impl IntoIterator<Item = Point>) -> Self {
        let mut field = vec![MineOrCount::ZERO; width as usize * height as usize];
        for pt in mines {
            assert!(
                pt.x < width && pt.y < height,
                "Point ({}, {}) is out of bounds for {width}x{height}",
                pt.x,
                pt.y
            );
            field[(pt.x + pt.y * width) as usize] = MineOrCount::MINE;
        }

        Self::from_vec(width, height, field)
    }

    /// Creates a [`FieldBuilder`] from an ASCII `spec`.
    ///
    /// The `spec` can be formatted in one of two ways:
    ///
    /// 1. **Single field spec (ground truth only)**: Contains only the mine layout (`'*'` for
    ///    mines, `'.'` for safe cells, or optional verified clue digits `'0'..='8'`). True neighbor
    ///    mine counts are computed for all non-mine cells, and all cells in the underlying
    ///    [`MineField`] start as [`CellValue::Unknown`](crate::CellValue::Unknown) until revealed
    ///    with `expose_points` or `expand_points`.
    ///
    /// 2. **Two-part field spec (ground truth and field state)**: Consists of two field specs
    ///    separated by a single line containing one contiguous set of `'='` characters (such as
    ///    `===`).
    ///    - The upper section defines the ground-truth mine layout (same as the single spec
    ///      format).
    ///    - The lower section defines cell states applied to the underlying [`MineField`] via
    ///      [`MineField::update`](crate::MineField::update), allowing tests to initialize boards
    ///      with pre-revealed clues, flags, or inferences.
    ///
    /// This two-part format directly lines up with the output of
    /// [`Display::fmt`](Self#impl-Display-for-FieldBuilder), making it possible to serialize and
    /// deserialize field builder states or copy test scenarios directly from displayed board
    /// output.
    ///
    /// Leading whitespace on each row is trimmed, so multi-line string literals can follow code
    /// indentation. Use `'.'` to represent leading unspecified cells.
    ///
    /// # Note
    ///
    /// Numbered clue cells in the ground-truth portion should generally not be provided as they are
    /// calculated directly from the placed mines. If specified, they must match the calculated
    /// values.
    ///
    /// # Examples
    ///
    /// Initializing with both ground-truth mines and pre-revealed field cells separated by `'='`
    /// characters:
    ///
    /// ```
    /// # use minesweeper_solver::{CellValue, FieldBuilder, Point};
    /// // 3x2 board with a mine at (0, 0), separated by '===':
    /// // - Upper section: ground-truth layout (*.. / ...)
    /// // - Lower section: (1, 0) is revealed as Opened(1)
    /// let mut builder = FieldBuilder::from_spec(
    ///     "*..
    ///      ...
    ///      ===
    ///      .1.
    ///      ...",
    /// );
    ///
    /// assert_eq!(builder.mine_field().width(), 3);
    /// assert_eq!(builder.mine_field().height(), 2);
    ///
    /// // The underlying MineField has (1, 0) revealed as Opened(1):
    /// assert_eq!(
    ///     builder.mine_field().cell(Point { x: 1, y: 0 }).value,
    ///     CellValue::Opened(1)
    /// );
    /// assert_eq!(
    ///     builder.mine_field().cell(Point { x: 0, y: 0 }).value,
    ///     CellValue::Unknown
    /// );
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if:
    /// - `spec` contains an invalid character.
    /// - Any digit `'0'..='8'` in the ground-truth spec does not match the actual number of mines
    ///   adjacent to that coordinate.
    /// - The inferred board dimensions and mine count fail [`MineField::new`] validation.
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

        let (width, height, cell_iter) = MineField::cells_and_size_from_spec(mine_spec);
        let mut field = vec![MineOrCount::ZERO; width as usize * height as usize];
        let mut user_checks = Vec::new();
        for UserCell { point, value } in cell_iter {
            if value == UserCellValue::Mine {
                field[cell_idx(point, width) as usize] = MineOrCount::MINE;
            } else if let UserCellValue::Opened(value) = value {
                user_checks.push((point, value));
            }
        }
        let mut builder = Self::from_vec(width, height, field);
        for (pt, expected) in user_checks {
            let actual = builder.mines[cell_idx(pt, width) as usize];
            assert!(
                actual.0 == expected as i8,
                "Invalid user provided value: {expected} at coordinates {}. \
                 It does not reflect the actual mine count {}",
                pt,
                actual.count()
            );
        }
        if !field_spec.trim().is_empty() {
            builder.field.update(field_spec);
        }
        builder
    }

    /// Creates a [`FieldBuilder`] of dimensions `width` × `height` with `mine_count` randomly
    /// placed mines.
    ///
    /// The caller provides a `shuffle` closure that randomly permutes the provided slice of cells.
    /// This allows callers to use their own random number generator (such as `slice.shuffle(&mut
    /// rng)` from [`rand::seq::SliceRandom`](https://docs.rs/rand/latest/rand/seq/trait.SliceRandom.html))
    /// or a deterministic shuffling algorithm without requiring `minesweeper_solver` to depend
    /// directly on `rand`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::FieldBuilder;
    /// // Using a simple deterministic closure:
    /// let builder = FieldBuilder::random(4, 4, 3, |cells| cells.reverse());
    /// let field = builder.into_mine_field();
    /// assert_eq!(field.mine_count(), Some(3));
    /// ```
    #[cfg(test)]
    pub(super) fn random(
        width: u32,
        height: u32,
        mine_count: u32,
        shuffle: impl FnMut(&mut [i8]),
    ) -> Self {
        Self::random_helper(width, height, mine_count, &[], shuffle)
    }

    /// Creates a [`FieldBuilder`] of dimensions `width` × `height` with `mine_count` randomly
    /// placed mines, guaranteeing that `zero_cell` and all of its neighbors are mine-free (so
    /// `zero_cell` has count `0`).
    ///
    /// Like `FieldBuilder::random`, the `shuffle` closure permutes the slice of available
    /// (non-reserved) cells so callers can supply their own random number generator.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minesweeper_solver::{CellValue, FieldBuilder, Point};
    /// let zero_pt = Point { x: 2, y: 2 };
    /// let mut builder =
    ///     FieldBuilder::random_with_zero_region(5, 5, 3, zero_pt, |cells| cells.reverse());
    /// builder.expand_points([zero_pt]);
    /// let field = builder.into_mine_field();
    /// assert_eq!(field.cell(zero_pt).value, CellValue::Opened(0));
    /// ```
    fn zero_region_points(width: u32, height: u32, zero_cell: Point) -> ([Point; 9], usize) {
        let mut reserved = [zero_cell; 9];
        let mut len = 1;
        for dir in DirectionSet::all_neighbors(zero_cell, width, height) {
            reserved[len] = zero_cell.neighbor(dir);
            len += 1;
        }
        (reserved, len)
    }

    pub fn random_with_zero_region(
        width: u32,
        height: u32,
        mine_count: u32,
        zero_cell: Point,
        shuffle: impl FnMut(&mut [i8]),
    ) -> Self {
        assert!(
            zero_cell.x < width && zero_cell.y < height,
            "zero_cell ({}, {}) is out of bounds for {width}x{height}",
            zero_cell.x,
            zero_cell.y
        );
        let (reserved, len) = Self::zero_region_points(width, height, zero_cell);
        Self::random_helper(width, height, mine_count, &reserved[..len], shuffle)
    }

    /// Reinitializes `self` as a random `width` × `height` board with `mine_count` mines and a
    /// mine-free 3×3 neighborhood around `zero_cell`, reusing internal buffers when dimensions match.
    pub fn reset_random_with_zero_region(
        &mut self,
        width: u32,
        height: u32,
        mine_count: u32,
        zero_cell: Point,
        shuffle: impl FnMut(&mut [i8]),
    ) {
        assert!(
            zero_cell.x < width && zero_cell.y < height,
            "zero_cell ({}, {}) is out of bounds for {width}x{height}",
            zero_cell.x,
            zero_cell.y
        );
        if self.field.width() == width && self.field.height() == height {
            let (reserved, len) = Self::zero_region_points(width, height, zero_cell);
            Self::populate_random_mines(
                &mut self.mines,
                width,
                mine_count,
                &reserved[..len],
                shuffle,
            );
            self.field.reset(Some(mine_count)).unwrap();
        } else {
            *self = Self::random_with_zero_region(width, height, mine_count, zero_cell, shuffle);
        }
    }

    /// Creates a [`FieldBuilder`] of dimensions `width` × `height` with `mine_count` randomly
    /// placed mines, guaranteeing that `safe_cell` is mine-free.
    ///
    /// Like [`FieldBuilder::random_with_zero_region`], the `shuffle` closure permutes the slice of
    /// available (non-reserved) cells so callers can supply their own random number generator.
    pub fn random_with_safe_cell(
        width: u32,
        height: u32,
        mine_count: u32,
        safe_cell: Point,
        shuffle: impl FnMut(&mut [i8]),
    ) -> Self {
        assert!(
            safe_cell.x < width && safe_cell.y < height,
            "safe_cell ({}, {}) is out of bounds for {width}x{height}",
            safe_cell.x,
            safe_cell.y
        );
        Self::random_helper(width, height, mine_count, &[safe_cell], shuffle)
    }

    fn populate_random_mines(
        field: &mut [MineOrCount],
        width: u32,
        mine_count: u32,
        reserved_points: &[Point],
        mut shuffle: impl FnMut(&mut [i8]),
    ) {
        let len = field.len();
        let end_shuffle = len - reserved_points.len();
        assert!(
            mine_count as usize <= end_shuffle,
            "Too many mines for reserved region"
        );
        field[..mine_count as usize].fill(MineOrCount::MINE);
        field[mine_count as usize..].fill(MineOrCount::UNCOMPUTED_SAFE);

        let ptr = field.as_mut_ptr() as *mut i8;
        // SAFETY:
        // 1. `MineOrCount` is `#[repr(transparent)]` over `i8`, guaranteeing identical memory
        //    layout, size, and alignment.
        // 2. `ptr` is non-null and valid for writes up to `end_shuffle` elements (`end_shuffle <=
        //    field.len()`).
        // 3. No other references to `field` exist while `bytes` is borrowed by `shuffle`.
        let bytes = unsafe { slice::from_raw_parts_mut(ptr, end_shuffle) };
        shuffle(bytes);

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
                field.swap(slot, idx);
                slot += 1;
            }
        }
    }

    /// Places `mine_count` mines randomly across a `width` × `height` board while keeping all
    /// `reserved_points` free of mines.
    fn random_helper(
        width: u32,
        height: u32,
        mine_count: u32,
        reserved_points: &[Point],
        shuffle: impl FnMut(&mut [i8]),
    ) -> Self {
        let len = width as usize * height as usize;
        let mut field = vec![MineOrCount::UNCOMPUTED_SAFE; len];
        Self::populate_random_mines(&mut field, width, mine_count, reserved_points, shuffle);

        Self {
            mines: field,
            field: MineField::with_mine_count(width, height, mine_count).unwrap(),
            expand: ExpandScratch::default(),
        }
    }

    /// Accumulates neighbor mine counts across `field` and initializes the [`FieldBuilder`].
    fn from_vec(width: u32, height: u32, mut field: Vec<MineOrCount>) -> Self {
        assert_eq!(width as usize * height as usize, field.len());

        let mut mine_count = 0;

        for idx in 0..field.len() {
            if field[idx].is_mine() {
                mine_count += 1;
                let pt = coordinates(idx as u32, width);
                for dir in DirectionSet::all_neighbors(pt, width, height) {
                    let idx = cell_idx(pt.neighbor(dir), width) as usize;
                    if field[idx] != MineOrCount::MINE {
                        field[idx] = MineOrCount(field[idx].count() + 1);
                    }
                }
            }
        }

        Self {
            mines: field,
            field: MineField::with_mine_count(width, height, mine_count).unwrap(),
            expand: ExpandScratch::default(),
        }
    }

    /// Returns a mutable reference to the underlying [`MineField`].
    pub fn mine_field(&mut self) -> &mut MineField {
        &mut self.field
    }

    /// Consumes the builder and returns the underlying [`MineField`].
    pub fn into_mine_field(self) -> MineField {
        self.field
    }

    fn ground_truth_at(&self, idx: usize) -> MineOrCount {
        let val = self.mines[idx];
        if val != MineOrCount::UNCOMPUTED_SAFE {
            return val;
        }
        let width = self.field.width();
        let height = self.field.height();
        let pt = coordinates(idx as u32, width);
        let mut count = 0i8;
        for dir in DirectionSet::all_neighbors(pt, width, height) {
            if self.mines[cell_idx(pt.neighbor(dir), width) as usize].is_mine() {
                count += 1;
            }
        }
        MineOrCount(count)
    }

    fn ground_truth_at_mut(&mut self, idx: usize) -> MineOrCount {
        let val = self.mines[idx];
        if val != MineOrCount::UNCOMPUTED_SAFE {
            return val;
        }
        let computed = self.ground_truth_at(idx);
        self.mines[idx] = computed;
        computed
    }

    /// Returns the ground-truth [`UserCellValue`] at `point`.
    #[track_caller]
    pub fn cell_value(&self, point: Point) -> UserCellValue {
        assert!(
            point.x < self.field.width() && point.y < self.field.height(),
            "point ({}, {}) is out of bounds for {}x{}",
            point.x,
            point.y,
            self.field.width(),
            self.field.height()
        );
        self.ground_truth_at((point.x + point.y * self.field.width()) as usize)
            .into()
    }

    /// Reveals the ground-truth values at `points` on the underlying [`MineField`] and runs a
    /// solver pass.
    pub fn expose_points(&mut self, points: impl IntoIterator<Item = Point>) -> &mut Self {
        let width = self.field.width();
        let Self { mines, field, .. } = self;
        let height = field.height();
        field
            .set_cells(points.into_iter().map(|point| {
                let idx = (point.x + point.y * width) as usize;
                let val = if mines[idx] != MineOrCount::UNCOMPUTED_SAFE {
                    mines[idx]
                } else {
                    let mut count = 0i8;
                    for dir in DirectionSet::all_neighbors(point, width, height) {
                        if mines[cell_idx(point.neighbor(dir), width) as usize].is_mine() {
                            count += 1;
                        }
                    }
                    let computed = MineOrCount(count);
                    mines[idx] = computed;
                    computed
                };
                UserCell {
                    point,
                    value: val.into(),
                }
            }))
            .unwrap();
        self
    }

    /// Reveals `points` on the underlying [`MineField`] and recursively flood-fills any revealed
    /// `0`-count cells to expose their entire connected zero-region and its adjacent clue boundary.
    pub fn expand_points(&mut self, points: impl IntoIterator<Item = Point>) -> &mut Self {
        let width = self.field.width();
        let height = self.field.height();
        let len = self.mines.len();
        self.expand.prepare(len);
        let epoch = self.expand.epoch;

        for pt in points {
            let idx = (pt.x + pt.y * width) as usize;
            if self.expand.visited_epoch[idx] != epoch {
                self.expand.visited_epoch[idx] = epoch;
                self.expand.all_pts.push(pt);
                if self.ground_truth_at_mut(idx).count() == 0 {
                    self.expand.zero_queue.push(pt);
                }
            }
        }
        while let Some(pt) = self.expand.zero_queue.pop() {
            for dir in DirectionSet::all_neighbors(pt, width, height) {
                let n_pt = pt.neighbor(dir);
                let n_idx = (n_pt.x + n_pt.y * width) as usize;
                if self.expand.visited_epoch[n_idx] != epoch {
                    self.expand.visited_epoch[n_idx] = epoch;
                    self.expand.all_pts.push(n_pt);
                    if self.ground_truth_at_mut(n_idx).count() == 0 {
                        self.expand.zero_queue.push(n_pt);
                    }
                }
            }
        }

        let Self {
            mines,
            field,
            expand,
        } = self;
        field
            .set_cells(expand.all_pts.iter().map(|&point| UserCell {
                point,
                value: mines[(point.x + point.y * width) as usize].into(),
            }))
            .unwrap();
        self
    }

    /// Returns the safest unknown, non-mine cell on the active frontier (lowest calculated mine
    /// probability first when [`MineField::solve`] has been run, or row-major order otherwise).
    ///
    /// Returns `None` if no active frontier cells remain.
    pub fn safe_frontier_hint(&self) -> Option<Point> {
        let width = self.field.width();
        self.field
            .frontier_cells()
            .find(|fc| self.mines[(fc.point.x + fc.point.y * width) as usize] != MineOrCount::MINE)
            .map(|fc| fc.point)
    }
}

impl Display for FieldBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut idx = 0;
        for _ in 0..self.field.height() {
            for _ in 0..self.field.width() {
                match self.mines[idx] {
                    MineOrCount::MINE => write!(f, "*"),
                    _ => write!(f, "."),
                }?;
                idx += 1;
            }
            writeln!(f)?;
        }
        for _ in 0..self.field.width() {
            write!(f, "=")?;
        }
        writeln!(f)?;

        Display::fmt(&self.field, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::cell::CellType;
    #[cfg(any(debug_assertions, feature = "debug-playthrough"))]
    use crate::solver::display::ColoredMineField;
    use crate::solver::metrics::{AggregatedMetrics, Counter, GameOutcome};
    use rand::{Rng, RngExt, SeedableRng, rng, rngs::StdRng, seq::SliceRandom};

    fn shuffle(rng: &mut impl Rng) -> impl FnMut(&mut [i8]) {
        |cells| cells.shuffle(rng)
    }

    #[test]
    fn test_field_builder_from_points_and_expose_cells() {
        // 3x2 board with mines at (0, 0) and (2, 1)
        let mut builder =
            FieldBuilder::from_points(3, 2, [Point { x: 0, y: 0 }, Point { x: 2, y: 1 }]);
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
    fn test_field_builder_from_spec_and_high_counts() {
        // 3x3 board with 8 mines surrounding center (1, 1), verifying '8' and mine specifier '*'
        let mut builder = FieldBuilder::from_spec(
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
        let mut builder7 = FieldBuilder::from_spec(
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
    fn test_field_builder_from_spec_mismatched_count_panics() {
        // (0, 0) only has 1 adjacent mine at (1, 0), so specifying '2' must panic
        FieldBuilder::from_spec("2*.");
    }

    #[test]
    fn test_field_builder_expand_cells_flood_fill() {
        // 4x3 board with a single mine at bottom-right (3, 2):
        // Ground-truth counts:
        // (0,0)=0  (1,0)=0  (2,0)=0  (3,0)=0
        // (0,1)=0  (1,1)=0  (2,1)=1  (3,1)=1
        // (0,2)=0  (1,2)=0  (2,2)=1  (3,2)=*
        let mut builder = FieldBuilder::from_spec(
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

        // Expanding from (0, 0) flood-fills all 0-cells and their adjacent clue boundary,
        // leaving only (3, 2) unexposed (and inferred as Mine by the solver!)
        builder.expand_points([Point { x: 0, y: 0 }]);
        let field = builder.into_mine_field();
        for y in 0..3 {
            for x in 0..4 {
                let pt = Point { x, y };
                if pt == (Point { x: 3, y: 2 }) {
                    assert_eq!(field.cell(pt).value, UserCellValue::Unknown);
                    assert_eq!(field.flagged_cells().collect::<Vec<Point>>(), vec![pt]);
                } else {
                    assert!(matches!(field.cell(pt).value, UserCellValue::Opened(_)));
                }
            }
        }
    }

    #[test]
    fn test_field_builder_random_and_zero_region() {
        let random_builder = FieldBuilder::random(6, 5, 7, shuffle(&mut rng()));
        assert_eq!(random_builder.field.width(), 6);
        assert_eq!(random_builder.field.height(), 5);
        assert_eq!(random_builder.field.mine_count(), Some(7));
        let actual_mines = random_builder
            .mines
            .iter()
            .filter(|&&v| v == MineOrCount::MINE)
            .count();
        assert_eq!(actual_mines, 7);

        let zero_pt = Point { x: 2, y: 2 };
        let mut zero_builder =
            FieldBuilder::random_with_zero_region(6, 5, 10, zero_pt, shuffle(&mut rng()));
        zero_builder.expand_points([zero_pt]);
        let field = zero_builder.into_mine_field();
        assert_eq!(field.cell(zero_pt).value, UserCellValue::Opened(0));
        for dir in DirectionSet::all_neighbors(zero_pt, 6, 5) {
            assert!(matches!(
                field.cells[field.cell_idx(zero_pt.neighbor(dir))]
                    .value
                    .cell_type(),
                CellType::Opened
            ));
        }
    }

    #[test]
    fn test_field_builder_from_spec_two_part() {
        let mut builder = FieldBuilder::from_spec(
            "*...
             ....
             ...*
             ====
             .1..
             ....
             ..1.",
        );

        assert_eq!(builder.field.width(), 4);
        assert_eq!(builder.field.height(), 3);
        assert_eq!(builder.field.mine_count(), Some(2));

        // Ground-truth check
        assert_eq!(builder.mines[0], MineOrCount::MINE); // (0, 0)
        assert_eq!(builder.mines[1].count(), 1); // (1, 0) has 1 neighbor mine at (0, 0)
        assert_eq!(builder.mines[11], MineOrCount::MINE); // (3, 2)
        assert_eq!(builder.mines[10].count(), 1); // (2, 2) has 1 neighbor mine at (3, 2)

        // Underlying MineField state check: pre-revealed cells from lower spec
        assert_eq!(
            builder.field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            builder.field.cell(Point { x: 2, y: 2 }).value,
            UserCellValue::Opened(1)
        );
        assert_eq!(
            builder.field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            builder.field.cell(Point { x: 3, y: 2 }).value,
            UserCellValue::Unknown
        );

        // Exposing remaining cells verifies ground-truth consistency
        builder.expose_points([Point { x: 1, y: 1 }]);
        assert_eq!(
            builder.field.cell(Point { x: 1, y: 1 }).value,
            UserCellValue::Opened(1)
        );
    }

    #[test]
    fn test_field_builder_from_spec_display_round_trip() {
        let mut builder = FieldBuilder::from_spec(
            "*..
             ...
             ..*
             ===
             .1.
             ...
             ...",
        );
        // Expose a cell to create a richer state with safe and inferred cells
        builder.expand_points([Point { x: 0, y: 1 }]);

        let displayed = builder.to_string();
        // The display output should contain ground-truth mines, the '===' separator, and field
        // cells
        assert!(displayed.contains("==="));

        let round_tripped = FieldBuilder::from_spec(&displayed);
        assert_eq!(round_tripped.field.width(), builder.field.width());
        assert_eq!(round_tripped.field.height(), builder.field.height());
        assert_eq!(round_tripped.field.mine_count(), builder.field.mine_count());
        assert_eq!(round_tripped.mines, builder.mines);

        for y in 0..builder.field.height() {
            for x in 0..builder.field.width() {
                let pt = Point { x, y };
                assert_eq!(round_tripped.field.cell(pt), builder.field.cell(pt));
            }
        }
        assert_eq!(round_tripped.to_string(), displayed);
    }

    #[test]
    fn test_field_builder_from_spec_various_separators_and_inferred_markers() {
        // Test with different separator lengths (e.g. single '=' or long '========')
        let builder_short_sep = FieldBuilder::from_spec(
            "*.*
             ...
             =
             .2.
             ...",
        );
        assert_eq!(builder_short_sep.field.mine_count(), Some(2));
        assert_eq!(
            builder_short_sep.field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Opened(2)
        );

        // Test with inferred display characters ('x' and '#') in the lower spec
        let builder_inferred = FieldBuilder::from_spec(
            "*..
             ...
             ==========
             x#.
             ...",
        );
        assert_eq!(builder_inferred.field.mine_count(), Some(1));
        // 'x' and '#' are parsed as Unknown, leaving them available for solver re-inference
        assert_eq!(
            builder_inferred.field.cell(Point { x: 0, y: 0 }).value,
            UserCellValue::Unknown
        );
        assert_eq!(
            builder_inferred.field.cell(Point { x: 1, y: 0 }).value,
            UserCellValue::Unknown
        );
    }

    #[test]
    fn test_field_builder_from_spec_single_part_preserves_unrevealed() {
        // Without an '=' separator line, all cells in the underlying MineField remain Unknown
        let builder = FieldBuilder::from_spec(
            "*..
             .*.
             ..*",
        );
        assert_eq!(builder.field.width(), 3);
        assert_eq!(builder.field.height(), 3);
        assert_eq!(builder.field.mine_count(), Some(3));
        for y in 0..3 {
            for x in 0..3 {
                assert_eq!(
                    builder.field.cell(Point { x, y }).value,
                    UserCellValue::Unknown
                );
            }
        }
    }

    fn validate_incremental_field(
        inc_field: &MineField,
        validation_metrics: &mut AggregatedMetrics,
    ) {
        let mut inc_partitioned = inc_field.clone();
        inc_partitioned.partition();
        let mut fresh_field = inc_field.rebuild_from_scratch();
        fresh_field.partition();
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

    fn safe_hint(builder: &FieldBuilder) -> Option<Point> {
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
        assert!(frontier_only.solve());
        assert_eq!(frontier_only.exterior_cells().next(), None);
        assert_ne!(
            frontier_only.frontier_cells().next().map(|f| f.point),
            Some(Point::new(0, 0))
        );
        assert_eq!(
            best_guess(&frontier_only),
            frontier_only.frontier_cells().next().map(|f| f.point)
        );

        // 2) Exterior beats frontier: 4x2 with `2` at (0,0) and 2 mines? No, with 3 mines:
        // Frontier touching (0,0)=2 has 2/3 ≈ 0.67 probability; exterior has 1/4 = 0.25.
        let mut ext_safer = MineField::with_mine_count(4, 2, 3).unwrap();
        ext_safer.update("2");
        assert!(ext_safer.solve());
        assert_eq!(best_guess(&ext_safer), Some(Point::new(2, 0)));

        // 3) Frontier beats exterior: 4x2 with `1` at (0,0) and 4 mines:
        // Frontier has 1/3 ≈ 0.33 probability; exterior has 3/4 = 0.75.
        let mut frontier_safer = MineField::with_mine_count(4, 2, 4).unwrap();
        frontier_safer.update("1");
        assert!(frontier_safer.solve());
        assert_eq!(best_guess(&frontier_safer), Some(Point::new(1, 0)));

        // 4) Empty frontier with exterior remaining: picks first exterior cell.
        let mut empty_frontier = MineField::with_mine_count(3, 1, 1).unwrap();
        assert!(empty_frontier.solve());
        assert_eq!(best_guess(&empty_frontier), Some(Point::new(0, 0)));
    }

    #[test]
    fn test_field_builder_random_zero_and_max_mines() {
        let zero_mines = FieldBuilder::random(4, 4, 0, shuffle(&mut StdRng::seed_from_u64(1)));
        assert_eq!(zero_mines.field.mine_count(), Some(0));
        assert!(zero_mines.mines.iter().all(|m| !m.is_mine()));

        let max_mines = FieldBuilder::random_with_zero_region(
            4,
            4,
            16 - 9,
            Point { x: 1, y: 1 },
            shuffle(&mut StdRng::seed_from_u64(2)),
        );
        assert_eq!(max_mines.field.mine_count(), Some(7));
    }

    #[test]
    fn test_deterministic_incremental_matches_fresh_rebuild() {
        let mut validation_metrics = AggregatedMetrics::default();
        for seed in 0..10u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let width = 12;
            let height = 10;
            let start_pt = Point {
                x: rng.random_range(0..width),
                y: rng.random_range(0..height),
            };
            let mut builder = FieldBuilder::random_with_zero_region(
                width,
                height,
                22,
                start_pt,
                shuffle(&mut rng),
            );
            builder.expand_points([start_pt]);
            validate_incremental_field(&builder.field, &mut validation_metrics);

            // Step through incremental playthrough, validating against rebuild_from_scratch at each
            // step
            for _ in 0..40 {
                let inferred: Vec<_> = builder.field.cleared_cells().collect();
                if !inferred.is_empty() {
                    builder.expand_points(inferred);
                } else if let Some(pt) = builder.safe_frontier_hint() {
                    builder.expand_points([pt]);
                } else {
                    break;
                }
                validate_incremental_field(&builder.field, &mut validation_metrics);
            }

            // Also test breaking reversion updates against rebuild_from_scratch
            let revert_pts: Vec<_> = builder
                .field
                .cells()
                .filter(|c| c.cell.value != UserCellValue::Unknown)
                .take(4)
                .map(|c| UserCell {
                    point: c.cell.point,
                    value: UserCellValue::Unknown,
                })
                .collect();
            if !revert_pts.is_empty() {
                builder.field.set_cells(revert_pts).unwrap();
                validate_incremental_field(&builder.field, &mut validation_metrics);
            }
        }
    }

    #[test]
    fn test_from_points_out_of_bounds_panics() {
        let res = std::panic::catch_unwind(|| {
            FieldBuilder::from_points(2, 2, [Point { x: 2, y: 0 }]);
        });
        assert!(res.is_err());

        let res_y = std::panic::catch_unwind(|| {
            FieldBuilder::from_points(2, 2, [Point { x: 0, y: 2 }]);
        });
        assert!(res_y.is_err());
    }

    #[test]
    fn test_safe_frontier_hint_returns_safe_unknown_in_partition() {
        // 3x2 board with mine at (2, 1), safe unknown frontier at {(0, 1), (1, 1), (2, 0)}
        let mut builder = FieldBuilder::from_spec(
            "...
             ..*",
        );
        builder.expose_points([Point { x: 0, y: 0 }, Point { x: 1, y: 0 }]);
        assert!(builder.field.frontier_cells().next().is_some());

        let hint = builder
            .safe_frontier_hint()
            .expect("frontier has safe unknown cells");
        assert_ne!(hint, Point { x: 2, y: 1 });
        assert_eq!(builder.field.cell(hint).value, UserCellValue::Unknown);

        // Once no partitions remain, safe_frontier_hint returns None
        let mut solved_builder = FieldBuilder::from_spec("...");
        solved_builder.expose_points([Point { x: 0, y: 0 }]);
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
        let mut builder = match start_mode {
            StartMode::RandomZeroRegion => FieldBuilder::random_with_zero_region(
                width,
                height,
                mine_count,
                start_pt,
                shuffle(rng),
            ),
            StartMode::SafeCorner | StartMode::RandomSafeCell => {
                FieldBuilder::random_with_safe_cell(
                    width,
                    height,
                    mine_count,
                    start_pt,
                    shuffle(rng),
                )
            }
        };
        builder.expand_points([start_pt]);

        let mut lost = false;
        let mut loop_count = 0;
        loop {
            if builder.field.is_won() {
                if !lost {
                    builder.field.metrics.set_outcome(GameOutcome::Won);
                }
                break;
            }
            #[cfg(feature = "debug-playthrough")]
            {
                // DetailMineField::eprintln(&builder.field);
                ColoredMineField::eprintln(&builder.field);
            }
            let mut inferred: Vec<_> = builder.field.cleared_cells().collect();
            if inferred.is_empty() {
                if builder.field.solve_until_cleared() {
                    inferred = builder.field.cleared_cells().collect();
                } else {
                    builder.field.solve();
                    inferred = builder.field.cleared_cells().collect();
                }
                #[cfg(feature = "debug-playthrough")]
                if !inferred.is_empty() {
                    // DetailMineField::eprintln(&builder.field);
                    ColoredMineField::eprintln(&builder.field);
                }
            }
            if inferred.is_empty() {
                if let Some(mut pt) = best_guess(&builder.field) {
                    builder.field.metrics.inc(Counter::HintsNeeded);
                    if builder.cell_value(pt) == UserCellValue::Mine {
                        lost = true;
                        builder.field.metrics.set_outcome(GameOutcome::Lost);
                        if !continue_after_loss {
                            break;
                        }
                        let Some(hint_pt) = safe_hint(&builder) else {
                            break;
                        };
                        pt = hint_pt;
                    }
                    let idx = builder.field.cell_idx(pt);
                    assert_eq!(builder.field.cells[idx].value, CellValue::UNKNOWN);
                    builder.expand_points([pt]);
                    assert_ne!(builder.field.cells[idx].value, CellValue::UNKNOWN);
                } else {
                    if !lost {
                        builder.field.metrics.set_outcome(GameOutcome::Won);
                    }
                    break;
                }
            } else {
                for &p in inferred.iter() {
                    assert_eq!(
                        builder.field.cells[builder.field.cell_idx(p)].value,
                        CellValue::CLEARED
                    );
                }
                builder.expand_points(inferred);
            }

            // compare against a fresh (non incremental) MineField
            // validate_incremental_field(&builder.field, _validation_metrics);

            loop_count += 1;
            if loop_count >= width * height {
                panic!("Loop count exceeded limit: {loop_count}");
            }
        }
        metrics.apply_metrics(&builder.field.metrics);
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
            for seed in 0..10u64 {
                test_single_random_incremental_play_through(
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
        for seed in 0..25u64 {
            test_single_random_incremental_play_through(
                stop_cfg,
                &mut stop_on_loss,
                &mut validation,
                &mut StdRng::seed_from_u64(seed),
            );
            test_single_random_incremental_play_through(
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
            let builder = FieldBuilder::random_with_safe_cell(
                4,
                4,
                15,
                safe_corner,
                shuffle(&mut StdRng::seed_from_u64(seed)),
            );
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
        for _ in 0..warmup_count {
            let seed = rng.next_u64();
            test_single_random_incremental_play_through(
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
        let mut builder =
            FieldBuilder::random_with_zero_region(width, height, mine_count, start_pt, shuffle(rng));
        builder.expand_points([start_pt]);

        let max_steps = (width * height) as usize;
        for _ in 0..max_steps {
            if builder.field.is_won() {
                builder.field.metrics.set_outcome(GameOutcome::Won);
                metrics.apply_metrics(&builder.field.metrics);
                return true;
            }

            let mut inferred: Vec<_> = builder.field.cleared_cells().collect();
            if inferred.is_empty() {
                if builder.field.solve_until_cleared() {
                    inferred = builder.field.cleared_cells().collect();
                }
            }
            if inferred.is_empty() {
                builder.field.metrics.inc(Counter::HintsNeeded);
                builder.field.metrics.set_outcome(GameOutcome::Lost);
                metrics.apply_metrics(&builder.field.metrics);
                return false;
            }

            builder.expand_points(inferred);
        }

        unreachable!("no-guess playthrough exceeded board area")
    }

    #[test]
    #[ignore]
    fn hunt_test() {
        let rng = &mut rng();
        let (width, height, mine_count) = (30, 16, 99);

        let mut warmup_metrics = AggregatedMetrics::default();
        for _ in 0..200 {
            let seed = rng.next_u64();
            hunt_single_no_guess_board(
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
        let mut builder = FieldBuilder::random_with_zero_region(
            10,
            8,
            15,
            Point { x: 0, y: 0 },
            shuffle(&mut rng),
        );
        builder.expand_points([Point { x: 0, y: 0 }]);
        assert!(builder.mine_field().opened_count() > 0);

        // Reset with different mine count and interior start point; verify zero region and fresh solve.
        let start = Point { x: 5, y: 4 };
        builder.reset_random_with_zero_region(10, 8, 20, start, shuffle(&mut rng));
        assert_eq!(builder.mine_field().opened_count(), 0);
        assert_eq!(builder.mine_field().mine_count(), Some(20));
        assert_eq!(builder.cell_value(start), UserCellValue::Opened(0));

        builder.expand_points([start]);
        assert!(builder.mine_field().opened_count() > 0);

        let mut fresh = MineField::with_mine_count(10, 8, 20).unwrap();
        let revealed: Vec<_> = builder
            .mine_field()
            .cells()
            .filter(|c| c.cell.value != UserCellValue::Unknown)
            .map(|c| c.cell)
            .collect();
        fresh.set_cells(revealed).unwrap();
        fresh.solve_until_cleared();
        builder.mine_field().solve_until_cleared();

        let mut actual_cleared: Vec<_> = builder.mine_field().cleared_cells().collect();
        let mut expected_cleared: Vec<_> = fresh.cleared_cells().collect();
        actual_cleared.sort_unstable();
        expected_cleared.sort_unstable();
        assert_eq!(actual_cleared, expected_cleared);
    }
}
