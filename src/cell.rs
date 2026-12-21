//! Cell data structures representing both external user-facing board state
//! ([`api::Cell`], [`api::CellValue`], [`api::InferredValue`], [`api::BoardCell`]) and internal
//! cell representations.

use std::{
    cmp::Ordering,
    fmt::{self, Display, Formatter},
    ops::{Index, IndexMut},
};

use crate::{
    Dimensions,
    bitset::BitSetIterator,
    effort,
    grid::{BitBoardIdx, DirectionSet, Point},
};

/// Returns the `(x, y)` [`Point`] for linear cell index `idx` in a grid of width `width`.
/// This is the inverse of [`cell_idx`].
pub(crate) fn coordinates(idx: u32, width: u32) -> Point {
    Point::from_index(idx, width)
}

/// Returns the linear cell index for coordinate `p` in a grid of width `width`.
/// This is the inverse of [`coordinates`].
pub(crate) fn cell_idx(p: Point, width: u32) -> u32 {
    p.to_index(width)
}

pub(crate) mod api {
    use std::fmt::{self, Display, Formatter};

    use crate::grid::Point;

    /// A single cell on the Minesweeper board, pairing its [`Point`] coordinates with its
    /// [`CellValue`].
    #[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
    pub struct Cell {
        /// Grid coordinates of the cell.
        pub point: Point,
        /// Current state/value of the cell.
        pub value: CellValue,
    }

    impl Cell {
        /// Creates a new [`Cell`] at `point` initialized to [`CellValue::Unknown`].
        #[inline]
        pub const fn new(point: Point) -> Cell {
            Cell {
                point,
                value: CellValue::Unknown,
            }
        }

        /// Creates a new [`Cell`] at `point` with [`CellValue::Opened(count)`](CellValue::Opened).
        #[inline]
        pub const fn opened(point: Point, count: u8) -> Cell {
            Cell {
                point,
                value: CellValue::Opened(count),
            }
        }

        /// Creates a new [`Cell`] at `point` with [`CellValue::Mine`].
        #[inline]
        pub const fn mine(point: Point) -> Cell {
            Cell {
                point,
                value: CellValue::Mine,
            }
        }

        /// Creates a new [`Cell`] at `point` with [`CellValue::Unknown`].
        #[inline]
        pub const fn unknown(point: Point) -> Cell {
            Cell {
                point,
                value: CellValue::Unknown,
            }
        }
    }

    impl Display for Cell {
        fn fmt(&self, f: &mut Formatter) -> fmt::Result {
            write!(f, "{}: {}", self.point, self.value)
        }
    }

    /// The state of a single cell on the Minesweeper board.
    #[derive(Debug, Default, Hash, Clone, Copy, PartialEq, Eq)]
    pub enum CellValue {
        /// The cell has not been revealed or flagged.
        #[default]
        Unknown,
        /// The cell is an interior wall
        Wall,
        /// The cell contains a mine.
        Mine,
        /// The cell is revealed and has the given number of adjacent mines (`0..=8`).
        Opened(u8),
    }

    impl Display for CellValue {
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            match self {
                CellValue::Unknown => write!(f, "Unknown"),
                CellValue::Wall => write!(f, "Wall"),
                CellValue::Mine => write!(f, "MINE"),
                CellValue::Opened(c) => write!(f, "{c}"),
            }
        }
    }

    /// Human-oriented difficulty tier for a Minesweeper deduction.
    ///
    /// Every cell inferred safe or mine is labeled with the [`DifficultyLevel`] that produced it
    /// (stored in [`InferredValue`] and tallied in [`InferenceStats`]). When
    /// [`LevelGranularity::Fast`] is active (the default), complex multi-clue and contradiction
    /// deductions are grouped under [`DifficultyLevel::Complex`]; [`LevelGranularity::Detailed`]
    /// further splits out 3-clue [`DifficultyLevel::TripleLinear`],
    /// [`DifficultyLevel::TripleCoupled`], and 1-step [`DifficultyLevel::Contradiction`] patterns
    /// (along with any triggered `Basic`/`Pair` cascades).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    #[repr(u8)]
    #[non_exhaustive]
    pub enum DifficultyLevel {
        /// Single-clue deductions where all remaining unknown neighbors are forced mines or safe.
        Basic = 1,
        /// Pairwise deductions across two overlapping opened clues sharing at least two unknown
        /// neighbors.
        Pair = 2,
        /// Endgame `mine_count` deductions when every frontier component has a fixed number of
        /// mines and the remaining exterior cells are either all safe or all mines.
        EndgameMineCount = 3,
        /// Three-clue additive subset deductions (`C - S1 - S2`) hitting a boundary limit.
        TripleLinear = 4,
        /// Three-clue coupled deductions (such as 3-cycles or parity constraints) not reducible
        /// to `C - S1 - S2`.
        TripleCoupled = 5,
        /// Partition-coupled global deductions that require combining total board `mine_count`
        /// with unsolved frontier partitions.
        MineCount = 6,
        /// Deductions proved by 1-step contradiction: assuming the opposite value and
        /// propagating [`DifficultyLevel::Basic`] and [`DifficultyLevel::Pair`] hits a
        /// contradiction.
        Contradiction = 7,
        /// Deep multi-clue (4+ clues) deductions, as well as unsplit complex deductions under
        /// [`LevelGranularity::Fast`].
        Complex = 8,
    }

    impl DifficultyLevel {
        pub(crate) const COUNT: usize = 8;
        pub(crate) const ALL: [Self; Self::COUNT] = [
            Self::Basic,
            Self::Pair,
            Self::EndgameMineCount,
            Self::TripleLinear,
            Self::TripleCoupled,
            Self::MineCount,
            Self::Contradiction,
            Self::Complex,
        ];

        #[inline]
        pub(crate) const fn index(self) -> usize {
            (self as u8 - 1) as usize
        }
    }

    /// Controls how finely complex deductions are attributed into [`DifficultyLevel`] tiers.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    #[non_exhaustive]
    pub enum LevelGranularity {
        /// Fast difficulty attribution: labels [`DifficultyLevel::Basic`],
        /// [`DifficultyLevel::Pair`], [`DifficultyLevel::EndgameMineCount`], and
        /// [`DifficultyLevel::MineCount`], grouping all other multi-clue deductions into
        /// [`DifficultyLevel::Complex`].
        ///
        /// Because [`DifficultyLevel::TripleLinear`], [`DifficultyLevel::TripleCoupled`],
        /// [`DifficultyLevel::Contradiction`], and 4+ clue [`DifficultyLevel::Complex`] patterns
        /// are collapsed into a single tier, [`InferenceStats::difficulty_score`] is less accurate
        /// in `Fast` mode (scoring `Complex` waves with a blended weight rather than per-tier
        /// weights).
        #[default]
        Fast,
        /// Classifies [`DifficultyLevel::TripleLinear`], [`DifficultyLevel::TripleCoupled`], and
        /// 1-step [`DifficultyLevel::Contradiction`] patterns (and any cascades they unlock) out
        /// of [`DifficultyLevel::Complex`].
        Detailed,
    }

    /// Per-[`DifficultyLevel`] accounting of deductions made over a
    /// [`MineField`](crate::MineField)'s lifetime.
    ///
    /// Counts are recorded when unknown cells are newly inferred, preserved when confirmed by user
    /// reveals, and decremented if stale inferences are invalidated by inconsistent edits.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    pub struct InferenceStats {
        pub(crate) safe_by_level: [u32; DifficultyLevel::COUNT],
        pub(crate) mine_by_level: [u32; DifficultyLevel::COUNT],
        pub(crate) waves_by_level: [u32; DifficultyLevel::COUNT],
        pub(crate) effort_by_level: [u64; DifficultyLevel::COUNT],
        pub(crate) used_fast_complex: bool,
    }

    impl InferenceStats {
        /// Number of safe cell inferences made at `level`.
        #[inline]
        pub const fn safe_count(&self, level: DifficultyLevel) -> u32 {
            self.safe_by_level[level.index()]
        }

        /// Number of mine inferences made at `level`.
        #[inline]
        pub const fn mine_count(&self, level: DifficultyLevel) -> u32 {
            self.mine_by_level[level.index()]
        }

        /// Total inferences (safe + mine) made at `level`.
        #[inline]
        pub const fn count(&self, level: DifficultyLevel) -> u32 {
            self.safe_by_level[level.index()] + self.mine_by_level[level.index()]
        }

        /// Total safe cell inferences across all difficulty levels.
        #[inline]
        pub const fn total_safe(&self) -> u32 {
            let mut sum = 0;
            let mut i = 0;
            while i < self.safe_by_level.len() {
                sum += self.safe_by_level[i];
                i += 1;
            }
            sum
        }

        /// Total mine inferences across all difficulty levels.
        #[inline]
        pub const fn total_mines(&self) -> u32 {
            let mut sum = 0;
            let mut i = 0;
            while i < self.mine_by_level.len() {
                sum += self.mine_by_level[i];
                i += 1;
            }
            sum
        }

        /// Total inferences across all difficulty levels.
        #[inline]
        pub const fn total(&self) -> u32 {
            self.total_safe() + self.total_mines()
        }

        /// Number of solver escalation waves that produced at least one deduction at `level`.
        #[inline]
        pub const fn wave_count(&self, level: DifficultyLevel) -> u32 {
            self.waves_by_level[level.index()]
        }

        /// Total solver escalation waves across all difficulty levels.
        #[inline]
        pub const fn total_waves(&self) -> u32 {
            let mut sum = 0;
            let mut i = 0;
            while i < self.waves_by_level.len() {
                sum += self.waves_by_level[i];
                i += 1;
            }
            sum
        }

        /// Highest [`DifficultyLevel`] that produced at least one inference, or `None` if no
        /// inferences were recorded.
        #[inline]
        pub fn peak_level(&self) -> Option<DifficultyLevel> {
            DifficultyLevel::ALL
                .into_iter()
                .rev()
                .find(|&level| self.count(level) > 0)
        }

        /// Composite human-effort difficulty score based on non-`Basic` escalation waves weighted
        /// by tier and local pattern complexity, normalized by `20 * sqrt(playable_cells)`.
        ///
        /// Sublinear square-root normalization matches how frontier length (and `Pair` volume)
        /// grows with board size, keeping difficulty scores comparable across Beginner (`9×9`),
        /// Intermediate (`16×16`), Expert (`30×16`), and larger boards.
        ///
        /// Within each tier, waves add effort in hundredths (divided by
        /// `20 * sqrt(playable_cells)` — e.g., `200` on a 100-cell board, `400` on a 400-cell
        /// board, or `~438` on a 480-cell Expert board):
        /// - **`Pair` (`100` base):** linear unreduced pairs stay at `100`; reduction
        ///   (flagged/inferred mines on clues) adds `+35`, corner wraps add `+35`, diagonal
        ///   triangles add `+55` (`190` when reduced, e.g., `T4`), and holes / distance-2 cavities
        ///   add `+65` (`200` when reduced).
        /// - **`EndgameMineCount` (`200` base).**
        /// - **`TripleLinear` (`350` base):** adds `+125` for reduced clues and `+200` for
        ///   non-collinear T-shaped patterns (`675` when both).
        /// - **`TripleCoupled` (`450`), `MineCount` (`500`), `Contradiction` (`700`), `Complex`
        ///   (`1200`):** scales upward (`+100` per extra cell above `2`, capped at `+1000`) when a
        ///   single wave resolves a long dependency chain.
        ///
        /// Each tier's normalized score contribution is also smoothly capped asymptotically
        /// (`cap * raw / (cap + raw)`, with `Pair: 6.0`, `EndgameMineCount: 2.0`,
        /// `TripleLinear: 8.0`, `MineCount: 8.0`, `TripleCoupled: 16.0`, `Contradiction: 18.0`,
        /// `Complex`: uncapped) so repetitive lower-tier density cannot inflate a board into
        /// higher difficulty bands on its own.
        ///
        /// Under [`LevelGranularity::Fast`] (the default), `TripleLinear`, `TripleCoupled`,
        /// `Contradiction`, and 4+ clue `Complex` waves are grouped under
        /// [`DifficultyLevel::Complex`] with a blended `450` base effort. Use
        /// [`LevelGranularity::Detailed`] for full per-tier and pattern-adjusted scoring.
        ///
        /// # Typical Empirical Ranges (`LevelGranularity::Detailed`, No-Guess)
        /// - **Beginner (`9×9/10`):** mean `0.69`, median `0.00`, p75 `0.67`, p90 `2.62`, p99
        ///   `5.36`.
        /// - **Intermediate (`16×16/40`):** mean `1.18`, median `0.65`, p75 `1.93`, p90 `3.06`, p99
        ///   `5.73`.
        /// - **Expert (`30×16/99`):** mean `3.45`, median `3.28`, p75 `4.33`, p90 `5.67`, p95
        ///   `6.56`, p99 `8.48`, p99.9 `11.20`, p99.99 `14.43`.
        /// - **Large (`24×30/151`):** mean `3.71`, median `3.57`, p75 `4.55`, p90 `5.80`, p99
        ///   `8.55`.
        ///
        /// # Rule-of-Thumb Difficulty Bands (Score Guide)
        /// For UI labels or
        /// [`HuntCriteria::with_difficulty_score`](crate::HuntCriteria::with_difficulty_score)
        /// (note that [`HuntCriteria::trivial`](crate::HuntCriteria::trivial) and
        /// [`HuntCriteria::easy`](crate::HuntCriteria::easy) constrain max deduction tier
        /// directly):
        /// - **Trivial (`0.0`):** `Basic`-only logic (`HuntCriteria::trivial()`).
        /// - **Easy (`0.0..=2.0`):** light `Pair` logic (most Beginner/Intermediate boards and the
        ///   easiest ~30% of Expert boards).
        /// - **Medium (`2.0..=6.0`):** moderate `Pair` / corner / hole / triangle density or
        ///   occasional `TripleLinear` / `EndgameMineCount` steps (Expert ~p30–p90).
        /// - **Hard (`6.0..=10.0`):** heavy `Pair` / `TripleLinear` / `MineCount` / `Contradiction`
        ///   deductions (~90th–99.3rd percentile on Expert).
        /// - **Very Hard (`10.0..=16.0`):** multiple hard tiers or `Complex` multi-clue solves
        ///   (~99.3rd–99.98th percentile on Expert).
        /// - **Insane (`>= 16.0`):** extreme multi-tier / `Complex` dependency chains (top ~0.02%
        ///   on Expert; `20.0+` is ~p99.999, while `25.0+` is very rare).
        #[inline]
        pub fn difficulty_score(&self, playable_cells: u32) -> f64 {
            crate::effort::difficulty_score(&self.effort_by_level, playable_cells)
        }

        #[inline]
        pub(crate) fn total_effort_hundredths(&self) -> u64 {
            self.effort_by_level.iter().sum()
        }
    }

    /// What the solver has deduced about a [`CellValue::Unknown`] cell, along with the
    /// [`DifficultyLevel`] that produced it.
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum InferredValue {
        /// Nothing has been deduced.
        #[default]
        None,
        /// The cell is certainly not a mine, deduced at the given [`DifficultyLevel`].
        Safe(DifficultyLevel),
        /// The cell is certainly a mine, deduced at the given [`DifficultyLevel`].
        Mine(DifficultyLevel),
    }

    impl InferredValue {
        /// Returns `true` if nothing has been deduced.
        #[inline]
        pub const fn is_none(self) -> bool {
            matches!(self, Self::None)
        }

        /// Returns `true` if the cell is deduced safe at any [`DifficultyLevel`].
        #[inline]
        pub const fn is_safe(self) -> bool {
            matches!(self, Self::Safe(_))
        }

        /// Returns `true` if the cell is deduced to be a mine at any [`DifficultyLevel`].
        #[inline]
        pub const fn is_mine(self) -> bool {
            matches!(self, Self::Mine(_))
        }

        /// Returns the [`DifficultyLevel`] that produced this inference, or `None` for
        /// [`InferredValue::None`].
        #[inline]
        pub const fn level(self) -> Option<DifficultyLevel> {
            match self {
                Self::None => None,
                Self::Safe(level) | Self::Mine(level) => Some(level),
            }
        }
    }

    /// A cell on the Minesweeper board paired with what the solver has inferred about it.
    ///
    /// `inferred` is only ever non-[`InferredValue::None`] when `value` is
    /// [`CellValue::Unknown`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct BoardCell {
        /// Grid coordinates of the cell.
        pub point: Point,
        /// The visible state supplied by the user.
        pub value: CellValue,
        /// The solver's deduction for this cell.
        pub inferred: InferredValue,
    }

    impl From<BoardCell> for Cell {
        #[inline]
        fn from(cell: BoardCell) -> Self {
            Cell {
                point: cell.point,
                value: cell.value,
            }
        }
    }
}

pub(crate) use api::{
    BoardCell, Cell as UserCell, CellValue as UserCellValue, DifficultyLevel, InferenceStats,
    InferredValue,
};

impl InferenceStats {
    #[inline]
    pub(crate) fn record(&mut self, value: CellValue, level: DifficultyLevel) {
        if value == CellValue::CLEARED {
            self.safe_by_level[level.index()] += 1;
        } else if value == CellValue::INF_MINE {
            self.mine_by_level[level.index()] += 1;
        } else {
            debug_assert!(false, "unexpected inferred CellValue {value}");
        }
    }

    #[inline]
    pub(crate) fn record_safe(&mut self, level: DifficultyLevel) {
        self.safe_by_level[level.index()] += 1;
    }

    #[inline]
    pub(crate) fn record_wave(&mut self, level: DifficultyLevel) {
        self.record_wave_effort(level, effort::base_wave_effort(level));
    }

    #[inline]
    pub(crate) fn record_wave_effort(&mut self, level: DifficultyLevel, effort_hundredths: u64) {
        self.waves_by_level[level.index()] += 1;
        self.effort_by_level[level.index()] += effort_hundredths;
    }

    #[inline]
    pub(crate) fn record_fast_complex_wave(&mut self) {
        self.used_fast_complex = true;
        self.waves_by_level[DifficultyLevel::Complex.index()] += 1;
        self.effort_by_level[DifficultyLevel::Complex.index()] += effort::FAST_COMPLEX_BASE;
    }

    #[inline]
    pub(crate) fn unrecord(&mut self, value: CellValue, level: DifficultyLevel) {
        if value == CellValue::CLEARED {
            self.safe_by_level[level.index()] = self.safe_by_level[level.index()].saturating_sub(1);
        } else if value == CellValue::INF_MINE {
            self.mine_by_level[level.index()] = self.mine_by_level[level.index()].saturating_sub(1);
        }
    }
}

impl BoardCell {
    #[inline]
    pub(crate) fn from_cell_state(
        point: Point,
        value: CellValue,
        inferred_level: Option<DifficultyLevel>,
    ) -> Self {
        let (value, inferred) = value.into_user_state(inferred_level);
        Self {
            point,
            value,
            inferred,
        }
    }
}

#[derive(Debug, Copy, Default, Hash, Clone, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
pub(crate) struct CellIdx(u32);

impl CellIdx {
    pub(crate) fn neighbor_offsets(width: u32) -> [i32; 8] {
        let w = width as i32;
        [-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1]
    }

    pub(crate) fn neighbor_iter<'a>(
        &self,
        offsets: &'a [i32; 8],
        directions: DirectionSet,
    ) -> impl Iterator<Item = CellIdx> + use<'a> {
        let idx = self.0 as i32;
        BitSetIterator(directions.mask()).map(move |i| {
            let index = idx + offsets[i as usize];
            debug_assert!(index >= 0);
            CellIdx(index as u32)
        })
    }

    pub(crate) fn neighbor_dirs_iter<'a>(
        &self,
        offsets: &'a [i32; 8],
        directions: DirectionSet,
    ) -> impl Iterator<Item = (CellIdx, u8)> + use<'a> {
        let idx = self.0 as i32;
        BitSetIterator(directions.mask()).map(move |i| {
            let index = idx + offsets[i as usize];
            debug_assert!(index >= 0);
            (CellIdx(index as u32), i)
        })
    }

    #[inline]
    #[must_use]
    pub(crate) fn val(&self) -> u32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub(crate) fn inc(&self) -> Self {
        Self(self.0 + 1)
    }

    #[inline]
    #[must_use]
    pub(crate) fn offset(&self, offset: i32) -> Self {
        debug_assert!(self.0 as i32 >= -offset);
        Self(self.0.wrapping_add_signed(offset))
    }

    /// Applies an in-place XOR across all 8 neighbor [`NeighborSets`] structs using a
    /// precomputed 16-entry lookup table indexed by the 4-bit [`CellType`] difference (`prev ^
    /// new`).
    ///
    /// Lane `k` (`0..=7`, corresponding to NW..SE) toggles bit `7 - k` in the neighbor because
    /// from that neighbor's point of view, `idx` lies in the opposite compass direction.
    #[inline]
    pub(crate) fn update_neighbors(
        &self,
        cells: &mut [Cell],
        width: u32,
        prev_value: CellValue,
        new_value: CellValue,
    ) {
        // Spread the 4-bit toggle mask across the 4 byte lanes of `NeighborSets`
        // (`unknown`, `opened`, `mines`, `inferred`), shifted to the neighbor's bit position.
        static TOGGLE_MASKS: [[u32; 8]; 16] = const {
            let mut table = [[0u32; 8]; 16];
            let mut bits = 0usize;
            while bits < 16 {
                let spread = ((bits as u32 * 0x204081) & 0x1010101).to_le();
                let mut lane = 0usize;
                while lane < 8 {
                    table[bits][lane] = spread << (7 - lane);
                    lane += 1;
                }
                bits += 1;
            }
            table
        };

        let i = self.0 as usize;
        let width = width as usize;
        let toggle_bits = (prev_value.cell_type().mask() ^ new_value.cell_type().mask()) as usize;
        let masks = TOGGLE_MASKS[toggle_bits];

        // Single contiguous window covering all 8 neighbors around `i` so LLVM proves every
        // neighbor offset is in bounds from a single slice check.
        let start = i
            .checked_sub(width + 1)
            .expect("cell index must not lie in top/left border");
        let window = &mut cells[start..][..2 * width + 3];
        *window[0].neighbors.as_u32_mut() ^= masks[0];
        *window[1].neighbors.as_u32_mut() ^= masks[1];
        *window[2].neighbors.as_u32_mut() ^= masks[2];
        *window[width].neighbors.as_u32_mut() ^= masks[3];
        *window[width + 2].neighbors.as_u32_mut() ^= masks[4];
        *window[2 * width].neighbors.as_u32_mut() ^= masks[5];
        *window[2 * width + 1].neighbors.as_u32_mut() ^= masks[6];
        *window[2 * width + 2].neighbors.as_u32_mut() ^= masks[7];
    }
}

impl From<u32> for CellIdx {
    #[inline]
    fn from(value: u32) -> Self {
        Self(value)
    }
}

impl From<CellIdx> for u32 {
    #[inline]
    fn from(value: CellIdx) -> Self {
        value.0
    }
}

impl From<CellIdx> for usize {
    #[inline]
    fn from(value: CellIdx) -> Self {
        value.0 as usize
    }
}

impl BitBoardIdx {
    /// Given the [`CellIdx`] for the center of the 8×8 [`BitBoard`](super::grid::BitBoard) `(3, 3)`
    /// and the bordered width of the board, returns the [`CellIdx`] for `self`.
    #[inline]
    pub fn cell_idx_from_center(&self, center: CellIdx, width: u32) -> CellIdx {
        let Point { x, y } = Point::from(*self);
        let (x, y) = (x as i32, y as i32);
        let offset = (y - 3) * width as i32 + (x - 3);
        center.offset(offset)
    }
}

impl Display for CellIdx {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Compact (4-bit) internal cell value that packs the user value and any solver inference.
///
/// # Encoding
///
/// | Value | Binary | Meaning | `is_opened()` | `is_safe()` | `is_mine()` | `is_inferred()` | `cell_type()` |
/// | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
/// | `0..=8` | `0000`..`1000` | Open with adjacent mine count (`0` to `8`) | `true` | `true` | `false` | `false` | [`CellType::Opened`] |
/// | `9` | `1001` | Inferred Clear | `false` | `true` | `false` | `true` | [`CellType::Cleared`] |
/// | `10` | `1010` | Interior Wall | `false` | `false` | `false` | `false` | [`CellType::Wall`] |
/// | `12` | `1100` | Unknown | `false` | `false` | `false` | `false` | [`CellType::Unknown`] |
/// | `14` | `1110` | User Mine | `false` | `false` | `true` | `false` | [`CellType::Mine`] |
/// | `15` | `1111` | Inferred Mine (Flag) | `false` | `false` | `true` | `true` | [`CellType::InfMine`] |
///
/// # Invariants & Predicates
///
/// - `is_safe()` (test-only helper): value $\le 9$ (all opened cells `0..=8` and inferred cleared
///   `9`).
/// - [`Self::is_opened`]: value $< 9$ (`0..=8`). Use [`Self::mine_count`] or [`Self::is_opened`] to
///   identify true opened cells.
/// - [`Self::is_mine`]: value $\ge 14$ (user mine `14` and inferred flag `15`).
/// - [`Self::is_wall`]: value $== 10$ ([`Self::WALL`]).
/// - [`Self::is_inferred`]: `value & 0b1001 == 0b1001` (matches only `9` and `15`).
/// - [`Self::cell_type`]: looked up via `(value & 0xf)` in a 16-entry `CELL_TYPES` table.
#[derive(Debug, Default, Hash, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct CellValue(u8);

impl CellValue {
    const INFERRED_MASK: u8 = 0b1001;

    /// The solver deduced the cell is safe.
    pub(crate) const CLEARED: Self = Self(0b1001);
    /// Nothing is known about the cell.
    pub(crate) const UNKNOWN: Self = Self(0b1100);
    /// Cell is an interior wall.
    pub(crate) const WALL: Self = Self(0b1010);
    /// The cell is provided as a mine.
    pub(crate) const MINE: Self = Self(0b1110);
    /// The solver deduced the cell is a mine.
    pub(crate) const INF_MINE: Self = Self(0b1111);

    /// Creates the value of a revealed, user-supplied count cell.
    pub(crate) fn for_mine_count(mine_count: u8) -> CellValue {
        assert!(
            mine_count <= 8,
            "invalid opened mine count {mine_count}: expected 0..=8"
        );
        CellValue(mine_count)
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn is_safe(&self) -> bool {
        self.0 <= Self::CLEARED.0
    }

    #[inline]
    pub(crate) fn is_opened(&self) -> bool {
        self.0 < Self::CLEARED.0
    }

    #[inline]
    pub(crate) fn is_mine(&self) -> bool {
        self.0 >= Self::MINE.0
    }

    #[inline]
    pub(crate) fn is_inferred(&self) -> bool {
        self.0 & Self::INFERRED_MASK == Self::INFERRED_MASK
    }

    #[inline]
    pub(crate) fn is_unknown(&self) -> bool {
        *self == Self::UNKNOWN
    }

    #[inline]
    pub(crate) fn is_wall(&self) -> bool {
        *self == Self::WALL
    }

    /// For open cells, this returns the mine count.
    #[inline]
    pub(crate) fn mine_count(&self) -> u8 {
        debug_assert!(self.is_opened());
        self.0
    }

    /// For open cells, this returns the mine count as `Some(count)`.
    /// For all other cell types, returns `None`.
    #[cfg(test)]
    fn safe_mine_count(&self) -> Option<u8> {
        self.is_opened().then_some(self.0)
    }

    /// Returns the high-level [`CellType`] classification for this cell value.
    #[inline]
    pub(crate) fn cell_type(&self) -> CellType {
        static CELL_TYPES: [CellType; 16] = [
            CellType::Opened,
            CellType::Opened,
            CellType::Opened,
            CellType::Opened,
            CellType::Opened,
            CellType::Opened,
            CellType::Opened,
            CellType::Opened,
            CellType::Opened,
            CellType::Cleared,
            CellType::Wall,
            CellType::Wall,
            CellType::Unknown,
            CellType::Wall,
            CellType::Mine,
            CellType::InfMine,
        ];
        CELL_TYPES[(self.0 & 0xf) as usize]
    }

    pub(crate) fn remaining_mines(&self, neighbors: NeighborSets) -> i8 {
        // only valid for count cells
        debug_assert!(self.is_opened());
        self.mine_count() as i8 - neighbors.mines.len() as i8
    }

    /// Returns `true` if this cell's count cannot be satisfied by its neighbors, i.e. it needs
    /// more mines than it has unknown neighbors left to hold, or it has more
    /// mines than remaining spaces
    pub(crate) fn is_invalid(&self, neighbors: NeighborSets) -> bool {
        // only valid for count cells
        debug_assert!(self.is_opened());
        let mine_neighbors = neighbors.mines.len() as i8;
        let mine_count = self.mine_count();
        let mines_remaining = mine_count as i8 - mine_neighbors;
        mines_remaining < 0
            || (mines_remaining > 0 && mines_remaining > neighbors.unknown.len() as i8)
    }

    /// Returns the inferred neighbor value (`CLEARED` or `INF_MINE`) if all remaining
    /// unknown neighbors of this opened count cell are forced, or `None` otherwise.
    pub(crate) fn infer_neighbors(&self, neighbors: NeighborSets) -> Option<CellValue> {
        // only valid for count cells
        debug_assert!(self.is_opened());

        let remaining = self.mine_count() as i8 - neighbors.mines.len() as i8;
        if remaining <= 0 {
            Some(CellValue::CLEARED)
        } else if remaining >= neighbors.unknown.len() as i8 {
            Some(CellValue::INF_MINE)
        } else {
            None
        }
    }
}

impl From<UserCellValue> for CellValue {
    fn from(value: UserCellValue) -> Self {
        match value {
            UserCellValue::Unknown => Self::UNKNOWN,
            UserCellValue::Wall => Self::WALL,
            UserCellValue::Mine => Self::MINE,
            UserCellValue::Opened(c) => Self::for_mine_count(c),
        }
    }
}

impl From<BoardCell> for CellValue {
    fn from(cell: BoardCell) -> Self {
        match (cell.value, cell.inferred) {
            (UserCellValue::Mine, InferredValue::None) => CellValue::MINE,
            (UserCellValue::Wall, InferredValue::None) => CellValue::WALL,
            (UserCellValue::Unknown, InferredValue::Mine(_)) => CellValue::INF_MINE,
            (UserCellValue::Unknown, InferredValue::Safe(_)) => CellValue::CLEARED,
            (UserCellValue::Unknown, InferredValue::None) => CellValue::UNKNOWN,
            (UserCellValue::Opened(c), _) => CellValue::for_mine_count(c),
            _ => unreachable!(),
        }
    }
}

impl CellValue {
    #[inline]
    pub(crate) fn into_user_state(
        self,
        inferred_level: Option<DifficultyLevel>,
    ) -> (UserCellValue, InferredValue) {
        match self {
            CellValue::MINE => (UserCellValue::Mine, InferredValue::None),
            CellValue::WALL => (UserCellValue::Wall, InferredValue::None),
            CellValue::INF_MINE => (
                UserCellValue::Unknown,
                InferredValue::Mine(inferred_level.unwrap_or(DifficultyLevel::Basic)),
            ),
            CellValue::CLEARED => (
                UserCellValue::Unknown,
                InferredValue::Safe(inferred_level.unwrap_or(DifficultyLevel::Basic)),
            ),
            CellValue::UNKNOWN => (UserCellValue::Unknown, InferredValue::None),
            c => (UserCellValue::Opened(c.0 & 0xf), InferredValue::None),
        }
    }
}

impl Display for CellValue {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UNKNOWN => write!(f, "??"),
            Self::MINE => write!(f, "**"),
            Self::WALL => write!(f, "@@"),
            Self::INF_MINE => write!(f, "!*"),
            Self::CLEARED => write!(f, "!#"),
            CellValue(c) => write!(f, "{}#", c & 0xf),
        }
    }
}

/// Packed 8-byte AoS per-cell state combining value, inferred [`DifficultyLevel`], 16-bit
/// queue/state flags, and neighbor masks.
///
/// Packs per-cell solver state into a single `#[repr(C, align(8))]` allocation with zero padding
/// so `MineField` only pays one bounds check and one base-pointer load per cell access.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(C, align(8))]
pub(crate) struct Cell {
    pub(crate) value: CellValue,
    /// When `value.is_inferred()` (`CLEARED` / `INF_MINE`), stores the [`DifficultyLevel`] that
    /// deduced this inference; `None` for all non-inferred states.
    pub(crate) inferred_level: Option<DifficultyLevel>,
    pub(crate) flags: CellFlags,
    pub(crate) neighbors: NeighborSets,
}

impl Cell {
    pub(crate) const UNKNOWN: Self = Self {
        value: CellValue::UNKNOWN,
        inferred_level: None,
        flags: CellFlags::new(),
        neighbors: NeighborSets::all_unknown(),
    };
    pub(crate) const WALL: Self = Self {
        value: CellValue::WALL,
        inferred_level: None,
        flags: CellFlags::new(),
        neighbors: NeighborSets::all_unknown(),
    };

    #[inline]
    pub(crate) fn remaining_mines(&self) -> i8 {
        self.value.remaining_mines(self.neighbors)
    }
}

impl Display for Cell {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let spacer = if f.alternate() { "\n    " } else { " " };
        write!(f, "Cell[{}] {{", self.value)?;
        write!(f, "{spacer}neighbors: {},", self.neighbors)?;
        if let Some(level) = self.inferred_level {
            write!(f, "{spacer}inferred_level: {level:?},")?;
        }
        write!(f, "{spacer}flags: {}", self.flags)?;
        if f.alternate() {
            writeln!(f)?;
        }
        write!(f, "}}")
    }
}

impl Index<CellIdx> for [Cell] {
    type Output = Cell;

    #[inline]
    fn index(&self, index: CellIdx) -> &Self::Output {
        &self[index.0 as usize]
    }
}

impl IndexMut<CellIdx> for [Cell] {
    #[inline]
    fn index_mut(&mut self, index: CellIdx) -> &mut Self::Output {
        &mut self[index.0 as usize]
    }
}

pub(crate) fn create_grid_with_border(dimensions: Dimensions) -> Box<[Cell]> {
    const {
        assert!(size_of::<Cell>() == 8 && align_of::<Cell>() == 8);
    }
    let len = (dimensions.width as usize + 1) * (dimensions.height as usize + 2) + 1;
    let mut cells = vec![Cell::WALL; len];
    reset_grid_with_border(&mut cells, dimensions);
    cells.into_boxed_slice()
}

/// Resets an already-allocated bordered grid for a `width` × `height` board back to its initial
/// all-`UNKNOWN` (plus border `WALL`) state in a single sequential row-by-row pass.
pub(crate) fn reset_grid_with_border(cells: &mut [Cell], dimensions: Dimensions) {
    let w = dimensions.width as usize;
    let h = dimensions.height as usize;
    let stride = w + 1;
    let len = stride * (h + 2) + 1;
    debug_assert_eq!(cells.len(), len);

    cells[..stride].fill(Cell::WALL);
    for y in 0..h {
        let row_start = (y + 1) * stride;
        cells[row_start] = Cell::WALL;

        let mut row_cell = Cell::UNKNOWN;
        if y == 0 {
            row_cell.neighbors.unknown -= DirectionSet::N_DIRECTIONS;
        }
        if y + 1 == h {
            row_cell.neighbors.unknown -= DirectionSet::S_DIRECTIONS;
        }
        let interior = &mut cells[row_start + 1..row_start + 1 + w];
        interior.fill(row_cell);
        interior[0].neighbors.unknown -= DirectionSet::W_DIRECTIONS;
        interior[w - 1].neighbors.unknown -= DirectionSet::E_DIRECTIONS;
    }
    cells[(h + 1) * stride..len].fill(Cell::WALL);
}

/// High-level classification of a cell's value used to simplify traversal and neighbor updates.
///
/// Note: [`CellType::Opened`] represents a user-provided open cell that has an adjacent mine count.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum CellType {
    /// An interior wall
    Wall = 0,
    /// User-provided safe cell with an adjacent mine count (`is_opened() == true`).
    Opened = Self::OPENED_MASK,
    /// Cell deduced by the solver to be safe.
    Cleared = Self::INFERRED_MASK,
    /// Cell whose state is unknown.
    #[default]
    Unknown = Self::UNKNOWN_MASK,
    /// Cell deduced by the solver to be a mine.
    InfMine = Self::MINE_MASK | Self::INFERRED_MASK,
    /// User-provided mine.
    Mine = Self::MINE_MASK,
}

impl CellType {
    // NOTE: To allow vectorized bit operations on neighbor values, these MASK values *must* be
    // kept in sync with the ordering of the corresponding DirectionSet values in NeighborSets.
    const UNKNOWN_MASK: u8 = 0b0001;
    const OPENED_MASK: u8 = 0b0010;
    const MINE_MASK: u8 = 0b0100;
    const INFERRED_MASK: u8 = 0b1000;

    pub(crate) fn mask(&self) -> u8 {
        *self as u8
    }
}

/// Packed 4-byte neighbor direction bitsets maintained per cell for `O(1)` neighborhood queries.
///
/// The field order (`unknown`, `opened`, `mines`, `inferred`) and `#[repr(C, align(4))]` layout
/// match [`CellType::UNKNOWN_MASK`], [`CellType::OPENED_MASK`], [`CellType::MINE_MASK`], and
/// [`CellType::INFERRED_MASK`] so [`CellIdx::update_neighbors`] can toggle all 4 masks in each
/// neighbor with a single precomputed `u32` XOR.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
#[repr(C, align(4))]
pub(crate) struct NeighborSets {
    /// The directions of neighboring [`CellType::Unknown`] cells
    unknown: DirectionSet,

    /// The directions of neighboring [`CellType::Opened`] cells
    opened: DirectionSet,

    /// The directions of neighboring [`CellType::Mine`] and [`CellType::InfMine`] cells
    mines: DirectionSet,

    /// The directions of neighboring [`CellType::Cleared`] and [`CellType::InfMine`] cells
    inferred: DirectionSet,
}

impl NeighborSets {
    pub(crate) const fn all_unknown() -> Self {
        Self {
            unknown: DirectionSet::ALL,
            opened: DirectionSet::EMPTY,
            mines: DirectionSet::EMPTY,
            inferred: DirectionSet::EMPTY,
        }
    }

    fn as_u32_mut(&mut self) -> &mut u32 {
        const {
            assert!(size_of::<Self>() == 4 && align_of::<Self>() == 4);
        }
        // SAFETY: `NeighborSets` is `#[repr(C, align(4))]` holding four 1-byte `DirectionSet`
        // fields with no padding, and the compile-time assert above verifies size and alignment.
        unsafe { &mut *(self as *mut NeighborSets as *mut u32) }
    }

    pub(crate) fn unknown(&self) -> DirectionSet {
        self.unknown
    }

    pub(crate) fn opened(&self) -> DirectionSet {
        self.opened
    }

    pub(crate) fn inferred(&self) -> DirectionSet {
        self.inferred
    }

    pub(crate) fn mines(&self) -> DirectionSet {
        self.mines
    }

    pub(crate) fn all(&self) -> DirectionSet {
        self.unknown | self.opened | self.mines | self.inferred
    }

    pub(crate) fn walls(&self) -> DirectionSet {
        !self.all()
    }
}

impl Display for NeighborSets {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let spacer;
        if f.alternate() {
            spacer = "\n    ";
            write!(f, "NeighborSets {{")?;
        } else {
            spacer = " ";
            write!(f, "{{")?;
        }
        write!(f, "{spacer}unknown: {},", self.unknown,)?;
        write!(f, "{spacer}open: {},", self.opened,)?;
        write!(f, "{spacer}mine: {},", self.mines,)?;
        write!(f, "{spacer}inferred: {}", self.inferred,)?;
        if f.alternate() {
            writeln!(f)?;
        } else {
            write!(f, " ")?;
        }
        write!(f, "}}")
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct IndexedCell {
    pub(crate) idx: CellIdx,
    pub(crate) cell: Cell,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct IndexedCellValue {
    pub(crate) idx: CellIdx,
    pub(crate) value: CellValue,
}

impl PartialEq for IndexedCellValue {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx
    }
}

impl Eq for IndexedCellValue {}

impl PartialOrd for IndexedCellValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for IndexedCellValue {
    fn cmp(&self, other: &Self) -> Ordering {
        self.idx.cmp(&other.idx)
    }
}

/// A set of cells surrounding a given point, as determined by the neighbors mask
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct IndexedNeighbors {
    pub(crate) idx: CellIdx,
    pub(crate) neighbors: DirectionSet,
}

impl IndexedNeighbors {
    pub(crate) fn normalized(&self, width: u32) -> IndexedNeighbors {
        let (dx, dy, neighbors) = self.neighbors.normalize_in_grid();
        let idx = CellIdx(
            self.idx
                .0
                .wrapping_add_signed(dy as i32 * width as i32 + dx as i32),
        );
        IndexedNeighbors { idx, neighbors }
    }

    pub(crate) fn id(&self) -> u32 {
        self.idx.0 << 8 | self.neighbors.mask() as u32
    }
}

/// 16-bit per-cell queue membership and state flags packed inside each 8-byte [`Cell`].
///
/// Bits `0..=6` track active queue/list memberships (`PARTITION_DIRTY`, `BASIC_QUEUE`,
/// `DESOLVE_QUEUE`, `IN_CLEARED`, `IN_FLAGGED`, `GLOBAL_INFERRED`, `IN_INVALID`), bit `7` caches
/// non-zero partition membership ([`FlagMask::IN_PARTITION`]), bit `8` tracks
/// [`FlagMask::SUBSET_QUEUE`], bit `9` tracks transient BFS visitation
/// ([`FlagMask::DESOLVE_VISITED`]), and bits `10..=15` remain free.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct CellFlags(u16);

impl CellFlags {
    pub(crate) const fn new() -> CellFlags {
        CellFlags(0)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_marked(&self, mask: FlagMask) -> bool {
        self.0 & mask.0 != 0
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn mark(&mut self, mask: FlagMask) -> bool {
        self.mark_mask(mask.0)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn clear(&mut self, mask: FlagMask) {
        self.clear_mask(mask.0);
    }

    #[inline]
    pub(crate) fn is_marked_mask(&self, mask: u16) -> bool {
        self.0 & mask != 0
    }

    #[inline]
    pub(crate) fn mark_mask(&mut self, mask: u16) -> bool {
        if !self.is_marked_mask(mask) {
            self.0 |= mask;
            true
        } else {
            false
        }
    }

    #[inline]
    pub(crate) fn clear_mask(&mut self, mask: u16) {
        self.0 &= !mask;
    }
}

impl Display for CellFlags {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        if self.is_marked_mask(FlagMask::PARTITION_DIRTY.0) {
            write!(f, "PARTITION_DIRTY,")?;
        }
        if self.is_marked_mask(FlagMask::BASIC_QUEUE.0) {
            write!(f, "BASIC_QUEUE,")?;
        }
        if self.is_marked_mask(FlagMask::DESOLVE_QUEUE.0) {
            write!(f, "DESOLVE_QUEUE,")?;
        }
        if self.is_marked_mask(FlagMask::IN_CLEARED.0) {
            write!(f, "IN_CLEARED,")?;
        }
        if self.is_marked_mask(FlagMask::IN_FLAGGED.0) {
            write!(f, "IN_FLAGGED,")?;
        }
        if self.is_marked_mask(FlagMask::GLOBAL_INFERRED.0) {
            write!(f, "GLOBAL_INFERRED,")?;
        }
        if self.is_marked_mask(FlagMask::IN_INVALID.0) {
            write!(f, "IN_INVALID,")?;
        }
        if self.is_marked_mask(FlagMask::IN_PARTITION.0) {
            write!(f, "IN_PARTITION,")?;
        }
        if self.is_marked_mask(FlagMask::SUBSET_QUEUE.0) {
            write!(f, "SUBSET_QUEUE,")?;
        }
        if self.is_marked_mask(FlagMask::DESOLVE_VISITED.0) {
            write!(f, "DESOLVE_VISITED,")?;
        }
        write!(f, "]")
    }
}

/// Typed 16-bit mask selecting a flag bit in [`CellFlags`].
#[derive(Debug, Copy, Clone)]
pub(crate) struct FlagMask(u16);

impl FlagMask {
    /// Queued in `partition_dirty_queue` (`Opened` cells only) for
    /// [`DifficultyLevel::Complex`] partition creation, splitting, or dissolution.
    pub(crate) const PARTITION_DIRTY: FlagMask = FlagMask(0b1);
    /// Queued in `basic_queue` (`Opened` cells only) for single-cell
    /// [`DifficultyLevel::Basic`] inspection.
    pub(crate) const BASIC_QUEUE: FlagMask = FlagMask(0b10);
    /// Transiently queued in `desolve_queue` (`Opened` or formerly-`Opened` cells reverting in the
    /// current batch); guaranteed `0` outside `apply_updates` / `prepare_partition_solve`.
    pub(crate) const DESOLVE_QUEUE: FlagMask = FlagMask(0b100);
    /// Present in `cleared_cells` (pruned lazily via `dirty_cleared` in `compact_inferred_lists`).
    pub(crate) const IN_CLEARED: FlagMask = FlagMask(0b1000);
    /// Present in `flagged_cells` (pruned lazily via `dirty_flagged` in `compact_inferred_lists`).
    pub(crate) const IN_FLAGGED: FlagMask = FlagMask(0b10000);
    /// Deduced via global `mine_count` (`global_inferred`) rather than local/partition rules.
    pub(crate) const GLOBAL_INFERRED: FlagMask = FlagMask(0b100000);
    /// Cached in `invalid_cells` (recorded by `process_basic`, pruned by `compact_inferred_lists`).
    pub(crate) const IN_INVALID: FlagMask = FlagMask(0b1000000);
    /// Cached non-zero `partition_ids[idx] != PartitionId::ZERO` indicator so non-partition passes
    /// avoid loading `partition_ids`.
    pub(crate) const IN_PARTITION: FlagMask = FlagMask(0b10000000);
    /// Queued in `subset_queue` (`Opened` cells only) for pairwise
    /// [`DifficultyLevel::Pair`] inspection.
    pub(crate) const SUBSET_QUEUE: FlagMask = FlagMask(0b1_0000_0000);
    /// Transiently marked during
    /// [`MineField::process_desolved`](super::MineField::process_desolved) BFS traversal;
    /// guaranteed `0` outside it.
    pub(crate) const DESOLVE_VISITED: FlagMask = FlagMask(0b10_0000_0000);

    pub(crate) const fn mask(&self) -> u16 {
        self.0
    }
}

/// A LIFO queue of [`CellIdx`] instances backed by a [`Vec`] and guarded by a
/// compile-time `MASK` bit in each cell's [`CellFlags`].
///
/// Ensures elements are added at most once without linear duplicate scans. When an element is
/// pushed, its corresponding flag bit is marked; pushing an already-marked cell is a no-op. When
/// popped, the flag bit is automatically cleared.
#[derive(Debug, Clone)]
pub(crate) struct GuardedQueue<const MASK: u16> {
    queue: Vec<CellIdx>,
}

impl<const MASK: u16> GuardedQueue<MASK> {
    /// Creates a new [`GuardedQueue`] with the specified initial capacity.
    pub(crate) fn with_capacity(capacity: usize) -> GuardedQueue<MASK> {
        GuardedQueue {
            queue: Vec::with_capacity(capacity),
        }
    }

    /// Pushes `idx` to the back of the queue if not already marked with `MASK`.
    #[inline]
    pub(crate) fn push(&mut self, cells: &mut [Cell], idx: CellIdx) {
        if cells[idx].flags.mark_mask(MASK) {
            self.queue.push(idx);
        }
    }

    /// Pops the most recently pushed index (LIFO) and clears `MASK` on its cell flags.
    #[inline]
    pub(crate) fn pop(&mut self, cells: &mut [Cell]) -> Option<IndexedCell> {
        self.queue.pop().map(|idx| {
            let cell = &mut cells[idx];
            // Read the 8-byte `Cell` before writing the 2-byte `flags` field (`clear_mask`) to
            // avoid an x86-64 store-to-load forwarding stall where a wide 8-byte load overlaps a
            // preceding narrow store in the store buffer.
            let mut copy = *cell;
            cell.flags.clear_mask(MASK);
            copy.flags.clear_mask(MASK);
            IndexedCell { idx, cell: copy }
        })
    }

    /// Pops the most recently pushed index (LIFO) while preserving `MASK` on its cell flags.
    ///
    /// Call [`Self::clear_mask`] after processing the popped index so future pushes aren't blocked.
    #[inline]
    pub(crate) fn pop_keep_mask(&mut self) -> Option<CellIdx> {
        self.queue.pop()
    }

    /// Clears `MASK` on `cells[idx]`, allowing `idx` to be pushed onto this queue again.
    #[inline]
    pub(crate) fn clear_mask(&self, cells: &mut [Cell], idx: CellIdx) {
        cells[idx].flags.clear_mask(MASK);
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = CellIdx> + use<'_, MASK> {
        self.queue.iter().copied()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.queue.clear();
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;
    use crate::grid::{E, N, NE, NW, S, SE, W};

    #[test]
    fn test_cell_value_is_known_and_display() {
        assert_eq!(UserCellValue::default(), UserCellValue::Unknown);
        assert_eq!(UserCellValue::Unknown.to_string(), "Unknown");
        assert_eq!(UserCellValue::Wall.to_string(), "Wall");
        assert_eq!(UserCellValue::Mine.to_string(), "MINE");
        assert_eq!(UserCellValue::Opened(4).to_string(), "4");

        let api_cell = api::Cell::new(Point::new(2, 3));
        assert_eq!(api_cell.value, UserCellValue::Unknown);
        assert_eq!(api_cell.to_string(), "(2, 3): Unknown");
        let board_cell = BoardCell::from_cell_state(Point::new(1, 2), CellValue::INF_MINE, None);
        assert_eq!(
            api::Cell::from(board_cell),
            api::Cell {
                point: Point::new(1, 2),
                value: UserCellValue::Unknown
            }
        );

        assert_eq!(CellValue::UNKNOWN.to_string(), "??");
        assert_eq!(CellValue::WALL.to_string(), "@@");
        assert_eq!(CellValue::MINE.to_string(), "**");
        assert_eq!(CellValue::INF_MINE.to_string(), "!*");
        assert_eq!(CellValue::CLEARED.to_string(), "!#");
        assert_eq!(CellValue::for_mine_count(3).to_string(), "3#");
        assert!(format!("{}", Cell::UNKNOWN).contains("Cell[??]"));
        assert!(format!("{:#}", Cell::UNKNOWN).contains("\n    neighbors:"));
    }

    #[test]
    fn test_cell_neighbors_initialization_and_display() {
        let width = 3;
        let mut grid = create_grid_with_border(Dimensions::new(width, 3));
        let idx = Point { x: 1, y: 1 }.to_index(width + 1) as usize;
        let pc = grid[idx].neighbors;
        assert_eq!(pc.unknown, E | S | SE);
        assert_eq!(pc.opened, DirectionSet::EMPTY);
        assert_eq!(pc.mines, DirectionSet::EMPTY);

        let compact = format!("{pc}");
        let alternate = format!("{pc:#}");
        assert!(compact.contains("{ unknown: "));
        assert!(alternate.contains("NeighborSets {\n    unknown: "));

        // Updating a neighbor updates bitmasks; reset_grid_with_border restores initial state.
        let n_idx = CellIdx(Point { x: 2, y: 1 }.to_index(width + 1));
        grid[n_idx].value = CellValue::MINE;
        n_idx.update_neighbors(&mut grid, width + 1, CellValue::UNKNOWN, CellValue::MINE);
        assert_eq!(grid[idx].neighbors.mines, !!E);
        assert_eq!(grid[idx].neighbors.unknown, S | SE);

        reset_grid_with_border(&mut grid, Dimensions::new(width, 3));
        assert_eq!(grid[idx].neighbors, pc);
        assert_eq!(grid[n_idx].value, CellValue::UNKNOWN);
    }

    #[test]
    fn test_cell_value_for_mine_count_bounds() {
        assert_eq!(CellValue::for_mine_count(0).safe_mine_count(), Some(0));
        assert_eq!(CellValue::for_mine_count(8).safe_mine_count(), Some(8));
        // `Safe(0)` must be distinguishable from `Unknown`
        assert_ne!(CellValue::for_mine_count(0), CellValue::UNKNOWN);
        assert!(CellValue::for_mine_count(0).is_safe());
        assert!(!CellValue::for_mine_count(0).is_unknown());
        assert!(std::panic::catch_unwind(|| CellValue::for_mine_count(9)).is_err());
    }

    #[test]
    fn test_cell_value_conversions_round_trip() {
        for user_value in [
            UserCellValue::Unknown,
            UserCellValue::Wall,
            UserCellValue::Mine,
            UserCellValue::Opened(0),
            UserCellValue::Opened(4),
            UserCellValue::Opened(8),
        ] {
            let internal: CellValue = user_value.into();
            let with_inference = BoardCell::from_cell_state(Point::default(), internal, None);
            assert_eq!(with_inference.value, user_value);
            assert_eq!(with_inference.inferred, InferredValue::None);
            assert_eq!(CellValue::from(with_inference), internal);
        }

        let inferred_mine = BoardCell::from_cell_state(
            Point::default(),
            CellValue::INF_MINE,
            Some(DifficultyLevel::Pair),
        );
        assert_eq!(inferred_mine.value, UserCellValue::Unknown);
        assert_eq!(
            inferred_mine.inferred,
            InferredValue::Mine(DifficultyLevel::Pair)
        );
        assert_eq!(CellValue::from(inferred_mine), CellValue::INF_MINE);

        let inferred_safe = BoardCell::from_cell_state(
            Point::default(),
            CellValue::CLEARED,
            Some(DifficultyLevel::Complex),
        );
        assert_eq!(inferred_safe.value, UserCellValue::Unknown);
        assert_eq!(
            inferred_safe.inferred,
            InferredValue::Safe(DifficultyLevel::Complex)
        );
        assert_eq!(CellValue::from(inferred_safe), CellValue::CLEARED);
        assert!(InferredValue::None.is_none());
        assert_eq!(InferredValue::None.level(), None);
        assert!(inferred_safe.inferred.is_safe());
        assert!(!inferred_safe.inferred.is_none());
        assert_eq!(
            inferred_safe.inferred.level(),
            Some(DifficultyLevel::Complex)
        );
        assert!(inferred_mine.inferred.is_mine());
        assert_eq!(inferred_mine.inferred.level(), Some(DifficultyLevel::Pair));
        assert!(InferredValue::None.is_none());
        assert_eq!(InferredValue::None.level(), None);
        assert!(inferred_safe.inferred.is_safe());
        assert!(!inferred_safe.inferred.is_none());
        assert_eq!(
            inferred_safe.inferred.level(),
            Some(DifficultyLevel::Complex)
        );
        assert!(inferred_mine.inferred.is_mine());
        assert_eq!(inferred_mine.inferred.level(), Some(DifficultyLevel::Pair));
        assert_eq!(std::mem::size_of::<Option<DifficultyLevel>>(), 1);
        assert_eq!(DifficultyLevel::Complex.index(), DifficultyLevel::COUNT - 1);
    }

    #[test]
    fn test_neighbor_iter() {
        // use a 3x3 grid, indices going from 0..=8, center 4
        let offsets = CellIdx::neighbor_offsets(3);
        let neighbors: Vec<_> = CellIdx(4).neighbor_iter(&offsets, E | S | SE).collect();
        assert_eq!(
            neighbors.iter().map(|idx| idx.0).collect::<Vec<_>>(),
            vec![5, 7, 8]
        );
    }

    #[test]
    fn test_cell_flags_and_display() {
        let mut flags = CellFlags::new();
        assert!(!flags.is_marked(FlagMask::PARTITION_DIRTY));
        assert!(!flags.is_marked(FlagMask::BASIC_QUEUE));
        assert!(!flags.is_marked(FlagMask::DESOLVE_QUEUE));
        assert!(!flags.is_marked(FlagMask::SUBSET_QUEUE));
        assert_eq!(format!("{flags}"), "[]");

        flags.mark(FlagMask::PARTITION_DIRTY);
        flags.mark(FlagMask::BASIC_QUEUE);
        flags.mark(FlagMask::DESOLVE_QUEUE);
        flags.mark(FlagMask::IN_CLEARED);
        flags.mark(FlagMask::IN_FLAGGED);
        flags.mark(FlagMask::GLOBAL_INFERRED);
        flags.mark(FlagMask::IN_INVALID);
        flags.mark(FlagMask::SUBSET_QUEUE);
        flags.mark(FlagMask::DESOLVE_VISITED);
        assert_eq!(
            format!("{flags}"),
            "[PARTITION_DIRTY,BASIC_QUEUE,DESOLVE_QUEUE,IN_CLEARED,IN_FLAGGED,GLOBAL_INFERRED,IN_INVALID,SUBSET_QUEUE,DESOLVE_VISITED,]"
        );

        flags.clear(FlagMask::PARTITION_DIRTY);
        flags.clear(FlagMask::BASIC_QUEUE);
        flags.clear(FlagMask::DESOLVE_QUEUE);
        flags.clear(FlagMask::IN_CLEARED);
        flags.clear(FlagMask::IN_FLAGGED);
        flags.clear(FlagMask::GLOBAL_INFERRED);
        flags.clear(FlagMask::IN_INVALID);
        flags.clear(FlagMask::SUBSET_QUEUE);
        flags.clear(FlagMask::DESOLVE_VISITED);
        assert_eq!(format!("{flags}"), "[]");
    }

    #[test]
    fn test_cell_value_4bit_encoding() {
        for count in 0..=8 {
            let val = CellValue::for_mine_count(count);
            assert!(val.is_opened());
            assert!(val.is_safe());
            assert!(!val.is_mine());
            assert!(!val.is_inferred());
            assert!(!val.is_unknown());
            assert_eq!(val.cell_type(), CellType::Opened);
            assert_eq!(val.safe_mine_count(), Some(count));
            assert_eq!(val.mine_count(), count);
        }

        let inf_safe = CellValue::CLEARED;
        assert!(!inf_safe.is_opened());
        assert!(inf_safe.is_safe());
        assert!(!inf_safe.is_mine());
        assert!(inf_safe.is_inferred());
        assert!(!inf_safe.is_unknown());
        assert_eq!(inf_safe.cell_type(), CellType::Cleared);
        assert_eq!(inf_safe.safe_mine_count(), None);

        let unk = CellValue::UNKNOWN;
        assert!(!unk.is_opened());
        assert!(!unk.is_safe());
        assert!(!unk.is_mine());
        assert!(!unk.is_inferred());
        assert!(unk.is_unknown());
        assert_eq!(unk.cell_type(), CellType::Unknown);
        assert_eq!(unk.safe_mine_count(), None);

        let wall = CellValue::WALL;
        assert!(!wall.is_opened());
        assert!(!wall.is_safe());
        assert!(!wall.is_mine());
        assert!(!wall.is_inferred());
        assert!(!wall.is_unknown());
        assert!(wall.is_wall());
        assert_eq!(wall.cell_type(), CellType::Wall);
        assert_eq!(wall.safe_mine_count(), None);

        let mine = CellValue::MINE;
        assert!(!mine.is_opened());
        assert!(!mine.is_safe());
        assert!(mine.is_mine());
        assert!(!mine.is_inferred());
        assert!(!mine.is_unknown());
        assert_eq!(mine.cell_type(), CellType::Mine);
        assert_eq!(mine.safe_mine_count(), None);

        let inf_mine = CellValue::INF_MINE;
        assert!(!inf_mine.is_opened());
        assert!(!inf_mine.is_safe());
        assert!(inf_mine.is_mine());
        assert!(inf_mine.is_inferred());
        assert!(!inf_mine.is_unknown());
        assert_eq!(inf_mine.cell_type(), CellType::InfMine);
        assert_eq!(inf_mine.safe_mine_count(), None);
    }

    #[test]
    fn test_cell_layout_size() {
        assert_eq!(std::mem::size_of::<Cell>(), 8);
        assert_eq!(std::mem::align_of::<Cell>(), 8);
        let mut cell = Cell::UNKNOWN;
        cell.value = CellValue::CLEARED;
        cell.inferred_level = Some(DifficultyLevel::Pair);
        assert!(format!("{cell}").contains("inferred_level: Pair"));
    }

    #[test]
    fn test_guarded_queue_push_pop_remove_dedup() {
        let mut cells = vec![Cell::UNKNOWN; 4].into_boxed_slice();
        let mut queue = GuardedQueue::<{ FlagMask::PARTITION_DIRTY.0 }>::with_capacity(4);
        assert!(queue.is_empty());

        // First push succeeds
        queue.push(&mut cells, CellIdx(1));
        assert!(!queue.is_empty());
        assert!(cells[1].flags.is_marked(FlagMask::PARTITION_DIRTY));

        // Duplicate push of the same index is ignored
        queue.push(&mut cells, CellIdx(1));
        let items: Vec<_> = queue.iter().collect();
        assert_eq!(items, vec![CellIdx(1)]);

        // Push another index and verify LIFO pop clears flag
        queue.push(&mut cells, CellIdx(3));
        assert_eq!(
            queue.iter().collect::<Vec<_>>(),
            vec![CellIdx(1), CellIdx(3)]
        );
        assert_eq!(
            queue.pop(&mut cells),
            Some(IndexedCell {
                idx: CellIdx(3),
                cell: Cell::UNKNOWN,
            })
        );
        assert!(!cells[3].flags.is_marked(FlagMask::PARTITION_DIRTY));
        assert_eq!(queue.iter().collect::<Vec<_>>(), vec![CellIdx(1)]);
        assert_eq!(
            queue.pop(&mut cells),
            Some(IndexedCell {
                idx: CellIdx(1),
                cell: Cell::UNKNOWN,
            })
        );
        assert!(!cells[1].flags.is_marked(FlagMask::PARTITION_DIRTY));
        assert!(queue.is_empty());
        assert_matches!(queue.pop(&mut cells), None);
    }

    #[test]
    fn test_guarded_queue_pop_keep_mask_and_clear_mask() {
        let mut cells = vec![Cell::UNKNOWN; 3].into_boxed_slice();
        let mut queue = GuardedQueue::<{ FlagMask::BASIC_QUEUE.0 }>::with_capacity(3);

        queue.push(&mut cells, CellIdx(0));
        queue.push(&mut cells, CellIdx(2));

        // pop_keep_mask pops LIFO while keeping BASIC_QUEUE marked so duplicate pushes remain
        // blocked
        assert_eq!(queue.pop_keep_mask(), Some(CellIdx(2)));
        assert!(cells[2].flags.is_marked(FlagMask::BASIC_QUEUE));
        queue.push(&mut cells, CellIdx(2));
        assert!(queue.iter().eq([CellIdx(0)]));

        // Once clear_mask is called, the index can be pushed again
        queue.clear_mask(&mut cells, CellIdx(2));
        assert!(!cells[2].flags.is_marked(FlagMask::BASIC_QUEUE));
        queue.push(&mut cells, CellIdx(2));
        assert_eq!(queue.pop_keep_mask(), Some(CellIdx(2)));
        assert_eq!(queue.pop_keep_mask(), Some(CellIdx(0)));
        assert_eq!(queue.pop_keep_mask(), None);

        queue.clear_mask(&mut cells, CellIdx(2));
        queue.clear_mask(&mut cells, CellIdx(0));
        queue.push(&mut cells, CellIdx(2));
        assert!(!queue.is_empty());
        queue.clear();
        assert!(queue.is_empty());

        let a = IndexedCellValue {
            idx: CellIdx(1),
            value: CellValue::MINE,
        };
        let b = IndexedCellValue {
            idx: CellIdx(2),
            value: CellValue::UNKNOWN,
        };
        assert!(a < b);
        assert_ne!(a, b);
    }

    #[test]
    fn test_cell_value_remaining_mines_infer_and_invalid() {
        use crate::grid::{E, N, S, W};

        let val = CellValue::for_mine_count(2);

        // 1 adjacent mine, 2 unknown -> 1 remaining mine, ambiguous (not inferable, valid)
        let ambiguous = NeighborSets {
            unknown: N | S,
            opened: DirectionSet::EMPTY,
            mines: !!E,
            inferred: DirectionSet::EMPTY,
        };
        assert_eq!(val.remaining_mines(ambiguous), 1);
        assert_eq!(val.infer_neighbors(ambiguous), None);
        assert!(!val.is_invalid(ambiguous));

        // 1 adjacent mine, 1 unknown -> 1 remaining == unknown.len() -> infer INF_MINE
        let force_mine = NeighborSets {
            unknown: !!N,
            opened: DirectionSet::EMPTY,
            mines: !!E,
            inferred: DirectionSet::EMPTY,
        };
        assert_eq!(val.remaining_mines(force_mine), 1);
        assert_eq!(val.infer_neighbors(force_mine), Some(CellValue::INF_MINE));
        assert!(!val.is_invalid(force_mine));

        // 2 adjacent mines, 1 unknown -> 0 remaining -> infer CLEARED
        let force_safe = NeighborSets {
            unknown: !!S,
            opened: DirectionSet::EMPTY,
            mines: E | W,
            inferred: DirectionSet::EMPTY,
        };
        assert_eq!(val.remaining_mines(force_safe), 0);
        assert_eq!(val.infer_neighbors(force_safe), Some(CellValue::CLEARED));
        assert!(!val.is_invalid(force_safe));

        // Too few unknowns for remaining mines (1 mine, 0 unknowns for count 2) -> invalid
        let underconstrained = NeighborSets {
            unknown: DirectionSet::EMPTY,
            opened: DirectionSet::EMPTY,
            mines: !!E,
            inferred: DirectionSet::EMPTY,
        };
        assert!(val.is_invalid(underconstrained));

        // Excess mines (3 mines for count 2) -> negative remaining_mines and invalid
        let excess_mines = NeighborSets {
            unknown: DirectionSet::EMPTY,
            opened: DirectionSet::EMPTY,
            mines: N | E | W,
            inferred: DirectionSet::EMPTY,
        };
        assert_eq!(val.remaining_mines(excess_mines), -1);
        assert!(val.is_invalid(excess_mines));
    }

    #[test]
    fn test_indexed_neighbor_normalized_and_id() {
        // assume a 4x4 grid
        let a = IndexedNeighbors {
            idx: CellIdx(9),
            neighbors: N | NE,
        }
        .normalized(4);
        let b = IndexedNeighbors {
            idx: CellIdx(10),
            neighbors: N | NW,
        }
        .normalized(4);
        let c = IndexedNeighbors {
            idx: CellIdx(9),
            neighbors: N | W,
        }
        .normalized(4);
        let expected = IndexedNeighbors {
            idx: CellIdx(1),
            neighbors: S | SE,
        };
        assert_eq!(a, expected);
        assert_eq!(b, expected);
        assert_eq!(a.id(), b.id());
        assert_ne!(a.id(), c.id());
    }

    #[test]
    fn test_inference_stats_fast_vs_detailed_complex_score() {
        let mut detailed = InferenceStats::default();
        detailed.record_wave(DifficultyLevel::Complex);
        assert!((detailed.difficulty_score(100) - 6.0).abs() < 1e-9);
        assert!((detailed.difficulty_score(400) - 3.0).abs() < 1e-9);

        let mut fast = InferenceStats::default();
        fast.record_fast_complex_wave();
        assert!((fast.difficulty_score(100) - 2.25).abs() < 1e-9);
        assert!((fast.difficulty_score(400) - 1.125).abs() < 1e-9);

        // Smooth asymptotic cap: Pair saturates strictly below 6.0, while remaining monotonic.
        let mut pair_heavy = InferenceStats::default();
        pair_heavy.record_wave_effort(DifficultyLevel::Pair, 200_000); // raw = 1000.0 on 100 cells
        let pair_score_1 = pair_heavy.difficulty_score(100);
        pair_heavy.record_wave_effort(DifficultyLevel::Pair, 200_000);
        let pair_score_2 = pair_heavy.difficulty_score(100);
        assert!(pair_score_1 > 5.9 && pair_score_1 < pair_score_2 && pair_score_2 < 6.0);
    }
}
