use minesweeper_solver::{
    BoardCell as CoreBoardCell, Cell as CoreCell, CellValue as CoreCellValue,
    DifficultyLevel as CoreDifficultyLevel, InferenceStats as CoreInferenceStats,
    InferredValue as CoreInferredValue, LevelGranularity as CoreLevelGranularity,
};
use wasm_bindgen::prelude::*;

use crate::wasm_grid::Point;

/// Discriminant for [`CellValue`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellKind {
    /// Unrevealed / unflagged cell.
    Unknown = 0,
    /// Interior wall cell.
    Wall = 1,
    /// Mine cell.
    Mine = 2,
    /// Revealed safe cell with adjacent mine count (`0..=8`).
    Opened = 3,
}

/// State/value of a single cell on a [`Board`](crate::Board) or [`MineField`](crate::MineField).
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellValue {
    pub(crate) inner: CoreCellValue,
}

#[wasm_bindgen]
impl CellValue {
    /// Creates `CellValue::Unknown`.
    pub fn unknown() -> Self {
        Self {
            inner: CoreCellValue::Unknown,
        }
    }

    /// Creates `CellValue::Wall`.
    pub fn wall() -> Self {
        Self {
            inner: CoreCellValue::Wall,
        }
    }

    /// Creates `CellValue::Mine`.
    pub fn mine() -> Self {
        Self {
            inner: CoreCellValue::Mine,
        }
    }

    /// Creates `CellValue::Opened(count)` (`0..=8`).
    pub fn opened(count: u8) -> Result<CellValue, JsError> {
        if count > 8 {
            return Err(JsError::new(&format!(
                "Opened count ({count}) must be in 0..=8"
            )));
        }
        Ok(Self {
            inner: CoreCellValue::Opened(count),
        })
    }

    /// Returns the discriminant [`CellKind`].
    pub fn kind(&self) -> CellKind {
        match self.inner {
            CoreCellValue::Unknown => CellKind::Unknown,
            CoreCellValue::Wall => CellKind::Wall,
            CoreCellValue::Mine => CellKind::Mine,
            CoreCellValue::Opened(_) => CellKind::Opened,
        }
    }

    /// Returns the adjacent mine count (`0..=8`) if [`CellKind::Opened`], otherwise `undefined`.
    pub fn opened_count(&self) -> Option<u8> {
        match self.inner {
            CoreCellValue::Opened(n) => Some(n),
            _ => None,
        }
    }

    /// Returns `true` if the cell is [`CellKind::Unknown`].
    pub fn is_unknown(&self) -> bool {
        matches!(self.inner, CoreCellValue::Unknown)
    }

    /// Returns `true` if the cell is [`CellKind::Wall`].
    pub fn is_wall(&self) -> bool {
        matches!(self.inner, CoreCellValue::Wall)
    }

    /// Returns `true` if the cell is [`CellKind::Mine`].
    pub fn is_mine(&self) -> bool {
        matches!(self.inner, CoreCellValue::Mine)
    }

    /// Returns `true` if the cell is [`CellKind::Opened`].
    pub fn is_opened(&self) -> bool {
        matches!(self.inner, CoreCellValue::Opened(_))
    }

    /// Formats the cell value as a human-readable string.
    pub fn to_string(&self) -> String {
        self.inner.to_string()
    }
}

impl From<CoreCellValue> for CellValue {
    fn from(inner: CoreCellValue) -> Self {
        Self { inner }
    }
}

impl From<CellValue> for CoreCellValue {
    fn from(value: CellValue) -> Self {
        value.inner
    }
}

/// Human-oriented difficulty tier for a Minesweeper deduction.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DifficultyLevel {
    /// Single-clue deductions where all remaining unknown neighbors are forced mines or safe.
    Basic = 1,
    /// Pairwise deductions across two overlapping opened clues.
    Pair = 2,
    /// Trivial endgame `mine_count` deductions.
    EndgameMineCount = 3,
    /// Three-clue additive subset deductions.
    TripleLinear = 4,
    /// Three-clue coupled deductions (3-cycles, parity).
    TripleCoupled = 5,
    /// Partition-coupled global `mine_count` deductions.
    MineCount = 6,
    /// Deductions proved by 1-step contradiction.
    Contradiction = 7,
    /// Deep multi-clue (4+ clues) deductions, or unsplit complex deductions under `Fast`.
    Complex = 8,
}

impl From<CoreDifficultyLevel> for DifficultyLevel {
    fn from(level: CoreDifficultyLevel) -> Self {
        match level {
            CoreDifficultyLevel::Basic => Self::Basic,
            CoreDifficultyLevel::Pair => Self::Pair,
            CoreDifficultyLevel::EndgameMineCount => Self::EndgameMineCount,
            CoreDifficultyLevel::TripleLinear => Self::TripleLinear,
            CoreDifficultyLevel::TripleCoupled => Self::TripleCoupled,
            CoreDifficultyLevel::Contradiction => Self::Contradiction,
            CoreDifficultyLevel::MineCount => Self::MineCount,
            CoreDifficultyLevel::Complex => Self::Complex,
            _ => Self::Complex,
        }
    }
}

impl From<DifficultyLevel> for CoreDifficultyLevel {
    fn from(level: DifficultyLevel) -> Self {
        match level {
            DifficultyLevel::Basic => Self::Basic,
            DifficultyLevel::Pair => Self::Pair,
            DifficultyLevel::EndgameMineCount => Self::EndgameMineCount,
            DifficultyLevel::TripleLinear => Self::TripleLinear,
            DifficultyLevel::TripleCoupled => Self::TripleCoupled,
            DifficultyLevel::Contradiction => Self::Contradiction,
            DifficultyLevel::MineCount => Self::MineCount,
            DifficultyLevel::Complex => Self::Complex,
        }
    }
}

/// Controls how finely complex deductions are attributed into [`DifficultyLevel`] tiers.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelGranularity {
    /// Zero-cost difficulty attribution grouping higher deductions under `Complex`.
    Fast = 0,
    /// Post-hoc classifies `TripleLinear`, `TripleCoupled`, and `Contradiction` out of `Complex`.
    Detailed = 1,
}

impl From<CoreLevelGranularity> for LevelGranularity {
    fn from(g: CoreLevelGranularity) -> Self {
        match g {
            CoreLevelGranularity::Fast => Self::Fast,
            CoreLevelGranularity::Detailed => Self::Detailed,
            _ => Self::Fast,
        }
    }
}

impl From<LevelGranularity> for CoreLevelGranularity {
    fn from(g: LevelGranularity) -> Self {
        match g {
            LevelGranularity::Fast => Self::Fast,
            LevelGranularity::Detailed => Self::Detailed,
        }
    }
}

/// Discriminant for [`InferredValue`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferredKind {
    /// Nothing has been deduced.
    None = 0,
    /// The cell is certainly not a mine.
    Safe = 1,
    /// The cell is certainly a mine.
    Mine = 2,
}

/// What the solver has deduced about an `Unknown` cell, paired with its [`DifficultyLevel`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferredValue {
    inner: CoreInferredValue,
}

#[wasm_bindgen]
impl InferredValue {
    /// Returns the deduction kind (`None`, `Safe`, or `Mine`).
    pub fn kind(&self) -> InferredKind {
        match self.inner {
            CoreInferredValue::None => InferredKind::None,
            CoreInferredValue::Safe(_) => InferredKind::Safe,
            CoreInferredValue::Mine(_) => InferredKind::Mine,
        }
    }

    /// Returns `true` if nothing has been deduced.
    pub fn is_none(&self) -> bool {
        self.inner.is_none()
    }

    /// Returns `true` if the cell is deduced safe at any [`DifficultyLevel`].
    pub fn is_safe(&self) -> bool {
        self.inner.is_safe()
    }

    /// Returns `true` if the cell is deduced to be a mine at any [`DifficultyLevel`].
    pub fn is_mine(&self) -> bool {
        self.inner.is_mine()
    }

    /// Returns the [`DifficultyLevel`] that produced this inference, or `undefined` if `None`.
    pub fn level(&self) -> Option<DifficultyLevel> {
        self.inner.level().map(Into::into)
    }
}

impl From<CoreInferredValue> for InferredValue {
    fn from(inner: CoreInferredValue) -> Self {
        Self { inner }
    }
}

/// A cell input pairing its [`Point`] coordinate with its [`CellValue`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    pub(crate) inner: CoreCell,
}

#[wasm_bindgen]
impl Cell {
    /// Creates a new [`Cell`] at `point` with `value`.
    #[wasm_bindgen(constructor)]
    pub fn new(point: &Point, value: &CellValue) -> Self {
        Self {
            inner: CoreCell {
                point: point.into(),
                value: (*value).into(),
            },
        }
    }

    /// Creates an `Opened(count)` cell at `point`.
    pub fn opened(point: &Point, count: u8) -> Result<Cell, JsError> {
        let value = CellValue::opened(count)?;
        Ok(Self::new(point, &value))
    }

    /// Creates a `Mine` cell at `point`.
    pub fn mine(point: &Point) -> Self {
        Self {
            inner: CoreCell::mine(point.into()),
        }
    }

    /// Creates an `Unknown` cell at `point`.
    pub fn unknown(point: &Point) -> Self {
        Self {
            inner: CoreCell::unknown(point.into()),
        }
    }

    /// Creates a `Wall` cell at `point`.
    pub fn wall(point: &Point) -> Self {
        Self {
            inner: CoreCell {
                point: point.into(),
                value: CoreCellValue::Wall,
            },
        }
    }

    /// Grid coordinates of the cell.
    pub fn point(&self) -> Point {
        self.inner.point.into()
    }

    /// State/value of the cell.
    pub fn value(&self) -> CellValue {
        self.inner.value.into()
    }

    /// Formats the cell as `<point>: <value>`.
    pub fn to_string(&self) -> String {
        self.inner.to_string()
    }
}

impl From<Cell> for CoreCell {
    fn from(c: Cell) -> Self {
        c.inner
    }
}

/// A cell on a [`MineField`](crate::MineField) paired with its visible [`CellValue`] and solver
/// [`InferredValue`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoardCell {
    inner: CoreBoardCell,
}

#[wasm_bindgen]
impl BoardCell {
    /// Grid coordinates of the cell.
    pub fn point(&self) -> Point {
        self.inner.point.into()
    }

    /// Visible state supplied by the user or revealed from the board.
    pub fn value(&self) -> CellValue {
        self.inner.value.into()
    }

    /// Solver deduction for this cell.
    pub fn inferred(&self) -> InferredValue {
        self.inner.inferred.into()
    }

    /// Converts this [`BoardCell`] into a [`Cell`].
    pub fn to_cell(&self) -> Cell {
        Cell {
            inner: CoreCell::from(self.inner),
        }
    }
}

impl From<CoreBoardCell> for BoardCell {
    fn from(inner: CoreBoardCell) -> Self {
        Self { inner }
    }
}

/// Per-[`DifficultyLevel`] accounting of deductions made over a [`MineField`](crate::MineField)'s
/// lifetime.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferenceStats {
    inner: CoreInferenceStats,
}

#[wasm_bindgen]
impl InferenceStats {
    /// Number of safe cell inferences made at `level`.
    pub fn safe_count(&self, level: DifficultyLevel) -> u32 {
        self.inner.safe_count(level.into())
    }

    /// Number of mine inferences made at `level`.
    pub fn mine_count(&self, level: DifficultyLevel) -> u32 {
        self.inner.mine_count(level.into())
    }

    /// Total inferences (safe + mine) made at `level`.
    pub fn count(&self, level: DifficultyLevel) -> u32 {
        self.inner.count(level.into())
    }

    /// Total safe cell inferences across all difficulty levels.
    pub fn total_safe(&self) -> u32 {
        self.inner.total_safe()
    }

    /// Total mine inferences across all difficulty levels.
    pub fn total_mines(&self) -> u32 {
        self.inner.total_mines()
    }

    /// Total inferences across all difficulty levels.
    pub fn total(&self) -> u32 {
        self.inner.total()
    }

    /// Number of solver escalation waves that produced at least one deduction at `level`.
    pub fn wave_count(&self, level: DifficultyLevel) -> u32 {
        self.inner.wave_count(level.into())
    }

    /// Total solver escalation waves across all difficulty levels.
    pub fn total_waves(&self) -> u32 {
        self.inner.total_waves()
    }

    /// Highest [`DifficultyLevel`] that produced at least one inference, or `undefined`.
    pub fn peak_level(&self) -> Option<DifficultyLevel> {
        self.inner.peak_level().map(Into::into)
    }

    /// Composite human-effort difficulty score normalized by `20 * sqrt(playable_cells)`.
    ///
    /// Rule-of-thumb bands under `LevelGranularity::Detailed`: Easy `0..=2.0`, Medium `2.0..=6.0`,
    /// Hard `6.0..=10.0`, Very Hard `10.0..=16.0`, Insane `>= 16.0` (typical Expert median is
    /// `3.53`, p90 `7.04`).
    pub fn difficulty_score(&self, playable_cells: u32) -> f64 {
        self.inner.difficulty_score(playable_cells)
    }
}

impl From<CoreInferenceStats> for InferenceStats {
    fn from(inner: CoreInferenceStats) -> Self {
        Self { inner }
    }
}
