//! WebAssembly (`wasm-bindgen`) bindings for [`minesweeper_solver`].

#![allow(clippy::inherent_to_string)]

use std::{
    ops::{Bound, ControlFlow},
    time::Duration,
};

use js_sys::{Function, Uint8Array};
use minesweeper_solver::{
    Board as CoreBoard, BoardCell as CoreBoardCell, BoardConfig as CoreBoardConfig,
    BoardHunter as CoreBoardHunter, BufferedEntropySource, Cell as CoreCell,
    CellProbability as CoreCellProbability, CellValue as CoreCellValue,
    DifficultyLevel as CoreDifficultyLevel, Dimensions as CoreDimensions,
    FrontierCell as CoreFrontierCell, Game as CoreGame, HuntCriteria as CoreHuntCriteria,
    HuntEstimate as CoreHuntEstimate, HuntOutcome as CoreHuntOutcome,
    HuntProgress as CoreHuntProgress, HuntStart as CoreHuntStart,
    HuntStrategy as CoreHuntStrategy, HuntedBoard as CoreHuntedBoard,
    InferenceStats as CoreInferenceStats, InferredValue as CoreInferredValue,
    LevelGranularity as CoreLevelGranularity, MineField as CoreMineField, Point as CorePoint,
    SolveDepth as CoreSolveDepth, SolveLimits as CoreSolveLimits,
    SolveOptions as CoreSolveOptions, SolveOutcome as CoreSolveOutcome,
    StartConstraint as CoreStartConstraint,
};
use wasm_bindgen::prelude::*;

fn to_js_err(err: impl std::fmt::Display) -> JsError {
    JsError::new(&err.to_string())
}

fn duration_from_ms(ms: f64, label: &str) -> Result<Duration, JsError> {
    if !ms.is_finite() || ms < 0.0 {
        return Err(JsError::new(&format!(
            "{label} must be a non-negative finite number of milliseconds"
        )));
    }
    Ok(Duration::from_secs_f64(ms / 1000.0))
}

fn duration_to_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn work_from_f64(work: f64) -> Result<u64, JsError> {
    if !work.is_finite() || work < 0.0 || work > u64::MAX as f64 {
        return Err(JsError::new(
            "max_work must be a non-negative finite number within u64 range",
        ));
    }
    Ok(work as u64)
}

fn u32_range(min: Option<u32>, max: Option<u32>) -> (Bound<u32>, Bound<u32>) {
    (
        min.map_or(Bound::Unbounded, Bound::Included),
        max.map_or(Bound::Unbounded, Bound::Included),
    )
}

fn f64_range(min: Option<f64>, max: Option<f64>) -> (Bound<f64>, Bound<f64>) {
    (
        min.map_or(Bound::Unbounded, Bound::Included),
        max.map_or(Bound::Unbounded, Bound::Included),
    )
}

/// Converts a JS callback `(byteCount: number) => Uint8Array` into a [`BufferedEntropySource`].
///
/// If the callback throws or returns anything smaller than requested, the unfilled tail stays
/// zeroed (still deterministic and non-panicking inside `BufferedEntropySource`).
fn buffered_entropy_from_js(
    fill_random: Function,
) -> BufferedEntropySource<impl FnMut(&mut [u64])> {
    let mut byte_buf = Vec::<u8>::new();
    BufferedEntropySource::with_defaults(move |words| {
        let byte_len = std::mem::size_of_val(words);
        byte_buf.resize(byte_len, 0);
        if let Ok(val) = fill_random.call1(&JsValue::NULL, &JsValue::from(byte_len as u32))
            && let Ok(arr) = val.dyn_into::<Uint8Array>()
        {
            let copy_len = (arr.length() as usize).min(byte_len);
            arr.slice(0, copy_len as u32)
                .copy_to(&mut byte_buf[..copy_len]);
        }
        for (slot, chunk) in words.iter_mut().zip(byte_buf.as_chunks::<8>().0) {
            *slot = u64::from_le_bytes(*chunk);
        }
    })
}

fn call_progress(on_progress: &Function, progress: &CoreHuntProgress) -> ControlFlow<()> {
    let js_progress = HuntProgress {
        attempts: progress.attempts() as f64,
        best_score: progress.best_score(),
        work_used: progress.work_used() as f64,
    };
    let keep_going = on_progress
        .call1(&JsValue::NULL, &JsValue::from(js_progress))
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    if keep_going {
        ControlFlow::Continue(())
    } else {
        ControlFlow::Break(())
    }
}

/// 2D integer grid coordinate `(x, y)` with `(0, 0)` at the top-left corner.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Point {
    /// Zero-based column index from the left edge.
    pub x: u32,
    /// Zero-based row index from the top edge.
    pub y: u32,
}

#[wasm_bindgen]
impl Point {
    /// Creates a new [`Point`] at `(x, y)`.
    #[wasm_bindgen(constructor)]
    pub fn new(x: u32, y: u32) -> Self {
        Self { x, y }
    }

    /// Formats the point as `(x, y)`.
    pub fn to_string(&self) -> String {
        CorePoint::from(*self).to_string()
    }
}

impl From<CorePoint> for Point {
    fn from(pt: CorePoint) -> Self {
        Self { x: pt.x, y: pt.y }
    }
}

impl From<Point> for CorePoint {
    fn from(pt: Point) -> Self {
        Self::new(pt.x, pt.y)
    }
}

impl From<&Point> for CorePoint {
    fn from(pt: &Point) -> Self {
        Self::new(pt.x, pt.y)
    }
}

/// Width and height of a Minesweeper grid.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimensions {
    /// Grid width in cells.
    pub width: u32,
    /// Grid height in cells.
    pub height: u32,
}

#[wasm_bindgen]
impl Dimensions {
    /// Standard Beginner grid dimensions (`9×9`).
    pub fn beginner() -> Self {
        CoreDimensions::BEGINNER.into()
    }

    /// Standard Intermediate grid dimensions (`16×16`).
    pub fn intermediate() -> Self {
        CoreDimensions::INTERMEDIATE.into()
    }

    /// Standard Expert grid dimensions (`30×16`).
    pub fn expert() -> Self {
        CoreDimensions::EXPERT.into()
    }

    /// Generic Large grid dimensions (`100×100`).
    pub fn large() -> Self {
        CoreDimensions::LARGE.into()
    }

    /// Creates a new [`Dimensions`] with the given `width` and `height`.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Returns the total number of cells (`width * height`).
    pub fn area(&self) -> u32 {
        CoreDimensions::from(*self).area()
    }

    /// Returns the grid perimeter (`(width + height) * 2`).
    pub fn perimeter(&self) -> u32 {
        CoreDimensions::from(*self).perimeter()
    }

    /// Returns `true` if `point` lies within `0..width` and `0..height`.
    pub fn contains(&self, point: &Point) -> bool {
        CoreDimensions::from(*self).contains(point.into())
    }

    /// Returns all coordinates in row-major order.
    pub fn points(&self) -> Vec<Point> {
        CoreDimensions::from(*self)
            .points()
            .map(Into::into)
            .collect()
    }

    /// Formats the dimensions as `<width> x <height>`.
    pub fn to_string(&self) -> String {
        CoreDimensions::from(*self).to_string()
    }
}

impl From<CoreDimensions> for Dimensions {
    fn from(d: CoreDimensions) -> Self {
        Self {
            width: d.width,
            height: d.height,
        }
    }
}

impl From<Dimensions> for CoreDimensions {
    fn from(d: Dimensions) -> Self {
        Self::new(d.width, d.height)
    }
}

impl From<&Dimensions> for CoreDimensions {
    fn from(d: &Dimensions) -> Self {
        Self::new(d.width, d.height)
    }
}

/// Grid dimensions and total mine count for a Minesweeper board.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoardConfig {
    inner: CoreBoardConfig,
}

#[wasm_bindgen]
impl BoardConfig {
    /// Standard Beginner board (`9×9`, `10` mines).
    pub fn beginner() -> Self {
        Self {
            inner: CoreBoardConfig::BEGINNER,
        }
    }

    /// Standard Intermediate board (`16×16`, `40` mines).
    pub fn intermediate() -> Self {
        Self {
            inner: CoreBoardConfig::INTERMEDIATE,
        }
    }

    /// Standard Expert board (`30×16`, `99` mines).
    pub fn expert() -> Self {
        Self {
            inner: CoreBoardConfig::EXPERT,
        }
    }

    /// Generic Large board (`100×100`, `1700` mines).
    pub fn large() -> Self {
        Self {
            inner: CoreBoardConfig::LARGE,
        }
    }

    /// Creates a new [`BoardConfig`] from `width`, `height`, and `mine_count`.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, mine_count: u32) -> Self {
        Self {
            inner: CoreBoardConfig::new(width, height, mine_count),
        }
    }

    /// Creates a new [`BoardConfig`] from [`Dimensions`] and `mine_count`.
    pub fn from_dimensions(dimensions: &Dimensions, mine_count: u32) -> Self {
        Self {
            inner: CoreBoardConfig::from_dimensions(dimensions.into(), mine_count),
        }
    }

    /// Returns the grid dimensions.
    pub fn dimensions(&self) -> Dimensions {
        self.inner.dimensions().into()
    }

    /// Returns the grid width in cells.
    pub fn width(&self) -> u32 {
        self.inner.width()
    }

    /// Returns the grid height in cells.
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    /// Returns the grid area.
    pub fn area(&self) -> u32 {
        self.inner.area()
    }

    /// Returns the total number of mines.
    pub fn mine_count(&self) -> u32 {
        self.inner.mine_count()
    }

    /// Formats the config as `<width> x <height>/<mines>`.
    pub fn to_string(&self) -> String {
        self.inner.to_string()
    }
}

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

/// State/value of a single cell on a [`Board`] or [`MineField`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellValue {
    inner: CoreCellValue,
}

#[wasm_bindgen]
impl CellValue {
    /// Creates [`CellValue::Unknown`].
    pub fn unknown() -> Self {
        Self {
            inner: CoreCellValue::Unknown,
        }
    }

    /// Creates [`CellValue::Wall`].
    pub fn wall() -> Self {
        Self {
            inner: CoreCellValue::Wall,
        }
    }

    /// Creates [`CellValue::Mine`].
    pub fn mine() -> Self {
        Self {
            inner: CoreCellValue::Mine,
        }
    }

    /// Creates [`CellValue::Opened(count)`] (`0..=8`).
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
    /// Deductions proved by 1-step human bifurcation.
    Bifurcation = 6,
    /// Partition-coupled global `mine_count` deductions.
    MineCount = 7,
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
            CoreDifficultyLevel::Bifurcation => Self::Bifurcation,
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
            DifficultyLevel::Bifurcation => Self::Bifurcation,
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
    /// Post-hoc classifies `TripleLinear`, `TripleCoupled`, and `Bifurcation` out of `Complex`.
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
    inner: CoreCell,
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

/// A cell on a [`MineField`] paired with its visible [`CellValue`] and solver [`InferredValue`].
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

/// Per-[`DifficultyLevel`] accounting of deductions made over a [`MineField`]'s lifetime.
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

    /// Composite human-effort difficulty score normalized per 100 playable cells.
    pub fn difficulty_score(&self, playable_cells: u32) -> f64 {
        self.inner.difficulty_score(playable_cells)
    }
}

impl From<CoreInferenceStats> for InferenceStats {
    fn from(inner: CoreInferenceStats) -> Self {
        Self { inner }
    }
}

/// Calculated mine probability state for a cell on a [`MineField`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellProbability {
    inner: CoreCellProbability,
}

#[wasm_bindgen]
impl CellProbability {
    /// Returns the numeric probability in `0.0..=1.0`, or `undefined` if not calculated.
    pub fn value(&self) -> Option<f64> {
        self.inner.value()
    }

    /// Returns `true` when a numeric probability is available.
    pub fn is_calculated(&self) -> bool {
        self.inner.is_calculated()
    }

    /// Returns `true` when the probability is exact (not density-estimated or interrupted).
    pub fn is_exact(&self) -> bool {
        self.inner.is_exact()
    }
}

impl From<CoreCellProbability> for CellProbability {
    fn from(inner: CoreCellProbability) -> Self {
        Self { inner }
    }
}

/// An un-inferred unknown cell on the active frontier paired with its [`CellProbability`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrontierCell {
    inner: CoreFrontierCell,
}

#[wasm_bindgen]
impl FrontierCell {
    /// Board coordinates of the frontier cell.
    pub fn point(&self) -> Point {
        self.inner.point.into()
    }

    /// Calculated mine probability for this cell.
    pub fn probability(&self) -> CellProbability {
        self.inner.probability.into()
    }
}

impl From<CoreFrontierCell> for FrontierCell {
    fn from(inner: CoreFrontierCell) -> Self {
        Self { inner }
    }
}

/// Maximum algorithmic pass depth for [`MineField::solve_with_options`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveDepth {
    /// Single-clue neighbor reductions (`Basic`) only.
    Basic = 1,
    /// Single-clue (`Basic`) and overlapping two-clue (`Pair`) reductions.
    Pair = 2,
    /// Exhaustive frontier partition solving and global `mine_count` deductions (default).
    Complete = 3,
}

impl From<CoreSolveDepth> for SolveDepth {
    fn from(d: CoreSolveDepth) -> Self {
        match d {
            CoreSolveDepth::Basic => Self::Basic,
            CoreSolveDepth::Pair => Self::Pair,
            CoreSolveDepth::Complete => Self::Complete,
            _ => Self::Complete,
        }
    }
}

impl From<SolveDepth> for CoreSolveDepth {
    fn from(d: SolveDepth) -> Self {
        match d {
            SolveDepth::Basic => Self::Basic,
            SolveDepth::Pair => Self::Pair,
            SolveDepth::Complete => Self::Complete,
        }
    }
}

/// Deterministic work and wall-clock duration limits for bounded [`BoardHunter`] or
/// [`MineField`] operations.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SolveLimits {
    inner: CoreSolveLimits,
}

#[wasm_bindgen]
impl SolveLimits {
    /// Creates an unbounded [`SolveLimits`] with no work or duration limit.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: CoreSolveLimits::new(),
        }
    }

    /// Caps deterministic work units consumed by the operation.
    pub fn with_max_work(&mut self, max_work: f64) -> Result<(), JsError> {
        let work = work_from_f64(max_work)?;
        self.inner = self.inner.with_max_work(work);
        Ok(())
    }

    /// Caps wall-clock duration in milliseconds for the operation.
    pub fn with_max_duration_ms(&mut self, max_duration_ms: f64) -> Result<(), JsError> {
        let dur = duration_from_ms(max_duration_ms, "max_duration_ms")?;
        self.inner = self.inner.with_max_duration(dur);
        Ok(())
    }

    /// Returns the configured work-unit cap, if any.
    pub fn max_work(&self) -> Option<f64> {
        self.inner.max_work().map(|w| w as f64)
    }

    /// Returns the configured wall-clock duration cap in milliseconds, if any.
    pub fn max_duration_ms(&self) -> Option<f64> {
        self.inner.max_duration().map(duration_to_ms)
    }
}

impl From<CoreSolveLimits> for SolveLimits {
    fn from(inner: CoreSolveLimits) -> Self {
        Self { inner }
    }
}

/// Execution options governing solver depth, early exit, difficulty attribution, and budgets.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveOptions {
    inner: CoreSolveOptions,
}

#[wasm_bindgen]
impl SolveOptions {
    /// Creates default options (`Complete`, no budget limits, `return_early = false`, `Fast`).
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: CoreSolveOptions::new(),
        }
    }

    /// Limits [`MineField::solve_with_options`] to at most `depth`.
    pub fn with_solve_depth(&mut self, depth: SolveDepth) {
        self.inner = self.inner.with_solve_depth(depth.into());
    }

    /// When `true`, skips higher passes once a safe cell is available after `Basic`.
    pub fn with_return_early(&mut self, return_early: bool) {
        self.inner = self.inner.with_return_early(return_early);
    }

    /// Limits solver execution to at most `work` deterministic work units.
    pub fn with_max_work(&mut self, work: f64) -> Result<(), JsError> {
        let work = work_from_f64(work)?;
        self.inner = self.inner.with_max_work(work);
        Ok(())
    }

    /// Limits solver execution to approximately `duration_ms` milliseconds of wall-clock time.
    pub fn with_max_duration_ms(&mut self, duration_ms: f64) -> Result<(), JsError> {
        let dur = duration_from_ms(duration_ms, "duration_ms")?;
        self.inner = self.inner.with_max_duration(dur);
        Ok(())
    }

    /// Sets the [`DifficultyLevel`] attribution granularity.
    pub fn with_level_granularity(&mut self, granularity: LevelGranularity) {
        self.inner = self.inner.with_level_granularity(granularity.into());
    }

    /// Sets the prior mine density (clamped to `0.0..=1.0`, default `0.20`).
    pub fn with_fallback_density(&mut self, density: f64) {
        self.inner = self.inner.with_fallback_density(density);
    }

    /// Returns the configured maximum [`SolveDepth`].
    pub fn solve_depth(&self) -> SolveDepth {
        self.inner.solve_depth().into()
    }

    /// Returns whether early exit on the first safe cell is enabled.
    pub fn return_early(&self) -> bool {
        self.inner.return_early()
    }

    /// Returns the configured work-unit cap, if any.
    pub fn max_work(&self) -> Option<f64> {
        self.inner.max_work().map(|w| w as f64)
    }

    /// Returns the configured wall-clock duration cap in milliseconds, if any.
    pub fn max_duration_ms(&self) -> Option<f64> {
        self.inner.max_duration().map(duration_to_ms)
    }

    /// Returns the configured difficulty-attribution granularity.
    pub fn level_granularity(&self) -> LevelGranularity {
        self.inner.level_granularity().into()
    }

    /// Returns the fallback mine density prior.
    pub fn fallback_density(&self) -> f64 {
        self.inner.fallback_density()
    }

    /// Extracts the work and duration limits into a [`SolveLimits`].
    pub fn limits(&self) -> SolveLimits {
        self.inner.limits().into()
    }
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Completion summary and remaining budget returned by [`MineField::solve_with_options`] and
/// [`MineField::calculate_probabilities_with_options`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveOutcome {
    inner: CoreSolveOutcome,
}

#[wasm_bindgen]
impl SolveOutcome {
    /// Returns `true` if all requested work completed without interruption or oversized skips.
    pub fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }

    /// Returns `true` if solving stopped early because `max_work` or `max_duration_ms` expired.
    pub fn was_interrupted(&self) -> bool {
        self.inner.was_interrupted()
    }

    /// Returns `true` if at least one active frontier region exceeded size limits and was skipped.
    pub fn has_skipped_too_large(&self) -> bool {
        self.inner.has_skipped_too_large()
    }

    /// Returns `true` if at least one safe cell is currently known.
    pub fn has_safe_cell(&self) -> bool {
        self.inner.has_safe_cell()
    }

    /// Returns remaining work units if `max_work` was set, or `undefined`.
    pub fn remaining_work(&self) -> Option<f64> {
        self.inner.remaining_work().map(|w| w as f64)
    }

    /// Returns remaining wall-clock duration in milliseconds if `max_duration_ms` was set.
    pub fn remaining_duration_ms(&self) -> Option<f64> {
        self.inner.remaining_duration().map(duration_to_ms)
    }

    /// Returns [`SolveOptions`] carrying the remaining budgets for reuse on a subsequent call.
    pub fn remaining_options(&self) -> SolveOptions {
        SolveOptions {
            inner: self.inner.remaining_options(),
        }
    }
}

/// Generates `#[wasm_bindgen]` `MineField` forwarding methods on `$ty`.
macro_rules! impl_mine_field_methods {
    ($ty:ty, $accessor:ident, $mut_accessor:ident) => {
        #[wasm_bindgen]
        impl $ty {
            /// Returns the grid dimensions.
            pub fn dimensions(&self) -> Dimensions {
                self.$accessor().dimensions().into()
            }

            /// Returns the total mine count, if configured.
            pub fn mine_count(&self) -> Option<u32> {
                self.$accessor().mine_count()
            }

            /// Returns the number of currently opened cells.
            pub fn opened_count(&self) -> u32 {
                self.$accessor().opened_count()
            }

            /// Returns the number of remaining unresolved `Unknown` cells (excluding inferred
            /// cells).
            pub fn unknown_count(&self) -> u32 {
                self.$accessor().unknown_count()
            }

            /// Returns the number of interior wall cells (`@`).
            pub fn wall_count(&self) -> u32 {
                self.$accessor().wall_count()
            }

            /// Returns `true` when all non-mine cells have been revealed without contradictions.
            pub fn is_won(&self) -> bool {
                self.$accessor().is_won()
            }

            /// Returns the visible + solver-inferred [`BoardCell`] at `point` on the [`MineField`].
            pub fn cell(&self, point: &Point) -> Result<BoardCell, JsError> {
                let pt = CorePoint::from(point);
                let dims = self.$accessor().dimensions();
                if !dims.contains(pt) {
                    return Err(JsError::new(&format!(
                        "Coordinates {pt} are outside the mine field ({dims})"
                    )));
                }
                Ok(self.$accessor().cell(pt).into())
            }

            /// Returns every [`BoardCell`] in row-major order.
            pub fn cells(&self) -> Vec<BoardCell> {
                self.$accessor().cells().map(Into::into).collect()
            }

            /// Returns cumulative per-[`DifficultyLevel`] inference accounting for the
            /// [`MineField`].
            pub fn inference_stats(&self) -> InferenceStats {
                (*self.$accessor().inference_stats()).into()
            }

            /// Applies a single [`Cell`] update without running solver deductions.
            pub fn set_cell(&mut self, cell: &Cell) -> Result<(), JsError> {
                self.$mut_accessor()
                    .set_cell((*cell).into())
                    .map_err(to_js_err)
            }

            /// Applies a batch of [`Cell`] updates without running solver deductions.
            pub fn set_cells(&mut self, cells: Vec<Cell>) -> Result<(), JsError> {
                self.$mut_accessor()
                    .set_cells(cells.into_iter().map(CoreCell::from))
                    .map_err(to_js_err)
            }

            /// Returns `true` if any unknown cell is currently deduced as safe.
            pub fn has_inferred_safe_cells(&self) -> bool {
                self.$accessor().has_inferred_safe_cells()
            }

            /// Returns all unknown [`Point`] coordinates currently deduced as safe.
            pub fn inferred_safe_cells(&self) -> Vec<Point> {
                self.$accessor()
                    .inferred_safe_cells()
                    .map(Into::into)
                    .collect()
            }

            /// Returns `true` if any unknown cell is currently deduced as a mine.
            pub fn has_inferred_mine_cells(&self) -> bool {
                self.$accessor().has_inferred_mine_cells()
            }

            /// Returns all unknown [`Point`] coordinates currently deduced as mines.
            pub fn inferred_mine_cells(&self) -> Vec<Point> {
                self.$accessor()
                    .inferred_mine_cells()
                    .map(Into::into)
                    .collect()
            }

            /// Returns `true` if any unknown cell is deduced as either safe or a mine.
            pub fn has_inferred_cells(&self) -> bool {
                self.$accessor().has_inferred_cells()
            }

            /// Returns all contradictory opened cell [`Point`] coordinates.
            pub fn invalid_cells(&self) -> Vec<Point> {
                self.$accessor().invalid_cells().map(Into::into).collect()
            }

            /// Returns the calculated or trivial [`CellProbability`] for `point`.
            pub fn cell_probability(&self, point: &Point) -> Result<CellProbability, JsError> {
                let pt = CorePoint::from(point);
                let dims = self.$accessor().dimensions();
                if !dims.contains(pt) {
                    return Err(JsError::new(&format!(
                        "Coordinates {pt} are outside the mine field ({dims})"
                    )));
                }
                Ok(self.$accessor().cell_probability(pt).into())
            }

            /// Returns the common [`CellProbability`] for un-inferred `Unknown` exterior cells.
            pub fn exterior_probability(&self) -> CellProbability {
                self.$accessor().exterior_probability().into()
            }

            /// Returns all currently `Unknown` exterior cell coordinates.
            pub fn exterior_cells(&self) -> Vec<Point> {
                self.$accessor().exterior_cells().map(Into::into).collect()
            }

            /// Returns all currently `Unknown` frontier cells paired with their
            /// [`CellProbability`] (sorted safest-first when probabilities have been calculated).
            pub fn frontier_cells(&self) -> Vec<FrontierCell> {
                self.$accessor().frontier_cells().map(Into::into).collect()
            }

            /// Progressively runs solver deductions until at least one safe cell is deduced.
            pub fn solve_until_safe(&mut self) -> bool {
                self.$mut_accessor().solve_until_safe()
            }

            /// Like `solve_until_safe()`, bounded to `timeout_ms` milliseconds.
            pub fn solve_until_safe_with_timeout(
                &mut self,
                timeout_ms: f64,
            ) -> Result<bool, JsError> {
                let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
                Ok(self.$mut_accessor().solve_until_safe_with_timeout(dur))
            }

            /// Runs exhaustive logical solver deductions without calculating marginal
            /// probabilities.
            pub fn solve(&mut self) -> bool {
                self.$mut_accessor().solve()
            }

            /// Like `solve()`, bounded to `timeout_ms` milliseconds.
            pub fn solve_with_timeout(&mut self, timeout_ms: f64) -> Result<bool, JsError> {
                let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
                Ok(self.$mut_accessor().solve_with_timeout(dur))
            }

            /// Runs logical deductions governed by `options`, returning a [`SolveOutcome`].
            pub fn solve_with_options(&mut self, options: &SolveOptions) -> SolveOutcome {
                SolveOutcome {
                    inner: self.$mut_accessor().solve_with_options(options.inner),
                }
            }

            /// Computes marginal mine probabilities across all unresolved frontier and exterior
            /// cells.
            pub fn calculate_probabilities(&mut self) -> bool {
                self.$mut_accessor().calculate_probabilities()
            }

            /// Like `calculate_probabilities()`, bounded to `timeout_ms` milliseconds.
            pub fn calculate_probabilities_with_timeout(
                &mut self,
                timeout_ms: f64,
            ) -> Result<bool, JsError> {
                let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
                Ok(self
                    .$mut_accessor()
                    .calculate_probabilities_with_timeout(dur))
            }

            /// Like `calculate_probabilities()`, governed by `options` and returning
            /// [`SolveOutcome`].
            pub fn calculate_probabilities_with_options(
                &mut self,
                options: &SolveOptions,
            ) -> SolveOutcome {
                SolveOutcome {
                    inner: self
                        .$mut_accessor()
                        .calculate_probabilities_with_options(options.inner),
                }
            }

            /// Calculates probabilities if needed and returns the safest unknown cell coordinate.
            pub fn best_guess(&mut self) -> Option<Point> {
                self.$mut_accessor().best_guess().map(Into::into)
            }

            /// Returns the safest unknown cell using only already-available
            /// probabilities/inferences.
            pub fn best_guess_fast(&self) -> Option<Point> {
                self.$accessor().best_guess_fast().map(Into::into)
            }
        }
    };
}

/// Standalone Minesweeper probability/logic solver backed by [`CoreMineField`].
#[wasm_bindgen]
pub struct MineField {
    inner: CoreMineField,
}

impl MineField {
    fn field(&self) -> &CoreMineField {
        &self.inner
    }

    fn field_mut(&mut self) -> &mut CoreMineField {
        &mut self.inner
    }
}

#[wasm_bindgen]
impl MineField {
    /// Creates an empty [`MineField`] of `dimensions` with optional `mine_count`.
    #[wasm_bindgen(constructor)]
    pub fn new(dimensions: &Dimensions, mine_count: Option<u32>) -> Result<MineField, JsError> {
        let dims = CoreDimensions::from(dimensions);
        let field = match mine_count {
            Some(mines) => {
                CoreMineField::try_with_mine_count(CoreBoardConfig::from_dimensions(dims, mines))
            }
            None => CoreMineField::try_new(dims),
        };
        field.map(|inner| Self { inner }).map_err(to_js_err)
    }

    /// Creates a [`MineField`] of `dimensions` with optional `mine_count` and initial `cells`
    /// mapping coordinates to [`CellValue`]s.
    pub fn from_cells(
        dimensions: &Dimensions,
        mine_count: Option<u32>,
        cells: Vec<Cell>,
    ) -> Result<MineField, JsError> {
        let mut field = Self::new(dimensions, mine_count)?;
        field.set_cells(cells)?;
        Ok(field)
    }

    /// Resets the field to all `Unknown` cells, optionally updating `mine_count`.
    pub fn reset(&mut self, mine_count: Option<u32>) -> Result<(), JsError> {
        self.inner.reset(mine_count).map_err(to_js_err)
    }

    /// Formats the field state as an ASCII spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }
}

impl_mine_field_methods!(MineField, field, field_mut);

/// Generates `#[wasm_bindgen]` `Board` read methods on `$ty`.
macro_rules! impl_board_read_methods {
    ($ty:ty, $accessor:ident) => {
        #[wasm_bindgen]
        impl $ty {
            /// Width of the board in cells.
            pub fn width(&self) -> u32 {
                self.$accessor().width()
            }

            /// Height of the board in cells.
            pub fn height(&self) -> u32 {
                self.$accessor().height()
            }

            /// Computes the standard 3BV (Bechtel's Board Benchmark Value) for the underlying
            /// board.
            pub fn bbbv(&self) -> u32 {
                self.$accessor().bbbv()
            }

            /// Returns the ground-truth [`CellValue`] (`Mine`, `Wall`, or `Opened(0..=8)`) at
            /// `point` on the underlying [`Board`].
            ///
            /// Unlike `MineField.cell(point)` / `Game.cell(point)` which return the
            /// player-visible and solver-inferred `BoardCell`, `board_cell(point)` always reads
            /// the hidden ground-truth layout.
            pub fn board_cell(&self, point: &Point) -> Result<CellValue, JsError> {
                let pt = CorePoint::from(point);
                let dims = self.$accessor().dimensions();
                if !dims.contains(pt) {
                    return Err(JsError::new(&format!(
                        "Coordinates {pt} are outside the board ({dims})"
                    )));
                }
                Ok(self.$accessor().cell_value(pt).into())
            }

            /// Returns `true` if `point` contains a mine on the underlying [`Board`].
            pub fn is_mine(&self, point: &Point) -> Result<bool, JsError> {
                let pt = CorePoint::from(point);
                let dims = self.$accessor().dimensions();
                if !dims.contains(pt) {
                    return Err(JsError::new(&format!(
                        "Coordinates {pt} are outside the board ({dims})"
                    )));
                }
                Ok(self.$accessor().is_mine(pt))
            }

            /// Returns `true` if `point` is an interior wall on the underlying [`Board`].
            pub fn is_wall(&self, point: &Point) -> Result<bool, JsError> {
                let pt = CorePoint::from(point);
                let dims = self.$accessor().dimensions();
                if !dims.contains(pt) {
                    return Err(JsError::new(&format!(
                        "Coordinates {pt} are outside the board ({dims})"
                    )));
                }
                Ok(self.$accessor().is_wall(pt))
            }

            /// Returns all mine [`Point`] coordinates in row-major order.
            pub fn mines(&self) -> Vec<Point> {
                self.$accessor().mines().map(Into::into).collect()
            }

            /// Returns all interior wall [`Point`] coordinates in row-major order.
            pub fn walls(&self) -> Vec<Point> {
                self.$accessor().walls().map(Into::into).collect()
            }
        }
    };
}

/// Complete ground-truth mine placements, interior walls, and adjacent mine counts.
#[wasm_bindgen]
pub struct Board {
    inner: CoreBoard,
}

impl Board {
    fn board_ref(&self) -> &CoreBoard {
        &self.inner
    }
}

#[wasm_bindgen]
impl Board {
    /// Creates an empty [`Board`] of `dimensions` with zero mines and zero walls.
    pub fn empty(dimensions: &Dimensions) -> Result<Board, JsError> {
        CoreBoard::try_empty(dimensions.into())
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Creates a [`Board`] of `dimensions` with mines placed at `mines`.
    pub fn from_points(dimensions: &Dimensions, mines: Vec<Point>) -> Result<Board, JsError> {
        CoreBoard::try_from_points(dimensions.into(), mines.into_iter().map(CorePoint::from))
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Creates a [`Board`] of `dimensions` with mines at `mines` and interior walls at `walls`.
    pub fn from_points_with_walls(
        dimensions: &Dimensions,
        mines: Vec<Point>,
        walls: Vec<Point>,
    ) -> Result<Board, JsError> {
        CoreBoard::try_from_points_with_walls(
            dimensions.into(),
            mines.into_iter().map(CorePoint::from),
            walls.into_iter().map(CorePoint::from),
        )
        .map(|inner| Self { inner })
        .map_err(to_js_err)
    }

    /// Generates a random [`Board`] with a mine-free 3×3 neighborhood around `start`.
    pub fn random_zero_region(
        config: &BoardConfig,
        start: &Point,
        fill_random: Function,
    ) -> Result<Board, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        CoreBoard::try_random(
            config.inner,
            CoreStartConstraint::ZeroRegion(start.into()),
            entropy,
        )
        .map(|inner| Self { inner })
        .map_err(to_js_err)
    }

    /// Generates a random [`Board`] deterministically from `seed` with a mine-free 3×3 region.
    pub fn random_zero_region_seeded(
        config: &BoardConfig,
        start: &Point,
        seed: u32,
    ) -> Result<Board, JsError> {
        CoreBoard::try_random(
            config.inner,
            CoreStartConstraint::ZeroRegion(start.into()),
            seed as u64,
        )
        .map(|inner| Self { inner })
        .map_err(to_js_err)
    }

    /// Generates a random [`Board`] guaranteeing `start` is mine-free.
    pub fn random_safe_cell(
        config: &BoardConfig,
        start: &Point,
        fill_random: Function,
    ) -> Result<Board, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        CoreBoard::try_random(
            config.inner,
            CoreStartConstraint::SafeCell(start.into()),
            entropy,
        )
        .map(|inner| Self { inner })
        .map_err(to_js_err)
    }

    /// Generates a random [`Board`] with unconstrained mine placement.
    pub fn random_unconstrained(
        config: &BoardConfig,
        fill_random: Function,
    ) -> Result<Board, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        CoreBoard::try_random(config.inner, CoreStartConstraint::Unconstrained, entropy)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Grid dimensions.
    pub fn dimensions(&self) -> Dimensions {
        self.inner.dimensions().into()
    }

    /// Total number of mines on the board.
    pub fn mine_count(&self) -> u32 {
        self.inner.mine_count()
    }

    /// Total number of interior wall cells on the board.
    pub fn wall_count(&self) -> u32 {
        self.inner.wall_count()
    }

    /// Creates a playable [`Game`] from a clone of this board.
    pub fn to_game(&self) -> Game {
        Game {
            inner: self.inner.to_game(),
        }
    }

    /// Consumes this [`Board`] into a playable [`Game`] without cloning.
    pub fn into_game(self) -> Game {
        Game {
            inner: self.inner.into_game(),
        }
    }

    /// Formats the ground-truth board as an ASCII spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }
}

impl_board_read_methods!(Board, board_ref);

/// Interactive Minesweeper game pairing a ground-truth [`Board`] with a live [`MineField`].
#[wasm_bindgen]
pub struct Game {
    inner: CoreGame,
}

impl Game {
    fn board_ref(&self) -> &CoreBoard {
        self.inner.board()
    }

    fn field(&self) -> &CoreMineField {
        self.inner.mine_field()
    }

    fn field_mut(&mut self) -> &mut CoreMineField {
        self.inner.mine_field_mut()
    }

    fn validate_points(&self, points: &[Point]) -> Result<(), JsError> {
        let dims = self.inner.board().dimensions();
        for pt in points {
            let core_pt = CorePoint::from(pt);
            if !dims.contains(core_pt) {
                return Err(JsError::new(&format!(
                    "Point {core_pt} is out of bounds for {dims}"
                )));
            }
        }
        Ok(())
    }
}

#[wasm_bindgen]
impl Game {
    /// Creates an empty [`Game`] of `dimensions` with zero mines.
    #[wasm_bindgen(constructor)]
    pub fn new(dimensions: &Dimensions) -> Result<Game, JsError> {
        CoreGame::try_empty(dimensions.into())
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Creates a [`Game`] wrapping an existing [`Board`].
    pub fn from_board(board: Board) -> Game {
        Self {
            inner: CoreGame::from_board(board.inner),
        }
    }

    /// Creates a [`Game`] from an existing [`Board`] and immediately exposes `exposed` coordinates
    /// on its [`MineField`].
    pub fn from_board_with_exposed(board: Board, exposed: Vec<Point>) -> Result<Game, JsError> {
        let mut game = Self::from_board(board);
        game.expose_points(exposed)?;
        Ok(game)
    }

    /// Creates a [`Game`] of `dimensions` with mines placed at `mines`.
    pub fn from_points(dimensions: &Dimensions, mines: Vec<Point>) -> Result<Game, JsError> {
        CoreGame::try_from_points(dimensions.into(), mines.into_iter().map(CorePoint::from))
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Creates a [`Game`] of `dimensions` with mines at `mines` and interior walls at `walls`.
    pub fn from_points_with_walls(
        dimensions: &Dimensions,
        mines: Vec<Point>,
        walls: Vec<Point>,
    ) -> Result<Game, JsError> {
        CoreGame::try_from_points_with_walls(
            dimensions.into(),
            mines.into_iter().map(CorePoint::from),
            walls.into_iter().map(CorePoint::from),
        )
        .map(|inner| Self { inner })
        .map_err(to_js_err)
    }

    /// Generates a random [`Game`] with a mine-free 3×3 neighborhood around `start`.
    pub fn random_zero_region(
        config: &BoardConfig,
        start: &Point,
        fill_random: Function,
    ) -> Result<Game, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        CoreGame::try_random(
            config.inner,
            CoreStartConstraint::ZeroRegion(start.into()),
            entropy,
        )
        .map(|inner| Self { inner })
        .map_err(to_js_err)
    }

    /// Generates a random [`Game`] deterministically from `seed` with a mine-free 3×3 region.
    pub fn random_zero_region_seeded(
        config: &BoardConfig,
        start: &Point,
        seed: u32,
    ) -> Result<Game, JsError> {
        CoreGame::try_random(
            config.inner,
            CoreStartConstraint::ZeroRegion(start.into()),
            seed as u64,
        )
        .map(|inner| Self { inner })
        .map_err(to_js_err)
    }

    /// Generates a random [`Game`] guaranteeing `start` is mine-free.
    pub fn random_safe_cell(
        config: &BoardConfig,
        start: &Point,
        fill_random: Function,
    ) -> Result<Game, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        CoreGame::try_random(
            config.inner,
            CoreStartConstraint::SafeCell(start.into()),
            entropy,
        )
        .map(|inner| Self { inner })
        .map_err(to_js_err)
    }

    /// Generates a random [`Game`] with unconstrained mine placement.
    pub fn random_unconstrained(
        config: &BoardConfig,
        fill_random: Function,
    ) -> Result<Game, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        CoreGame::try_random(config.inner, CoreStartConstraint::Unconstrained, entropy)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Consumes this [`Game`] and returns the ground-truth [`Board`] without cloning.
    pub fn into_board(self) -> Board {
        Board {
            inner: self.inner.into_board(),
        }
    }

    /// Consumes this [`Game`] and returns the [`MineField`] without cloning.
    pub fn into_mine_field(self) -> MineField {
        MineField {
            inner: self.inner.into_mine_field(),
        }
    }

    /// Reveals the ground-truth values at `points` on the [`MineField`] without flood-filling.
    pub fn expose_points(&mut self, points: Vec<Point>) -> Result<(), JsError> {
        self.validate_points(&points)?;
        self.inner
            .expose_points(points.into_iter().map(CorePoint::from));
        Ok(())
    }

    /// Reverts `points` on the [`MineField`] back to `Unknown`.
    pub fn hide_points(&mut self, points: Vec<Point>) -> Result<(), JsError> {
        self.validate_points(&points)?;
        self.inner
            .hide_points(points.into_iter().map(CorePoint::from));
        Ok(())
    }

    /// Reveals `points` and recursively flood-fills any revealed `0`-count regions.
    pub fn expand_points(&mut self, points: Vec<Point>) -> Result<(), JsError> {
        self.validate_points(&points)?;
        self.inner
            .expand_points(points.into_iter().map(CorePoint::from));
        Ok(())
    }

    /// Expands all currently inferred safe cells (flood-filling zeros) and returns `true` if any
    /// were opened.
    pub fn expand_inferred_safe(&mut self) -> bool {
        self.inner.expand_inferred_safe()
    }

    /// Returns the safest unknown, non-mine cell using already-available probabilities/inferences.
    pub fn hint(&self) -> Option<Point> {
        self.inner.hint().map(Into::into)
    }

    /// Formats the underlying ground-truth [`Board`] as an ASCII spec string.
    pub fn board_to_spec(&self) -> String {
        self.inner.board().to_string()
    }

    /// Formats the combined board + visible field state as a two-part (`===`) ASCII spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }
}

impl_board_read_methods!(Game, board_ref);
impl_mine_field_methods!(Game, field, field_mut);

/// Strategy used by [`BoardHunter`] when a candidate board stalls on a guess.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HuntStrategy {
    /// Discard any stalled candidate and sample a fresh random board.
    UniformRejection = 0,
    /// Relocate a frontier mine to an unrevealed exterior safe cell when stalled >= 70% solved.
    GuidedRepair = 1,
}

impl From<CoreHuntStrategy> for HuntStrategy {
    fn from(s: CoreHuntStrategy) -> Self {
        match s {
            CoreHuntStrategy::UniformRejection => Self::UniformRejection,
            CoreHuntStrategy::GuidedRepair => Self::GuidedRepair,
        }
    }
}

impl From<HuntStrategy> for CoreHuntStrategy {
    fn from(s: HuntStrategy) -> Self {
        match s {
            HuntStrategy::UniformRejection => Self::UniformRejection,
            HuntStrategy::GuidedRepair => Self::GuidedRepair,
        }
    }
}

/// Rough heuristic estimate of candidate attempts and duration for a hunt.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuntEstimate {
    inner: CoreHuntEstimate,
}

#[wasm_bindgen]
impl HuntEstimate {
    /// Estimated mean number of candidate boards required.
    pub fn expected_attempts(&self) -> f64 {
        self.inner.expected_attempts()
    }

    /// Rough wall-clock duration estimate in milliseconds, or `undefined` if unsatisfiable.
    pub fn expected_duration_ms(&self) -> Option<f64> {
        self.inner.expected_duration().map(duration_to_ms)
    }

    /// Estimated probability in `[0.0, 1.0]` that a random board satisfies the criteria.
    pub fn pass_probability(&self) -> f64 {
        self.inner.pass_probability()
    }

    /// Formats the estimate as a human-readable summary.
    pub fn to_string(&self) -> String {
        self.inner.to_string()
    }
}

/// Criteria controlling which boards [`BoardHunter`] accepts.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuntCriteria {
    inner: CoreHuntCriteria,
}

#[wasm_bindgen]
impl HuntCriteria {
    /// Creates unbounded criteria allowing any number of guesses (`0..=u32::MAX`).
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: CoreHuntCriteria::new(),
        }
    }

    /// Requires boards completely solvable without guessing (`max_guesses == 0`).
    pub fn no_guess() -> Self {
        Self {
            inner: CoreHuntCriteria::no_guess(),
        }
    }

    /// A `no_guess` config rejecting any deductions beyond [`DifficultyLevel::Basic`].
    pub fn trivial() -> Self {
        Self {
            inner: CoreHuntCriteria::trivial(),
        }
    }

    /// A `no_guess` config rejecting any deductions beyond [`DifficultyLevel::Pair`].
    pub fn easy() -> Self {
        Self {
            inner: CoreHuntCriteria::easy(),
        }
    }

    /// Sets inclusive `[min, max]` guess-count bounds (`undefined` = unbounded).
    pub fn with_guesses(&mut self, min: Option<u32>, max: Option<u32>) {
        self.inner = self.inner.with_guesses(u32_range(min, max));
    }

    /// Returns the configured minimum guess count.
    pub fn min_guesses(&self) -> u32 {
        self.inner.min_guesses()
    }

    /// Returns the configured maximum guess count (`u32::MAX` when unbounded).
    pub fn max_guesses(&self) -> u32 {
        self.inner.max_guesses()
    }

    /// Sets inclusive `[min, max]` cell inference count bounds at `level` (`undefined` = unbounded).
    pub fn with_inferences(
        &mut self,
        level: DifficultyLevel,
        min: Option<u32>,
        max: Option<u32>,
    ) {
        self.inner = self
            .inner
            .with_inferences(level.into(), u32_range(min, max));
    }

    /// Returns the configured minimum inference count at `level`.
    pub fn min_inferences(&self, level: DifficultyLevel) -> u32 {
        self.inner.min_inferences(level.into())
    }

    /// Returns the configured maximum inference count at `level`.
    pub fn max_inferences(&self, level: DifficultyLevel) -> u32 {
        self.inner.max_inferences(level.into())
    }

    /// Sets inclusive `[min, max]` escalation wave count bounds at `level` (`undefined` = unbounded).
    pub fn with_waves(&mut self, level: DifficultyLevel, min: Option<u32>, max: Option<u32>) {
        self.inner = self.inner.with_waves(level.into(), u32_range(min, max));
    }

    /// Returns the configured minimum wave count at `level`.
    pub fn min_waves(&self, level: DifficultyLevel) -> u32 {
        self.inner.min_waves(level.into())
    }

    /// Returns the configured maximum wave count at `level`.
    pub fn max_waves(&self, level: DifficultyLevel) -> u32 {
        self.inner.max_waves(level.into())
    }

    /// Sets inclusive `[min, max]` difficulty score bounds (`undefined` = unbounded).
    pub fn with_difficulty_score(&mut self, min: Option<f64>, max: Option<f64>) {
        self.inner = self.inner.with_difficulty_score(f64_range(min, max));
    }

    /// Returns the configured minimum difficulty score, if any.
    pub fn min_difficulty_score(&self) -> Option<f64> {
        self.inner.min_difficulty_score()
    }

    /// Returns the configured maximum difficulty score, if any.
    pub fn max_difficulty_score(&self) -> Option<f64> {
        self.inner.max_difficulty_score()
    }

    /// Configures the [`HuntStrategy`] used when a candidate stalls on a guess.
    pub fn with_strategy(&mut self, strategy: HuntStrategy) {
        self.inner = self.inner.with_strategy(strategy.into());
    }

    /// Returns the configured [`HuntStrategy`].
    pub fn strategy(&self) -> HuntStrategy {
        self.inner.strategy().into()
    }

    /// Picks a random starting cell per candidate with a mine-free 3×3 region (default).
    pub fn with_random_zero_region(&mut self) {
        self.inner = self.inner.with_start(CoreHuntStart::RandomZeroRegion);
    }

    /// Picks a random starting cell per candidate guaranteed to be mine-free.
    pub fn with_random_safe_cell(&mut self) {
        self.inner = self.inner.with_start(CoreHuntStart::RandomSafeCell);
    }

    /// Uses a fixed starting `point` with a mine-free 3×3 neighborhood.
    pub fn with_fixed_zero_region(&mut self, point: &Point) {
        self.inner = self
            .inner
            .with_start_constraint(CoreStartConstraint::ZeroRegion(point.into()));
    }

    /// Uses a fixed starting `point` guaranteed to be mine-free.
    pub fn with_fixed_safe_cell(&mut self, point: &Point) {
        self.inner = self
            .inner
            .with_start_constraint(CoreStartConstraint::SafeCell(point.into()));
    }

    /// Leaves starting mine placement unconstrained (`start()` on [`HuntedBoard`] will be
    /// `undefined`).
    pub fn with_unconstrained_start(&mut self) {
        self.inner = self
            .inner
            .with_start_constraint(CoreStartConstraint::Unconstrained);
    }

    /// Returns the fixed starting coordinate if a fixed `ZeroRegion` or `SafeCell` start is set.
    pub fn fixed_start_point(&self) -> Option<Point> {
        match self.inner.start() {
            CoreHuntStart::Fixed(
                CoreStartConstraint::ZeroRegion(pt) | CoreStartConstraint::SafeCell(pt),
            ) => Some(pt.into()),
            _ => None,
        }
    }

    /// Returns a heuristic estimate of attempts and time required to satisfy these criteria.
    pub fn estimate_for(&self, config: &BoardConfig) -> HuntEstimate {
        HuntEstimate {
            inner: self.inner.estimate_for(config.inner),
        }
    }

    /// Like `estimate_for()`, using a caller-supplied `us_per_cell` speed calibration (e.g. from
    /// `BoardHunter.calibrate()`).
    pub fn estimate_for_with_us_per_cell(
        &self,
        config: &BoardConfig,
        us_per_cell: f64,
    ) -> HuntEstimate {
        HuntEstimate {
            inner: self
                .inner
                .estimate_for_with_us_per_cell(config.inner, us_per_cell),
        }
    }
}

impl Default for HuntCriteria {
    fn default() -> Self {
        Self::new()
    }
}

/// Progress snapshot passed to `on_progress` callbacks during a hunt.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuntProgress {
    /// Candidate boards evaluated so far.
    pub attempts: f64,
    /// Best difficulty score found so far (during `hunt_hardest*` calls), or `undefined`.
    pub best_score: Option<f64>,
    /// Deterministic solver work units consumed so far.
    pub work_used: f64,
}

/// Qualifying board returned by [`BoardHunter`].
#[wasm_bindgen]
#[derive(Clone)]
pub struct HuntedBoard {
    inner: CoreHuntedBoard,
}

impl HuntedBoard {
    fn board_ref(&self) -> &CoreBoard {
        self.inner.board()
    }
}

#[wasm_bindgen]
impl HuntedBoard {
    /// Returns a clone of the underlying ground-truth [`Board`].
    pub fn board(&self) -> Board {
        Board {
            inner: self.inner.board().clone(),
        }
    }

    /// Consumes `self` and returns the underlying ground-truth [`Board`] without cloning.
    pub fn into_board(self) -> Board {
        Board {
            inner: self.inner.into_board(),
        }
    }

    /// Dimensions of the generated board.
    pub fn dimensions(&self) -> Dimensions {
        self.inner.dimensions().into()
    }

    /// Number of mines placed on the generated board.
    pub fn mine_count(&self) -> u32 {
        self.inner.mine_count()
    }

    /// Starting cell coordinate to open first, or `undefined` if unconstrained.
    pub fn start(&self) -> Option<Point> {
        self.inner.start().map(Into::into)
    }

    /// Number of candidate boards evaluated to find this board.
    pub fn attempts(&self) -> f64 {
        self.inner.attempts() as f64
    }

    /// Number of guesses required when solving from `start()`.
    pub fn guesses(&self) -> u32 {
        self.inner.guesses()
    }

    /// Per-[`DifficultyLevel`] inference statistics recorded while solving from `start()`.
    pub fn inference_stats(&self) -> InferenceStats {
        (*self.inner.inference_stats()).into()
    }

    /// Composite difficulty score of the board.
    pub fn difficulty_score(&self) -> f64 {
        self.inner.difficulty_score()
    }

    /// Creates a playable [`Game`] from a clone of this board.
    pub fn to_game(&self) -> Game {
        Game {
            inner: self.inner.to_game(),
        }
    }

    /// Consumes this [`HuntedBoard`] into a playable [`Game`] without cloning.
    pub fn into_game(self) -> Game {
        Game {
            inner: self.inner.into_game(),
        }
    }

    /// Formats the underlying ground-truth board as an ASCII spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }
}

impl_board_read_methods!(HuntedBoard, board_ref);

/// Result of a bounded or progress-monitored [`BoardHunter`] search.
#[wasm_bindgen]
pub struct HuntOutcome {
    inner: CoreHuntOutcome,
}

#[wasm_bindgen]
impl HuntOutcome {
    /// Returns a clone of the qualifying [`HuntedBoard`], if one was found.
    pub fn board(&self) -> Option<HuntedBoard> {
        self.inner
            .board()
            .cloned()
            .map(|inner| HuntedBoard { inner })
    }

    /// Consumes this [`HuntOutcome`] and returns the qualifying [`HuntedBoard`] without cloning.
    pub fn into_board(self) -> Option<HuntedBoard> {
        self.inner
            .into_board()
            .map(|inner| HuntedBoard { inner })
    }

    /// Total candidate boards evaluated during this hunt call.
    pub fn attempts(&self) -> f64 {
        self.inner.attempts() as f64
    }

    /// Returns `true` if the hunt stopped due to `max_work`, `max_duration_ms`, or cancellation.
    pub fn was_interrupted(&self) -> bool {
        self.inner.was_interrupted()
    }

    /// Returns remaining work units if `max_work` was configured, or `undefined`.
    pub fn remaining_work(&self) -> Option<f64> {
        self.inner.remaining_work().map(|w| w as f64)
    }

    /// Returns remaining wall-clock duration in milliseconds if `max_duration_ms` was configured.
    pub fn remaining_duration_ms(&self) -> Option<f64> {
        self.inner.remaining_duration().map(duration_to_ms)
    }

    /// Returns [`SolveLimits`] carrying the remaining work and duration budgets.
    pub fn remaining_limits(&self) -> SolveLimits {
        self.inner.remaining_limits().into()
    }
}

/// Reusable board hunter backed by [`CoreBoardHunter`].
#[wasm_bindgen]
pub struct BoardHunter {
    inner: CoreBoardHunter,
}

impl BoardHunter {
    fn run_hunt(
        &mut self,
        limits: &SolveLimits,
        fill_random: Function,
        on_progress: Option<&Function>,
        hardest: bool,
    ) -> Result<HuntOutcome, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        let mut cb = |progress: &CoreHuntProgress| match on_progress {
            Some(f) => call_progress(f, progress),
            None => ControlFlow::Continue(()),
        };
        let outcome = if hardest {
            self.inner
                .hunt_hardest_with_progress(limits.inner, entropy, &mut cb)
        } else {
            self.inner
                .hunt_with_progress(limits.inner, entropy, &mut cb)
        }
        .map_err(to_js_err)?;
        Ok(HuntOutcome { inner: outcome })
    }

    fn run_hunt_seeded(
        &mut self,
        limits: &SolveLimits,
        seed: u32,
        on_progress: Option<&Function>,
        hardest: bool,
    ) -> Result<HuntOutcome, JsError> {
        let mut cb = |progress: &CoreHuntProgress| match on_progress {
            Some(f) => call_progress(f, progress),
            None => ControlFlow::Continue(()),
        };
        let outcome = if hardest {
            self.inner
                .hunt_hardest_with_progress(limits.inner, seed as u64, &mut cb)
        } else {
            self.inner
                .hunt_with_progress(limits.inner, seed as u64, &mut cb)
        }
        .map_err(to_js_err)?;
        Ok(HuntOutcome { inner: outcome })
    }
}

#[wasm_bindgen]
impl BoardHunter {
    /// Creates a new [`BoardHunter`] for `config` matching `criteria`.
    #[wasm_bindgen(constructor)]
    pub fn new(config: &BoardConfig, criteria: &HuntCriteria) -> Result<BoardHunter, JsError> {
        CoreBoardHunter::try_new(config.inner, criteria.inner)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Creates a new [`BoardHunter`] targeting [`HuntCriteria::no_guess`] boards for `config`.
    pub fn no_guess(config: &BoardConfig) -> Result<BoardHunter, JsError> {
        CoreBoardHunter::try_no_guess(config.inner)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Dimensions of candidate boards.
    pub fn dimensions(&self) -> Dimensions {
        self.inner.dimensions().into()
    }

    /// Board configuration for candidate boards.
    pub fn board_config(&self) -> BoardConfig {
        BoardConfig {
            inner: self.inner.board_config(),
        }
    }

    /// Width of candidate boards in cells.
    pub fn width(&self) -> u32 {
        self.inner.width()
    }

    /// Height of candidate boards in cells.
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    /// Target mine count for candidate boards.
    pub fn mine_count(&self) -> u32 {
        self.inner.mine_count()
    }

    /// Qualification criteria checked for each candidate board.
    pub fn criteria(&self) -> HuntCriteria {
        HuntCriteria {
            inner: self.inner.criteria(),
        }
    }

    /// Updates `mine_count` for future hunts while preserving internal allocations.
    pub fn set_mine_count(&mut self, mine_count: u32) -> Result<(), JsError> {
        self.inner.set_mine_count(mine_count).map_err(to_js_err)
    }

    /// Updates the qualification criteria checked for future hunts.
    pub fn set_criteria(&mut self, criteria: &HuntCriteria) {
        self.inner.set_criteria(criteria.inner);
    }

    /// Returns a heuristic estimate of attempts and duration for this hunter's config & criteria.
    pub fn estimate(&self) -> HuntEstimate {
        HuntEstimate {
            inner: self.inner.estimate(),
        }
    }

    /// Like `estimate()`, using a caller-supplied `us_per_cell` speed calibration (e.g. from
    /// `calibrate()`).
    pub fn estimate_with_us_per_cell(&self, us_per_cell: f64) -> HuntEstimate {
        HuntEstimate {
            inner: self.inner.estimate_with_us_per_cell(us_per_cell),
        }
    }

    /// Runs a brief (~15 ms) benchmark on `board_config()` to measure `us_per_cell` speed for
    /// `estimate_with_us_per_cell()`.
    pub fn calibrate(&mut self) -> f64 {
        self.inner.calibrate()
    }

    /// Searches random boards using `fill_random: (byteCount: number) => Uint8Array` until one
    /// qualifies.
    pub fn hunt(&mut self, fill_random: Function) -> Result<HuntedBoard, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .hunt(entropy)
            .map(|inner| HuntedBoard { inner })
            .map_err(to_js_err)
    }

    /// Hunts deterministically from a `u32` `seed`.
    pub fn hunt_seeded(&mut self, seed: u32) -> Result<HuntedBoard, JsError> {
        self.inner
            .hunt(seed as u64)
            .map(|inner| HuntedBoard { inner })
            .map_err(to_js_err)
    }

    /// Hunts using `fill_random` until a board qualifies or `limits` expire.
    pub fn hunt_with_limits(
        &mut self,
        limits: &SolveLimits,
        fill_random: Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt(limits, fill_random, None, false)
    }

    /// Hunts deterministically from `seed` until a board qualifies or `limits` expire.
    pub fn hunt_with_limits_seeded(
        &mut self,
        limits: &SolveLimits,
        seed: u32,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt_seeded(limits, seed, None, false)
    }

    /// Hunts using `fill_random` until a board qualifies, `limits` expire, or
    /// `on_progress(progress)` returns `false`.
    pub fn hunt_with_progress(
        &mut self,
        limits: &SolveLimits,
        fill_random: Function,
        on_progress: &Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt(limits, fill_random, Some(on_progress), false)
    }

    /// Hunts deterministically from `seed` until a board qualifies, `limits` expire, or
    /// `on_progress(progress)` returns `false`.
    pub fn hunt_with_progress_seeded(
        &mut self,
        limits: &SolveLimits,
        seed: u32,
        on_progress: &Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt_seeded(limits, seed, Some(on_progress), false)
    }

    /// Searches using `fill_random` for up to `max_duration_ms` milliseconds and returns the
    /// highest-scoring qualifying board found.
    pub fn hunt_hardest(
        &mut self,
        max_duration_ms: f64,
        fill_random: Function,
    ) -> Result<HuntOutcome, JsError> {
        let dur = duration_from_ms(max_duration_ms, "max_duration_ms")?;
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .hunt_hardest(dur, entropy)
            .map(|inner| HuntOutcome { inner })
            .map_err(to_js_err)
    }

    /// Searches deterministically from `seed` for up to `max_duration_ms` milliseconds and returns
    /// the highest-scoring qualifying board found.
    pub fn hunt_hardest_seeded(
        &mut self,
        max_duration_ms: f64,
        seed: u32,
    ) -> Result<HuntOutcome, JsError> {
        let dur = duration_from_ms(max_duration_ms, "max_duration_ms")?;
        self.inner
            .hunt_hardest(dur, seed as u64)
            .map(|inner| HuntOutcome { inner })
            .map_err(to_js_err)
    }

    /// Searches using `fill_random` until `limits` expire, returning the highest-scoring
    /// qualifying board found.
    pub fn hunt_hardest_with_limits(
        &mut self,
        limits: &SolveLimits,
        fill_random: Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt(limits, fill_random, None, true)
    }

    /// Searches deterministically from `seed` until `limits` expire, returning the highest-scoring
    /// qualifying board found.
    pub fn hunt_hardest_with_limits_seeded(
        &mut self,
        limits: &SolveLimits,
        seed: u32,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt_seeded(limits, seed, None, true)
    }

    /// Searches using `fill_random` until `limits` expire or `on_progress(progress)` returns
    /// `false`, returning the highest-scoring qualifying board found.
    pub fn hunt_hardest_with_progress(
        &mut self,
        limits: &SolveLimits,
        fill_random: Function,
        on_progress: &Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt(limits, fill_random, Some(on_progress), true)
    }

    /// Searches deterministically from `seed` until `limits` expire or `on_progress(progress)`
    /// returns `false`, returning the highest-scoring qualifying board found.
    pub fn hunt_hardest_with_progress_seeded(
        &mut self,
        limits: &SolveLimits,
        seed: u32,
        on_progress: &Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt_seeded(limits, seed, Some(on_progress), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hunt_criteria_and_limits_seeded_hunt_flow() {
        let config = BoardConfig::beginner();
        let mut criteria = HuntCriteria::no_guess();
        criteria.with_guesses(Some(0), Some(0));
        criteria.with_waves(DifficultyLevel::Pair, Some(0), Some(5));
        criteria.with_inferences(DifficultyLevel::Complex, Some(0), Some(10));
        criteria.with_difficulty_score(Some(0.0), Some(50.0));
        criteria.with_strategy(HuntStrategy::GuidedRepair);
        criteria.with_fixed_zero_region(&Point::new(0, 0));

        assert_eq!(criteria.min_guesses(), 0);
        assert_eq!(criteria.max_guesses(), 0);
        assert_eq!(criteria.fixed_start_point(), Some(Point::new(0, 0)));
        assert!(criteria.estimate_for(&config).pass_probability() > 0.0);

        let mut limits = SolveLimits::new();
        limits.with_max_work(5_000_000.0).unwrap();
        limits.with_max_duration_ms(5_000.0).unwrap();
        assert_eq!(limits.max_work(), Some(5_000_000.0));
        assert_eq!(limits.max_duration_ms(), Some(5_000.0));

        let mut hunter = BoardHunter::new(&config, &criteria).unwrap();
        let outcome = hunter.hunt_with_limits_seeded(&limits, 42).unwrap();
        let hunted = outcome.into_board().expect("seed 42 should qualify");
        assert_eq!(hunted.start(), Some(Point::new(0, 0)));

        let mut game = hunted.into_game();
        let start = Point::new(0, 0);
        assert!(game.board_cell(&start).unwrap().is_opened());
        assert!(!game.is_mine(&start).unwrap());
        game.expand_points(vec![start]).unwrap();
        while !game.is_won() {
            assert!(game.solve_until_safe());
            assert!(game.expand_inferred_safe());
        }
        assert!(game.is_won());
    }

    #[test]
    fn mine_field_solver_and_probabilities() {
        let mut field = MineField::from_cells(
            &Dimensions::new(4, 2),
            Some(2),
            vec![Cell::opened(&Point::new(3, 1), 1).unwrap()],
        )
        .unwrap();
        field
            .set_cell(&Cell::opened(&Point::new(2, 1), 1).unwrap())
            .unwrap();
        assert!(field.solve());
        assert!(field.calculate_probabilities());
        let guess = field.best_guess().unwrap();
        assert!(field.cell_probability(&guess).unwrap().is_calculated());
        assert!(!field.cells().is_empty());

        let board = Board::from_points(&Dimensions::new(3, 2), vec![Point::new(0, 0)]).unwrap();
        let game = Game::from_board_with_exposed(board, vec![Point::new(1, 0)]).unwrap();
        assert_eq!(
            game.cell(&Point::new(1, 0)).unwrap().value().opened_count(),
            Some(1)
        );
    }
}
