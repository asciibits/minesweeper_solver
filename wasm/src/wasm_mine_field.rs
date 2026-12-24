use js_sys::Function;
use minesweeper_solver::{
    BoardConfig as CoreBoardConfig, ChordStrategy as CoreChordStrategy,
    Dimensions as CoreDimensions, Hint as CoreHint, HintOptions as CoreHintOptions,
    MineField as CoreMineField, Point as CorePoint,
};
use wasm_bindgen::prelude::*;

use crate::{
    wasm_board::Board,
    wasm_cell::{BoardCell, Cell, DifficultyLevel, InferenceStats},
    wasm_grid::{Dimensions, Point},
    wasm_options::{SolveOptions, SolveOutcome},
    wasm_probability::{CellProbability, FrontierCell},
    wasm_utils::{buffered_entropy_from_js, duration_from_ms, to_js_err},
};

/// Controls how `hint_with_options` uses chord recommendations.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChordStrategy {
    /// Never recommend chords; always return a single unknown cell to open.
    None = 0,
    /// Strictly within the current easiest deduction tier, recommend a chord when
    /// `clicks <= cells_opened` and `cells_opened > 1`.
    Local = 1,
    /// Skilled-player ordering: ready chords -> Direct Basic flag+chord -> Direct Pair flag+chord
    /// -> Direct Basic open -> Direct Pair open -> deeper tiers -> probabilistic fallback.
    Skilled = 2,
    /// Search for qualifying chords across all logical tiers before falling back to single-cell
    /// opens.
    Aggressive = 3,
}

impl From<CoreChordStrategy> for ChordStrategy {
    fn from(s: CoreChordStrategy) -> Self {
        match s {
            CoreChordStrategy::None => Self::None,
            CoreChordStrategy::Local => Self::Local,
            CoreChordStrategy::Skilled => Self::Skilled,
            CoreChordStrategy::Aggressive => Self::Aggressive,
        }
    }
}

impl From<ChordStrategy> for CoreChordStrategy {
    fn from(s: ChordStrategy) -> Self {
        match s {
            ChordStrategy::None => Self::None,
            ChordStrategy::Local => Self::Local,
            ChordStrategy::Skilled => Self::Skilled,
            ChordStrategy::Aggressive => Self::Aggressive,
        }
    }
}

/// Configuration for `MineField.hint_with_options()` and `Game.hint_with_options()`.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HintOptions {
    pub(crate) inner: CoreHintOptions,
}

#[wasm_bindgen]
impl HintOptions {
    /// Creates default hint options (`include_mines = true`, `ChordStrategy.None`).
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: CoreHintOptions::new(),
        }
    }

    /// Easiest single-cell opening without mines or chords.
    pub fn easiest() -> Self {
        Self {
            inner: CoreHintOptions::easiest(),
        }
    }

    /// Fully flagged easiest opening (`include_mines = true`, `ChordStrategy.None`).
    pub fn fully_flagged() -> Self {
        Self {
            inner: CoreHintOptions::fully_flagged(),
        }
    }

    /// Level-strict chord mode (`include_mines = true`, `ChordStrategy.Local`).
    pub fn local_chords() -> Self {
        Self {
            inner: CoreHintOptions::local_chords(),
        }
    }

    /// Skilled-player click-saving mode (`include_mines = true`, `ChordStrategy.Skilled`).
    pub fn skilled() -> Self {
        Self {
            inner: CoreHintOptions::skilled(),
        }
    }

    /// Aggressive cross-level chord optimization (`include_mines = true`,
    /// `ChordStrategy.Aggressive`).
    pub fn aggressive() -> Self {
        Self {
            inner: CoreHintOptions::aggressive(),
        }
    }

    /// Controls whether deduced mines participating in an `Open` deduction are included.
    pub fn with_mines(&mut self, include_mines: bool) {
        self.inner = self.inner.with_mines(include_mines);
    }

    /// Returns whether deduced mines participating in `Open` deductions are included.
    #[wasm_bindgen(getter)]
    pub fn include_mines(&self) -> bool {
        self.inner.include_mines()
    }

    /// Sets the `ChordStrategy` used by `hint_with_options`.
    pub fn with_chord_strategy(&mut self, chord_strategy: ChordStrategy) {
        self.inner = self.inner.with_chord_strategy(chord_strategy.into());
    }

    /// Returns the configured `ChordStrategy`.
    #[wasm_bindgen(getter)]
    pub fn chord_strategy(&self) -> ChordStrategy {
        self.inner.chord_strategy().into()
    }

    /// Sets underlying `SolveOptions` (work budget, timeout, and fallback mine density).
    pub fn with_solve_options(&mut self, solve_options: &SolveOptions) {
        self.inner = self.inner.with_solve_options(solve_options.inner);
    }

    /// Returns the underlying `SolveOptions`.
    #[wasm_bindgen(getter)]
    pub fn solve_options(&self) -> SolveOptions {
        SolveOptions {
            inner: self.inner.solve_options(),
        }
    }
}

/// Recommended move returned by `MineField.hint()` and `Game.hint()`.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq)]
pub struct Hint {
    inner: CoreHint,
}

#[wasm_bindgen]
impl Hint {
    /// Returns `true` if this hint recommends flagging `mines()` (if any) and chording `point()`,
    /// or `false` if it recommends flagging `mines()` (if any) and opening `point()`.
    pub fn is_chord(&self) -> bool {
        self.inner.is_chord()
    }

    /// Coordinate of the unknown cell to open (`!is_chord()`), or the already-opened cell to
    /// chord (`is_chord()`).
    pub fn point(&self) -> Point {
        self.inner.point().into()
    }

    /// Mines to mark before executing the action (`Open` or `Chord`).
    pub fn mines(&self) -> Vec<Point> {
        self.inner.mines().iter().copied().map(Into::into).collect()
    }

    /// Returns `true` if this move is backed by a logical deduction, or `false` if it is a
    /// probabilistic fallback guess.
    pub fn is_logical(&self) -> bool {
        self.inner.is_logical()
    }

    /// Lowest `DifficultyLevel` required for this move, or `undefined` for probabilistic guesses.
    pub fn level(&self) -> Option<DifficultyLevel> {
        self.inner.level().map(Into::into)
    }

    /// Mine probability of `point()` for probabilistic guesses, or `undefined` for logical moves.
    pub fn probability(&self) -> Option<f64> {
        self.inner.probability().and_then(|prob| prob.value())
    }
}

impl From<CoreHint> for Hint {
    fn from(inner: CoreHint) -> Self {
        Self { inner }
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

            /// Returns a flat row-major `Int8Array` of visible cell states:
            /// `-1 = Unknown`, `-2 = Mine`, `-3 = Wall`, `0..=8 = Opened(n)`.
            pub fn visible_cells(&self) -> Vec<i8> {
                self.$accessor()
                    .cells()
                    .map(|c| match c.value {
                        ::minesweeper_solver::CellValue::Unknown => -1,
                        ::minesweeper_solver::CellValue::Mine => -2,
                        ::minesweeper_solver::CellValue::Wall => -3,
                        ::minesweeper_solver::CellValue::Opened(n) => n as i8,
                    })
                    .collect()
            }

            /// Returns cumulative per-[`DifficultyLevel`](crate::DifficultyLevel) inference
            /// accounting for the [`MineField`].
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
                    .set_cells(cells.into_iter().map(::minesweeper_solver::Cell::from))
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

            /// Returns deduplicated contradictory opened cell [`Point`] coordinates, including
            /// multi-cell contradictions reachable via basic unit propagation.
            pub fn invalid_cells(&self) -> Vec<Point> {
                self.$accessor().invalid_cells().map(Into::into).collect()
            }

            /// Runs an on-demand diagnostic to isolate minimal unsatisfiable clue sets (MUS) or
            /// global mine-count contradictions.
            ///
            /// Unlike the fast `invalid_cells()`, this uses partition isolation, a layered solver
            /// oracle (unit propagation -> `Pair` -> exact partition backtracking), and QuickXplain
            /// shrinking. See `DiagnoseOptions`, `DiagnosisStatus`, and `InvalidConflict` for mine
            /// semantics, non-uniqueness, and multiple-conflict caveats.
            pub fn diagnose_invalid(&self) -> $crate::wasm_diagnose::InvalidDiagnosis {
                self.$accessor().diagnose_invalid().into()
            }

            /// Like `diagnose_invalid()`, bounded to `timeout_ms` milliseconds.
            pub fn diagnose_invalid_with_timeout(
                &self,
                timeout_ms: f64,
            ) -> Result<$crate::wasm_diagnose::InvalidDiagnosis, JsError> {
                let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
                Ok(self.$accessor().diagnose_invalid_with_timeout(dur).into())
            }

            /// Like `diagnose_invalid()`, configured by `options`.
            pub fn diagnose_invalid_with_options(
                &self,
                options: &$crate::wasm_diagnose::DiagnoseOptions,
            ) -> $crate::wasm_diagnose::InvalidDiagnosis {
                self.$accessor()
                    .diagnose_invalid_with_options(options.inner)
                    .into()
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

            /// Returns all currently unflagged mines directly forced by `Basic` logic on visible
            /// clues.
            pub fn direct_basic_mines(&self) -> Vec<Point> {
                self.$accessor()
                    .direct_basic_mines()
                    .into_iter()
                    .map(Into::into)
                    .collect()
            }

            /// Returns the next recommended `Hint` (defaults to including deduced mines, no
            /// chording, and probabilistic fallback when no logical deduction exists).
            pub fn hint(&mut self) -> Option<Hint> {
                self.$mut_accessor().hint().map(Into::into)
            }

            /// Like `hint`, bounding search and probabilistic fallback to `timeout_ms`
            /// milliseconds.
            pub fn hint_with_timeout(&mut self, timeout_ms: f64) -> Result<Option<Hint>, JsError> {
                let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
                Ok(self.$mut_accessor().hint_with_timeout(dur).map(Into::into))
            }

            /// Like `hint`, governed by `options`.
            pub fn hint_with_options(&mut self, options: &HintOptions) -> Option<Hint> {
                self.$mut_accessor()
                    .hint_with_options(options.inner)
                    .map(Into::into)
            }
        }
    };
}

pub(crate) use impl_mine_field_methods;

/// Standalone Minesweeper probability and logic solver for a visible board state.
#[wasm_bindgen]
pub struct MineField {
    pub(crate) inner: CoreMineField,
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

    /// Returns the total mine count, if configured.
    pub fn mine_count(&self) -> Option<u32> {
        self.inner.mine_count()
    }

    /// Creates a [`MineField`] of `dimensions` with optional `mine_count` and initial `cells`
    /// mapping coordinates to [`CellValue`](crate::CellValue)s.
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

    /// Creates a [`MineField`] from an ASCII spec string.
    ///
    /// Accepts optional `mines: N` header, digits `0..=8`, `.`/`+`/`?` (unknown),
    /// `*`/`!` (mine), and `#` (wall).
    pub fn from_spec(spec: &str) -> Result<MineField, JsError> {
        CoreMineField::try_from_spec(spec)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Formats the field state as an ASCII spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }

    /// Samples a random valid `Board` consistent with this `MineField`'s visible clues, walls,
    /// and optional `mine_count`.
    pub fn sample_board(&mut self, fill_random: Function) -> Result<Board, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .sample_board(entropy)
            .map(|inner| Board { inner })
            .map_err(to_js_err)
    }

    /// Like `sample_board`, bounding solving and sampling to `timeout_ms` milliseconds.
    pub fn sample_board_with_timeout(
        &mut self,
        timeout_ms: f64,
        fill_random: Function,
    ) -> Result<Board, JsError> {
        let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .sample_board_with_timeout(dur, entropy)
            .map(|inner| Board { inner })
            .map_err(to_js_err)
    }

    /// Like `sample_board`, governed by `options`.
    pub fn sample_board_with_options(
        &mut self,
        options: &SolveOptions,
        fill_random: Function,
    ) -> Result<Board, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .sample_board_with_options(options.inner, entropy)
            .map(|inner| Board { inner })
            .map_err(to_js_err)
    }
}

impl_mine_field_methods!(MineField, field, field_mut);
