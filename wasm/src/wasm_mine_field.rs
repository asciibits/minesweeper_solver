use js_sys::Function;
use minesweeper_solver::{
    BoardConfig as CoreBoardConfig, Dimensions as CoreDimensions, EasiestHint as CoreEasiestHint,
    EasiestHintWithMines as CoreEasiestHintWithMines, HintKind as CoreHintKind,
    HintMineScope as CoreHintMineScope, MineField as CoreMineField, Point as CorePoint,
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

/// Safest-to-find logical deduction returned by `MineField.easiest_hint()` and
/// `Game.easiest_hint()`.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EasiestHint {
    inner: CoreEasiestHint,
}

#[wasm_bindgen]
impl EasiestHint {
    /// Coordinate of the deduced safe cell to open.
    pub fn point(&self) -> Point {
        self.inner.point.into()
    }

    /// Returns `true` if this hint is backed by a logical deduction, or `false` if it is a
    /// probabilistic fallback guess.
    pub fn is_logical(&self) -> bool {
        matches!(self.inner.kind, CoreHintKind::Logical(_))
    }

    /// Lowest [`DifficultyLevel`] bottleneck required to unlock this cell, or `undefined` when
    /// `Game.easiest_hint()` fell back to a probability-based guess.
    pub fn level(&self) -> Option<DifficultyLevel> {
        match self.inner.kind {
            CoreHintKind::Logical(level) => Some(level.into()),
            CoreHintKind::Probabilistic(_) => None,
        }
    }

    /// Mine probability of the cell when `Game.easiest_hint()` fell back to a probabilistic guess,
    /// or `undefined` for logical deductions.
    pub fn probability(&self) -> Option<f64> {
        match self.inner.kind {
            CoreHintKind::Logical(_) => None,
            CoreHintKind::Probabilistic(prob) => prob.value(),
        }
    }
}

impl From<CoreEasiestHint> for EasiestHint {
    fn from(inner: CoreEasiestHint) -> Self {
        Self { inner }
    }
}

/// Controls which inferred mines (`<=` the hinted cell's difficulty level) are returned by
/// `easiest_hint_with_mines_and_options`.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HintMineScope {
    /// Only inferred mines in the same clue-connected frontier component as the hinted cell
    /// (falling back to all inferred mines for `EndgameMineCount` / `MineCount`).
    ConnectedComponent,
    /// All mines inferred across the board at or below the hinted cell's difficulty level.
    AllAtOrBelowLevel,
}

impl From<HintMineScope> for CoreHintMineScope {
    fn from(scope: HintMineScope) -> Self {
        match scope {
            HintMineScope::ConnectedComponent => CoreHintMineScope::ConnectedComponent,
            HintMineScope::AllAtOrBelowLevel => CoreHintMineScope::AllAtOrBelowLevel,
        }
    }
}

/// `EasiestHint` paired with associated mines deduced at or below the hinted cell's difficulty
/// level.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq)]
pub struct EasiestHintWithMines {
    inner: CoreEasiestHintWithMines,
}

#[wasm_bindgen]
impl EasiestHintWithMines {
    /// Underlying `EasiestHint`.
    pub fn hint(&self) -> EasiestHint {
        self.inner.hint.into()
    }

    /// Coordinate of the deduced cell to open.
    pub fn point(&self) -> Point {
        self.inner.hint.point.into()
    }

    /// Returns `true` if this hint is backed by a logical deduction.
    pub fn is_logical(&self) -> bool {
        matches!(self.inner.hint.kind, CoreHintKind::Logical(_))
    }

    /// Lowest [`DifficultyLevel`] bottleneck required to unlock this cell, or `undefined` when
    /// `Game.easiest_hint_with_mines()` fell back to a probability-based guess.
    pub fn level(&self) -> Option<DifficultyLevel> {
        match self.inner.hint.kind {
            CoreHintKind::Logical(level) => Some(level.into()),
            CoreHintKind::Probabilistic(_) => None,
        }
    }

    /// Mine probability of the cell when `Game.easiest_hint_with_mines()` fell back to a
    /// probabilistic guess, or `undefined` for logical deductions.
    pub fn probability(&self) -> Option<f64> {
        match self.inner.hint.kind {
            CoreHintKind::Logical(_) => None,
            CoreHintKind::Probabilistic(prob) => prob.value(),
        }
    }

    /// Associated mines deduced at or below the hinted cell's difficulty level.
    pub fn mines(&self) -> Vec<Point> {
        self.inner.mines.iter().copied().map(Into::into).collect()
    }
}

impl From<CoreEasiestHintWithMines> for EasiestHintWithMines {
    fn from(inner: CoreEasiestHintWithMines) -> Self {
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

            /// Like `best_guess`, bounding probability calculation to `timeout_ms` milliseconds.
            pub fn best_guess_with_timeout(
                &mut self,
                timeout_ms: f64,
            ) -> Result<Option<Point>, JsError> {
                let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
                Ok(self
                    .$mut_accessor()
                    .best_guess_with_timeout(dur)
                    .map(Into::into))
            }

            /// Like `best_guess`, governed by `options`.
            pub fn best_guess_with_options(&mut self, options: &SolveOptions) -> Option<Point> {
                self.$mut_accessor()
                    .best_guess_with_options(options.inner)
                    .map(Into::into)
            }

            /// Returns the safest unknown cell using only already-available
            /// probabilities/inferences.
            pub fn best_guess_fast(&self) -> Option<Point> {
                self.$accessor().best_guess_fast().map(Into::into)
            }
        }
    };
}

pub(crate) use impl_mine_field_methods;

/// Standalone Minesweeper probability/logic solver backed by [`CoreMineField`].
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

    /// Formats the field state as an ASCII spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }

    /// Returns the easiest logical safe deduction (lowest [`DifficultyLevel`] bottleneck)
    /// to emulate real human deduction solving, or `undefined` if a guess is required.
    /// Prefer `Game.hint()` / `best_guess_fast()` when performance is important.
    pub fn easiest_hint(&self) -> Option<EasiestHint> {
        self.inner.easiest_hint().map(Into::into)
    }

    /// Like `easiest_hint`, bounding search to `timeout_ms` milliseconds.
    pub fn easiest_hint_with_timeout(
        &self,
        timeout_ms: f64,
    ) -> Result<Option<EasiestHint>, JsError> {
        let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
        Ok(self.inner.easiest_hint_with_timeout(dur).map(Into::into))
    }

    /// Like `easiest_hint`, governed by `options`.
    pub fn easiest_hint_with_options(&self, options: &SolveOptions) -> Option<EasiestHint> {
        self.inner
            .easiest_hint_with_options(options.inner)
            .map(Into::into)
    }

    /// Like `easiest_hint`, also returning associated mines deduced at or below the hinted
    /// cell's difficulty level (`ConnectedComponent` scope).
    pub fn easiest_hint_with_mines(&self) -> Option<EasiestHintWithMines> {
        self.inner.easiest_hint_with_mines().map(Into::into)
    }

    /// Like `easiest_hint_with_mines`, bounding search to `timeout_ms` milliseconds.
    pub fn easiest_hint_with_mines_and_timeout(
        &self,
        timeout_ms: f64,
    ) -> Result<Option<EasiestHintWithMines>, JsError> {
        let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
        Ok(self
            .inner
            .easiest_hint_with_mines_and_timeout(dur)
            .map(Into::into))
    }

    /// Like `easiest_hint_with_mines`, governed by `options` and `scope`.
    pub fn easiest_hint_with_mines_and_options(
        &self,
        options: &SolveOptions,
        scope: HintMineScope,
    ) -> Option<EasiestHintWithMines> {
        self.inner
            .easiest_hint_with_mines_and_options(options.inner, scope.into())
            .map(Into::into)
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
