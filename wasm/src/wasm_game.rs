use js_sys::Function;
use minesweeper_solver::{
    AdvanceResult as CoreAdvanceResult, AdvanceStop as CoreAdvanceStop, Board as CoreBoard,
    Game as CoreGame, MineField as CoreMineField, Point as CorePoint,
    StartConstraint as CoreStartConstraint,
};
use wasm_bindgen::prelude::*;

use crate::{
    wasm_board::{Board, impl_board_read_methods},
    wasm_cell::{BoardCell, Cell, DifficultyLevel, InferenceStats},
    wasm_grid::{BoardConfig, Dimensions, Point},
    wasm_mine_field::{Hint, HintOptions, MineField, impl_mine_field_methods},
    wasm_options::{SolveOptions, SolveOutcome},
    wasm_probability::{CellProbability, FrontierCell},
    wasm_utils::{buffered_entropy_from_js, duration_from_ms, to_js_err},
};

/// Reason `Game.advance_to_level()` stopped advancing.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdvanceStop {
    /// Stopped right before a logical move with `level >= target_level`.
    ReachedTarget = 0,
    /// Board was completely solved before reaching `target_level`.
    Won = 1,
    /// Logical solving stalled and a guess is required before reaching `target_level`.
    NeedsGuess = 2,
    /// Search timed out or exhausted its work budget before reaching a stopping condition.
    Interrupted = 3,
}

impl From<CoreAdvanceStop> for AdvanceStop {
    fn from(stop: CoreAdvanceStop) -> Self {
        match stop {
            CoreAdvanceStop::ReachedTarget => Self::ReachedTarget,
            CoreAdvanceStop::Won => Self::Won,
            CoreAdvanceStop::NeedsGuess => Self::NeedsGuess,
            CoreAdvanceStop::Interrupted => Self::Interrupted,
        }
    }
}

/// Result of advancing a `Game` by opening the simplest logical move at each step (no chording)
/// toward a target `DifficultyLevel`.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq)]
pub struct AdvanceResult {
    inner: CoreAdvanceResult,
}

#[wasm_bindgen]
impl AdvanceResult {
    /// Why advancement stopped.
    pub fn stop(&self) -> AdvanceStop {
        self.inner.stop.into()
    }

    /// Returns `true` if advancement stopped at a logical move with `level >= target_level`.
    pub fn reached_target(&self) -> bool {
        self.inner.stop == CoreAdvanceStop::ReachedTarget
    }

    /// Number of single-cell moves expanded before stopping.
    pub fn steps(&self) -> u32 {
        self.inner.steps
    }

    /// Coordinate of the next hint when `reached_target()` is `true` or `stop() == NeedsGuess`
    /// (when a fallback hint is available), or `undefined`.
    pub fn next_hint_point(&self) -> Option<Point> {
        self.inner.next_hint.as_ref().map(|h| h.point().into())
    }

    /// `DifficultyLevel` of the next logical hint when available, or `undefined`.
    pub fn next_hint_level(&self) -> Option<DifficultyLevel> {
        self.inner
            .next_hint
            .as_ref()
            .and_then(|h| h.level().map(Into::into))
    }
}

/// Interactive Minesweeper game pairing a ground-truth [`Board`] with a live [`MineField`].
#[wasm_bindgen]
pub struct Game {
    pub(crate) inner: CoreGame,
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

    /// Creates a [`Game`] from an existing [`MineField`] by sampling a consistent backing [`Board`]
    /// and preserving all currently opened/known cells.
    pub fn from_mine_field(field: &MineField, fill_random: Function) -> Result<Game, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        CoreGame::from_mine_field(field.inner.clone(), entropy)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Like `from_mine_field`, bounding board sampling to `timeout_ms` milliseconds.
    pub fn from_mine_field_with_timeout(
        field: &MineField,
        timeout_ms: f64,
        fill_random: Function,
    ) -> Result<Game, JsError> {
        let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
        let entropy = buffered_entropy_from_js(fill_random);
        CoreGame::from_mine_field_with_timeout(field.inner.clone(), dur, entropy)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Like `from_mine_field`, governed by `options`.
    pub fn from_mine_field_with_options(
        field: &MineField,
        options: &SolveOptions,
        fill_random: Function,
    ) -> Result<Game, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        CoreGame::from_mine_field_with_options(field.inner.clone(), options.inner, entropy)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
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

    /// Reveals `(x, y)` and recursively flood-fills any revealed `0`-count region.
    pub fn expand_point(&mut self, x: u32, y: u32) -> Result<(), JsError> {
        self.expand_points(vec![Point::new(x, y)])
    }

    /// Expands all currently inferred safe cells (flood-filling zeros) and returns `true` if any
    /// were opened.
    pub fn expand_inferred_safe(&mut self) -> bool {
        self.inner.expand_inferred_safe()
    }

    /// Advances this `Game` by opening the simplest logical move at each step (no chording) until
    /// the next logical move has `level >= target_level`, the board is won, or a guess is required.
    pub fn advance_to_level(&mut self, target_level: DifficultyLevel) -> AdvanceResult {
        AdvanceResult {
            inner: self.inner.advance_to_level(target_level.into()),
        }
    }

    /// Like `advance_to_level`, bounding total search to `timeout_ms` milliseconds.
    pub fn advance_to_level_with_timeout(
        &mut self,
        target_level: DifficultyLevel,
        timeout_ms: f64,
    ) -> Result<AdvanceResult, JsError> {
        let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
        Ok(AdvanceResult {
            inner: self
                .inner
                .advance_to_level_with_timeout(target_level.into(), dur),
        })
    }

    /// Like `advance_to_level`, governed by `options`.
    pub fn advance_to_level_with_options(
        &mut self,
        target_level: DifficultyLevel,
        options: &SolveOptions,
    ) -> AdvanceResult {
        AdvanceResult {
            inner: self
                .inner
                .advance_to_level_with_options(target_level.into(), options.inner),
        }
    }

    /// Verifies that advancing this `Game` to `target_level` stops at a clean handover state
    /// where the next move requires exactly `target_level`, and that solving forward stays within
    /// `{Basic, Pair, target_level}`. Does not mutate `self`.
    pub fn verify_practice_level(&self, target_level: DifficultyLevel) -> bool {
        self.inner.verify_practice_level(target_level.into())
    }

    /// Like `verify_practice_level`, bounding search to `timeout_ms` milliseconds.
    pub fn verify_practice_level_with_timeout(
        &self,
        target_level: DifficultyLevel,
        timeout_ms: f64,
    ) -> Result<bool, JsError> {
        let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
        Ok(self
            .inner
            .verify_practice_level_with_timeout(target_level.into(), dur))
    }

    /// Like `verify_practice_level`, governed by `options`.
    pub fn verify_practice_level_with_options(
        &self,
        target_level: DifficultyLevel,
        options: &SolveOptions,
    ) -> bool {
        self.inner
            .verify_practice_level_with_options(target_level.into(), options.inner)
    }

    /// Ensures `point` is safe on the backing `Board`, resampling a consistent replacement `Board`
    /// if `point` currently contains a mine.
    pub fn ensure_safe(&mut self, point: &Point, fill_random: Function) -> Result<(), JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .ensure_safe(point.into(), entropy)
            .map_err(to_js_err)
    }

    /// Like `ensure_safe`, bounding resampling to `timeout_ms` milliseconds.
    pub fn ensure_safe_with_timeout(
        &mut self,
        point: &Point,
        timeout_ms: f64,
        fill_random: Function,
    ) -> Result<(), JsError> {
        let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .ensure_safe_with_timeout(point.into(), dur, entropy)
            .map_err(to_js_err)
    }

    /// Like `ensure_safe`, governed by `options`.
    pub fn ensure_safe_with_options(
        &mut self,
        point: &Point,
        options: &SolveOptions,
        fill_random: Function,
    ) -> Result<(), JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .ensure_safe_with_options(point.into(), options.inner, entropy)
            .map_err(to_js_err)
    }

    /// Ensures `point` contains a mine on the backing `Board`, resampling a consistent replacement
    /// `Board` if `point` is currently safe.
    pub fn ensure_mine(&mut self, point: &Point, fill_random: Function) -> Result<(), JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .ensure_mine(point.into(), entropy)
            .map_err(to_js_err)
    }

    /// Like `ensure_mine`, bounding resampling to `timeout_ms` milliseconds.
    pub fn ensure_mine_with_timeout(
        &mut self,
        point: &Point,
        timeout_ms: f64,
        fill_random: Function,
    ) -> Result<(), JsError> {
        let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .ensure_mine_with_timeout(point.into(), dur, entropy)
            .map_err(to_js_err)
    }

    /// Like `ensure_mine`, governed by `options`.
    pub fn ensure_mine_with_options(
        &mut self,
        point: &Point,
        options: &SolveOptions,
        fill_random: Function,
    ) -> Result<(), JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .ensure_mine_with_options(point.into(), options.inner, entropy)
            .map_err(to_js_err)
    }

    /// Total number of mines on the underlying board.
    pub fn mine_count(&self) -> u32 {
        self.inner.board().mine_count()
    }

    /// Creates a [`Game`] from a single-part or two-part (`===`) ASCII spec string.
    pub fn from_spec(spec: &str) -> Result<Game, JsError> {
        CoreGame::try_from_spec(spec)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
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
