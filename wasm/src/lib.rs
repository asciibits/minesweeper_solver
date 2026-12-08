//! WebAssembly (`wasm-bindgen`) bindings for [`minesweeper_solver`].

use std::ops::ControlFlow;

use js_sys::{Function, Uint8Array};
use minesweeper_solver::{
    BoardConfig, BoardHunter, BufferedEntropySource, Cell, CellValue, Dimensions, Game,
    HuntCriteria, HuntProgress, HuntStrategy, HuntedBoard, MineField, Point, SolveLimits,
    StartConstraint,
};
use wasm_bindgen::prelude::*;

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

fn call_progress(on_progress: Option<&Function>, progress: &HuntProgress) -> ControlFlow<()> {
    let Some(cb) = on_progress else {
        return ControlFlow::Continue(());
    };
    let best = progress
        .best_score()
        .map_or(JsValue::UNDEFINED, JsValue::from);
    let keep_going = cb
        .call3(
            &JsValue::NULL,
            &JsValue::from(progress.attempts() as f64),
            &best,
            &JsValue::from(progress.work_used() as f64),
        )
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    if keep_going {
        ControlFlow::Continue(())
    } else {
        ControlFlow::Break(())
    }
}

/// 2D integer grid coordinate returned by solver and guess methods.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasmPoint {
    /// Zero-based column coordinate.
    pub x: u32,
    /// Zero-based row coordinate.
    pub y: u32,
}

impl From<Point> for WasmPoint {
    fn from(pt: Point) -> Self {
        Self { x: pt.x, y: pt.y }
    }
}

/// Interactive Minesweeper game backed by [`Game`].
#[wasm_bindgen]
pub struct WasmGame {
    inner: Game,
}

#[wasm_bindgen]
impl WasmGame {
    /// Creates an empty game of `width` × `height`.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32) -> Result<WasmGame, JsError> {
        Game::try_empty(Dimensions::new(width, height))
            .map(|inner| Self { inner })
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Parses a board/game from a string specification.
    pub fn from_spec(spec: &str) -> Result<WasmGame, JsError> {
        Game::try_from_spec(spec)
            .map(|inner| Self { inner })
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Generates a random game with a 3×3 mine-free region around `(start_x, start_y)`.
    pub fn random_zero_region(
        width: u32,
        height: u32,
        mines: u32,
        start_x: u32,
        start_y: u32,
        fill_random: Function,
    ) -> Result<WasmGame, JsError> {
        let config = BoardConfig::new(width, height, mines);
        let entropy = buffered_entropy_from_js(fill_random);
        Game::try_random(
            config,
            StartConstraint::ZeroRegion(Point::new(start_x, start_y)),
            entropy,
        )
        .map(|inner| Self { inner })
        .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Exposes `(x, y)` (flood-filling zeros) and returns whether a mine was hit.
    pub fn click(&mut self, x: u32, y: u32) -> bool {
        let pt = Point::new(x, y);
        let hit_mine = self.inner.cell_value(pt) == CellValue::Mine;
        self.inner.expand_points([pt]);
        hit_mine
    }

    /// Runs logical solver deductions until a safe cell is found or deductions stall.
    pub fn solve_until_safe(&mut self) -> bool {
        self.inner.mine_field_mut().solve_until_safe()
    }

    /// Runs full logical solver deductions.
    pub fn solve(&mut self) -> bool {
        self.inner.mine_field_mut().solve()
    }

    /// Expands all currently inferred safe cells and returns `true` if any were opened.
    pub fn expand_inferred_safe(&mut self) -> bool {
        self.inner.expand_inferred_safe()
    }

    /// Calculates exact probabilities and returns the recommended guess coordinate, if any.
    pub fn best_guess(&mut self) -> Option<WasmPoint> {
        self.inner.mine_field_mut().best_guess().map(Into::into)
    }

    /// Returns the best guess from whatever probabilities/inferences are already present.
    pub fn best_guess_fast(&self) -> Option<WasmPoint> {
        self.inner.mine_field().best_guess_fast().map(Into::into)
    }

    /// Returns the calculated mine probability for `(x, y)`, or `undefined` if not calculated.
    pub fn cell_probability(&self, x: u32, y: u32) -> Option<f64> {
        self.inner
            .mine_field()
            .cell_probability(Point::new(x, y))
            .value()
    }

    /// Returns `true` when all non-mine cells have been revealed.
    pub fn is_won(&self) -> bool {
        self.inner.mine_field().is_won()
    }

    /// Formats the current game state as a spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }
}

/// Standalone Minesweeper probability/logic solver backed by [`MineField`].
#[wasm_bindgen]
pub struct WasmMineField {
    inner: MineField,
}

#[wasm_bindgen]
impl WasmMineField {
    /// Creates an empty [`WasmMineField`] of `width` × `height` with optional `mine_count`.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, mine_count: Option<u32>) -> Result<WasmMineField, JsError> {
        let dims = Dimensions::new(width, height);
        let field = match mine_count {
            Some(mines) => {
                MineField::try_with_mine_count(BoardConfig::from_dimensions(dims, mines))
            }
            None => MineField::try_new(dims),
        };
        field
            .map(|inner| Self { inner })
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Parses a [`WasmMineField`] from a string specification.
    pub fn from_spec(spec: &str) -> Result<WasmMineField, JsError> {
        MineField::try_from_spec(spec)
            .map(|inner| Self { inner })
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Marks `(x, y)` as opened with `count` (`0..=8`).
    pub fn set_opened(&mut self, x: u32, y: u32, count: u8) -> Result<(), JsError> {
        self.inner
            .set_cell(Cell::opened(Point::new(x, y), count))
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Marks `(x, y)` as a known mine.
    pub fn set_mine(&mut self, x: u32, y: u32) -> Result<(), JsError> {
        self.inner
            .set_cell(Cell::mine(Point::new(x, y)))
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Marks `(x, y)` as unknown.
    pub fn set_unknown(&mut self, x: u32, y: u32) -> Result<(), JsError> {
        self.inner
            .set_cell(Cell::unknown(Point::new(x, y)))
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Runs logical solver deductions.
    pub fn solve(&mut self) -> bool {
        self.inner.solve()
    }

    /// Runs logical solver deductions until a safe cell is found or deductions stall.
    pub fn solve_until_safe(&mut self) -> bool {
        self.inner.solve_until_safe()
    }

    /// Calculates exact cell mine probabilities.
    pub fn calculate_probabilities(&mut self) -> bool {
        self.inner.calculate_probabilities()
    }

    /// Returns the recommended guess coordinate (calculating probabilities if needed).
    pub fn best_guess(&mut self) -> Option<WasmPoint> {
        self.inner.best_guess().map(Into::into)
    }

    /// Returns the best guess using only already-computed probabilities/inferences.
    pub fn best_guess_fast(&self) -> Option<WasmPoint> {
        self.inner.best_guess_fast().map(Into::into)
    }

    /// Returns the calculated mine probability for `(x, y)`, or `undefined` if not calculated.
    pub fn cell_probability(&self, x: u32, y: u32) -> Option<f64> {
        self.inner.cell_probability(Point::new(x, y)).value()
    }

    /// Returns `true` if any cell is currently deduced as safe.
    pub fn has_inferred_safe_cells(&self) -> bool {
        self.inner.has_inferred_safe_cells()
    }

    /// Formats the field state as a spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }
}

/// Qualifying board returned by [`WasmBoardHunter`].
#[wasm_bindgen]
pub struct WasmHuntedBoard {
    inner: HuntedBoard,
}

#[wasm_bindgen]
impl WasmHuntedBoard {
    /// Starting coordinate to open first, if constrained (`RandomZeroRegion` / `RandomSafeCell` /
    /// fixed cell).
    pub fn start(&self) -> Option<WasmPoint> {
        self.inner.start().map(Into::into)
    }

    /// Number of candidate attempts required to find this board.
    pub fn attempts(&self) -> f64 {
        self.inner.attempts() as f64
    }

    /// Number of guesses required when solving from `start()`.
    pub fn guesses(&self) -> u32 {
        self.inner.guesses()
    }

    /// Difficulty score of the board.
    pub fn difficulty_score(&self) -> f64 {
        self.inner.difficulty_score()
    }

    /// Converts the hunted board into a playable [`WasmGame`].
    pub fn into_game(self) -> WasmGame {
        WasmGame {
            inner: self.inner.into_game(),
        }
    }

    /// Formats the underlying ground-truth board as a spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }
}

/// Reusable board hunter backed by [`BoardHunter`].
#[wasm_bindgen]
pub struct WasmBoardHunter {
    inner: BoardHunter,
}

#[wasm_bindgen]
impl WasmBoardHunter {
    /// Creates a new [`WasmBoardHunter`] for `width` × `height` with `mines`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        width: u32,
        height: u32,
        mines: u32,
        no_guess: bool,
        guided_repair: bool,
    ) -> Result<WasmBoardHunter, JsError> {
        let config = BoardConfig::new(width, height, mines);
        let mut criteria = if no_guess {
            HuntCriteria::no_guess()
        } else {
            HuntCriteria::new()
        };
        if guided_repair {
            criteria = criteria.with_strategy(HuntStrategy::GuidedRepair);
        }
        BoardHunter::try_new(config, criteria)
            .map(|inner| Self { inner })
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Hunts deterministically from a 64-bit `seed`.
    pub fn hunt_seeded(&mut self, seed: u64) -> Result<WasmHuntedBoard, JsError> {
        self.inner
            .hunt(seed)
            .map(|inner| WasmHuntedBoard { inner })
            .map_err(|e| JsError::new(&e.to_string()))
    }

    fn run_hunt(
        &mut self,
        fill_random: Function,
        max_work: Option<u64>,
        on_progress: Option<Function>,
        hardest: bool,
    ) -> Result<Option<WasmHuntedBoard>, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        let mut limits = SolveLimits::new();
        if let Some(work) = max_work {
            limits = limits.with_max_work(work);
        }
        let mut cb = |progress: &HuntProgress| call_progress(on_progress.as_ref(), progress);
        let outcome = if hardest {
            self.inner
                .hunt_hardest_with_progress(limits, entropy, &mut cb)
        } else {
            self.inner.hunt_with_progress(limits, entropy, &mut cb)
        }
        .map_err(|e| JsError::new(&e.to_string()))?;
        Ok(outcome.into_board().map(|inner| WasmHuntedBoard { inner }))
    }

    /// Hunts using a JS entropy callback `(byteCount: number) => Uint8Array` and an optional
    /// progress/cancellation callback `(attempts: number, bestScore: number | undefined, workUsed:
    /// number) => boolean`.
    pub fn hunt(
        &mut self,
        fill_random: Function,
        max_work: Option<u64>,
        on_progress: Option<Function>,
    ) -> Result<Option<WasmHuntedBoard>, JsError> {
        self.run_hunt(fill_random, max_work, on_progress, false)
    }

    /// Hunts for the highest-scoring qualifying board within `max_work` (or until `on_progress`
    /// returns `false`).
    pub fn hunt_hardest(
        &mut self,
        fill_random: Function,
        max_work: Option<u64>,
        on_progress: Option<Function>,
    ) -> Result<Option<WasmHuntedBoard>, JsError> {
        self.run_hunt(fill_random, max_work, on_progress, true)
    }
}
