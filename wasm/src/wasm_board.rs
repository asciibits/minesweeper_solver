use js_sys::Function;
use minesweeper_solver::{
    Board as CoreBoard, BoardDifficulty as CoreBoardDifficulty, Point as CorePoint,
    StartConstraint as CoreStartConstraint,
};
use wasm_bindgen::prelude::*;

use crate::{
    wasm_cell::{DifficultyLevel, InferenceStats},
    wasm_game::Game,
    wasm_grid::{BoardConfig, Dimensions, Point},
    wasm_options::SolveOptions,
    wasm_utils::{buffered_entropy_from_js, duration_from_ms, to_js_err},
};

/// Result of scoring a `Board` from a starting position by opening the simplest logical move at
/// each step (matching `HuntedBoard.difficulty_score()`).
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoardDifficulty {
    inner: CoreBoardDifficulty,
}

#[wasm_bindgen]
impl BoardDifficulty {
    /// Difficulty score matching `HuntedBoard.difficulty_score()`.
    pub fn difficulty_score(&self) -> f64 {
        self.inner.difficulty_score()
    }

    /// Number of guesses required when logical deductions stalled.
    pub fn guesses(&self) -> u32 {
        self.inner.guesses()
    }

    /// Highest `DifficultyLevel` reached during the playthrough, or `undefined`.
    pub fn peak_level(&self) -> Option<DifficultyLevel> {
        self.inner.peak_level().map(Into::into)
    }

    /// Per-level inference statistics recorded during the playthrough.
    pub fn inference_stats(&self) -> InferenceStats {
        (*self.inner.inference_stats()).into()
    }
}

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

            /// Returns the ground-truth [`CellValue`](crate::CellValue) (`Mine`, `Wall`, or
            /// `Opened(0..=8)`) at `point` on the underlying [`Board`].
            ///
            /// Unlike `MineField.cell(point)` / `Game.cell(point)` which return the
            /// player-visible and solver-inferred `BoardCell`, `board_cell(point)` always reads
            /// the hidden ground-truth layout.
            pub fn board_cell(
                &self,
                point: &Point,
            ) -> Result<$crate::wasm_cell::CellValue, JsError> {
                let pt = ::minesweeper_solver::Point::from(point);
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
                let pt = ::minesweeper_solver::Point::from(point);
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
                let pt = ::minesweeper_solver::Point::from(point);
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

            /// Returns `true` if `(x, y)` contains a mine on the underlying [`Board`].
            pub fn is_mine_at(&self, x: u32, y: u32) -> Result<bool, JsError> {
                self.is_mine(&Point::new(x, y))
            }

            /// Returns a flat row-major `Uint8Array` (`1` = mine, `0` = not mine).
            pub fn mine_map(&self) -> Vec<u8> {
                let board = self.$accessor();
                board
                    .dimensions()
                    .points()
                    .map(|pt| u8::from(board.is_mine(pt)))
                    .collect()
            }
        }
    };
}

pub(crate) use impl_board_read_methods;

/// Complete ground-truth mine placements, interior walls, and adjacent mine counts.
#[wasm_bindgen]
pub struct Board {
    pub(crate) inner: CoreBoard,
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

    /// Evaluates the difficulty of this `Board` from `start` by opening the simplest logical move
    /// at each step (matching `HuntedBoard.difficulty_score()`).
    ///
    /// Returns `undefined` if `start` is a mine or interior wall. When logical deductions stall,
    /// continues using the safest non-mine guess and reports the count in `guesses()`.
    pub fn evaluate_difficulty(&self, start: &Point) -> Result<Option<BoardDifficulty>, JsError> {
        let pt = CorePoint::from(start);
        let dims = self.inner.dimensions();
        if !dims.contains(pt) {
            return Err(JsError::new(&format!(
                "Coordinates {pt} are outside the board ({dims})"
            )));
        }
        Ok(self
            .inner
            .evaluate_difficulty(pt)
            .map(|inner| BoardDifficulty { inner }))
    }

    /// Like `evaluate_difficulty`, bounding solving to `timeout_ms` milliseconds.
    pub fn evaluate_difficulty_with_timeout(
        &self,
        start: &Point,
        timeout_ms: f64,
    ) -> Result<Option<BoardDifficulty>, JsError> {
        let pt = CorePoint::from(start);
        let dims = self.inner.dimensions();
        if !dims.contains(pt) {
            return Err(JsError::new(&format!(
                "Coordinates {pt} are outside the board ({dims})"
            )));
        }
        let dur = duration_from_ms(timeout_ms, "timeout_ms")?;
        Ok(self
            .inner
            .evaluate_difficulty_with_timeout(pt, dur)
            .map(|inner| BoardDifficulty { inner }))
    }

    /// Like `evaluate_difficulty`, governed by `options`.
    pub fn evaluate_difficulty_with_options(
        &self,
        start: &Point,
        options: &SolveOptions,
    ) -> Result<Option<BoardDifficulty>, JsError> {
        let pt = CorePoint::from(start);
        let dims = self.inner.dimensions();
        if !dims.contains(pt) {
            return Err(JsError::new(&format!(
                "Coordinates {pt} are outside the board ({dims})"
            )));
        }
        Ok(self
            .inner
            .evaluate_difficulty_with_options(pt, options.inner)
            .map(|inner| BoardDifficulty { inner }))
    }

    /// Creates a [`Board`] from an ASCII spec string.
    ///
    /// Accepts `*` (mine), `#` (wall), and `.` (safe) characters; rows may be separated by
    /// newlines.
    pub fn from_spec(spec: &str) -> Result<Board, JsError> {
        CoreBoard::try_from_spec(spec)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Formats the ground-truth board as an ASCII spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }
}

impl_board_read_methods!(Board, board_ref);
