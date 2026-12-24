#![warn(missing_docs)]

//! A Minesweeper [`Board`] representation, [`MineField`] constraint solver, and
//! [`BoardHunter`].
//!
//! - [`Board`] stores complete ground-truth mine placements and adjacent mine counts.
//! - [`MineField`] represents the current visible state of an in-progress Minesweeper game and
//!   deduces safe cells, mines, and exact/estimated probabilities.
//! - [`Game`] pairs a [`Board`] with a [`MineField`] for progressive reveals and replay.
//! - [`BoardHunter`] searches random boards for layouts satisfying [`HuntCriteria`].
//!
//! # Quick Start
//!
//! ```
//! use minesweeper_solver::BoardConfig;
//! use minesweeper_solver::BoardHunter;
//!
//! // Hunt a deterministic 9x9 no-guess board:
//! let mut hunter = BoardHunter::no_guess(BoardConfig::BEGINNER);
//! let hunted = hunter.hunt(42u64).unwrap();
//!
//! // Replay it on a fresh MineField until won:
//! let start = hunted.start();
//! let mut game = hunted.into_game();
//! if let Some(start) = start {
//!     game.expand_points([start]);
//! }
//! while !game.mine_field().is_won() {
//!     assert!(game.mine_field_mut().solve_until_safe());
//!     let safe: Vec<_> = game.mine_field().inferred_safe_cells().collect();
//!     game.expand_points(safe);
//! }
//! ```
//!
//! # Specification Format
//!
//! [`MineField::from_spec`], [`MineField::update_with_spec`], [`Board::from_spec`], and
//! [`Game::from_spec`] parse multi-line ASCII grids (`y = 0` at the top, `x = 0` on the
//! left; leading whitespace per line is trimmed):
//!
//! - Optional `mines: <N>` header line: specifies total board mines (sets [`MineField::mine_count`]
//!   in [`MineField::from_spec`], echoed by [`MineField`]'s `Display` when set, and validated
//!   against [`MineField::mine_count`] / [`Board::mine_count`] if present in
//!   [`MineField::update_with_spec`], [`Board::from_spec`], or [`Game::from_spec`]).
//! - `'0'..='8'`: [`CellValue::Opened(n)`](CellValue::Opened) (in [`Board::from_spec`] and
//!   [`Game::from_spec`], asserts that the computed adjacent mine count equals `n`).
//! - `'+'`: In the [`MineField`] section of [`Game::from_spec`], reveals the cell's value from the
//!   underlying [`Board`] without having to manually specify the count digit (also output by
//!   [`Game`]'s `Display` in place of adjacent mine counts).
//! - `'*'`: [`CellValue::Mine`].
//! - `'@'`: [`CellValue::Wall`] (interior wall).
//! - `'_'`, `'x'`, or `'#'`: Explicit [`CellValue::Unknown`] (e.g., to clear previously set cells
//!   in [`MineField::update_with_spec`]; `'x'` and `'#'` match [`MineField`]'s inferred mine/safe
//!   display).
//! - `'.'` or `' '`: Skipped cell (defaults to [`CellValue::Unknown`] on construction, or left
//!   untouched in [`MineField::update_with_spec`]; use `'.'` for leading unspecified cells).
//! - Any other character panics.
//! - [`Game::from_spec`] also accepts a two-part spec separated by a line of `'='` characters
//!   (`<board spec>\n===\n<visible MineField spec>`).

mod bitset;
mod board;
mod cell;
#[cfg(any(feature = "colored", feature = "debug", feature = "debug-playthrough"))]
mod colored;
mod diagnose;
mod effort;
mod game;
mod grid;
mod hunt;
mod hunt_estimate;
mod metrics;
mod mine_field;
mod options;
mod partition;
mod priority_queue;
mod probability;
mod time {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) use std::time::Instant;
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    pub(crate) use web_time::Instant;
}
mod utils;

pub use board::Board;
pub use cell::api::{
    BoardCell, Cell, CellValue, DifficultyLevel, InferenceStats, InferredValue, LevelGranularity,
};
pub use diagnose::{
    BudgetPhase, DiagnoseOptions, DiagnosisStatus, InvalidConflict, InvalidDiagnosis,
};
pub use game::{AdvanceResult, AdvanceStop, Game};
pub use grid::{BoardConfig, Dimensions, Point};
pub use hunt::{
    BoardDifficulty, BoardHunter, HuntCriteria, HuntOutcome, HuntProgress, HuntStart, HuntedBoard,
};
pub use hunt_estimate::HuntEstimate;
pub use metrics::{AggregatedMetrics, Metrics};
pub use mine_field::{ChordStrategy, Hint, HintKind, HintOptions, MineField};
pub use options::{SolveDepth, SolveLimits, SolveOptions, SolveOutcome, SolverError};
pub use probability::{CellProbability, FrontierCell};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub use utils::OsRandom;
pub use utils::{BufferedEntropySource, EntropySource, StartConstraint};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
