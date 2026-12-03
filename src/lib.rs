//! A Minesweeper [`Board`] representation, [`MineField`] constraint solver, and no-guess
//! [`BoardHunter`].
//!
//! - [`Board`] stores complete ground-truth mine placements and adjacent clue counts.
//! - [`MineField`] represents the current visible state of an in-progress Minesweeper game and
//!   deduces safe cells, mines, and exact/estimated probabilities.
//! - [`Game`] pairs a [`Board`] with a [`MineField`] for progressive reveals and replay.
//! - [`BoardHunter`] searches random boards for layouts satisfying [`HuntConfig`] criteria.
//!
//! # Quick Start
//!
//! ```
//! use minesweeper_solver::{BoardHunter, HuntConfig, Point, SolveLevel};
//!
//! // Hunt a deterministic 9x9 no-guess board opened at (4, 4):
//! let mut hunter = BoardHunter::new();
//! let hunted = hunter
//!     .hunt_with_seed(&HuntConfig::no_guess(9, 9, 10, Point::new(4, 4)), 42)
//!     .unwrap();
//!
//! // Replay it on a fresh MineField until won:
//! let start = hunted.start();
//! let mut game = hunted.into_game();
//! game.expand_points([start]);
//! while !game.mine_field().is_won() {
//!     assert!(game.mine_field().solve_until_safe(SolveLevel::Complete));
//!     let safe: Vec<_> = game.mine_field().inferred_safe_cells().collect();
//!     game.expand_points(safe);
//! }
//! ```
//!
//! # Specification Format
//!
//! [`MineField::create`], [`MineField::update`], [`Board::from_spec`], and
//! [`Game::from_spec`] parse multi-line ASCII grids (`y = 0` at the top, `x = 0` on the
//! left; leading whitespace per line is trimmed):
//!
//! - Optional `mines: <N>` header line: specifies total board mines (sets [`MineField::mine_count`]
//!   in [`MineField::create`], echoed by [`MineField`]'s `Display` when set, and validated against
//!   [`MineField::mine_count`] / [`Board::mine_count`] if present in [`MineField::update`],
//!   [`Board::from_spec`], or [`Game::from_spec`]).
//! - `'0'..='8'`: [`CellValue::Opened(n)`](CellValue::Opened) (in [`Board::from_spec`] and
//!   [`Game::from_spec`], asserts that the computed adjacent mine count equals `n`).
//! - `'+'`: In the [`MineField`] section of [`Game::from_spec`], reveals the cell's value from the
//!   underlying [`Board`] without having to manually specify the clue digit (also output by
//!   [`Game`]'s `Display` in place of clue counts).
//! - `'*'`: [`CellValue::Mine`].
//! - `'@'`: [`CellValue::Wall`] (interior wall).
//! - `'_'`, `'x'`, or `'#'`: Explicit [`CellValue::Unknown`] (e.g., to clear previously set cells
//!   in [`MineField::update`]; `'x'` and `'#'` match [`MineField`]'s inferred mine/safe display).
//! - `'.'` or `' '`: Skipped cell (defaults to [`CellValue::Unknown`] on construction, or left
//!   untouched in [`MineField::update`]; use `'.'` for leading unspecified cells).
//! - Any other character panics.
//! - [`Game::from_spec`] also accepts a two-part spec separated by a line of `'='` characters
//!   (`<board spec>\n===\n<visible MineField spec>`).

mod solver;

pub use solver::{
    Board, BoardHunter, CellProbability, FrontierCell, HuntConfig, HuntCriteria, HuntedBoard,
    MineField, SolveOptions, SolveOutcome, SolverError,
    cell::api::{BoardCell, Cell, CellValue, InferenceStats, InferredValue, SolveLevel},
    game::Game,
    grid::Point,
};
