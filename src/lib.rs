//! A Minesweeper [`Board`] representation, [`MineField`] constraint solver, and no-guess
//! [`BoardHunter`].
//!
//! - [`Board`] stores complete ground-truth mine placements and adjacent clue counts.
//! - [`MineField`] represents the current visible state of an in-progress Minesweeper game and
//!   deduces safe cells, mines, and exact/estimated probabilities.
//! - [`FieldBuilder`] pairs a [`Board`] with a [`MineField`] for progressive reveals and replay.
//! - [`BoardHunter`] searches random boards for layouts satisfying [`HuntConfig`] criteria.
//!
//! # Quick Start
//!
//! ```
//! use minesweeper_solver::{BoardHunter, HuntConfig, Point};
//!
//! // Hunt a deterministic 9x9 no-guess board opened at (4, 4):
//! let mut hunter = BoardHunter::new();
//! let hunted = hunter
//!     .hunt_with_seed(&HuntConfig::no_guess(9, 9, 10, Point::new(4, 4)), 42)
//!     .unwrap();
//!
//! // Replay it on a fresh MineField until won:
//! let mut game = hunted.to_field_builder();
//! game.expand_points([hunted.start()]);
//! while !game.mine_field().is_won() {
//!     assert!(game.mine_field().solve_until_safe());
//!     let safe: Vec<_> = game.mine_field().inferred_safe_cells().collect();
//!     game.expand_points(safe);
//! }
//! ```
//!
//! # Specification Format
//!
//! [`MineField::create`], [`MineField::update`], [`Board::from_spec`], and
//! [`FieldBuilder::from_spec`] parse multi-line ASCII grids (`y = 0` at the top, `x = 0` on the
//! left; leading whitespace per line is trimmed):
//!
//! - `'0'..='8'`: [`CellValue::Opened(n)`](CellValue::Opened) (in [`Board::from_spec`] and
//!   [`FieldBuilder::from_spec`], asserts that the computed adjacent mine count equals `n`).
//! - `'*'`: [`CellValue::Mine`].
//! - `'@'`: [`CellValue::Wall`] (interior wall on [`MineField`]).
//! - `'_'`, `'x'`, or `'#'`: Explicit [`CellValue::Unknown`] (e.g., to clear previously set cells
//!   in [`MineField::update`]; `'x'` and `'#'` match [`MineField`]'s inferred mine/safe display).
//! - `'.'` or `' '`: Skipped cell (defaults to [`CellValue::Unknown`] on construction, or left
//!   untouched in [`MineField::update`]; use `'.'` for leading unspecified cells).
//! - Any other character panics.
//! - [`FieldBuilder::from_spec`] also accepts a two-part spec separated by a line of `'='`
//!   characters (`<board spec>\n===\n<visible MineField spec>`).

mod solver;

pub use solver::{
    Board, BoardHunter, CellProbability, FrontierCell, HuntConfig, HuntCriteria, HuntedBoard,
    MineField, SolverError,
    cell::api::{BoardCell, Cell, CellValue, InferredValue},
    field_builder::FieldBuilder,
    grid::Point,
};
