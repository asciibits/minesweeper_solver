//! Automated board hunting to generate Minesweeper boards satisfying solver criteria.

use std::fmt::{self, Display, Formatter};

use crate::CellValue;
use crate::solver::{Board, Point, SolveLevel, SolverError, game::Game, utils::splitmix64};

/// Qualification criteria checked when hunting for candidate Minesweeper boards.
///
/// Currently supports no-guess generation via [`HuntCriteria::no_guess`]; future criteria fields
/// will be added in a backwards-compatible manner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct HuntCriteria {}

impl HuntCriteria {
    /// Requires the generated board to be completely solvable without guessing from the
    /// configured starting position.
    #[inline]
    pub const fn no_guess() -> Self {
        Self {}
    }
}

impl Default for HuntCriteria {
    #[inline]
    fn default() -> Self {
        Self::no_guess()
    }
}

/// Configuration for hunting a random Minesweeper board via [`BoardHunter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct HuntConfig {
    /// Width of the board in cells.
    pub width: u32,
    /// Height of the board in cells.
    pub height: u32,
    /// Total number of mines placed on the board.
    pub mine_count: u32,
    /// Initial cell clicked; its 3×3 neighborhood is kept mine-free so the game opens a zero
    /// region.
    pub start: Point,
    /// Criteria a candidate board must satisfy to be accepted.
    pub criteria: HuntCriteria,
}

impl HuntConfig {
    /// Creates a [`HuntConfig`] targeting a no-guess board of size `width` × `height` with
    /// `mine_count` mines, opened from a zero-region at `start`.
    #[inline]
    pub const fn no_guess(width: u32, height: u32, mine_count: u32, start: Point) -> Self {
        Self {
            width,
            height,
            mine_count,
            start,
            criteria: HuntCriteria::no_guess(),
        }
    }

    /// Returns a copy of `self` with `criteria` updated.
    #[inline]
    pub const fn with_criteria(mut self, criteria: HuntCriteria) -> Self {
        self.criteria = criteria;
        self
    }

    /// Validates that dimensions, starting position, and mine count can form a valid board.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if dimensions are out of range, `start` is out of bounds, or
    /// `mine_count` does not fit outside the 3×3 neighborhood around `start`.
    pub fn validate(&self) -> Result<(), SolverError> {
        Board::validate_zero_region(self.width, self.height, self.mine_count, self.start)
            .map(|_| ())
    }
}

/// A generated Minesweeper [`Board`] matching a [`HuntConfig`], paired with the hunt metadata
/// (`start` and `attempts`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HuntedBoard {
    board: Board,
    start: Point,
    attempts: u64,
}

impl From<HuntedBoard> for Board {
    fn from(hunted: HuntedBoard) -> Self {
        hunted.board
    }
}

impl HuntedBoard {
    /// Returns the underlying ground-truth [`Board`].
    #[inline]
    pub fn board(&self) -> &Board {
        &self.board
    }

    /// Consumes `self` and returns the underlying ground-truth [`Board`].
    #[inline]
    pub fn into_board(self) -> Board {
        self.board
    }

    /// Width of the generated board in cells.
    #[inline]
    pub fn width(&self) -> u32 {
        self.board.width()
    }

    /// Height of the generated board in cells.
    #[inline]
    pub fn height(&self) -> u32 {
        self.board.height()
    }

    /// Number of mines placed on the generated board.
    #[inline]
    pub fn mine_count(&self) -> u32 {
        self.board.mine_count()
    }

    /// Starting cell coordinate whose 3×3 neighborhood is mine-free (`Opened(0)` at `start`).
    #[inline]
    pub fn start(&self) -> Point {
        self.start
    }

    /// Number of candidate boards evaluated during this hunt to find this board.
    #[inline]
    pub fn attempts(&self) -> u64 {
        self.attempts
    }

    /// Returns the ground-truth [`CellValue`] (`Mine` or `Opened(0..=8)`) at `point`.
    ///
    /// # Panics
    ///
    /// Panics if `point` lies outside `width` × `height`.
    #[track_caller]
    #[inline]
    pub fn cell_value(&self, point: Point) -> CellValue {
        self.board.cell_value(point)
    }

    /// Returns `true` if `point` contains a mine.
    ///
    /// # Panics
    ///
    /// Panics if `point` lies outside `width` × `height`.
    #[track_caller]
    #[inline]
    pub fn is_mine(&self, point: Point) -> bool {
        self.board.is_mine(point)
    }

    /// Iterates in row-major order over all mine [`Point`] coordinates on this board.
    #[inline]
    pub fn mines(&self) -> impl Iterator<Item = Point> + '_ {
        self.board.mines()
    }

    /// Converts this board into a [`Game`] initialized with playable cells unknown (ready for
    /// `expand_points([board.start()])` or step-by-step replay).
    #[inline]
    pub fn to_game(&self) -> Game {
        self.board.to_game()
    }

    /// Consumes `self` and converts the underlying [`Board`] into a [`Game`] initialized with
    /// playable cells unknown without cloning.
    #[inline]
    pub fn into_game(self) -> Game {
        self.board.into_game()
    }
}

impl Display for HuntedBoard {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.board, f)
    }
}

/// Reusable hunter that searches random Minesweeper boards until a candidate satisfies a
/// [`HuntConfig`].
///
/// Reusing a single [`BoardHunter`] across multiple calls avoids reallocating internal solver and
/// flood-fill scratch buffers on every attempt.
///
/// # Examples
///
/// ```
/// use minesweeper_solver::{BoardHunter, CellValue, HuntConfig, Point};
///
/// let config = HuntConfig::no_guess(9, 9, 10, Point::new(0, 0));
/// let mut hunter = BoardHunter::new();
/// let hunted = hunter.hunt_with_seed(&config, 7).unwrap();
///
/// assert_eq!(hunted.cell_value(hunted.start()), CellValue::Opened(0));
/// assert_eq!(hunted.mines().count(), 10);
/// ```
#[derive(Debug, Default, Clone)]
pub struct BoardHunter {
    game: Option<Game>,
    inferred: Vec<Point>,
}

impl BoardHunter {
    /// Creates a new [`BoardHunter`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Searches random boards using `next_u64` as the entropy source until one satisfies `config`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `config.validate()` fails.
    pub fn hunt(
        &mut self,
        config: &HuntConfig,
        next_u64: impl FnMut() -> u64,
    ) -> Result<HuntedBoard, SolverError> {
        self.hunt_with_attempt_limit(config, u64::MAX, next_u64)
            .map(|board| board.expect("u64::MAX attempts exhausted"))
    }

    /// Searches at most `max_attempts` random boards using `next_u64` until one satisfies `config`,
    /// returning `Ok(None)` if none qualify within the budget.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `config.validate()` fails.
    pub fn hunt_with_attempt_limit(
        &mut self,
        config: &HuntConfig,
        max_attempts: u64,
        mut next_u64: impl FnMut() -> u64,
    ) -> Result<Option<HuntedBoard>, SolverError> {
        config.validate()?;

        let max_steps = (config.width * config.height) as usize;
        for attempt in 1..=max_attempts {
            let game = match self.game.as_mut() {
                Some(game) => {
                    game.reset_random_with_zero_region(
                        config.width,
                        config.height,
                        config.mine_count,
                        config.start,
                        &mut next_u64,
                    )?;
                    game
                }
                None => self.game.insert(Game::random_with_zero_region(
                    config.width,
                    config.height,
                    config.mine_count,
                    config.start,
                    &mut next_u64,
                )?),
            };

            if is_no_guess(game, config.start, max_steps, &mut self.inferred) {
                return Ok(Some(HuntedBoard {
                    board: game.board().clone(),
                    start: config.start,
                    attempts: attempt,
                }));
            }
        }

        Ok(None)
    }

    /// Deterministically searches random boards derived from `seed` until one satisfies `config`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `config.validate()` fails.
    pub fn hunt_with_seed(
        &mut self,
        config: &HuntConfig,
        seed: u64,
    ) -> Result<HuntedBoard, SolverError> {
        let mut state = seed;
        self.hunt(config, || splitmix64(&mut state))
    }

    /// Deterministically searches at most `max_attempts` random boards derived from `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `config.validate()` fails.
    pub fn hunt_with_seed_and_limit(
        &mut self,
        config: &HuntConfig,
        seed: u64,
        max_attempts: u64,
    ) -> Result<Option<HuntedBoard>, SolverError> {
        let mut state = seed;
        self.hunt_with_attempt_limit(config, max_attempts, || splitmix64(&mut state))
    }
}

/// Attempts to open and solve `game` from `start` within `max_steps` flood-fill rounds
/// using `inferred` as a reusable cleared-cell buffer. Returns `false` if any guess is needed.
fn is_no_guess(game: &mut Game, start: Point, max_steps: usize, inferred: &mut Vec<Point>) -> bool {
    game.expand_points([start]);
    for _ in 0..max_steps {
        let field = game.mine_field();
        if field.is_won() {
            return true;
        }

        inferred.clear();
        inferred.extend(field.inferred_safe_cells());
        if inferred.is_empty() {
            if !field.solve_until_safe(SolveLevel::Complete) {
                return false;
            }
            inferred.extend(field.inferred_safe_cells());
            if inferred.is_empty() {
                return false;
            }
        }

        game.expand_points(inferred.drain(..));
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_no_guess_playable(board: &HuntedBoard) {
        assert_eq!(board.cell_value(board.start()), CellValue::Opened(0));
        assert_eq!(board.mines().count(), board.mine_count() as usize);

        let mut game = board.to_game();
        game.expand_points([board.start()]);
        loop {
            if game.mine_field().is_won() {
                break;
            }
            let mut safe: Vec<Point> = game.mine_field().inferred_safe_cells().collect();
            if safe.is_empty() {
                assert!(
                    game.mine_field().solve_until_safe(SolveLevel::Complete),
                    "hunted board stalled and required a guess"
                );
                safe = game.mine_field().inferred_safe_cells().collect();
            }
            assert!(!safe.is_empty());
            for &pt in &safe {
                assert!(!board.is_mine(pt));
            }
            game.expand_points(safe);
        }
    }

    #[test]
    fn test_hunt_no_guess_board_is_solvable_and_deterministic() {
        let mut hunter = BoardHunter::new();
        let config = HuntConfig::no_guess(16, 16, 40, Point::new(8, 8));

        let board_a = hunter.hunt_with_seed(&config, 123).unwrap();
        let mut hunter_b = BoardHunter::new();
        let board_b = hunter_b.hunt_with_seed(&config, 123).unwrap();

        assert_eq!(board_a, board_b);
        assert_eq!(board_a.board(), board_b.board());
        assert!(board_a.attempts() >= 1);
        verify_no_guess_playable(&board_a);

        // Display output should round-trip via Board::from_spec and Game::from_spec.
        let reparsed = Board::from_spec(&board_a.to_string());
        assert_eq!(&reparsed, board_a.board());
        let reparsed_game = Game::from_spec(&board_a.to_string());
        for y in 0..board_a.height() {
            for x in 0..board_a.width() {
                let pt = Point::new(x, y);
                assert_eq!(reparsed_game.cell_value(pt), board_a.cell_value(pt));
            }
        }
    }

    #[test]
    fn test_hunt_expert_corner_and_reuse_across_dimensions() {
        let mut hunter = BoardHunter::new();
        let corner_cfg = HuntConfig::no_guess(30, 16, 99, Point::new(0, 0));
        let corner_board = hunter.hunt_with_seed(&corner_cfg, 7).unwrap();
        verify_no_guess_playable(&corner_board);

        let small_cfg = HuntConfig::no_guess(9, 9, 10, Point::new(4, 4));
        let small_board = hunter.hunt_with_seed(&small_cfg, 99).unwrap();
        verify_no_guess_playable(&small_board);
        let small_start = small_board.start();
        assert_eq!(
            small_board.into_game().cell_value(small_start),
            CellValue::Opened(0)
        );
    }

    #[test]
    fn test_hunt_attempt_limit_and_validation_errors() {
        let mut hunter = BoardHunter::new();
        let cfg = HuntConfig::no_guess(9, 9, 10, Point::new(4, 4));
        assert_eq!(hunter.hunt_with_seed_and_limit(&cfg, 0, 0).unwrap(), None);

        assert_eq!(
            hunter.hunt_with_seed(&HuntConfig::no_guess(0, 5, 1, Point::new(0, 0)), 0),
            Err(SolverError::AreaTooSmall)
        );
        assert_eq!(
            hunter.hunt_with_seed(&HuntConfig::no_guess(5, 5, 1, Point::new(5, 0)), 0),
            Err(SolverError::CoordinatesOutOfBounds {
                p: Point::new(5, 0),
                width: 5,
                height: 5,
            })
        );
        assert_eq!(
            hunter.hunt_with_seed(&HuntConfig::no_guess(4, 4, 17, Point::new(0, 0)), 0),
            Err(SolverError::MineCountTooLarge {
                mine_count: 17,
                width: 4,
                height: 4,
            })
        );
        assert_eq!(
            hunter.hunt_with_seed(&HuntConfig::no_guess(4, 4, 8, Point::new(1, 1)), 0),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 8,
                available: 7,
                width: 4,
                height: 4,
            })
        );

        // HuntConfig::validate / with_criteria, BoardHunter::hunt, From<HuntedBoard>, and Display
        let tiny_cfg = HuntConfig::no_guess(3, 3, 1, Point::new(1, 1));
        assert_eq!(
            tiny_cfg.validate(),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 1,
                available: 0,
                width: 3,
                height: 3,
            })
        );

        let mut rng_state = 12345u64;
        let mut next = || crate::solver::utils::splitmix64(&mut rng_state);
        let cfg = HuntConfig::no_guess(9, 9, 10, Point::new(4, 4))
            .with_criteria(HuntCriteria::no_guess());
        assert_eq!(cfg.validate(), Ok(()));
        let hunted = hunter.hunt(&cfg, &mut next).unwrap();
        assert_eq!(hunted.to_string(), hunted.board().to_string());
        let expected_board = hunted.board().clone();
        let converted: Board = hunted.into();
        assert_eq!(converted, expected_board);

        // Non-zero max_attempts exhaustion returns Ok(None).
        let hard_cfg = HuntConfig::no_guess(8, 8, 25, Point::new(0, 0));
        assert_eq!(
            hunter.hunt_with_seed_and_limit(&hard_cfg, 1, 1).unwrap(),
            None
        );
        assert_eq!(
            hunter.hunt_with_attempt_limit(&hard_cfg, 2, next).unwrap(),
            None
        );
    }
}
