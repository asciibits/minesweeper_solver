//! Automated board hunting to generate Minesweeper boards satisfying solver criteria.

use std::{
    fmt::{self, Display, Formatter},
    time::Duration,
};

use crate::CellValue;
use crate::solver::{
    Board, DifficultyLevel, InferenceStats, LevelGranularity, MineField, Point, SolveBudget,
    SolveOptions, SolverError, game::Game, utils::splitmix64,
};

const CANDIDATE_ATTEMPT_WORK: u64 = 16;

/// Qualification criteria checked when hunting for candidate Minesweeper boards.
///
/// Requires the board to be completely solvable without guessing from the starting position
/// ([`HuntCriteria::no_guess`]), and optionally enforces minimum per-[`DifficultyLevel`] cell
/// inference counts via [`HuntCriteria::with_min_inferences`].
///
/// # Examples
///
/// ```
/// use minesweeper_solver::{DifficultyLevel, HuntCriteria};
///
/// // No-guess board with at least 4 Pair inferences and 2 Complex inferences:
/// let criteria = HuntCriteria::no_guess()
///     .with_min_inferences(DifficultyLevel::Pair, 4)
///     .with_min_inferences(DifficultyLevel::Complex, 2);
/// assert_eq!(criteria.min_inferences(DifficultyLevel::Pair), 4);
/// assert_eq!(criteria.min_inferences(DifficultyLevel::Complex), 2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct HuntCriteria {
    min_inferences: [u32; DifficultyLevel::COUNT],
}

impl HuntCriteria {
    /// Requires the generated board to be completely solvable without guessing from the
    /// configured starting position, with no minimum per-level inference thresholds.
    #[inline]
    pub const fn no_guess() -> Self {
        Self {
            min_inferences: [0; DifficultyLevel::COUNT],
        }
    }

    /// Requires at least `min` cell inferences (safe + mine) at `level` while solving the board
    /// from the configured starting position.
    #[inline]
    #[must_use]
    pub const fn with_min_inferences(mut self, level: DifficultyLevel, min: u32) -> Self {
        self.min_inferences[level.index()] = min;
        self
    }

    /// Returns the configured minimum cell inference count required at `level`.
    #[inline]
    pub const fn min_inferences(&self, level: DifficultyLevel) -> u32 {
        self.min_inferences[level.index()]
    }

    #[inline]
    pub(super) const fn level_granularity(&self) -> LevelGranularity {
        if self.min_inferences[DifficultyLevel::TripleLinear.index()] > 0
            || self.min_inferences[DifficultyLevel::TripleCoupled.index()] > 0
        {
            LevelGranularity::Detailed
        } else {
            LevelGranularity::Fast
        }
    }

    #[inline]
    const fn total_min_inferences(&self) -> u32 {
        let mut sum = 0u32;
        let mut i = 0;
        while i < self.min_inferences.len() {
            sum = sum.saturating_add(self.min_inferences[i]);
            i += 1;
        }
        sum
    }

    #[inline]
    fn matches(&self, stats: &InferenceStats) -> bool {
        let levels = [
            DifficultyLevel::Basic,
            DifficultyLevel::Pair,
            DifficultyLevel::TripleLinear,
            DifficultyLevel::TripleCoupled,
            DifficultyLevel::Complex,
        ];
        levels
            .into_iter()
            .all(|level| stats.count(level) >= self.min_inferences[level.index()])
    }

    #[inline]
    fn remaining_deficit(&self, stats: &InferenceStats) -> u32 {
        let levels = [
            DifficultyLevel::Basic,
            DifficultyLevel::Pair,
            DifficultyLevel::TripleLinear,
            DifficultyLevel::TripleCoupled,
            DifficultyLevel::Complex,
        ];
        levels
            .into_iter()
            .map(|level| self.min_inferences[level.index()].saturating_sub(stats.count(level)))
            .fold(0u32, u32::saturating_add)
    }
}

impl Default for HuntCriteria {
    #[inline]
    fn default() -> Self {
        Self::no_guess()
    }
}

/// A generated Minesweeper [`Board`] satisfying a [`BoardHunter`]'s criteria, paired with hunt
/// metadata (`start`, `attempts`, and [`InferenceStats`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HuntedBoard {
    board: Board,
    start: Point,
    attempts: u64,
    inference_stats: InferenceStats,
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

    /// Per-[`DifficultyLevel`] inference statistics recorded while solving this board from
    /// [`Self::start`].
    #[inline]
    pub const fn inference_stats(&self) -> &InferenceStats {
        &self.inference_stats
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

/// Summary and remaining budget returned by [`BoardHunter::hunt_with_options`] and
/// [`BoardHunter::hunt_with_seed_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct HuntOutcome {
    board: Option<HuntedBoard>,
    attempts: u64,
    interrupted: bool,
    options: SolveOptions,
}

impl HuntOutcome {
    /// Returns the qualifying [`HuntedBoard`], if one was found before the budget expired.
    #[inline]
    pub fn board(&self) -> Option<&HuntedBoard> {
        self.board.as_ref()
    }

    /// Consumes `self` and returns the qualifying [`HuntedBoard`], if one was found.
    #[inline]
    pub fn into_board(self) -> Option<HuntedBoard> {
        self.board
    }

    /// Number of candidate boards evaluated during this hunt (including `attempts` prior to
    /// interruption if no board qualified).
    #[inline]
    pub const fn attempts(&self) -> u64 {
        self.attempts
    }

    /// Returns `true` if hunting stopped early because `max_work` or `max_duration` expired before
    /// a qualifying board was found.
    #[inline]
    pub const fn was_interrupted(&self) -> bool {
        self.interrupted
    }

    /// Returns remaining work units if `max_work` was configured on [`SolveOptions`], or `None`
    /// when unlimited.
    #[inline]
    pub const fn remaining_work(&self) -> Option<u64> {
        self.options.max_work()
    }

    /// Returns remaining wall-clock duration if `max_duration` was configured on [`SolveOptions`],
    /// or `None` when unlimited.
    #[inline]
    pub const fn remaining_duration(&self) -> Option<Duration> {
        self.options.max_duration()
    }

    /// Returns a [`SolveOptions`] carrying the remaining work and duration budgets for reuse on a
    /// subsequent [`BoardHunter`] or [`MineField`](crate::MineField) call.
    #[inline]
    pub const fn remaining_options(&self) -> SolveOptions {
        self.options
    }
}

/// Reusable fixed-dimension hunter that searches random Minesweeper boards until a candidate
/// satisfies its configured [`HuntCriteria`].
///
/// Reusing a single [`BoardHunter`] across multiple calls reuses internal [`Board`], [`MineField`],
/// and flood-fill scratch allocations without reallocating on every attempt.
///
/// # Examples
///
/// ```
/// use minesweeper_solver::{BoardHunter, CellValue, Point, SolveOptions};
///
/// let mut hunter = BoardHunter::no_guess(9, 9, 10).unwrap();
/// let hunted = hunter.hunt_with_seed(Point::new(0, 0), 7).unwrap();
///
/// assert_eq!(hunted.cell_value(hunted.start()), CellValue::Opened(0));
/// assert_eq!(hunted.mines().count(), 10);
///
/// // Or bound the hunt deterministically with SolveOptions (or wall-clock timeout):
/// let outcome = hunter
///     .hunt_with_seed_with_options(
///         Point::new(4, 4),
///         7,
///         SolveOptions::new().with_max_work(10_000),
///     )
///     .unwrap();
/// assert!(outcome.board().is_some());
/// ```
#[derive(Debug, Clone)]
pub struct BoardHunter {
    width: u32,
    height: u32,
    mine_count: u32,
    criteria: HuntCriteria,
    game: Game,
    inferred: Vec<Point>,
}

impl BoardHunter {
    /// Creates a new [`BoardHunter`] for `width` × `height` boards with `mine_count` mines matching
    /// `criteria`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `width` × `height` fails board validation or `mine_count > width
    /// * height`.
    pub fn new(
        width: u32,
        height: u32,
        mine_count: u32,
        criteria: HuntCriteria,
    ) -> Result<Self, SolverError> {
        MineField::validate_config(width, height, Some(mine_count))?;
        let game = Game::empty(width, height)?;
        Ok(Self {
            width,
            height,
            mine_count,
            criteria,
            game,
            inferred: Vec::new(),
        })
    }

    /// Creates a new [`BoardHunter`] targeting [`HuntCriteria::no_guess`] boards of size `width` ×
    /// `height` with `mine_count` mines.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `width` × `height` fails board validation or `mine_count > width
    /// * height`.
    #[inline]
    pub fn no_guess(width: u32, height: u32, mine_count: u32) -> Result<Self, SolverError> {
        Self::new(width, height, mine_count, HuntCriteria::no_guess())
    }

    /// Width of candidate boards in cells.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Height of candidate boards in cells.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Target mine count for candidate boards.
    #[inline]
    pub const fn mine_count(&self) -> u32 {
        self.mine_count
    }

    /// Qualification criteria checked for each candidate board.
    #[inline]
    pub const fn criteria(&self) -> HuntCriteria {
        self.criteria
    }

    /// Updates `mine_count` for future hunts while preserving existing internal allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::MineCountTooLarge`] if `mine_count > self.width() * self.height()`,
    /// leaving `self` unchanged.
    pub fn set_mine_count(&mut self, mine_count: u32) -> Result<(), SolverError> {
        MineField::validate_config(self.width, self.height, Some(mine_count))?;
        self.mine_count = mine_count;
        Ok(())
    }

    /// Updates the qualification criteria checked for future hunts.
    #[inline]
    pub fn set_criteria(&mut self, criteria: HuntCriteria) {
        self.criteria = criteria;
    }

    /// Searches random boards using `next_u64` as the entropy source until one qualifies from
    /// starting cell `start`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `start` is out of bounds or `mine_count` does not fit outside
    /// `start`'s 3×3 neighborhood.
    pub fn hunt(
        &mut self,
        start: Point,
        next_u64: impl FnMut() -> u64,
    ) -> Result<HuntedBoard, SolverError> {
        self.hunt_with_options(start, SolveOptions::new(), next_u64)
            .map(|outcome| {
                outcome
                    .into_board()
                    .expect("unbounded hunt only stops once a board is found")
            })
    }

    /// Searches random boards using `next_u64` until one qualifies from `start` or `timeout`
    /// expires, returning `Ok(None)` if timed out.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `start` is out of bounds or `mine_count` does not fit outside
    /// `start`'s 3×3 neighborhood.
    pub fn hunt_with_timeout(
        &mut self,
        start: Point,
        timeout: Duration,
        next_u64: impl FnMut() -> u64,
    ) -> Result<Option<HuntedBoard>, SolverError> {
        self.hunt_with_options(
            start,
            SolveOptions::new().with_max_duration(timeout),
            next_u64,
        )
        .map(HuntOutcome::into_board)
    }

    /// Searches random boards using `next_u64` until one qualifies from `start` or the `options`
    /// budget (`max_work` / `max_duration`) expires, returning a [`HuntOutcome`].
    ///
    /// Both candidate generation/expansion and solver checks deduct from the shared `max_work` and
    /// `max_duration` budgets, which can be inspected or carried forward via
    /// [`HuntOutcome::remaining_options`]. `options.return_early()` and
    /// `options.fallback_density()` are ignored during hunting and preserved in
    /// [`HuntOutcome::remaining_options`].
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `start` is out of bounds, `mine_count` does not fit outside
    /// `start`'s 3×3 neighborhood, or `criteria` requires more inferences than playable cells
    /// outside that neighborhood.
    pub fn hunt_with_options(
        &mut self,
        start: Point,
        options: SolveOptions,
        mut next_u64: impl FnMut() -> u64,
    ) -> Result<HuntOutcome, SolverError> {
        let (_, reserved_len) =
            Board::validate_zero_region(self.width, self.height, self.mine_count, start)?;
        let required_inferences = self.criteria.total_min_inferences();
        let inferable_cells = if self.mine_count == 0 {
            0
        } else {
            (self.width * self.height).saturating_sub(reserved_len as u32)
        };
        if required_inferences > inferable_cells {
            return Err(SolverError::TooManyInferencesForReservedRegion {
                required: required_inferences,
                available: inferable_cells,
                width: self.width,
                height: self.height,
            });
        }

        let normalized_options = options.normalize();
        let mut budget = SolveBudget::from_options(normalized_options);
        let max_rounds = (self.width * self.height) as usize;
        let has_min_inferences = required_inferences > 0;
        let mut attempts = 0u64;

        loop {
            if budget.check_exhausted() {
                return Ok(HuntOutcome {
                    board: None,
                    attempts,
                    interrupted: true,
                    options: budget.remaining_options_for(normalized_options),
                });
            }
            attempts += 1;

            self.game
                .reset_random_with_zero_region(self.mine_count, start, &mut next_u64)?;
            // Charge one DFS-step equivalent per candidate attempt for board reset + initial open.
            budget.consume_work(CANDIDATE_ATTEMPT_WORK);

            match eval_candidate(
                &mut self.game,
                start,
                max_rounds,
                self.criteria,
                has_min_inferences,
                &mut self.inferred,
                &mut budget,
            ) {
                CandidateEval::Qualified(inference_stats) => {
                    let board = HuntedBoard {
                        board: self.game.board().clone(),
                        start,
                        attempts,
                        inference_stats,
                    };
                    return Ok(HuntOutcome {
                        board: Some(board),
                        attempts,
                        interrupted: false,
                        options: budget.remaining_options_for(normalized_options),
                    });
                }
                CandidateEval::Rejected => {}
                CandidateEval::Interrupted => {
                    return Ok(HuntOutcome {
                        board: None,
                        attempts,
                        interrupted: true,
                        options: budget.remaining_options_for(normalized_options),
                    });
                }
            }
        }
    }

    /// Deterministically searches random boards derived from `seed` until one qualifies from
    /// `start`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `start` is out of bounds or `mine_count` does not fit outside
    /// `start`'s 3×3 neighborhood.
    pub fn hunt_with_seed(&mut self, start: Point, seed: u64) -> Result<HuntedBoard, SolverError> {
        let mut state = seed;
        self.hunt(start, || splitmix64(&mut state))
    }

    /// Deterministically searches random boards derived from `seed` until one qualifies from
    /// `start` or `timeout` expires, returning `Ok(None)` if timed out.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `start` is out of bounds or `mine_count` does not fit outside
    /// `start`'s 3×3 neighborhood.
    pub fn hunt_with_seed_with_timeout(
        &mut self,
        start: Point,
        seed: u64,
        timeout: Duration,
    ) -> Result<Option<HuntedBoard>, SolverError> {
        let mut state = seed;
        self.hunt_with_timeout(start, timeout, || splitmix64(&mut state))
    }

    /// Deterministically searches random boards derived from `seed` starting at `start` governed
    /// by `options`, returning a [`HuntOutcome`].
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `start` is out of bounds or `mine_count` does not fit outside
    /// `start`'s 3×3 neighborhood.
    pub fn hunt_with_seed_with_options(
        &mut self,
        start: Point,
        seed: u64,
        options: SolveOptions,
    ) -> Result<HuntOutcome, SolverError> {
        let mut state = seed;
        self.hunt_with_options(start, options, || splitmix64(&mut state))
    }
}

enum CandidateEval {
    Qualified(InferenceStats),
    Rejected,
    Interrupted,
}

/// Evaluates whether `game` is completely solvable without guessing from `start` within
/// `max_rounds` flood-fill rounds while satisfying `criteria` and deducting work and deadline
/// checks from `budget`.
///
/// # Entry Preconditions
/// - `game` holds a freshly reset [`Board`] with an unrevealed [`MineField`] (`opened_count == 0`).
/// - `start` has a mine-free 3×3 neighborhood (`Opened(0)`).
///
/// # Exit Postconditions
/// - Returns `Qualified(inference_stats)` if `game` reaches `is_won()` without guessing and meets
///   all [`HuntCriteria`] thresholds.
/// - Returns `Rejected` if the candidate stalls (requires a guess) or can no longer satisfy
///   `criteria` before `budget` expires.
/// - Returns `Interrupted` if `budget` expires during evaluation (so the caller should stop hunting
///   immediately rather than testing more candidates).
/// - Leaves `inferred` cleared on exit.
fn eval_candidate(
    game: &mut Game,
    start: Point,
    max_rounds: usize,
    criteria: HuntCriteria,
    has_min_inferences: bool,
    inferred: &mut Vec<Point>,
    budget: &mut SolveBudget,
) -> CandidateEval {
    let granularity = criteria.level_granularity();
    game.expand_points([start]);
    for _ in 0..max_rounds {
        let field = game.mine_field();
        if field.is_won() {
            inferred.clear();
            let stats = *field.inference_stats();
            return if !has_min_inferences || criteria.matches(&stats) {
                CandidateEval::Qualified(stats)
            } else {
                CandidateEval::Rejected
            };
        }
        if has_min_inferences
            && criteria.remaining_deficit(field.inference_stats())
                > field.remaining_inferable_count()
        {
            inferred.clear();
            return CandidateEval::Rejected;
        }

        inferred.clear();
        inferred.extend(field.inferred_safe_cells());
        if inferred.is_empty() {
            let (found_safe, interrupted) = field.solve_until_safe_with_budget(granularity, budget);
            if interrupted {
                return CandidateEval::Interrupted;
            }
            if !found_safe {
                return CandidateEval::Rejected;
            }
            inferred.extend(field.inferred_safe_cells());
            if inferred.is_empty() {
                return CandidateEval::Rejected;
            }
        }

        game.expand_points(inferred.drain(..));
    }
    inferred.clear();
    CandidateEval::Rejected
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_no_guess_playable_with_granularity(
        board: &HuntedBoard,
        granularity: LevelGranularity,
    ) {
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
                    game.mine_field()
                        .solve_with_options(
                            SolveOptions::new()
                                .with_return_early(true)
                                .with_level_granularity(granularity)
                        )
                        .has_safe_cell(),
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
        assert_eq!(game.mine_field().inference_stats(), board.inference_stats());
    }

    fn verify_no_guess_playable(board: &HuntedBoard) {
        verify_no_guess_playable_with_granularity(board, LevelGranularity::Fast);
    }

    #[test]
    fn test_hunt_no_guess_board_is_solvable_and_deterministic() {
        let mut hunter = BoardHunter::no_guess(16, 16, 40).unwrap();
        let start = Point::new(8, 8);

        let board_a = hunter.hunt_with_seed(start, 123).unwrap();
        let mut hunter_b = BoardHunter::no_guess(16, 16, 40).unwrap();
        let board_b = hunter_b.hunt_with_seed(start, 123).unwrap();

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
    fn test_hunt_expert_corner_and_reuse_across_starts_and_mines() {
        let mut corner_hunter = BoardHunter::no_guess(30, 16, 99).unwrap();
        let corner_board = corner_hunter.hunt_with_seed(Point::new(0, 0), 7).unwrap();
        verify_no_guess_playable(&corner_board);

        let mut hunter = BoardHunter::no_guess(9, 9, 10).unwrap();
        let small_board = hunter.hunt_with_seed(Point::new(4, 4), 99).unwrap();
        verify_no_guess_playable(&small_board);
        let small_start = small_board.start();
        assert_eq!(
            small_board.into_game().cell_value(small_start),
            CellValue::Opened(0)
        );

        // Adjusting mine_count and criteria reuses the same hunter without reallocation.
        hunter.set_mine_count(12).unwrap();
        hunter.set_criteria(HuntCriteria::default());
        assert_eq!(hunter.mine_count(), 12);
        let denser_board = hunter.hunt_with_seed(Point::new(0, 0), 5).unwrap();
        verify_no_guess_playable(&denser_board);
    }

    #[test]
    fn test_hunt_options_timeout_and_validation_errors() {
        let start = Point::new(4, 4);
        let mut hunter = BoardHunter::no_guess(9, 9, 10).unwrap();
        assert_eq!(hunter.width(), 9);
        assert_eq!(hunter.height(), 9);
        assert_eq!(hunter.mine_count(), 10);
        assert_eq!(hunter.criteria(), HuntCriteria::no_guess());

        let zero_work = hunter
            .hunt_with_seed_with_options(start, 0, SolveOptions::new().with_max_work(0))
            .unwrap();
        assert_eq!(zero_work.board(), None);
        assert_eq!(zero_work.attempts(), 0);
        assert!(zero_work.was_interrupted());
        assert_eq!(zero_work.remaining_work(), Some(0));

        assert_eq!(
            BoardHunter::no_guess(0, 5, 1).unwrap_err(),
            SolverError::AreaTooSmall
        );
        assert_eq!(
            BoardHunter::no_guess(4, 4, 17).unwrap_err(),
            SolverError::MineCountTooLarge {
                mine_count: 17,
                width: 4,
                height: 4,
            }
        );

        assert_eq!(
            hunter.hunt_with_seed(Point::new(9, 0), 0),
            Err(SolverError::CoordinatesOutOfBounds {
                p: Point::new(9, 0),
                width: 9,
                height: 9,
            })
        );
        assert_eq!(
            hunter.set_mine_count(82),
            Err(SolverError::MineCountTooLarge {
                mine_count: 82,
                width: 9,
                height: 9,
            })
        );
        assert_eq!(hunter.mine_count(), 10);

        // Corner vs interior reserved region check on a 4x4 hunter:
        let mut hunter_4x4 = BoardHunter::no_guess(4, 4, 8).unwrap();
        assert_eq!(
            hunter_4x4.hunt_with_seed(Point::new(1, 1), 0),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 8,
                available: 7,
                width: 4,
                height: 4,
            })
        );

        let mut rng_state = 12345u64;
        let mut next = || crate::solver::utils::splitmix64(&mut rng_state);
        let hunted = hunter.hunt(start, &mut next).unwrap();
        assert_eq!(hunted.to_string(), hunted.board().to_string());
        let expected_board = hunted.board().clone();
        let converted: Board = hunted.clone().into();
        assert_eq!(converted, expected_board);

        // Bounded hunt finds the exact same board as `hunt_with_seed` when given ample budget and
        // preserves remaining work + duration for subsequent calls.
        let bounded = hunter
            .hunt_with_seed_with_options(
                start,
                7,
                SolveOptions::new()
                    .with_max_work(10_000)
                    .with_max_duration(Duration::from_secs(5)),
            )
            .unwrap();
        let expected_7 = hunter.hunt_with_seed(start, 7).unwrap();
        assert_eq!(bounded.board(), Some(&expected_7));
        assert!(!bounded.was_interrupted());
        assert_eq!(bounded.attempts(), expected_7.attempts());
        let rem_work = bounded.remaining_work().unwrap();
        assert!(rem_work < 10_000);
        assert!(bounded.remaining_duration().is_some());

        // Chaining `remaining_options()` to a second hunt consumes further work from `rem_work`.
        let chained = hunter
            .hunt_with_seed_with_options(start, 8, bounded.remaining_options())
            .unwrap();
        assert!(chained.board().is_some());
        assert!(chained.remaining_work().unwrap() < rem_work);

        // Immediate timeout and tight work budget on a dense board return interrupted `None`.
        let mut hard_hunter = BoardHunter::no_guess(8, 8, 25).unwrap();
        assert_eq!(
            hard_hunter
                .hunt_with_seed_with_timeout(Point::new(0, 0), 1, Duration::ZERO)
                .unwrap(),
            None
        );
        assert_eq!(
            hard_hunter
                .hunt_with_timeout(Point::new(0, 0), Duration::ZERO, &mut next)
                .unwrap(),
            None
        );
        let tiny_hard = hard_hunter
            .hunt_with_seed_with_options(Point::new(0, 0), 1, SolveOptions::new().with_max_work(5))
            .unwrap();
        assert_eq!(tiny_hard.board(), None);
        assert!(tiny_hard.was_interrupted());
        assert!(tiny_hard.attempts() >= 1);
        assert_eq!(tiny_hard.remaining_work(), Some(0));

        // Ample timeout returns Some qualifying board.
        assert!(
            hunter
                .hunt_with_seed_with_timeout(start, 7, Duration::from_secs(5))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn test_hunt_criteria_min_inferences_by_level_and_validation() {
        let criteria = HuntCriteria::no_guess()
            .with_min_inferences(DifficultyLevel::Pair, 4)
            .with_min_inferences(DifficultyLevel::Complex, 2);
        assert_eq!(criteria.min_inferences(DifficultyLevel::Basic), 0);
        assert_eq!(criteria.min_inferences(DifficultyLevel::Pair), 4);
        assert_eq!(criteria.min_inferences(DifficultyLevel::Complex), 2);
        assert_eq!(criteria.level_granularity(), LevelGranularity::Fast);
        assert_ne!(criteria, HuntCriteria::no_guess());

        // Hunt a 16x16/40 board with at least 4 Pair inferences and 2 Complex inferences.
        let mut hunter = BoardHunter::new(16, 16, 40, criteria).unwrap();
        let start = Point::new(8, 8);
        let board_a = hunter.hunt_with_seed(start, 42).unwrap();
        assert!(board_a.inference_stats().count(DifficultyLevel::Pair) >= 4);
        assert!(board_a.inference_stats().count(DifficultyLevel::Complex) >= 2);
        verify_no_guess_playable(&board_a);

        // Requesting TripleLinear automatically enables Detailed attribution granularity during hunting.
        let triple_criteria = HuntCriteria::no_guess()
            .with_min_inferences(DifficultyLevel::TripleLinear, 1);
        assert_eq!(
            triple_criteria.level_granularity(),
            LevelGranularity::Detailed
        );
        let mut triple_hunter = BoardHunter::new(16, 16, 40, triple_criteria).unwrap();
        let triple_board = triple_hunter.hunt_with_seed(start, 7).unwrap();
        assert!(triple_board.inference_stats().count(DifficultyLevel::TripleLinear) >= 1);
        verify_no_guess_playable_with_granularity(&triple_board, LevelGranularity::Detailed);

        let mut hunter_b = BoardHunter::new(16, 16, 40, criteria).unwrap();
        let board_b = hunter_b.hunt_with_seed(start, 42).unwrap();
        assert_eq!(board_a, board_b);

        // Updating criteria via set_criteria on an existing hunter works cleanly too.
        let mut relaxed = BoardHunter::no_guess(16, 16, 40).unwrap();
        relaxed.set_criteria(criteria);
        let board_c = relaxed.hunt_with_seed(start, 42).unwrap();
        assert_eq!(board_c, board_a);

        // Exceeding playable cells outside the reserved 3x3 neighborhood returns
        // TooManyInferencesForReservedRegion (and handles u32 saturation cleanly).
        let mut too_high = BoardHunter::new(
            4,
            4,
            1,
            HuntCriteria::no_guess()
                .with_min_inferences(DifficultyLevel::Pair, 5)
                .with_min_inferences(DifficultyLevel::Complex, 3),
        )
        .unwrap();
        assert_eq!(
            too_high.hunt_with_seed(Point::new(1, 1), 0),
            Err(SolverError::TooManyInferencesForReservedRegion {
                required: 8,
                available: 7,
                width: 4,
                height: 4,
            })
        );

        too_high.set_criteria(
            HuntCriteria::no_guess()
                .with_min_inferences(DifficultyLevel::Pair, u32::MAX)
                .with_min_inferences(DifficultyLevel::Complex, 1),
        );
        assert_eq!(
            too_high.hunt_with_seed(Point::new(1, 1), 0),
            Err(SolverError::TooManyInferencesForReservedRegion {
                required: u32::MAX,
                available: 7,
                width: 4,
                height: 4,
            })
        );

        // Zero mines flood-fills the whole board with 0 inferences, so any >0 requirement fails.
        let mut zero_mines = BoardHunter::new(
            4,
            4,
            0,
            HuntCriteria::no_guess().with_min_inferences(DifficultyLevel::Basic, 1),
        )
        .unwrap();
        assert_eq!(
            zero_mines.hunt_with_seed(Point::new(0, 0), 0),
            Err(SolverError::TooManyInferencesForReservedRegion {
                required: 1,
                available: 0,
                width: 4,
                height: 4,
            })
        );
    }
}
