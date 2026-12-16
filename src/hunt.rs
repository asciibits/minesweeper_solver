//! Automated board hunting to generate Minesweeper boards satisfying solver criteria.

use std::{
    cmp::Ordering,
    fmt::{self, Display, Formatter},
    ops::{Bound, ControlFlow, RangeBounds},
    time::Duration,
};

use crate::{
    BoardConfig, CellValue, Dimensions, EntropySource, HuntEstimate, InferenceStats,
    LevelGranularity, MineField, Point, SolveLimits, SolveOptions, SolverError, StartConstraint,
    board::Board,
    cell::DifficultyLevel,
    effort,
    game::Game,
    grid::DirectionSet,
    hunt_estimate::{self, estimate_hunt_with_us_per_cell},
    mine_field::HintKind,
    options::SolveBudget,
    time::Instant,
};

const CANDIDATE_ATTEMPT_WORK: u64 = 16;
/// Work-unit cadence between `on_progress` callbacks (~15–40 ms native / ~40–100 ms WASM on
/// Expert), keeping JS/WASM boundary crossings rare while staying well within a ~100 ms
/// human-perception window for UI updates and cancellation.
const PROGRESS_WORK_INTERVAL: u64 = 65_536;
/// Warmup work units before disabling early-rejections for a single fallback capture when no
/// `best_so_far` board has been recorded yet.
const FALLBACK_WARMUP_WORK: u64 = 16_384;
const MAX_GUIDED_REPAIRS: usize = 3;

/// Strategy used by [`BoardHunter`] when a candidate board stalls on a guess.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum HuntStrategy {
    /// Discard any stalled candidate and sample a fresh random board (uniform sampling).
    #[default]
    UniformRejection,
    /// When a candidate stalls after solving at least 70% of the board, relocate a mine
    /// bordering the stuck frontier to an unrevealed exterior safe cell and re-verify.
    ///
    /// This can significantly speed up hunting on dense boards, at the cost of slightly biasing
    /// sampling toward boards near local repairs.
    GuidedRepair,
}

/// Qualification criteria checked when hunting for candidate Minesweeper boards.
///
/// Use [`HuntCriteria::no_guess`] to require boards that are completely solvable without guessing
/// from the starting position (`max_guesses == 0`), or [`HuntCriteria::new`] to allow any number
/// of guesses (`0..=u32::MAX`). Optionally enforces guess-count bounds
/// ([`HuntCriteria::with_guesses`]), per-[`DifficultyLevel`] wave/inference bounds
/// ([`HuntCriteria::with_waves`], [`HuntCriteria::with_inferences`]), and
/// [`InferenceStats::difficulty_score`] bounds ([`HuntCriteria::with_difficulty_score`]).
///
/// # Waves vs. Inferences
///
/// Each bound can be expressed either in terms of **waves** ([`HuntCriteria::with_waves`]) or
/// **inferences** ([`HuntCriteria::with_inferences`]):
///
/// - **Waves** ([`InferenceStats::wave_count`]) count how many solver escalation passes at a given
///   [`DifficultyLevel`] produced at least one deduction.
/// - **Inferences** count the total number of individual cells deduced (safe or mine) at that
///   [`DifficultyLevel`].
///
/// In general, prefer the **wave** bounds (`with_waves`):
///
/// - **A single deduction step can resolve multiple cells at once.** One `Pair`, `Complex`,
///   `EndgameMineCount`, or `MineCount` pass can deduce several cells simultaneously (for example,
///   forcing 3 or 4 cells from one constraint). Raw inference counts treat one 4-cell deduction the
///   same as four separate deductions, whereas wave counts measure how many distinct times a player
///   actually has to apply reasoning at that difficulty level.
/// - **Waves align with difficulty scoring.** [`InferenceStats::difficulty_score`] is computed from
///   weighted escalation waves rather than raw cell counts, so wave bounds correlate much more
///   closely with perceived puzzle difficulty and score bounds.
///
/// Note that for a zero upper bound (`..=0`), `with_waves(level, ..=0)` and
/// `with_inferences(level, ..=0)` are equivalent—neither allows any deduction at `level`—though
/// `with_waves` keeps your criteria consistent with other wave bounds.
///
/// # Examples
///
/// ```
/// use minesweeper_solver::{DifficultyLevel, HuntCriteria};
///
/// // No-guess board with at least 2 Pair waves, at most 1 Complex wave,
/// // and no MineCount waves:
/// let criteria = HuntCriteria::no_guess()
///     .with_waves(DifficultyLevel::Pair, 2..)
///     .with_waves(DifficultyLevel::Complex, ..=1)
///     .with_waves(DifficultyLevel::MineCount, ..=0);
/// assert_eq!(criteria.min_waves(DifficultyLevel::Pair), 2);
/// assert_eq!(criteria.max_waves(DifficultyLevel::Complex), 1);
/// ```
/// How [`BoardHunter`] chooses and constrains the starting cell of each candidate board.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HuntStart {
    /// Picks a random cell for each candidate and guarantees its 3×3 neighborhood is mine-free.
    #[default]
    RandomZeroRegion,
    /// Picks a random cell for each candidate and guarantees that cell is mine-free.
    RandomSafeCell,
    /// Uses a fixed [`StartConstraint`] (`ZeroRegion(Point)`, `SafeCell(Point)`, or
    /// `Unconstrained`).
    Fixed(StartConstraint),
}

/// Criteria controlling which boards [`BoardHunter`] accepts.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
#[must_use]
pub struct HuntCriteria {
    min_guesses: u32,
    max_guesses: u32,
    min_inferences: [u32; DifficultyLevel::COUNT],
    max_inferences: [u32; DifficultyLevel::COUNT],
    min_waves: [u32; DifficultyLevel::COUNT],
    max_waves: [u32; DifficultyLevel::COUNT],
    min_difficulty_score: Option<f64>,
    max_difficulty_score: Option<f64>,
    min_bbbv: u32,
    max_bbbv: u32,
    strategy: HuntStrategy,
    start: HuntStart,
}

impl HuntCriteria {
    /// Creates unbounded hunt criteria allowing any number of guesses (`0..=u32::MAX`) and
    /// imposing no per-level inference, wave, or difficulty score thresholds.
    ///
    /// Use [`HuntCriteria::no_guess`] (or [`HuntCriteria::with_guesses`] with `..=0`) to require
    /// boards that are completely solvable without guessing.
    #[inline]
    pub const fn new() -> Self {
        Self {
            min_guesses: 0,
            max_guesses: u32::MAX,
            min_inferences: [0; DifficultyLevel::COUNT],
            max_inferences: [u32::MAX; DifficultyLevel::COUNT],
            min_waves: [0; DifficultyLevel::COUNT],
            max_waves: [u32::MAX; DifficultyLevel::COUNT],
            min_difficulty_score: None,
            max_difficulty_score: None,
            min_bbbv: 0,
            max_bbbv: u32::MAX,
            strategy: HuntStrategy::UniformRejection,
            start: HuntStart::RandomZeroRegion,
        }
    }

    /// Sets how [`BoardHunter`] chooses and constrains the starting cell (default:
    /// [`HuntStart::RandomZeroRegion`]).
    #[inline]
    pub const fn with_start(mut self, start: HuntStart) -> Self {
        self.start = start;
        self
    }

    /// Sets a fixed [`StartConstraint`] for [`BoardHunter`] (equivalent to
    /// `self.with_start(HuntStart::Fixed(constraint))`).
    #[inline]
    pub const fn with_start_constraint(mut self, constraint: StartConstraint) -> Self {
        self.start = HuntStart::Fixed(constraint);
        self
    }

    /// Returns the configured [`HuntStart`] mode.
    #[inline]
    pub const fn start(&self) -> HuntStart {
        self.start
    }

    /// Requires the generated board to be completely solvable without guessing from the
    /// configured starting position (`max_guesses == 0`), with no minimum or maximum per-level
    /// inference or wave thresholds.
    #[inline]
    pub const fn no_guess() -> Self {
        let mut criteria = Self::new();
        criteria.max_guesses = 0;
        criteria
    }

    /// A no_guess config that rejects boards with any difficulty levels beyond
    /// [`DifficultyLevel::Basic`].
    #[inline]
    pub const fn trivial() -> Self {
        let mut criteria = Self::no_guess();
        let mut i = 1;
        while i < DifficultyLevel::ALL.len() {
            criteria.max_inferences[i] = 0;
            criteria.max_waves[i] = 0;
            i += 1;
        }
        criteria
    }

    /// A no_guess config that rejects boards with any difficulty levels beyond
    /// [`DifficultyLevel::Pair`].
    #[inline]
    pub const fn easy() -> Self {
        let mut criteria = Self::no_guess();
        let mut i = 2;
        while i < DifficultyLevel::ALL.len() {
            criteria.max_inferences[i] = 0;
            criteria.max_waves[i] = 0;
            i += 1;
        }
        criteria
    }

    /// Requires the number of guesses when solving the board from the configured starting position
    /// to fall within `range`.
    ///
    /// A guess is any move required after logical solving stalls (including any move beyond the
    /// solver's deduction depth or limits, even if a deeper solver pass could have deduced it).
    /// Setting `..=0` requires a no-guess board (equivalent to [`HuntCriteria::no_guess`]).
    #[inline]
    pub fn with_guesses(mut self, range: impl RangeBounds<u32>) -> Self {
        let (min, max) = resolve_u32_range(range);
        self.min_guesses = min;
        self.max_guesses = max;
        self
    }

    /// Returns the configured minimum guess count required.
    #[inline]
    pub const fn min_guesses(&self) -> u32 {
        self.min_guesses
    }

    /// Returns the configured maximum guess count allowed (`u32::MAX` when unbounded).
    #[inline]
    pub const fn max_guesses(&self) -> u32 {
        self.max_guesses
    }

    /// Requires the number of cell inferences (safe + mine) at `level` while solving the board
    /// from the configured starting position to fall within `range`.
    #[inline]
    pub fn with_inferences(mut self, level: DifficultyLevel, range: impl RangeBounds<u32>) -> Self {
        let (min, max) = resolve_u32_range(range);
        let idx = level.index();
        self.min_inferences[idx] = min;
        self.max_inferences[idx] = max;
        self
    }

    /// Requires the number of solver escalation waves at `level` while solving the board from the
    /// configured starting position to fall within `range`.
    #[inline]
    pub fn with_waves(mut self, level: DifficultyLevel, range: impl RangeBounds<u32>) -> Self {
        let (min, max) = resolve_u32_range(range);
        let idx = level.index();
        self.min_waves[idx] = min;
        self.max_waves[idx] = max;
        self
    }

    /// Returns the configured minimum cell inference count required at `level`.
    #[inline]
    pub const fn min_inferences(&self, level: DifficultyLevel) -> u32 {
        self.min_inferences[level.index()]
    }

    /// Returns the configured maximum cell inference count allowed at `level` (`u32::MAX` when
    /// unbounded).
    #[inline]
    pub const fn max_inferences(&self, level: DifficultyLevel) -> u32 {
        self.max_inferences[level.index()]
    }

    /// Returns the configured minimum solver escalation wave count required at `level`.
    #[inline]
    pub const fn min_waves(&self, level: DifficultyLevel) -> u32 {
        self.min_waves[level.index()]
    }

    /// Returns the configured maximum solver escalation wave count allowed at `level` (`u32::MAX`
    /// when unbounded).
    #[inline]
    pub const fn max_waves(&self, level: DifficultyLevel) -> u32 {
        self.max_waves[level.index()]
    }

    /// Requires the board's [`InferenceStats::difficulty_score`] to fall within `range`.
    ///
    /// Typical no-guess means/p90s under [`LevelGranularity::Detailed`] are `0.91 / 3.14` on
    /// Beginner (`9×9/10`), `1.27 / 3.75` on Intermediate (`16×16/40`), and `3.89 / 7.04` on
    /// Expert (`30×16/99`). As a general guide: **Easy** `0.0..=2.0`, **Medium** `2.0..=6.0`,
    /// **Hard** `6.0..=10.0`, **Very Hard** `10.0..=16.0`, **Insane** `>= 16.0` (see
    /// [`InferenceStats::difficulty_score`] for full weights and percentiles; use
    /// [`HuntCriteria::trivial`] / [`HuntCriteria::easy`] to cap deduction tier directly).
    ///
    /// Exclusive bounds are treated identically to inclusive bounds.
    #[inline]
    pub fn with_difficulty_score(mut self, range: impl RangeBounds<f64>) -> Self {
        let (min, max) = resolve_f64_range(range);
        self.min_difficulty_score = min;
        self.max_difficulty_score = max;
        self
    }

    /// Returns the configured minimum [`InferenceStats::difficulty_score`], if any.
    #[inline]
    pub const fn min_difficulty_score(&self) -> Option<f64> {
        self.min_difficulty_score
    }

    /// Returns the configured maximum [`InferenceStats::difficulty_score`], if any.
    #[inline]
    pub const fn max_difficulty_score(&self) -> Option<f64> {
        self.max_difficulty_score
    }

    /// Requires the board's 3BV ([`Board::bbbv`](crate::Board::bbbv)) to fall within `range`.
    #[inline]
    pub fn with_bbbv(mut self, range: impl RangeBounds<u32>) -> Self {
        let (min, max) = resolve_u32_range(range);
        self.min_bbbv = min;
        self.max_bbbv = max;
        self
    }

    /// Returns the configured minimum 3BV bound.
    #[inline]
    pub const fn min_bbbv(&self) -> u32 {
        self.min_bbbv
    }

    /// Returns the configured maximum 3BV bound (`u32::MAX` when unbounded).
    #[inline]
    pub const fn max_bbbv(&self) -> u32 {
        self.max_bbbv
    }

    #[inline]
    const fn has_bbbv_bounds(&self) -> bool {
        self.min_bbbv > 0 || self.max_bbbv < u32::MAX
    }

    #[inline]
    const fn matches_bbbv(&self, bbbv: u32) -> bool {
        bbbv >= self.min_bbbv && bbbv <= self.max_bbbv
    }

    /// Configures the [`HuntStrategy`] used when a candidate board stalls on a guess.
    #[inline]
    pub const fn with_strategy(mut self, strategy: HuntStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Returns the configured [`HuntStrategy`].
    #[inline]
    pub const fn strategy(&self) -> HuntStrategy {
        self.strategy
    }

    /// Returns a rough heuristic estimate of how many candidate boards and how much release-mode
    /// time will be required to satisfy these criteria on `config`.
    #[inline]
    pub fn estimate_for(&self, config: BoardConfig) -> HuntEstimate {
        hunt_estimate::estimate_hunt(config, *self)
    }

    /// Like [`HuntCriteria::estimate_for`], using a caller-supplied `us_per_cell` speed
    /// calibration (e.g., from [`BoardHunter::calibrate`]).
    #[inline]
    pub fn estimate_for_with_us_per_cell(
        &self,
        config: BoardConfig,
        us_per_cell: f64,
    ) -> HuntEstimate {
        estimate_hunt_with_us_per_cell(config, *self, us_per_cell)
    }

    #[inline]
    pub(crate) const fn level_granularity(&self) -> LevelGranularity {
        if self.min_difficulty_score.is_some() || self.max_difficulty_score.is_some() {
            return LevelGranularity::Detailed;
        }
        let mut i = 0;
        let detailed_levels = [
            DifficultyLevel::TripleLinear.index(),
            DifficultyLevel::TripleCoupled.index(),
            DifficultyLevel::Bifurcation.index(),
            DifficultyLevel::Complex.index(),
        ];
        while i < detailed_levels.len() {
            let idx = detailed_levels[i];
            if self.min_inferences[idx] > 0
                || self.max_inferences[idx] < u32::MAX
                || self.min_waves[idx] > 0
                || self.max_waves[idx] < u32::MAX
            {
                return LevelGranularity::Detailed;
            }
            i += 1;
        }
        LevelGranularity::Fast
    }

    #[inline]
    const fn has_max_bounds(&self) -> bool {
        if self.max_difficulty_score.is_some() {
            return true;
        }
        let mut i = 0;
        while i < DifficultyLevel::COUNT {
            if self.max_inferences[i] < u32::MAX || self.max_waves[i] < u32::MAX {
                return true;
            }
            i += 1;
        }
        false
    }

    #[inline]
    const fn has_min_waves(&self) -> bool {
        let mut i = 0;
        while i < self.min_waves.len() {
            if self.min_waves[i] > 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    #[inline]
    const fn has_min_bounds(&self) -> bool {
        if self.min_difficulty_score.is_some() {
            return true;
        }
        let mut i = 0;
        while i < DifficultyLevel::COUNT {
            if self.min_inferences[i] > 0 || self.min_waves[i] > 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    #[inline]
    const fn requires_human_playthrough(&self) -> bool {
        matches!(self.level_granularity(), LevelGranularity::Detailed) || self.has_min_bounds()
    }

    #[inline]
    pub(crate) const fn total_min_inferences(&self) -> u32 {
        let mut sum = 0u32;
        let mut i = 0;
        while i < self.min_inferences.len() {
            sum = sum.saturating_add(self.min_inferences[i]);
            i += 1;
        }
        sum
    }

    #[inline]
    fn matches_wave_prefilter(&self, stats: &InferenceStats, playable_cells: u32) -> bool {
        if !self.requires_human_playthrough() {
            return self.matches(stats, playable_cells);
        }
        if let Some(min_score) = self.min_difficulty_score
            && min_score > 0.0
            && stats.difficulty_score(playable_cells) < min_score * 0.15
        {
            return false;
        }
        DifficultyLevel::ALL.into_iter().all(|level| {
            let idx = level.index();
            let count = stats.count(level);
            let waves = stats.wave_count(level);
            let needs_any = self.min_inferences[idx] > 0 || self.min_waves[idx] > 0;
            (!needs_any || count > 0)
                && (self.max_inferences[idx] > 0 || count == 0)
                && (self.max_waves[idx] > 0 || waves == 0)
        })
    }

    #[inline]
    fn exceeds_wave_prefilter(&self, stats: &InferenceStats, playable_cells: u32) -> bool {
        if !self.requires_human_playthrough() {
            return self.exceeds_max(stats, playable_cells);
        }
        DifficultyLevel::ALL.into_iter().any(|level| {
            let idx = level.index();
            (self.max_inferences[idx] == 0 && stats.count(level) > 0)
                || (self.max_waves[idx] == 0 && stats.wave_count(level) > 0)
        })
    }

    #[inline]
    fn matches(&self, stats: &InferenceStats, playable_cells: u32) -> bool {
        if self.min_difficulty_score.is_some() || self.max_difficulty_score.is_some() {
            let score = stats.difficulty_score(playable_cells);
            if let Some(min_score) = self.min_difficulty_score
                && score < min_score
            {
                return false;
            }
            if let Some(max_score) = self.max_difficulty_score
                && score > max_score
            {
                return false;
            }
        }
        DifficultyLevel::ALL.into_iter().all(|level| {
            let idx = level.index();
            let count = stats.count(level);
            let waves = stats.wave_count(level);
            count >= self.min_inferences[idx]
                && count <= self.max_inferences[idx]
                && waves >= self.min_waves[idx]
                && waves <= self.max_waves[idx]
        })
    }

    #[inline]
    fn exceeds_max(&self, stats: &InferenceStats, playable_cells: u32) -> bool {
        if let Some(max_score) = self.max_difficulty_score
            && stats.difficulty_score(playable_cells) > max_score
        {
            return true;
        }
        DifficultyLevel::ALL.into_iter().any(|level| {
            let idx = level.index();
            stats.count(level) > self.max_inferences[idx]
                || stats.wave_count(level) > self.max_waves[idx]
        })
    }

    #[inline]
    fn remaining_deficit(&self, stats: &InferenceStats) -> u32 {
        DifficultyLevel::ALL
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

#[inline]
fn resolve_u32_range(range: impl RangeBounds<u32>) -> (u32, u32) {
    let min = match range.start_bound() {
        Bound::Included(&n) => n,
        Bound::Excluded(&n) => n.saturating_add(1),
        Bound::Unbounded => 0,
    };
    let max = match range.end_bound() {
        Bound::Included(&n) => n,
        Bound::Excluded(&n) => {
            if n == 0 {
                // Empty range (e.g. `0..0`): force min > max so validation rejects it.
                return (1, 0);
            }
            n - 1
        }
        Bound::Unbounded => u32::MAX,
    };
    (min, max)
}

#[inline]
fn resolve_f64_range(range: impl RangeBounds<f64>) -> (Option<f64>, Option<f64>) {
    let min = match range.start_bound() {
        Bound::Included(&x) | Bound::Excluded(&x) => Some(x),
        Bound::Unbounded => None,
    };
    let max = match range.end_bound() {
        Bound::Included(&x) | Bound::Excluded(&x) => Some(x),
        Bound::Unbounded => None,
    };
    (min, max)
}

/// A generated Minesweeper [`Board`] satisfying a [`BoardHunter`]'s criteria, paired with hunt
/// metadata (`start`, `attempts`, `guesses`, and [`InferenceStats`]).
#[derive(Debug, Clone, PartialEq)]
pub struct HuntedBoard {
    board: Board,
    start: Option<Point>,
    attempts: u64,
    guesses: u32,
    inference_stats: InferenceStats,
    criteria_distance: f64,
}

impl Eq for HuntedBoard {}

impl From<HuntedBoard> for Board {
    fn from(hunted: HuntedBoard) -> Self {
        hunted.board
    }
}

impl HuntedBoard {
    /// Returns the underlying ground-truth [`Board`].
    #[inline]
    pub const fn board(&self) -> &Board {
        &self.board
    }

    /// Consumes `self` and returns the underlying ground-truth [`Board`].
    #[inline]
    pub fn into_board(self) -> Board {
        self.board
    }

    /// Dimensions of the generated board.
    #[inline]
    pub const fn dimensions(&self) -> Dimensions {
        self.board.dimensions()
    }

    /// Width of the generated board in cells.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.board.width()
    }

    /// Height of the generated board in cells.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.board.height()
    }

    /// Number of mines placed on the generated board.
    #[inline]
    pub const fn mine_count(&self) -> u32 {
        self.board.mine_count()
    }

    /// Starting cell coordinate used to begin solving, or `None` when hunted with
    /// [`StartConstraint::Unconstrained`].
    #[inline]
    pub const fn start(&self) -> Option<Point> {
        self.start
    }

    /// Number of candidate boards evaluated during this hunt to find this board.
    #[inline]
    pub const fn attempts(&self) -> u64 {
        self.attempts
    }

    /// Number of guesses required while solving this board from [`Self::start`] using optimal
    /// hinted play ([`Game::hint`]).
    #[inline]
    pub const fn guesses(&self) -> u32 {
        self.guesses
    }

    /// Per-[`DifficultyLevel`] inference statistics recorded while solving this board from
    /// [`Self::start`].
    #[inline]
    pub const fn inference_stats(&self) -> &InferenceStats {
        &self.inference_stats
    }

    /// Difficulty score. See [`InferenceStats::difficulty_score`].
    #[inline]
    pub fn difficulty_score(&self) -> f64 {
        self.inference_stats
            .difficulty_score(self.dimensions().area())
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

    /// Monotonic distance from satisfying all configured [`HuntCriteria`] bounds.
    ///
    /// Returns `0.0` for qualifying boards and a positive penalty (`> 0.0`) for near-miss
    /// `best_so_far` candidates, where smaller values are closer to qualifying (normalized across
    /// `bbbv`, solver tier bounds, and `difficulty_score` bounds).
    #[inline]
    pub const fn criteria_distance(&self) -> f64 {
        self.criteria_distance
    }
}

impl AsRef<Board> for HuntedBoard {
    #[inline]
    fn as_ref(&self) -> &Board {
        &self.board
    }
}

impl Display for HuntedBoard {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.board, f)
    }
}

/// Progress snapshot passed to [`BoardHunter::hunt_with_progress`] and
/// [`BoardHunter::hunt_hardest_with_progress`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuntProgress<'a> {
    attempts: u64,
    best_score: Option<f64>,
    best_so_far: Option<&'a HuntedBoard>,
    best_so_far_score: Option<f64>,
    criteria_distance: Option<f64>,
    has_new_best: bool,
    work_used: u64,
}

impl<'a> HuntProgress<'a> {
    #[inline]
    fn snapshot(
        attempts: u64,
        best_score: Option<f64>,
        best_so_far: Option<&'a HuntedBoard>,
        playable_cells: u32,
        has_new_best: bool,
        work_used: u64,
    ) -> Self {
        Self {
            attempts,
            best_score,
            best_so_far,
            best_so_far_score: best_score.or_else(|| {
                best_so_far.map(|board| board.inference_stats.difficulty_score(playable_cells))
            }),
            criteria_distance: best_so_far.map(HuntedBoard::criteria_distance),
            has_new_best,
            work_used,
        }
    }

    /// Number of candidate boards evaluated so far.
    #[inline]
    pub const fn attempts(&self) -> u64 {
        self.attempts
    }

    /// Highest [`InferenceStats::difficulty_score`] among qualifying boards found so far in
    /// [`BoardHunter::hunt_hardest_with_progress`], or `None` if no qualifying board has been
    /// found yet (always `None` in [`BoardHunter::hunt_with_progress`]).
    #[inline]
    pub const fn best_score(&self) -> Option<f64> {
        self.best_score
    }

    /// Best [`HuntedBoard`] seen so far (either the best qualifying board in
    /// [`BoardHunter::hunt_hardest_with_progress`], or the closest guess-compliant near-miss if
    /// no qualifying board has been found yet), or `None` if no guess-compliant board has been
    /// completed yet.
    #[inline]
    pub const fn best_so_far(&self) -> Option<&'a HuntedBoard> {
        self.best_so_far
    }

    /// [`InferenceStats::difficulty_score`] of the best candidate seen so far (either the best
    /// qualifying board, or the closest guess-compliant near-miss if no qualifying board has been
    /// found yet), or `None` if no guess-compliant board has been completed yet.
    #[inline]
    pub const fn best_so_far_score(&self) -> Option<f64> {
        self.best_so_far_score
    }

    /// Monotonic [`HuntedBoard::criteria_distance`] of [`Self::best_so_far`] (`0.0` when
    /// qualifying, positive near-miss penalty otherwise), or `None` if no guess-compliant board
    /// has been completed yet.
    #[inline]
    pub const fn criteria_distance(&self) -> Option<f64> {
        self.criteria_distance
    }

    /// Returns `true` if [`Self::best_so_far`] improved since the previous `on_progress` call.
    #[inline]
    pub const fn has_new_best(&self) -> bool {
        self.has_new_best
    }

    /// Total solver work units consumed so far.
    #[inline]
    pub const fn work_used(&self) -> u64 {
        self.work_used
    }
}

/// Summary and remaining budget returned by [`BoardHunter::hunt_with_limits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HuntOutcome {
    board: Option<HuntedBoard>,
    best_so_far: Option<HuntedBoard>,
    attempts: u64,
    interrupted: bool,
    limits: SolveLimits,
}

impl HuntOutcome {
    /// Returns `true` if a qualifying [`HuntedBoard`] is present in [`Self::board`].
    #[inline]
    pub const fn has_board(&self) -> bool {
        self.board.is_some()
    }

    /// Returns the qualifying [`HuntedBoard`], if one was found before the budget expired.
    #[inline]
    pub const fn board(&self) -> Option<&HuntedBoard> {
        self.board.as_ref()
    }

    /// Takes the qualifying [`HuntedBoard`] out of `self` without invalidating remaining fields
    /// (such as [`Self::best_so_far`]) when `None`.
    #[inline]
    pub fn take_board(&mut self) -> Option<HuntedBoard> {
        self.board.take()
    }

    /// Consumes `self` and returns the qualifying [`HuntedBoard`], if one was found.
    #[inline]
    pub fn into_board(self) -> Option<HuntedBoard> {
        self.board
    }

    /// Returns `true` if either [`Self::board`] or a near-miss [`Self::best_so_far`] is present.
    #[inline]
    pub const fn has_best_so_far(&self) -> bool {
        self.board.is_some() || self.best_so_far.is_some()
    }

    /// Returns the best [`HuntedBoard`] found so far: the qualifying [`Self::board`] if one was
    /// found, or the closest guess-compliant candidate evaluated before early termination (if any).
    #[inline]
    pub const fn best_so_far(&self) -> Option<&HuntedBoard> {
        match &self.board {
            Some(board) => Some(board),
            None => self.best_so_far.as_ref(),
        }
    }

    /// Takes [`Self::best_so_far`] out of `self` without invalidating remaining fields when `None`.
    #[inline]
    pub fn take_best_so_far(&mut self) -> Option<HuntedBoard> {
        self.board.take().or_else(|| self.best_so_far.take())
    }

    /// Consumes `self` and returns [`Self::best_so_far`].
    #[inline]
    pub fn into_best_so_far(self) -> Option<HuntedBoard> {
        self.board.or(self.best_so_far)
    }

    /// Monotonic [`HuntedBoard::criteria_distance`] of [`Self::best_so_far`], or `None` if no
    /// board or near-miss was recorded.
    #[inline]
    pub const fn criteria_distance(&self) -> Option<f64> {
        match self.best_so_far() {
            Some(board) => Some(board.criteria_distance()),
            None => None,
        }
    }

    /// Number of candidate boards evaluated during this hunt (including `attempts` prior to
    /// interruption if no board qualified).
    #[inline]
    pub const fn attempts(&self) -> u64 {
        self.attempts
    }

    /// Returns `true` if hunting stopped because `max_work` or `max_duration` expired (either
    /// before a qualifying board was found in [`BoardHunter::hunt_with_limits`], or when
    /// [`BoardHunter::hunt_hardest_with_limits`] finished its search budget).
    #[inline]
    pub const fn was_interrupted(&self) -> bool {
        self.interrupted
    }

    /// Returns remaining work units if `max_work` was configured on [`SolveLimits`], or `None`
    /// when unlimited.
    #[inline]
    pub const fn remaining_work(&self) -> Option<u64> {
        self.limits.max_work()
    }

    /// Returns remaining wall-clock duration if `max_duration` was configured on [`SolveLimits`],
    /// or `None` when unlimited.
    #[inline]
    pub const fn remaining_duration(&self) -> Option<Duration> {
        self.limits.max_duration()
    }

    /// Returns a [`SolveLimits`] carrying the remaining work and duration budgets for reuse on a
    /// subsequent [`BoardHunter`] or [`MineField`] call.
    #[inline]
    pub const fn remaining_limits(&self) -> SolveLimits {
        self.limits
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
/// use minesweeper_solver::{BoardHunter, CellValue, SolveLimits};
///
/// let mut hunter = BoardHunter::no_guess(minesweeper_solver::BoardConfig::BEGINNER);
/// let hunted = hunter.hunt(7u64).unwrap();
///
/// assert_eq!(
///     hunted.cell_value(hunted.start().unwrap()),
///     CellValue::Opened(0)
/// );
/// assert_eq!(hunted.mines().count(), 10);
///
/// // Or bound the hunt deterministically with SolveLimits (or wall-clock timeout):
/// let outcome = hunter
///     .hunt_with_limits(SolveLimits::new().with_max_work(10_000), 7u64)
///     .unwrap();
/// assert!(outcome.board().is_some());
/// ```
#[derive(Debug, Clone)]
pub struct BoardHunter {
    board_config: BoardConfig,
    criteria: HuntCriteria,
    game: Game,
}

impl BoardHunter {
    /// Creates a new [`BoardHunter`] for `board_config` matching `criteria`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `board_config.dimensions` fails board validation or
    /// `board_config.mine_count > board_config.area()`.
    pub fn try_new(board_config: BoardConfig, criteria: HuntCriteria) -> Result<Self, SolverError> {
        MineField::validate_config(board_config.dimensions, Some(board_config.mine_count))?;
        let game = Game::empty(board_config.dimensions());
        Ok(Self {
            board_config,
            criteria,
            game,
        })
    }

    /// Creates a new [`BoardHunter`] for `board_config` matching `criteria`.
    ///
    /// # Panics
    ///
    /// Panics if `board_config` fails [`Self::try_new`] validation.
    pub fn new(board_config: BoardConfig, criteria: HuntCriteria) -> Self {
        Self::try_new(board_config, criteria).unwrap()
    }

    /// Creates a new [`BoardHunter`] targeting [`HuntCriteria::no_guess`] boards for `config`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `config` fails board validation or `mine_count > width * height`.
    #[inline]
    pub fn try_no_guess(config: BoardConfig) -> Result<Self, SolverError> {
        Self::try_new(config, HuntCriteria::no_guess())
    }

    /// Creates a new [`BoardHunter`] targeting [`HuntCriteria::no_guess`] boards for `config`.
    ///
    /// # Panics
    ///
    /// Panics if `config` fails [`Self::try_no_guess`] validation.
    #[inline]
    pub fn no_guess(config: BoardConfig) -> Self {
        Self::try_no_guess(config).unwrap()
    }

    /// Dimensions of candidate boards.
    #[inline]
    pub const fn dimensions(&self) -> Dimensions {
        self.board_config.dimensions
    }

    /// Board configuration (dimensions and mine count) for candidate boards.
    #[inline]
    pub const fn board_config(&self) -> BoardConfig {
        self.board_config
    }

    /// Width of candidate boards in cells.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.board_config.width()
    }

    /// Height of candidate boards in cells.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.board_config.height()
    }

    /// Target mine count for candidate boards.
    #[inline]
    pub const fn mine_count(&self) -> u32 {
        self.board_config.mine_count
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
        MineField::validate_config(self.board_config.dimensions, Some(mine_count))?;
        self.board_config.mine_count = mine_count;
        Ok(())
    }

    /// Updates the qualification criteria checked for future hunts.
    #[inline]
    pub fn set_criteria(&mut self, criteria: HuntCriteria) {
        self.criteria = criteria;
    }

    /// Returns a rough heuristic estimate of how many candidate boards and how much release-mode
    /// time will be required to satisfy this hunter's [`BoardConfig`] and [`HuntCriteria`].
    #[inline]
    pub fn estimate(&self) -> HuntEstimate {
        self.criteria.estimate_for(self.board_config)
    }

    /// Like [`BoardHunter::estimate`], using a caller-supplied `us_per_cell` speed calibration
    /// (e.g., from [`BoardHunter::calibrate`]).
    #[inline]
    pub fn estimate_with_us_per_cell(&self, us_per_cell: f64) -> HuntEstimate {
        self.criteria
            .estimate_for_with_us_per_cell(self.board_config, us_per_cell)
    }

    /// Runs a brief (~15ms) native benchmark on `self.board_config` to measure host `us_per_cell`
    /// speed for [`BoardHunter::estimate_with_us_per_cell`].
    pub fn calibrate(&mut self) -> f64 {
        let area = self.board_config.area() as f64;
        if area == 0.0 {
            return hunt_estimate::DEFAULT_US_PER_CELL;
        }
        let start = Point::new(self.width() / 2, self.height() / 2);
        let mut bench_hunter = Self::new(
            self.board_config,
            HuntCriteria::no_guess().with_start_constraint(StartConstraint::ZeroRegion(start)),
        );
        let t0 = Instant::now();
        let mut total_attempts = 0u64;
        for i in 0..200u64 {
            if t0.elapsed() >= Duration::from_millis(15) {
                break;
            }
            if let Ok(outcome) = bench_hunter.hunt_with_limits(
                SolveLimits::new().with_max_duration(Duration::from_millis(15)),
                0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i + 1),
            ) {
                total_attempts += outcome.attempts();
            }
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        if total_attempts == 0 || elapsed_us <= 0.0 {
            hunt_estimate::DEFAULT_US_PER_CELL
        } else {
            elapsed_us / (total_attempts as f64 * area)
        }
    }

    /// Searches random boards using `entropy` until one qualifies from starting cell `start`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `start` is out of bounds, `mine_count` does not fit outside
    /// `start`'s 3×3 neighborhood, or `criteria` requires more inferences than playable cells
    /// outside that neighborhood.
    pub fn hunt(&mut self, entropy: impl EntropySource) -> Result<HuntedBoard, SolverError> {
        self.hunt_with_limits(SolveLimits::new(), entropy)
            .map(|outcome| {
                outcome
                    .into_board()
                    .expect("unbounded hunt only stops once a board is found")
            })
    }

    /// Searches random boards using `entropy` for up to `max_duration` and returns the
    /// highest-scoring qualifying [`HuntedBoard`] found (ranked by
    /// [`InferenceStats::difficulty_score`], evaluated with [`LevelGranularity::Detailed`]).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the configured [`HuntStart`] or [`HuntCriteria`] is invalid.
    pub fn hunt_hardest(
        &mut self,
        max_duration: std::time::Duration,
        entropy: impl EntropySource,
    ) -> Result<HuntOutcome, SolverError> {
        self.hunt_hardest_with_limits(SolveLimits::new().with_max_duration(max_duration), entropy)
    }

    /// Searches random boards using `entropy` until `limits` (`max_work` / `max_duration`)
    /// expire, returning the highest-scoring qualifying [`HuntedBoard`] found (ranked by
    /// [`InferenceStats::difficulty_score`], evaluated with [`LevelGranularity::Detailed`]).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the configured [`HuntStart`] or [`HuntCriteria`] is invalid.
    pub fn hunt_hardest_with_limits(
        &mut self,
        limits: SolveLimits,
        entropy: impl EntropySource,
    ) -> Result<HuntOutcome, SolverError> {
        self.hunt_hardest_with_progress(limits, entropy, |_| ControlFlow::Continue(()))
    }

    /// Searches random boards using `entropy` until `limits` (`max_work` / `max_duration`)
    /// expire or `on_progress` returns [`ControlFlow::Break`], returning the highest-scoring
    /// qualifying [`HuntedBoard`] found.
    ///
    /// `on_progress` is invoked periodically (roughly every 65,536 work units).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the configured [`HuntStart`] or [`HuntCriteria`] is invalid.
    pub fn hunt_hardest_with_progress(
        &mut self,
        limits: SolveLimits,
        mut entropy: impl EntropySource,
        mut on_progress: impl FnMut(&HuntProgress) -> ControlFlow<()>,
    ) -> Result<HuntOutcome, SolverError> {
        self.validate_hunt_inputs()?;

        let normalized_options = SolveOptions::from(limits).normalize();
        let mut budget = SolveBudget::from_options(normalized_options);
        let playable_cells = self.board_config.area();
        let max_rounds = playable_cells as usize;
        let mut attempts = 0u64;
        let mut next_progress_work = PROGRESS_WORK_INTERVAL;
        let mut best: Option<(f64, HuntedBoard)> = None;
        let mut best_fallback: Option<(FallbackRank, HuntedBoard)> = None;
        let mut has_new_best = false;
        let prefer_higher = self.criteria.prefer_higher_fallback_score(true);

        let criteria_granularity = self.criteria.level_granularity();
        loop {
            if budget.check_exhausted() {
                return Ok(HuntOutcome {
                    board: best.map(|(_, board)| board),
                    best_so_far: best_fallback.map(|(_, board)| board),
                    attempts,
                    interrupted: true,
                    limits: budget.remaining_options_for(normalized_options).limits(),
                });
            }
            let work_used = budget.work_used();
            if work_used >= next_progress_work {
                next_progress_work = work_used.saturating_add(PROGRESS_WORK_INTERVAL);
                let (best_qualifying_score, best_so_far) = match &best {
                    Some((score, board)) => (Some(*score), Some(board)),
                    None => (None, best_fallback.as_ref().map(|(_, board)| board)),
                };
                let progress = HuntProgress::snapshot(
                    attempts,
                    best_qualifying_score,
                    best_so_far,
                    playable_cells,
                    has_new_best,
                    work_used,
                );
                has_new_best = false;
                if on_progress(&progress).is_break() {
                    return Ok(HuntOutcome {
                        board: best.map(|(_, board)| board),
                        best_so_far: best_fallback.map(|(_, board)| board),
                        attempts,
                        interrupted: true,
                        limits: budget.remaining_options_for(normalized_options).limits(),
                    });
                }
            }
            attempts += 1;

            let (start, start_constraint) = Self::next_start(
                self.board_config.dimensions,
                self.criteria.start,
                &mut entropy,
            );
            self.game
                .reset_board_only(self.mine_count(), start_constraint, || entropy.next_u64())?;
            budget.consume_work(CANDIDATE_ATTEMPT_WORK);

            if self.criteria.max_guesses == 0 && self.game.board().has_unavoidable_guess() {
                continue;
            }
            let allow_early_exit = best.is_some()
                || best_fallback.is_some()
                || budget.work_used() < FALLBACK_WARMUP_WORK;
            if allow_early_exit
                && self.criteria.strategy == HuntStrategy::UniformRejection
                && self.criteria.has_bbbv_bounds()
                && !self.criteria.matches_bbbv(self.game.board().bbbv())
            {
                continue;
            }
            self.game.reset_field_to_board()?;

            match eval_candidate(
                &mut self.game,
                start,
                max_rounds,
                self.criteria,
                criteria_granularity,
                allow_early_exit,
                &mut budget,
                &mut entropy,
            ) {
                CandidateEval::Qualified(fast_stats, fast_guesses) => {
                    if self.criteria.strategy == HuntStrategy::GuidedRepair
                        && self.criteria.has_bbbv_bounds()
                        && !self.criteria.matches_bbbv(self.game.board().bbbv())
                    {
                        if best.is_none()
                            && record_near_miss(
                                &mut best_fallback,
                                &mut has_new_best,
                                &mut self.game,
                                start,
                                max_rounds,
                                attempts,
                                self.criteria,
                                criteria_granularity,
                                false,
                                prefer_higher,
                                fast_stats,
                                fast_guesses,
                                playable_cells,
                                &mut budget,
                            )?
                        {
                            return Ok(HuntOutcome {
                                board: None,
                                best_so_far: best_fallback.map(|(_, board)| board),
                                attempts,
                                interrupted: true,
                                limits: budget.remaining_options_for(normalized_options).limits(),
                            });
                        }
                        continue;
                    }
                    let (mut inference_stats, guesses) =
                        if criteria_granularity == LevelGranularity::Detailed {
                            (fast_stats, fast_guesses)
                        } else {
                            self.game.reset_field_to_board()?;
                            match eval_candidate(
                                &mut self.game,
                                start,
                                max_rounds,
                                self.criteria,
                                LevelGranularity::Detailed,
                                true,
                                &mut budget,
                                &mut entropy,
                            ) {
                                CandidateEval::Qualified(detailed_stats, detailed_guesses) => {
                                    (detailed_stats, detailed_guesses)
                                }
                                CandidateEval::NearMiss(detailed_stats, detailed_guesses) => {
                                    if best.is_none()
                                        && record_near_miss(
                                            &mut best_fallback,
                                            &mut has_new_best,
                                            &mut self.game,
                                            start,
                                            max_rounds,
                                            attempts,
                                            self.criteria,
                                            LevelGranularity::Detailed,
                                            false,
                                            prefer_higher,
                                            detailed_stats,
                                            detailed_guesses,
                                            playable_cells,
                                            &mut budget,
                                        )?
                                    {
                                        return Ok(HuntOutcome {
                                            board: None,
                                            best_so_far: best_fallback.map(|(_, board)| board),
                                            attempts,
                                            interrupted: true,
                                            limits: budget
                                                .remaining_options_for(normalized_options)
                                                .limits(),
                                        });
                                    }
                                    continue;
                                }
                                CandidateEval::Rejected => continue,
                                CandidateEval::Interrupted => {
                                    return Ok(HuntOutcome {
                                        board: best.map(|(_, board)| board),
                                        best_so_far: best_fallback.map(|(_, board)| board),
                                        attempts,
                                        interrupted: true,
                                        limits: budget
                                            .remaining_options_for(normalized_options)
                                            .limits(),
                                    });
                                }
                            }
                        };
                    if self.criteria.requires_human_playthrough() {
                        match verify_human_playthrough(
                            &mut self.game,
                            start,
                            max_rounds,
                            self.criteria,
                            playable_cells,
                            &mut budget,
                        )? {
                            HumanVerify::Qualified(human_stats) => {
                                inference_stats = human_stats;
                            }
                            HumanVerify::Interrupted => {
                                return Ok(HuntOutcome {
                                    board: best.map(|(_, board)| board),
                                    best_so_far: best_fallback.map(|(_, board)| board),
                                    attempts,
                                    interrupted: true,
                                    limits: budget
                                        .remaining_options_for(normalized_options)
                                        .limits(),
                                });
                            }
                            HumanVerify::Rejected(human_stats) => {
                                if best.is_none()
                                    && record_near_miss(
                                        &mut best_fallback,
                                        &mut has_new_best,
                                        &mut self.game,
                                        start,
                                        max_rounds,
                                        attempts,
                                        self.criteria,
                                        LevelGranularity::Detailed,
                                        true,
                                        prefer_higher,
                                        human_stats,
                                        guesses,
                                        playable_cells,
                                        &mut budget,
                                    )?
                                {
                                    return Ok(HuntOutcome {
                                        board: None,
                                        best_so_far: best_fallback.map(|(_, board)| board),
                                        attempts,
                                        interrupted: true,
                                        limits: budget
                                            .remaining_options_for(normalized_options)
                                            .limits(),
                                    });
                                }
                                continue;
                            }
                        }
                    }
                    let score = inference_stats.difficulty_score(playable_cells);
                    if best
                        .as_ref()
                        .is_none_or(|(best_score, _)| score > *best_score)
                    {
                        best_fallback = None;
                        best = Some((
                            score,
                            HuntedBoard {
                                board: self.game.board().clone(),
                                start,
                                attempts,
                                guesses,
                                inference_stats,
                                criteria_distance: 0.0,
                            },
                        ));
                        has_new_best = true;
                    }
                }
                CandidateEval::NearMiss(fast_stats, fast_guesses) => {
                    if best.is_none()
                        && record_near_miss(
                            &mut best_fallback,
                            &mut has_new_best,
                            &mut self.game,
                            start,
                            max_rounds,
                            attempts,
                            self.criteria,
                            criteria_granularity,
                            false,
                            prefer_higher,
                            fast_stats,
                            fast_guesses,
                            playable_cells,
                            &mut budget,
                        )?
                    {
                        return Ok(HuntOutcome {
                            board: None,
                            best_so_far: best_fallback.map(|(_, board)| board),
                            attempts,
                            interrupted: true,
                            limits: budget.remaining_options_for(normalized_options).limits(),
                        });
                    }
                }
                CandidateEval::Rejected => {}
                CandidateEval::Interrupted => {
                    return Ok(HuntOutcome {
                        board: best.map(|(_, board)| board),
                        best_so_far: best_fallback.map(|(_, board)| board),
                        attempts,
                        interrupted: true,
                        limits: budget.remaining_options_for(normalized_options).limits(),
                    });
                }
            }
        }
    }

    fn next_start(
        dimensions: Dimensions,
        start_mode: HuntStart,
        entropy: &mut impl EntropySource,
    ) -> (Option<Point>, StartConstraint) {
        match start_mode {
            HuntStart::RandomZeroRegion => {
                let pt = Point::new(
                    (entropy.next_u64() % dimensions.width as u64) as u32,
                    (entropy.next_u64() % dimensions.height as u64) as u32,
                );
                (Some(pt), StartConstraint::ZeroRegion(pt))
            }
            HuntStart::RandomSafeCell => {
                let pt = Point::new(
                    (entropy.next_u64() % dimensions.width as u64) as u32,
                    (entropy.next_u64() % dimensions.height as u64) as u32,
                );
                (Some(pt), StartConstraint::SafeCell(pt))
            }
            HuntStart::Fixed(constraint) => match constraint {
                StartConstraint::ZeroRegion(pt) | StartConstraint::SafeCell(pt) => {
                    (Some(pt), constraint)
                }
                StartConstraint::Unconstrained => (None, constraint),
            },
        }
    }

    fn validate_hunt_inputs(&self) -> Result<(), SolverError> {
        let dims = self.board_config.dimensions;
        let mines = self.board_config.mine_count;
        let reserved_len = match self.criteria.start {
            HuntStart::RandomZeroRegion => {
                let (_, len) = Board::validate_zero_region(dims, mines, Point::new(0, 0))?;
                len
            }
            HuntStart::RandomSafeCell => {
                MineField::validate_config(dims, Some(mines))?;
                Board::validate_reserved_count(dims, mines, 1)?;
                1
            }
            HuntStart::Fixed(StartConstraint::ZeroRegion(pt)) => {
                let (_, len) = Board::validate_zero_region(dims, mines, pt)?;
                len
            }
            HuntStart::Fixed(StartConstraint::SafeCell(pt)) => {
                Board::validate_point_config(dims, mines, pt)?;
                Board::validate_reserved_count(dims, mines, 1)?;
                1
            }
            HuntStart::Fixed(StartConstraint::Unconstrained) => {
                MineField::validate_config(dims, Some(mines))?;
                0
            }
        };
        let required_inferences = self.criteria.total_min_inferences();
        let inferable_cells = if self.mine_count() == 0 {
            0
        } else {
            (self.width() * self.height()).saturating_sub(reserved_len as u32)
        };
        if required_inferences > inferable_cells {
            return Err(SolverError::TooManyInferencesForReservedRegion {
                required: required_inferences,
                available: inferable_cells,
                dimensions: self.board_config.dimensions,
            });
        }
        if self.criteria.min_guesses > self.criteria.max_guesses {
            return Err(SolverError::InvalidSpec {
                message: format!(
                    "Minimum guesses ({}) exceeds maximum guesses ({})",
                    self.criteria.min_guesses, self.criteria.max_guesses
                ),
            });
        }
        for level in DifficultyLevel::ALL {
            let min = self.criteria.min_inferences(level);
            let max = self.criteria.max_inferences(level);
            if min > max {
                return Err(SolverError::InvalidSpec {
                    message: format!(
                        "Minimum inferences ({min}) exceeds maximum inferences ({max}) for {level:?}"
                    ),
                });
            }
            let min_w = self.criteria.min_waves(level);
            let max_w = self.criteria.max_waves(level);
            if min_w > max_w {
                return Err(SolverError::InvalidSpec {
                    message: format!(
                        "Minimum waves ({min_w}) exceeds maximum waves ({max_w}) for {level:?}"
                    ),
                });
            }
        }
        if self.criteria.min_bbbv > self.criteria.max_bbbv {
            return Err(SolverError::InvalidSpec {
                message: format!(
                    "Minimum 3BV ({}) exceeds maximum 3BV ({})",
                    self.criteria.min_bbbv, self.criteria.max_bbbv
                ),
            });
        }
        if let Some(min_score) = self.criteria.min_difficulty_score
            && min_score.is_nan()
        {
            return Err(SolverError::InvalidSpec {
                message: "Minimum difficulty score cannot be NaN".to_string(),
            });
        }
        if let Some(max_score) = self.criteria.max_difficulty_score
            && max_score.is_nan()
        {
            return Err(SolverError::InvalidSpec {
                message: "Maximum difficulty score cannot be NaN".to_string(),
            });
        }
        if let (Some(min_score), Some(max_score)) = (
            self.criteria.min_difficulty_score,
            self.criteria.max_difficulty_score,
        ) && min_score > max_score
        {
            return Err(SolverError::InvalidSpec {
                message: format!(
                    "Minimum difficulty score ({min_score}) exceeds maximum difficulty score ({max_score})"
                ),
            });
        }
        Ok(())
    }

    /// Searches random boards using `entropy` until one qualifies from `start` or `limits`
    /// (`max_work` / `max_duration`) expire, returning a [`HuntOutcome`].
    ///
    /// Both candidate generation/expansion and solver checks deduct from the shared `max_work` and
    /// `max_duration` budgets, which can be inspected or carried forward via
    /// [`HuntOutcome::remaining_limits`].
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if `start` is out of bounds, `mine_count` does not fit outside
    /// `start`'s 3×3 neighborhood, or `criteria` requires more inferences than playable cells
    /// outside that neighborhood.
    pub fn hunt_with_limits(
        &mut self,
        limits: SolveLimits,
        entropy: impl EntropySource,
    ) -> Result<HuntOutcome, SolverError> {
        self.hunt_with_progress(limits, entropy, |_| ControlFlow::Continue(()))
    }

    /// Searches random boards using `entropy` until a qualifying board is found, `limits`
    /// (`max_work` / `max_duration`) expire, or `on_progress` returns [`ControlFlow::Break`].
    ///
    /// `on_progress` is invoked periodically (roughly every 65,536 work units).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the configured [`HuntStart`] or [`HuntCriteria`] is invalid.
    pub fn hunt_with_progress(
        &mut self,
        limits: SolveLimits,
        mut entropy: impl EntropySource,
        mut on_progress: impl FnMut(&HuntProgress) -> ControlFlow<()>,
    ) -> Result<HuntOutcome, SolverError> {
        self.validate_hunt_inputs()?;

        let normalized_options = SolveOptions::from(limits).normalize();
        let mut budget = SolveBudget::from_options(normalized_options);
        let playable_cells = self.board_config.area();
        let max_rounds = playable_cells as usize;
        let mut attempts = 0u64;
        let mut next_progress_work = PROGRESS_WORK_INTERVAL;
        let criteria_granularity = self.criteria.level_granularity();
        let prefer_higher = self.criteria.prefer_higher_fallback_score(false);
        let mut best_fallback: Option<(FallbackRank, HuntedBoard)> = None;
        let mut has_new_best = false;

        loop {
            if budget.check_exhausted() {
                return Ok(HuntOutcome {
                    board: None,
                    best_so_far: best_fallback.map(|(_, board)| board),
                    attempts,
                    interrupted: true,
                    limits: budget.remaining_options_for(normalized_options).limits(),
                });
            }
            let work_used = budget.work_used();
            if work_used >= next_progress_work {
                next_progress_work = work_used.saturating_add(PROGRESS_WORK_INTERVAL);
                let progress = HuntProgress::snapshot(
                    attempts,
                    None,
                    best_fallback.as_ref().map(|(_, board)| board),
                    playable_cells,
                    has_new_best,
                    work_used,
                );
                has_new_best = false;
                if on_progress(&progress).is_break() {
                    return Ok(HuntOutcome {
                        board: None,
                        best_so_far: best_fallback.map(|(_, board)| board),
                        attempts,
                        interrupted: true,
                        limits: budget.remaining_options_for(normalized_options).limits(),
                    });
                }
            }
            attempts += 1;

            let (start, start_constraint) = Self::next_start(
                self.board_config.dimensions,
                self.criteria.start,
                &mut entropy,
            );
            self.game
                .reset_board_only(self.mine_count(), start_constraint, || entropy.next_u64())?;
            // Charge one DFS-step equivalent per candidate attempt for board reset + initial open.
            budget.consume_work(CANDIDATE_ATTEMPT_WORK);

            if self.criteria.max_guesses == 0 && self.game.board().has_unavoidable_guess() {
                continue;
            }
            let allow_early_exit =
                best_fallback.is_some() || budget.work_used() < FALLBACK_WARMUP_WORK;
            if allow_early_exit
                && self.criteria.strategy == HuntStrategy::UniformRejection
                && self.criteria.has_bbbv_bounds()
                && !self.criteria.matches_bbbv(self.game.board().bbbv())
            {
                continue;
            }
            self.game.reset_field_to_board()?;

            match eval_candidate(
                &mut self.game,
                start,
                max_rounds,
                self.criteria,
                criteria_granularity,
                allow_early_exit,
                &mut budget,
                &mut entropy,
            ) {
                CandidateEval::Qualified(mut inference_stats, guesses) => {
                    if self.criteria.strategy == HuntStrategy::GuidedRepair
                        && self.criteria.has_bbbv_bounds()
                        && !self.criteria.matches_bbbv(self.game.board().bbbv())
                    {
                        if record_near_miss(
                            &mut best_fallback,
                            &mut has_new_best,
                            &mut self.game,
                            start,
                            max_rounds,
                            attempts,
                            self.criteria,
                            criteria_granularity,
                            false,
                            prefer_higher,
                            inference_stats,
                            guesses,
                            playable_cells,
                            &mut budget,
                        )? {
                            return Ok(HuntOutcome {
                                board: None,
                                best_so_far: best_fallback.map(|(_, board)| board),
                                attempts,
                                interrupted: true,
                                limits: budget.remaining_options_for(normalized_options).limits(),
                            });
                        }
                        continue;
                    }
                    if self.criteria.requires_human_playthrough() {
                        match verify_human_playthrough(
                            &mut self.game,
                            start,
                            max_rounds,
                            self.criteria,
                            playable_cells,
                            &mut budget,
                        )? {
                            HumanVerify::Qualified(human_stats) => {
                                inference_stats = human_stats;
                            }
                            HumanVerify::Interrupted => {
                                return Ok(HuntOutcome {
                                    board: None,
                                    best_so_far: best_fallback.map(|(_, board)| board),
                                    attempts,
                                    interrupted: true,
                                    limits: budget
                                        .remaining_options_for(normalized_options)
                                        .limits(),
                                });
                            }
                            HumanVerify::Rejected(human_stats) => {
                                if record_near_miss(
                                    &mut best_fallback,
                                    &mut has_new_best,
                                    &mut self.game,
                                    start,
                                    max_rounds,
                                    attempts,
                                    self.criteria,
                                    LevelGranularity::Detailed,
                                    true,
                                    prefer_higher,
                                    human_stats,
                                    guesses,
                                    playable_cells,
                                    &mut budget,
                                )? {
                                    return Ok(HuntOutcome {
                                        board: None,
                                        best_so_far: best_fallback.map(|(_, board)| board),
                                        attempts,
                                        interrupted: true,
                                        limits: budget
                                            .remaining_options_for(normalized_options)
                                            .limits(),
                                    });
                                }
                                continue;
                            }
                        }
                    }
                    let board = HuntedBoard {
                        board: self.game.board().clone(),
                        start,
                        attempts,
                        guesses,
                        inference_stats,
                        criteria_distance: 0.0,
                    };
                    return Ok(HuntOutcome {
                        board: Some(board),
                        best_so_far: None,
                        attempts,
                        interrupted: false,
                        limits: budget.remaining_options_for(normalized_options).limits(),
                    });
                }
                CandidateEval::NearMiss(stats, guesses) => {
                    if record_near_miss(
                        &mut best_fallback,
                        &mut has_new_best,
                        &mut self.game,
                        start,
                        max_rounds,
                        attempts,
                        self.criteria,
                        criteria_granularity,
                        false,
                        prefer_higher,
                        stats,
                        guesses,
                        playable_cells,
                        &mut budget,
                    )? {
                        return Ok(HuntOutcome {
                            board: None,
                            best_so_far: best_fallback.map(|(_, board)| board),
                            attempts,
                            interrupted: true,
                            limits: budget.remaining_options_for(normalized_options).limits(),
                        });
                    }
                }
                CandidateEval::Rejected => {}
                CandidateEval::Interrupted => {
                    return Ok(HuntOutcome {
                        board: None,
                        best_so_far: best_fallback.map(|(_, board)| board),
                        attempts,
                        interrupted: true,
                        limits: budget.remaining_options_for(normalized_options).limits(),
                    });
                }
            }
        }
    }
}

enum CandidateEval {
    Qualified(InferenceStats, u32),
    NearMiss(InferenceStats, u32),
    Rejected,
    Interrupted,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct FallbackRank {
    total_penalty: f64,
    tie_score: f64,
}

impl FallbackRank {
    fn compute(
        criteria: HuntCriteria,
        board: &Board,
        stats: &InferenceStats,
        playable_cells: u32,
        prefer_higher: bool,
    ) -> Self {
        // Scale 3BV misses into difficulty-score units (~10:1 on Expert 480 cells, so a miss of
        // 20 on 3BV matches a miss of 2.0 on difficulty_score) while scaling naturally on
        // smaller or larger boards.
        let bbbv_penalty = if criteria.has_bbbv_bounds() {
            let bbbv = board.bbbv();
            let bbbv_dist = if bbbv < criteria.min_bbbv {
                (criteria.min_bbbv - bbbv) as f64
            } else if bbbv > criteria.max_bbbv {
                (bbbv - criteria.max_bbbv) as f64
            } else {
                0.0
            };
            let bbbv_scale = (playable_cells as f64 / 48.0).max(3.0);
            bbbv_dist / bbbv_scale
        } else {
            0.0
        };

        let mut level_penalty = 0.0f64;
        for level in DifficultyLevel::ALL {
            let wave_unit = effort::base_wave_effort(level).max(effort::PAIR_BASE / 2);
            let waves = stats.wave_count(level);
            let min_w = criteria.min_waves(level);
            let max_w = criteria.max_waves(level);
            let wave_miss = if waves < min_w {
                min_w - waves
            } else {
                waves.saturating_sub(max_w)
            };
            let wave_pen = if wave_miss > 0 {
                effort::difficulty_score(u64::from(wave_miss) * wave_unit, playable_cells)
            } else {
                0.0
            };

            let inf = stats.count(level);
            let min_i = criteria.min_inferences(level);
            let max_i = criteria.max_inferences(level);
            let inf_miss = if inf < min_i {
                min_i - inf
            } else {
                inf.saturating_sub(max_i)
            };
            let inf_pen = if inf_miss > 0 {
                effort::difficulty_score(u64::from(inf_miss) * (wave_unit / 2), playable_cells)
            } else {
                0.0
            };

            level_penalty += wave_pen.max(inf_pen);
        }

        let score = stats.difficulty_score(playable_cells);
        let score_penalty = if let Some(min_s) = criteria.min_difficulty_score
            && score < min_s
        {
            min_s - score
        } else if let Some(max_s) = criteria.max_difficulty_score
            && score > max_s
        {
            score - max_s
        } else {
            0.0
        };

        let total_penalty = bbbv_penalty + level_penalty + score_penalty;
        let tie_score = if prefer_higher { -score } else { score };
        Self {
            total_penalty,
            tie_score,
        }
    }

    fn is_better_than(&self, other: &Self) -> bool {
        self.total_penalty
            .total_cmp(&other.total_penalty)
            .then_with(|| self.tie_score.total_cmp(&other.tie_score))
            == Ordering::Less
    }
}

impl HuntCriteria {
    fn prefer_higher_fallback_score(self, is_hardest: bool) -> bool {
        if is_hardest || self.min_difficulty_score.is_some() {
            return true;
        }
        if self.max_difficulty_score.is_some() {
            return false;
        }
        for level in DifficultyLevel::ALL {
            if level >= DifficultyLevel::TripleLinear
                && (self.min_waves(level) > 0 || self.min_inferences(level) > 0)
            {
                return true;
            }
        }
        for level in DifficultyLevel::ALL {
            if level >= DifficultyLevel::Pair
                && (self.max_waves(level) < u32::MAX || self.max_inferences(level) < u32::MAX)
            {
                return false;
            }
        }
        true
    }
}

enum HumanVerify {
    Qualified(InferenceStats),
    Rejected(InferenceStats),
    Interrupted,
}

fn human_play_matches_criteria(
    criteria: HuntCriteria,
    stats: &InferenceStats,
    guesses: u32,
    playable_cells: u32,
) -> bool {
    guesses >= criteria.min_guesses
        && guesses <= criteria.max_guesses
        && criteria.matches(stats, playable_cells)
}

/// Verifies that `game`'s current board still satisfies `criteria`'s difficulty bottlenecks when
/// played in single-cell `easiest_hint` human order (draining confluent `Basic` steps cleanly and
/// revealing one `easiest_hint` cell per higher-tier step), returning the `easiest_hint`-derived
/// [`InferenceStats`].
fn verify_human_playthrough(
    game: &mut Game,
    start: Option<Point>,
    max_rounds: usize,
    criteria: HuntCriteria,
    playable_cells: u32,
    budget: &mut SolveBudget,
) -> Result<HumanVerify, SolverError> {
    game.reset_field_to_board()?;
    if let Some(start) = start {
        game.expand_points([start]);
    }

    let mut single_cell_stats = InferenceStats::default();
    let mut human_guesses = 0u32;
    let mut scratch = MineField::with_mine_count(BoardConfig::from_dimensions(
        game.board().dimensions(),
        game.board().mine_count(),
    ));

    for _ in 0..max_rounds {
        if game.mine_field().is_won() {
            let basic_stats = *game.mine_field().inference_stats();
            let basic_idx = DifficultyLevel::Basic.index();
            single_cell_stats.safe_by_level[basic_idx] = basic_stats.safe_by_level[basic_idx];
            single_cell_stats.mine_by_level[basic_idx] = basic_stats.mine_by_level[basic_idx];
            single_cell_stats.waves_by_level[basic_idx] = basic_stats.waves_by_level[basic_idx];
            single_cell_stats.effort_hundredths += basic_stats.effort_hundredths;

            return Ok(
                if human_play_matches_criteria(
                    criteria,
                    &single_cell_stats,
                    human_guesses,
                    playable_cells,
                ) {
                    HumanVerify::Qualified(single_cell_stats)
                } else {
                    HumanVerify::Rejected(single_cell_stats)
                },
            );
        }
        if budget.check_exhausted() {
            return Ok(HumanVerify::Interrupted);
        }

        if game.mine_field().has_inferred_safe_cells() {
            if !game.expand_inferred_safe() {
                return Ok(HumanVerify::Rejected(single_cell_stats));
            }
            continue;
        }

        let (found_basic, interrupted) = game.mine_field_mut().solve_basic_with_budget(budget);
        if interrupted {
            return Ok(HumanVerify::Interrupted);
        }
        if found_basic {
            if !game.expand_inferred_safe() {
                return Ok(HumanVerify::Rejected(single_cell_stats));
            }
            continue;
        }

        let (Some(hint), step_effort) = game
            .mine_field()
            .easiest_hint_with_scratch_effort_and_budget(&mut scratch, budget, |_| true)
        else {
            return Ok(if budget.check_exhausted() {
                HumanVerify::Interrupted
            } else {
                HumanVerify::Rejected(single_cell_stats)
            });
        };

        match hint.kind {
            HintKind::Logical(level) => {
                single_cell_stats.record_safe(level);
                single_cell_stats.record_wave_effort(level, step_effort);
                game.expand_points([hint.point]);
            }
            HintKind::Probabilistic(_) => {
                human_guesses += 1;
                if human_guesses > criteria.max_guesses || game.board().is_mine(hint.point) {
                    return Ok(HumanVerify::Rejected(single_cell_stats));
                }
                game.expand_points([hint.point]);
            }
        }
    }

    Ok(HumanVerify::Rejected(single_cell_stats))
}

#[allow(clippy::too_many_arguments)]
fn record_near_miss(
    best_fallback: &mut Option<(FallbackRank, HuntedBoard)>,
    has_new_best: &mut bool,
    game: &mut Game,
    start: Option<Point>,
    max_rounds: usize,
    attempts: u64,
    criteria: HuntCriteria,
    granularity: LevelGranularity,
    stats_are_human: bool,
    prefer_higher: bool,
    stats: InferenceStats,
    guesses: u32,
    playable_cells: u32,
    budget: &mut SolveBudget,
) -> Result<bool, SolverError> {
    let pre_rank = FallbackRank::compute(
        criteria,
        game.board(),
        &stats,
        playable_cells,
        prefer_higher,
    );
    if !best_fallback
        .as_ref()
        .is_none_or(|(best_rank, _)| pre_rank.is_better_than(best_rank))
    {
        return Ok(false);
    }

    let final_stats = if !stats_are_human
        && criteria.requires_human_playthrough()
        && !budget.check_exhausted()
    {
        match verify_human_playthrough(game, start, max_rounds, criteria, playable_cells, budget)? {
            HumanVerify::Qualified(s) | HumanVerify::Rejected(s) => s,
            HumanVerify::Interrupted => return Ok(true),
        }
    } else if granularity == LevelGranularity::Fast && !budget.check_exhausted() {
        game.reset_field_to_board()?;
        match eval_candidate_no_repair(
            game,
            start,
            max_rounds,
            criteria,
            LevelGranularity::Detailed,
            false,
            budget,
        ) {
            CandidateEval::Qualified(s, _) | CandidateEval::NearMiss(s, _) => s,
            CandidateEval::Interrupted => return Ok(true),
            CandidateEval::Rejected => stats,
        }
    } else {
        stats
    };

    let final_rank = FallbackRank::compute(
        criteria,
        game.board(),
        &final_stats,
        playable_cells,
        prefer_higher,
    );
    if !best_fallback
        .as_ref()
        .is_none_or(|(best_rank, _)| final_rank.is_better_than(best_rank))
    {
        return Ok(false);
    }

    *best_fallback = Some((
        final_rank,
        HuntedBoard {
            board: game.board().clone(),
            start,
            attempts,
            guesses,
            inference_stats: final_stats,
            criteria_distance: final_rank.total_penalty,
        },
    ));
    *has_new_best = true;
    Ok(false)
}

#[inline]
const fn playable_mul(area: u32, num: u32, den: u32) -> u32 {
    (area * num).div_ceil(den)
}

/// Attempts an in-place incremental repair on a stalled [`Game`] by swapping a mine bordering
/// the stuck frontier with an unrevealed exterior safe cell (outside `start`'s 3×3 neighborhood)
/// and updating only the affected `Opened` neighbors on the [`MineField`].
///
/// Returns `true` if the repair succeeded and solving can resume in place, or `false` if fewer
/// than `min_opened` cells are opened or no valid frontier-mine / exterior-safe pair exists.
fn try_incremental_repair(
    game: &mut Game,
    start: Option<Point>,
    min_opened: u32,
    entropy: &mut impl EntropySource,
) -> bool {
    let Some(start) = start else {
        return false;
    };
    let opened = game.mine_field().opened_count();
    if opened < min_opened {
        return false;
    }

    let mut frontier_mine_count = 0usize;
    let mut mine_pt = None;
    let frontier_pick = entropy.next_u64();
    for fc in game.mine_field().frontier_cells() {
        if game.board().is_mine(fc.point) {
            frontier_mine_count += 1;
            if frontier_mine_count == 1
                || (frontier_pick as usize).is_multiple_of(frontier_mine_count)
            {
                mine_pt = Some(fc.point);
            }
        }
    }
    let Some(mine_pt) = mine_pt else {
        return false;
    };

    // Pick an exterior safe cell (no adjacent Opened cells) so flipping it to a mine changes
    // zero existing clues on the visible MineField.
    let mut exterior_safe_count = 0usize;
    let mut safe_pt = None;
    let pick_seed = entropy.next_u64();
    for pt in game.mine_field().exterior_cells() {
        if pt.x.abs_diff(start.x) <= 1 && pt.y.abs_diff(start.y) <= 1 {
            continue;
        }
        if !game.board().is_mine(pt) {
            exterior_safe_count += 1;
            if exterior_safe_count == 1 || (pick_seed as usize).is_multiple_of(exterior_safe_count)
            {
                safe_pt = Some(pt);
            }
        }
    }
    let Some(safe_pt) = safe_pt else {
        return false;
    };

    game.board_mut().swap_mine(mine_pt, safe_pt);

    let dims = game.board().dimensions();
    let mut updates = [crate::Cell {
        point: start,
        value: CellValue::Unknown,
    }; 8];
    let mut update_len = 0usize;
    for dir in DirectionSet::all_neighbors(mine_pt, dims) {
        let n_pt = mine_pt.neighbor(dir);
        if matches!(game.mine_field().cell(n_pt).value, CellValue::Opened(_)) {
            updates[update_len] = crate::Cell {
                point: n_pt,
                value: game.board().cell_value(n_pt),
            };
            update_len += 1;
        }
    }
    game.mine_field_mut()
        .set_cells(updates[..update_len].iter().copied())
        .is_ok()
}

enum GuessStep {
    Advanced,
    BudgetExceeded,
    Rejected,
    Interrupted,
}

/// Attempts to advance a stalled [`Game`] by computing marginal probabilities and opening the
/// safest non-mine cell via [`Game::hint`], incrementing `guesses` if a guess is made.
///
/// Returns `GuessStep::BudgetExceeded` immediately without calculating probabilities if
/// `*guesses >= criteria.max_guesses`.
fn try_apply_guess(
    game: &mut Game,
    criteria: HuntCriteria,
    granularity: LevelGranularity,
    budget: &mut SolveBudget,
    guesses: &mut u32,
) -> GuessStep {
    if *guesses >= criteria.max_guesses {
        return GuessStep::BudgetExceeded;
    }
    let (found_safe, interrupted) = game
        .mine_field_mut()
        .calculate_probabilities_with_budget(granularity, budget);
    if interrupted {
        return GuessStep::Interrupted;
    }
    if found_safe {
        return if game.expand_inferred_safe() {
            GuessStep::Advanced
        } else {
            GuessStep::Rejected
        };
    }
    let Some(guess_pt) = game.hint() else {
        return GuessStep::Rejected;
    };
    *guesses += 1;
    game.expand_points([guess_pt]);
    GuessStep::Advanced
}

/// Evaluates whether `game` is solvable from `start` within `max_rounds` flood-fill rounds while
/// satisfying `criteria` (including guess bounds) and deducting work and deadline checks from
/// `budget`.
///
/// When `criteria.strategy == HuntStrategy::GuidedRepair`, stalls that would exceed
/// `criteria.max_guesses` after solving at least 70% of the board trigger up to
/// `MAX_GUIDED_REPAIRS` in-place repairs via [`try_incremental_repair`], followed by a clean
/// [`eval_candidate_no_repair`] pass if a repaired board wins.
///
/// # Entry Preconditions
/// - `game` holds a freshly reset [`Board`] with an unrevealed [`MineField`] (`opened_count == 0`).
/// - `start` has a mine-free 3×3 neighborhood (`Opened(0)`).
///
/// # Exit Postconditions
/// - Returns `Qualified(inference_stats, guesses)` if `game` reaches `is_won()` and meets all
///   [`HuntCriteria`] thresholds.
/// - Returns `Rejected` if the candidate stalls beyond `criteria.max_guesses` (and cannot be
///   repaired) or can no longer satisfy `criteria` before `budget` expires.
/// - Returns `Interrupted` if `budget` expires during evaluation (so the caller should stop hunting
///   immediately rather than testing more candidates).
#[allow(clippy::too_many_arguments)]
fn eval_candidate(
    game: &mut Game,
    start: Option<Point>,
    max_rounds: usize,
    criteria: HuntCriteria,
    granularity: LevelGranularity,
    allow_early_exit: bool,
    budget: &mut SolveBudget,
    entropy: &mut impl EntropySource,
) -> CandidateEval {
    let has_min_inferences = criteria.min_inferences.iter().any(|&c| c > 0);
    let has_min_bounds =
        has_min_inferences || criteria.has_min_waves() || criteria.min_difficulty_score.is_some();
    let has_max_bounds = criteria.has_max_bounds();
    let mut repairs = 0usize;
    let mut guesses = 0u32;
    let min_inferences_gate = !criteria.requires_human_playthrough() && has_min_inferences;
    let min_repair_opened = if has_min_bounds {
        playable_mul(game.board().dimensions().area(), 5, 10)
    } else {
        playable_mul(game.board().dimensions().area(), 7, 10)
    };
    if let Some(start) = start {
        game.expand_points([start]);
    }
    for _ in 0..max_rounds {
        let field = game.mine_field_mut();
        if field.is_won() {
            let stats = *field.inference_stats();
            let stats_match = (!has_min_bounds && !has_max_bounds)
                || criteria.matches_wave_prefilter(&stats, max_rounds as u32);
            if repairs > 0 {
                if !stats_match && allow_early_exit {
                    return CandidateEval::Rejected;
                }
                if criteria.requires_human_playthrough() && stats_match {
                    return CandidateEval::Qualified(stats, guesses);
                }
                // Re-verify cleanly from `start` once for accurate `InferenceStats`, `guesses`, and
                // guaranteed end-to-end replay soundness.
                if game.reset_field_to_board().is_err() {
                    return CandidateEval::Rejected;
                }
                return eval_candidate_no_repair(
                    game,
                    start,
                    max_rounds,
                    criteria,
                    granularity,
                    allow_early_exit,
                    budget,
                );
            }
            if guesses < criteria.min_guesses || guesses > criteria.max_guesses {
                return CandidateEval::Rejected;
            }
            return if stats_match {
                CandidateEval::Qualified(stats, guesses)
            } else {
                CandidateEval::NearMiss(stats, guesses)
            };
        }
        if allow_early_exit
            && repairs == 0
            && ((min_inferences_gate
                && criteria.remaining_deficit(field.inference_stats())
                    > field.remaining_inferable_count())
                || (has_max_bounds
                    && criteria.exceeds_wave_prefilter(field.inference_stats(), max_rounds as u32)))
        {
            return CandidateEval::Rejected;
        }

        if !field.has_inferred_safe_cells() {
            let (found_safe, interrupted) = field.solve_until_safe_with_budget(granularity, budget);
            if interrupted {
                return CandidateEval::Interrupted;
            }
            if !found_safe {
                match try_apply_guess(game, criteria, granularity, budget, &mut guesses) {
                    GuessStep::Advanced => continue,
                    GuessStep::Interrupted => return CandidateEval::Interrupted,
                    GuessStep::Rejected => return CandidateEval::Rejected,
                    GuessStep::BudgetExceeded => {
                        if criteria.strategy == HuntStrategy::GuidedRepair
                            && repairs < MAX_GUIDED_REPAIRS
                            && !budget.check_exhausted()
                            && try_incremental_repair(game, start, min_repair_opened, entropy)
                        {
                            repairs += 1;
                            budget.consume_work(CANDIDATE_ATTEMPT_WORK);
                            continue;
                        }
                        return CandidateEval::Rejected;
                    }
                }
            }
        }

        if !game.expand_inferred_safe() {
            return CandidateEval::Rejected;
        }
    }
    CandidateEval::Rejected
}

/// Cleanly evaluates `game` from `start` without performing any guided repairs (used both
/// directly in unit tests and to cleanly re-verify repaired winners for exact [`InferenceStats`]).
fn eval_candidate_no_repair(
    game: &mut Game,
    start: Option<Point>,
    max_rounds: usize,
    criteria: HuntCriteria,
    granularity: LevelGranularity,
    allow_early_exit: bool,
    budget: &mut SolveBudget,
) -> CandidateEval {
    let has_min_inferences = criteria.min_inferences.iter().any(|&c| c > 0);
    let has_min_bounds =
        has_min_inferences || criteria.has_min_waves() || criteria.min_difficulty_score.is_some();
    let has_max_bounds = criteria.has_max_bounds();
    let min_inferences_gate = !criteria.requires_human_playthrough() && has_min_inferences;
    let mut guesses = 0u32;
    if let Some(start) = start {
        game.expand_points([start]);
    }
    for _ in 0..max_rounds {
        let field = game.mine_field_mut();
        if field.is_won() {
            if guesses < criteria.min_guesses || guesses > criteria.max_guesses {
                return CandidateEval::Rejected;
            }
            let stats = *field.inference_stats();
            return if (!has_min_bounds && !has_max_bounds)
                || criteria.matches_wave_prefilter(&stats, max_rounds as u32)
            {
                CandidateEval::Qualified(stats, guesses)
            } else {
                CandidateEval::NearMiss(stats, guesses)
            };
        }
        if allow_early_exit
            && ((min_inferences_gate
                && criteria.remaining_deficit(field.inference_stats())
                    > field.remaining_inferable_count())
                || (has_max_bounds
                    && criteria.exceeds_wave_prefilter(field.inference_stats(), max_rounds as u32)))
        {
            return CandidateEval::Rejected;
        }

        if !field.has_inferred_safe_cells() {
            let (found_safe, interrupted) = field.solve_until_safe_with_budget(granularity, budget);
            if interrupted {
                return CandidateEval::Interrupted;
            }
            if !found_safe {
                match try_apply_guess(game, criteria, granularity, budget, &mut guesses) {
                    GuessStep::Advanced => continue,
                    GuessStep::Interrupted => return CandidateEval::Interrupted,
                    GuessStep::Rejected | GuessStep::BudgetExceeded => {
                        return CandidateEval::Rejected;
                    }
                }
            }
        }

        if !game.expand_inferred_safe() {
            return CandidateEval::Rejected;
        }
    }
    CandidateEval::Rejected
}

#[cfg(test)]
mod tests {
    use crate::{Dimensions, StartConstraint, metrics, utils::splitmix64};

    use super::*;

    fn verify_no_guess_playable_with_granularity(
        board: &HuntedBoard,
        granularity: LevelGranularity,
    ) {
        if let Some(start) = board.start() {
            assert_eq!(board.cell_value(start), CellValue::Opened(0));
        }
        assert_eq!(board.mines().count(), board.mine_count() as usize);

        let mut game = board.to_game();
        if let Some(start) = board.start() {
            game.expand_points([start]);
        }
        loop {
            if game.mine_field().is_won() {
                break;
            }
            let mut safe: Vec<Point> = game.mine_field().inferred_safe_cells().collect();
            if safe.is_empty() {
                assert!(
                    game.mine_field_mut()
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

    fn verify_no_guess_playable_human(board: &HuntedBoard) {
        if let Some(start) = board.start() {
            assert_eq!(board.cell_value(start), CellValue::Opened(0));
        }
        assert_eq!(board.mines().count(), board.mine_count() as usize);
        let mut game = board.to_game();
        let max_rounds = board.dimensions().area() as usize;
        let mut budget = SolveBudget::from_options(SolveOptions::new());
        let res = verify_human_playthrough(
            &mut game,
            board.start(),
            max_rounds,
            HuntCriteria::no_guess(),
            board.dimensions().area(),
            &mut budget,
        )
        .unwrap();
        match res {
            HumanVerify::Qualified(human_stats) => {
                assert_eq!(&human_stats, board.inference_stats());
                assert_eq!(
                    human_stats.difficulty_score(board.dimensions().area()),
                    board.difficulty_score()
                );
            }
            _ => panic!("expected no-guess board to pass human playthrough"),
        }
    }

    #[test]
    fn test_hunt_no_guess_board_is_solvable_and_deterministic() {
        let mut hunter = BoardHunter::no_guess(BoardConfig::INTERMEDIATE);

        let board_a = hunter.hunt(123u64).unwrap();
        let mut hunter_b = BoardHunter::no_guess(BoardConfig::INTERMEDIATE);
        let board_b = hunter_b.hunt(123u64).unwrap();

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
        let mut corner_hunter = BoardHunter::no_guess(BoardConfig::EXPERT);
        let corner_board = corner_hunter.hunt(7u64).unwrap();
        verify_no_guess_playable(&corner_board);

        let mut hunter = BoardHunter::no_guess(BoardConfig::BEGINNER);
        let small_board = hunter.hunt(99u64).unwrap();
        verify_no_guess_playable(&small_board);
        let small_start = small_board.start().unwrap();
        assert_eq!(
            small_board.into_game().cell_value(small_start),
            CellValue::Opened(0)
        );

        // Adjusting mine_count and criteria reuses the same hunter without reallocation.
        hunter.set_mine_count(12).unwrap();
        hunter.set_criteria(HuntCriteria::default());
        assert_eq!(hunter.mine_count(), 12);
        let denser_board = hunter.hunt(5u64).unwrap();
        verify_no_guess_playable(&denser_board);
    }

    #[test]
    fn test_hunt_options_timeout_and_validation_errors() {
        let mut hunter = BoardHunter::no_guess(BoardConfig::BEGINNER);
        assert_eq!(hunter.width(), 9);
        assert_eq!(hunter.height(), 9);
        assert_eq!(hunter.mine_count(), 10);
        assert_eq!(hunter.criteria(), HuntCriteria::no_guess());

        let zero_work = hunter
            .hunt_with_limits(SolveLimits::new().with_max_work(0), 0u64)
            .unwrap();
        assert_eq!(zero_work.board(), None);
        assert_eq!(zero_work.attempts(), 0);
        assert!(zero_work.was_interrupted());
        assert_eq!(zero_work.remaining_work(), Some(0));

        assert_eq!(
            BoardHunter::try_no_guess(BoardConfig::new(0, 5, 1)).unwrap_err(),
            SolverError::AreaTooSmall
        );
        assert_eq!(
            BoardHunter::try_no_guess(BoardConfig::new(4, 4, 17)).unwrap_err(),
            SolverError::MineCountTooLarge {
                board_config: BoardConfig::new(4, 4, 17),
            }
        );

        hunter.set_criteria(
            HuntCriteria::no_guess()
                .with_start_constraint(StartConstraint::ZeroRegion(Point::new(9, 0))),
        );
        assert_eq!(
            hunter.hunt(0u64),
            Err(SolverError::CoordinatesOutOfBounds {
                point: Point::new(9, 0),
                dimensions: Dimensions::BEGINNER,
            })
        );
        hunter.set_criteria(HuntCriteria::no_guess());
        assert_eq!(
            hunter.set_mine_count(82),
            Err(SolverError::MineCountTooLarge {
                board_config: BoardConfig::new(9, 9, 82),
            })
        );
        assert_eq!(hunter.mine_count(), 10);

        // Corner vs interior reserved region check on a 4x4 hunter:
        let mut hunter_4x4 = BoardHunter::new(
            BoardConfig::new(4, 4, 8),
            HuntCriteria::no_guess()
                .with_start_constraint(StartConstraint::ZeroRegion(Point::new(1, 1))),
        );
        assert_eq!(
            hunter_4x4.hunt(0u64),
            Err(SolverError::TooManyMinesForReservedRegion {
                mine_count: 8,
                available: 7,
                dimensions: Dimensions::new(4, 4),
            })
        );

        let mut rng_state = 12345u64;
        let mut next = || splitmix64(&mut rng_state);
        let hunted = hunter.hunt(&mut next).unwrap();
        assert_eq!(hunted.to_string(), hunted.board().to_string());
        let expected_board = hunted.board().clone();
        let converted: Board = hunted.clone().into();
        assert_eq!(converted, expected_board);

        // Bounded hunt finds the exact same board as `hunt_with_seed` when given ample budget and
        // preserves remaining work + duration for subsequent calls.
        let bounded = hunter
            .hunt_with_limits(
                SolveLimits::new()
                    .with_max_work(10_000)
                    .with_max_duration(Duration::from_secs(5)),
                7u64,
            )
            .unwrap();
        let expected_7 = hunter.hunt(7u64).unwrap();
        assert_eq!(bounded.board(), Some(&expected_7));
        assert!(!bounded.was_interrupted());
        assert_eq!(bounded.attempts(), expected_7.attempts());
        let rem_work = bounded.remaining_work().unwrap();
        assert!(rem_work < 10_000);
        assert!(bounded.remaining_duration().is_some());

        // Chaining `remaining_limits()` to a second hunt consumes further work from `rem_work`.
        let chained = hunter
            .hunt_with_limits(bounded.remaining_limits(), 8u64)
            .unwrap();
        assert!(chained.board().is_some());
        assert!(chained.remaining_work().unwrap() < rem_work);

        // Immediate timeout and tight work budget on a dense board return interrupted `None`.
        let mut hard_hunter = BoardHunter::no_guess(BoardConfig::new(8, 8, 25));
        assert_eq!(
            hard_hunter
                .hunt_with_limits(SolveLimits::new().with_max_duration(Duration::ZERO), 1u64,)
                .map(HuntOutcome::into_board)
                .unwrap(),
            None
        );
        assert_eq!(
            hard_hunter
                .hunt_with_limits(
                    SolveLimits::new().with_max_duration(Duration::ZERO),
                    &mut next,
                )
                .map(HuntOutcome::into_board)
                .unwrap(),
            None
        );
        let tiny_hard = hard_hunter
            .hunt_with_limits(SolveLimits::new().with_max_work(5), 1u64)
            .unwrap();
        assert_eq!(tiny_hard.board(), None);
        assert!(tiny_hard.was_interrupted());
        assert!(tiny_hard.attempts() >= 1);
        assert_eq!(tiny_hard.remaining_work(), Some(0));

        // Ample timeout returns Some qualifying board.
        assert!(
            hunter
                .hunt_with_limits(
                    SolveLimits::new().with_max_duration(Duration::from_secs(5)),
                    7u64,
                )
                .map(HuntOutcome::into_board)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn test_hunt_criteria_min_inferences_by_level_and_validation() {
        let criteria = HuntCriteria::no_guess()
            .with_inferences(DifficultyLevel::Pair, 4..)
            .with_inferences(DifficultyLevel::Complex, 1..);
        assert_eq!(criteria.min_inferences(DifficultyLevel::Basic), 0);
        assert_eq!(criteria.min_inferences(DifficultyLevel::Pair), 4);
        assert_eq!(criteria.min_inferences(DifficultyLevel::Complex), 1);
        assert_eq!(criteria.level_granularity(), LevelGranularity::Detailed);
        assert_ne!(criteria, HuntCriteria::no_guess());

        // Hunt a 30x16/99 board with at least 4 Pair inferences and 1 Complex inference.
        let mut hunter = BoardHunter::new(BoardConfig::EXPERT, criteria);
        let board_a = hunter.hunt(94u64).unwrap();
        assert!(board_a.inference_stats().count(DifficultyLevel::Pair) >= 4);
        assert!(board_a.inference_stats().count(DifficultyLevel::Complex) >= 1);
        verify_no_guess_playable_human(&board_a);

        // Requesting TripleLinear automatically enables Detailed attribution granularity during
        // hunting.
        let triple_criteria =
            HuntCriteria::no_guess().with_inferences(DifficultyLevel::TripleLinear, 1..);
        assert_eq!(
            triple_criteria.level_granularity(),
            LevelGranularity::Detailed
        );
        let mut triple_hunter = BoardHunter::new(BoardConfig::INTERMEDIATE, triple_criteria);
        let triple_board = triple_hunter.hunt(7u64).unwrap();
        assert!(
            triple_board
                .inference_stats()
                .count(DifficultyLevel::TripleLinear)
                >= 1
        );
        verify_no_guess_playable_human(&triple_board);

        let mut hunter_b = BoardHunter::new(BoardConfig::EXPERT, criteria);
        let board_b = hunter_b.hunt(94u64).unwrap();
        assert_eq!(board_a, board_b);

        // Updating criteria via set_criteria on an existing hunter works cleanly too.
        let mut relaxed = BoardHunter::no_guess(BoardConfig::EXPERT);
        relaxed.set_criteria(criteria);
        let board_c = relaxed.hunt(94u64).unwrap();
        assert_eq!(board_c, board_a);

        // `with_inferences` enforces upper bounds (e.g. `MineCount == 0` and `Complex <= 4`)
        // and triggers Detailed granularity when bounding TripleLinear / TripleCoupled.
        let capped_criteria = HuntCriteria::no_guess()
            .with_inferences(DifficultyLevel::MineCount, ..=0)
            .with_inferences(DifficultyLevel::Complex, ..=4);
        assert_eq!(
            capped_criteria.max_inferences(DifficultyLevel::MineCount),
            0
        );
        assert_eq!(
            capped_criteria.max_inferences(DifficultyLevel::Basic),
            u32::MAX
        );
        assert_eq!(
            HuntCriteria::no_guess()
                .with_inferences(DifficultyLevel::TripleCoupled, ..=0)
                .level_granularity(),
            LevelGranularity::Detailed
        );
        let mut capped_hunter = BoardHunter::new(BoardConfig::INTERMEDIATE, capped_criteria);
        let capped_board = capped_hunter.hunt(11u64).unwrap();
        assert_eq!(
            capped_board
                .inference_stats()
                .count(DifficultyLevel::MineCount),
            0
        );
        assert!(
            capped_board
                .inference_stats()
                .count(DifficultyLevel::Complex)
                <= 4
        );
        verify_no_guess_playable_human(&capped_board);

        // `min > max` returns `SolverError::InvalidSpec` instead of looping forever.
        let mut invalid_range = BoardHunter::new(
            BoardConfig::BEGINNER,
            HuntCriteria::no_guess().with_inferences(DifficultyLevel::Pair, 3..3),
        );
        assert!(matches!(
            invalid_range.hunt(0u64),
            Err(SolverError::InvalidSpec { .. })
        ));

        // `with_waves` bounds escalation wave counts and validates `min_waves > max_waves`.
        let wave_criteria = HuntCriteria::no_guess()
            .with_waves(DifficultyLevel::Pair, 1..)
            .with_waves(DifficultyLevel::MineCount, ..=0);
        assert_eq!(wave_criteria.min_waves(DifficultyLevel::Pair), 1);
        assert_eq!(wave_criteria.max_waves(DifficultyLevel::MineCount), 0);
        assert_eq!(wave_criteria.max_waves(DifficultyLevel::Basic), u32::MAX);
        assert_eq!(
            HuntCriteria::no_guess()
                .with_waves(DifficultyLevel::Bifurcation, 1..)
                .level_granularity(),
            LevelGranularity::Detailed
        );
        let mut wave_hunter = BoardHunter::new(BoardConfig::INTERMEDIATE, wave_criteria);
        let wave_board = wave_hunter.hunt(11u64).unwrap();
        assert!(
            wave_board
                .inference_stats()
                .wave_count(DifficultyLevel::Pair)
                >= 1
        );
        assert_eq!(
            wave_board
                .inference_stats()
                .wave_count(DifficultyLevel::MineCount),
            0
        );
        let mut invalid_wave_range = BoardHunter::new(
            BoardConfig::BEGINNER,
            HuntCriteria::no_guess().with_waves(DifficultyLevel::Pair, 2..2),
        );
        assert!(matches!(
            invalid_wave_range.hunt(0u64),
            Err(SolverError::InvalidSpec { .. })
        ));

        // Exceeding playable cells outside the reserved 3x3 neighborhood returns
        // TooManyInferencesForReservedRegion (and handles u32 saturation cleanly).
        let mut too_high = BoardHunter::new(
            BoardConfig::new(4, 4, 1),
            HuntCriteria::no_guess()
                .with_inferences(DifficultyLevel::Pair, 5..)
                .with_inferences(DifficultyLevel::Complex, 3..)
                .with_start_constraint(StartConstraint::ZeroRegion(Point::new(1, 1))),
        );
        assert_eq!(
            too_high.hunt(0u64),
            Err(SolverError::TooManyInferencesForReservedRegion {
                required: 8,
                available: 7,
                dimensions: Dimensions::new(4, 4),
            })
        );

        too_high.set_criteria(
            HuntCriteria::no_guess()
                .with_inferences(DifficultyLevel::Pair, u32::MAX..)
                .with_inferences(DifficultyLevel::Complex, 1..)
                .with_start_constraint(StartConstraint::ZeroRegion(Point::new(1, 1))),
        );
        assert_eq!(
            too_high.hunt(0u64),
            Err(SolverError::TooManyInferencesForReservedRegion {
                required: u32::MAX,
                available: 7,
                dimensions: Dimensions::new(4, 4),
            })
        );

        // Zero mines flood-fills the whole board with 0 inferences, so any >0 requirement fails.
        let mut zero_mines = BoardHunter::new(
            BoardConfig::new(4, 4, 0),
            HuntCriteria::no_guess().with_inferences(DifficultyLevel::Basic, 1..),
        );
        assert_eq!(
            zero_mines.hunt(0u64),
            Err(SolverError::TooManyInferencesForReservedRegion {
                required: 1,
                available: 0,
                dimensions: Dimensions::new(4, 4),
            })
        );
    }

    #[test]
    fn test_unavoidable_guess_filter_soundness() {
        // Verify across hundreds of random Expert and small boards that `has_unavoidable_guess`
        // never rejects a no-guess solvable board.
        for (w, h, mines, start) in [
            (30, 16, 99, Point::new(15, 8)),
            (30, 16, 99, Point::new(0, 0)),
            (9, 9, 20, Point::new(4, 4)),
            (6, 4, 8, Point::new(0, 0)),
        ] {
            let mut game = Game::empty(Dimensions::new(w, h));
            let mut filtered = 0usize;
            for seed in 0..250u64 {
                game.reset_random(mines, StartConstraint::ZeroRegion(start), seed)
                    .unwrap();
                if game.board().has_unavoidable_guess() {
                    filtered += 1;
                    let mut budget = SolveBudget::from_options(SolveOptions::new());
                    let eval = eval_candidate_no_repair(
                        &mut game,
                        Some(start),
                        (w * h) as usize,
                        HuntCriteria::no_guess(),
                        LevelGranularity::Fast,
                        true,
                        &mut budget,
                    );
                    assert!(
                        matches!(eval, CandidateEval::Rejected),
                        "false rejection on {w}x{h}/{mines} seed {seed}:\n{}",
                        game.board()
                    );
                }
            }
            assert!(filtered > 0, "expected filter hits on {w}x{h}/{mines}");
        }
    }

    #[test]
    fn test_hunt_hardest_with_limits_returns_highest_scoring_board() {
        let mut hunter = BoardHunter::no_guess(BoardConfig::BEGINNER);
        let first = hunter.hunt(42u64).unwrap();
        let first_score = first.inference_stats().difficulty_score(81);

        let mut hardest_hunter = BoardHunter::no_guess(BoardConfig::BEGINNER);
        let outcome = hardest_hunter
            .hunt_hardest_with_limits(SolveLimits::new().with_max_work(50_000), 42u64)
            .unwrap();
        assert!(outcome.was_interrupted());
        assert!(outcome.attempts() > first.attempts());
        let hardest = outcome.into_board().expect("expected at least one board");
        assert!(hardest.inference_stats().difficulty_score(81) >= first_score);
        verify_no_guess_playable_with_granularity(&hardest, LevelGranularity::Detailed);

        // `hunt_hardest` with a tiny budget returns `board() == None` cleanly.
        let empty_outcome = hardest_hunter
            .hunt_hardest_with_limits(SolveLimits::new().with_max_work(1), 42u64)
            .unwrap();
        assert!(empty_outcome.was_interrupted());
        assert!(empty_outcome.board().is_none());

        // `hunt_hardest` duration wrapper runs cleanly.
        let timed = hardest_hunter
            .hunt_hardest(Duration::from_millis(5), 42u64)
            .unwrap();
        assert!(timed.was_interrupted());
    }

    #[test]
    fn test_hunt_criteria_min_max_difficulty_score() {
        let criteria = HuntCriteria::no_guess().with_difficulty_score(1.0..=10.0);
        assert_eq!(criteria.min_difficulty_score(), Some(1.0));
        assert_eq!(criteria.max_difficulty_score(), Some(10.0));
        assert_eq!(criteria.level_granularity(), LevelGranularity::Detailed);

        let mut hunter = BoardHunter::new(BoardConfig::BEGINNER, criteria);
        let board = hunter.hunt(7u64).unwrap();
        let score = board.inference_stats().difficulty_score(81);
        assert!((1.0..=10.0).contains(&score), "score was {score}");
        verify_no_guess_playable_human(&board);

        let mut invalid = BoardHunter::new(
            BoardConfig::BEGINNER,
            HuntCriteria::no_guess().with_difficulty_score(10.0..=5.0),
        );
        assert!(matches!(
            invalid.hunt(0u64),
            Err(SolverError::InvalidSpec { .. })
        ));

        for nan_criteria in [
            HuntCriteria::no_guess().with_difficulty_score(f64::NAN..),
            HuntCriteria::no_guess().with_difficulty_score(..=f64::NAN),
        ] {
            let mut nan_hunter = BoardHunter::new(BoardConfig::BEGINNER, nan_criteria);
            assert!(matches!(
                nan_hunter.hunt(0u64),
                Err(SolverError::InvalidSpec { .. })
            ));
        }
    }

    #[test]
    fn test_hunt_strategy_guided_repair_produces_valid_no_guess_board() {
        let criteria = HuntCriteria::no_guess().with_strategy(HuntStrategy::GuidedRepair);
        assert_eq!(criteria.strategy(), HuntStrategy::GuidedRepair);
        let mut hunter = BoardHunter::new(BoardConfig::INTERMEDIATE, criteria);
        let board = hunter.hunt(42u64).unwrap();
        assert_eq!(board.guesses(), 0);
        verify_no_guess_playable(&board);
    }

    fn verify_hinted_playable(board: &HuntedBoard) {
        let mut game = Game::from_board(board.board().clone());
        if let Some(start) = board.start() {
            game.expand_points([start]);
        }
        let mut guesses = 0u32;
        while !game.mine_field().is_won() {
            if !game.mine_field().has_inferred_safe_cells()
                && !game.mine_field_mut().solve_until_safe()
            {
                assert!(game.mine_field_mut().calculate_probabilities());
                if !game.mine_field().has_inferred_safe_cells() {
                    let guess_pt = game
                        .hint()
                        .expect("hunted board should always have a safe hint");
                    guesses += 1;
                    game.expand_points([guess_pt]);
                    continue;
                }
            }
            assert!(game.expand_inferred_safe());
        }
        assert_eq!(guesses, board.guesses());
        assert_eq!(
            game.mine_field()
                .metrics()
                .counter(metrics::Counter::Guesses),
            u64::from(board.guesses())
        );
    }

    #[test]
    fn test_hunt_criteria_guesses_bounds_and_validation() {
        let unbounded = HuntCriteria::new();
        assert_eq!(unbounded.min_guesses(), 0);
        assert_eq!(unbounded.max_guesses(), u32::MAX);

        let no_guess = HuntCriteria::no_guess();
        assert_eq!(no_guess.min_guesses(), 0);
        assert_eq!(no_guess.max_guesses(), 0);

        // Invalid: min_guesses > max_guesses (including empty exclusive range `0..0`).
        for bad_criteria in [
            HuntCriteria::new().with_guesses(0..0),
            HuntCriteria::new().with_guesses(3..3),
        ] {
            let mut hunter = BoardHunter::new(BoardConfig::BEGINNER, bad_criteria);
            assert!(matches!(
                hunter.hunt(0u64),
                Err(SolverError::InvalidSpec { .. })
            ));
        }

        // Hunt a board requiring between 1 and 2 guesses on Intermediate (16x16/40).
        let criteria = HuntCriteria::new().with_guesses(1..=2);
        let mut hunter = BoardHunter::new(BoardConfig::INTERMEDIATE, criteria);
        let board = hunter.hunt(19u64).unwrap();
        assert!(
            (1..=2).contains(&board.guesses()),
            "expected 1..=2 guesses, got {}",
            board.guesses()
        );
        verify_hinted_playable(&board);
    }

    #[test]
    fn test_hunt_criteria_guesses_with_guided_repair() {
        let criteria = HuntCriteria::new()
            .with_guesses(1..=1)
            .with_strategy(HuntStrategy::GuidedRepair);
        let mut hunter = BoardHunter::new(BoardConfig::INTERMEDIATE, criteria);
        let board = hunter.hunt(77u64).unwrap();
        assert_eq!(board.guesses(), 1);
        verify_hinted_playable(&board);
    }

    #[test]
    fn test_hunt_with_progress_reports_and_cancels() {
        // Hardest search on Beginner: expect progress reports with a best_score, then cancel.
        let mut hunter = BoardHunter::no_guess(BoardConfig::BEGINNER);
        let mut calls = 0usize;
        let mut last_work = 0u64;
        let outcome = hunter
            .hunt_hardest_with_progress(SolveLimits::new(), 42u64, |progress| {
                calls += 1;
                assert!(progress.attempts() > 0);
                assert!(progress.work_used() >= PROGRESS_WORK_INTERVAL);
                assert!(progress.work_used() > last_work);
                last_work = progress.work_used();
                if calls >= 2 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert_eq!(calls, 2);
        assert!(outcome.was_interrupted());
        assert!(outcome.board().is_some());

        // Impossible criteria in `hunt_with_progress` cancels cleanly on first Break.
        let mut impossible = BoardHunter::new(
            BoardConfig::BEGINNER,
            HuntCriteria::no_guess().with_inferences(DifficultyLevel::Complex, 10..),
        );
        let mut hunt_calls = 0usize;
        let canceled = impossible
            .hunt_with_progress(SolveLimits::new(), 7u64, |progress| {
                hunt_calls += 1;
                assert_eq!(progress.best_score(), None);
                ControlFlow::Break(())
            })
            .unwrap();
        assert_eq!(hunt_calls, 1);
        assert!(canceled.was_interrupted());
        assert!(canceled.board().is_none());
    }

    #[test]
    fn test_hunt_criteria_bbbv_bounds_and_validation() {
        let criteria = HuntCriteria::no_guess().with_bbbv(5..=25);
        assert_eq!(criteria.min_bbbv(), 5);
        assert_eq!(criteria.max_bbbv(), 25);

        let mut hunter = BoardHunter::new(BoardConfig::BEGINNER, criteria);
        let board = hunter.hunt(7u64).unwrap();
        let bbbv = board.board().bbbv();
        assert!((5..=25).contains(&bbbv), "unexpected bbbv: {bbbv}");

        #[allow(clippy::reversed_empty_ranges)]
        let mut invalid = BoardHunter::new(
            BoardConfig::BEGINNER,
            HuntCriteria::no_guess().with_bbbv(20..=10),
        );
        assert!(matches!(
            invalid.hunt(0u64),
            Err(SolverError::InvalidSpec { .. })
        ));
    }

    #[test]
    fn test_hunt_best_so_far_on_cancel_and_work_limit() {
        // 1. `hunt_with_progress` cancelled on impossible score captures a valid `no_guess`
        //    fallback.
        let criteria = HuntCriteria::no_guess().with_difficulty_score(50.0..);
        let mut hunter = BoardHunter::new(BoardConfig::BEGINNER, criteria);
        let mut saw_progress_score = false;
        let canceled = hunter
            .hunt_with_progress(SolveLimits::new(), 11u64, |progress| {
                assert_eq!(progress.best_score(), None);
                saw_progress_score |= progress.best_so_far_score().is_some();
                ControlFlow::Break(())
            })
            .unwrap();
        assert!(canceled.was_interrupted());
        assert!(canceled.board().is_none());
        assert!(saw_progress_score);
        let fallback_board = {
            let fallback = canceled.best_so_far().expect("expected fallback board");
            assert_eq!(fallback.guesses(), 0);
            verify_no_guess_playable_human(fallback);
            fallback.board().clone()
        };
        let owned = canceled
            .into_best_so_far()
            .expect("expected owned fallback");
        assert_eq!(owned.board(), &fallback_board);

        // 2. `hunt_with_limits` work limit expiration also exposes `best_so_far`.
        let timed_out = hunter
            .hunt_with_limits(SolveLimits::new().with_max_work(120_000), 19u64)
            .unwrap();
        assert!(timed_out.was_interrupted());
        assert!(timed_out.board().is_none());
        let lim_fallback = timed_out.best_so_far().expect("expected fallback on limit");
        verify_no_guess_playable_human(lim_fallback);

        // 3. `hunt_hardest_with_progress` cancelled before any qualifying board still populates
        //    `best_so_far` while keeping `board()` == `None`.
        let hardest_missed = hunter
            .hunt_hardest_with_progress(SolveLimits::new(), 23u64, |progress| {
                assert_eq!(progress.best_score(), None);
                ControlFlow::Break(())
            })
            .unwrap();
        assert!(hardest_missed.was_interrupted());
        assert!(hardest_missed.board().is_none());
        assert!(hardest_missed.best_so_far().is_some());

        // 4. `trivial()` on Expert hits warmup fallback capture and returns a `no_guess` fallback.
        let mut exp_trivial = BoardHunter::new(BoardConfig::EXPERT, HuntCriteria::trivial());
        let trivial_limit = exp_trivial
            .hunt_with_limits(SolveLimits::new().with_max_work(150_000), 5u64)
            .unwrap();
        if trivial_limit.board().is_none() {
            let best = trivial_limit
                .best_so_far()
                .expect("expected warmup fallback for trivial Expert");
            assert_eq!(best.guesses(), 0);
            verify_no_guess_playable_human(best);
        }

        // 5. Normal qualifying hunt returns the same board from `board()` and `best_so_far()`.
        let mut easy = BoardHunter::no_guess(BoardConfig::BEGINNER);
        let ok = easy.hunt_with_limits(SolveLimits::new(), 1u64).unwrap();
        assert!(!ok.was_interrupted());
        assert!(ok.board().is_some());
        assert_eq!(ok.best_so_far(), ok.board());
    }

    #[test]
    fn test_fallback_rank_range_proportionality() {
        let expert_area = BoardConfig::EXPERT.area(); // 480 -> bbbv_scale = 10.0
        let board = Board::from_points(
            Dimensions::new(30, 16),
            (0..99).map(|i| Point::new((i * 3) % 30, (i * 3) / 30)),
        );
        let bbbv_a = board.bbbv();
        let mut stats_8 = InferenceStats::default();
        // 480 cells -> 20 * sqrt(480) ~= 438.18; 3505 hundredths -> score ~= 8.00
        stats_8.record_wave_effort(DifficultyLevel::Complex, 3_505);
        let mut stats_4 = InferenceStats::default();
        stats_4.record_wave_effort(DifficultyLevel::Complex, 1_752); // score ~= 4.00

        let rank_small_bbbv_miss = FallbackRank::compute(
            HuntCriteria::no_guess()
                .with_bbbv((bbbv_a + 5)..)
                .with_difficulty_score(8.0..),
            &board,
            &stats_8,
            expert_area,
            true,
        );
        let rank_large_score_miss = FallbackRank::compute(
            HuntCriteria::no_guess()
                .with_bbbv(bbbv_a..)
                .with_difficulty_score(8.0..),
            &board,
            &stats_4,
            expert_area,
            true,
        );
        // 5/10 = 0.50 penalty vs 4.00 difficulty miss penalty: small 3BV miss wins!
        assert!(rank_small_bbbv_miss.is_better_than(&rank_large_score_miss));

        // 20 miss on 3BV (20/10 = 2.0) closely matches a 2.0 miss on difficulty_score.
        let rank_20_bbbv = FallbackRank::compute(
            HuntCriteria::no_guess()
                .with_bbbv((bbbv_a + 20)..)
                .with_difficulty_score(8.0..),
            &board,
            &stats_8,
            expert_area,
            true,
        );
        let mut stats_6 = InferenceStats::default();
        stats_6.record_wave_effort(DifficultyLevel::Complex, 2_629); // score ~= 6.00 (miss 2.00)
        let rank_2_score = FallbackRank::compute(
            HuntCriteria::no_guess()
                .with_bbbv(bbbv_a..)
                .with_difficulty_score(8.0..),
            &board,
            &stats_6,
            expert_area,
            true,
        );
        assert!((rank_20_bbbv.total_penalty - rank_2_score.total_penalty).abs() < 0.05);
    }

    #[test]
    fn test_hunt_progress_and_outcome_take_apis() {
        // 1. `hunt_with_progress`: near-miss `best_so_far`, `has_new_best`, and monotonic
        //    `criteria_distance` across ticks, then `take_board()` / `take_best_so_far()`.
        let near_miss_criteria = HuntCriteria::no_guess().with_difficulty_score(50.0..);
        let mut hunter = BoardHunter::new(BoardConfig::BEGINNER, near_miss_criteria);
        let mut new_best_ticks = 0u32;
        let mut unchanged_ticks = 0u32;
        let mut prev_dist: Option<f64> = None;
        let mut captured_last_board = None;
        let mut outcome = hunter
            .hunt_with_progress(
                SolveLimits::new().with_max_work(400_000),
                77u64,
                |progress| {
                    if let Some(board) = progress.best_so_far() {
                        let dist = progress.criteria_distance().expect("distance present");
                        assert!(dist > 0.0);
                        assert_eq!(board.criteria_distance(), dist);
                        assert_eq!(progress.best_so_far_score(), Some(board.difficulty_score()));
                        if let Some(prev) = prev_dist {
                            assert!(dist <= prev + 1e-12);
                        }
                        prev_dist = Some(dist);
                        if progress.has_new_best() {
                            new_best_ticks += 1;
                        } else {
                            unchanged_ticks += 1;
                        }
                        captured_last_board = Some(board.board().clone());
                    } else {
                        assert!(!progress.has_new_best());
                        assert_eq!(progress.criteria_distance(), None);
                    }
                    ControlFlow::Continue(())
                },
            )
            .unwrap();
        assert!(outcome.was_interrupted());
        assert!(new_best_ticks >= 1);
        assert!(unchanged_ticks >= 1);
        assert!(captured_last_board.is_some());
        assert!(!outcome.has_board());
        assert!(outcome.has_best_so_far());
        assert!(outcome.criteria_distance().is_some_and(|d| d > 0.0));
        // Taking `board` when absent leaves `best_so_far` intact.
        assert!(outcome.take_board().is_none());
        assert!(outcome.has_best_so_far());
        let fallback = outcome.take_best_so_far().expect("expected fallback");
        assert!(fallback.criteria_distance() > 0.0);
        assert!(!outcome.has_best_so_far());
        assert!(outcome.take_best_so_far().is_none());

        // 2. `hunt_hardest_with_progress`: qualifying candidate has `criteria_distance() == 0.0` on
        //    both `HuntProgress` and `HuntOutcome`, and `take_board()` empties outcome.
        let mut easy_hardest = BoardHunter::no_guess(BoardConfig::BEGINNER);
        let mut saw_qualifying_progress = false;
        let mut hardest_outcome = easy_hardest
            .hunt_hardest_with_progress(
                SolveLimits::new().with_max_work(300_000),
                31u64,
                |progress| {
                    if progress.best_score().is_some() {
                        saw_qualifying_progress = true;
                        assert_eq!(progress.criteria_distance(), Some(0.0));
                        let best = progress.best_so_far().expect("expected qualifying board");
                        assert_eq!(best.criteria_distance(), 0.0);
                    }
                    ControlFlow::Continue(())
                },
            )
            .unwrap();
        assert!(saw_qualifying_progress);
        assert!(hardest_outcome.has_board());
        assert!(hardest_outcome.has_best_so_far());
        assert_eq!(hardest_outcome.criteria_distance(), Some(0.0));
        let taken = hardest_outcome.take_board().expect("expected board");
        assert_eq!(taken.criteria_distance(), 0.0);
        assert!(!hardest_outcome.has_board());
        assert!(!hardest_outcome.has_best_so_far());
    }

    #[test]
    fn test_hunt_complex_forces_easiest_hint_level() {
        let criteria = HuntCriteria::no_guess().with_waves(DifficultyLevel::Complex, 1..);
        let config = BoardConfig::EXPERT;
        let mut hunter = BoardHunter::new(config, criteria);
        for seed in [94u64, 250u64, 19u64] {
            let board = hunter.hunt(seed).unwrap();
            let mut game = board.to_game();
            if let Some(start) = board.start() {
                game.expand_points([start]);
            }
            let mut complex_hits = 0u32;
            while !game.mine_field().is_won() {
                let hint = game
                    .easiest_hint()
                    .expect("no-guess board must yield logical easiest_hint");
                match hint.kind {
                    HintKind::Logical(level) => {
                        if level == DifficultyLevel::Complex {
                            complex_hits += 1;
                        }
                        game.expand_points([hint.point]);
                    }
                    HintKind::Probabilistic(_) => {
                        panic!("no-guess board fell back to guess under easiest_hint");
                    }
                }
            }
            assert!(
                complex_hits >= 1,
                "seed {seed} hunted Complex board solved without Complex under easiest_hint"
            );
            assert_eq!(
                board.inference_stats().wave_count(DifficultyLevel::Complex),
                complex_hits
            );
            verify_no_guess_playable_human(&board);
        }
    }

    #[test]
    fn test_hunt_high_score_prefilter_and_guided_repair_soundness() {
        for strategy in [HuntStrategy::UniformRejection, HuntStrategy::GuidedRepair] {
            let criteria = HuntCriteria::no_guess()
                .with_strategy(strategy)
                .with_difficulty_score(18.0..);
            let mut hunter = BoardHunter::new(BoardConfig::EXPERT, criteria);
            let board = hunter.hunt(1u64).unwrap();
            assert!(
                board.difficulty_score() >= 18.0,
                "expected score >= 18.0, got {}",
                board.difficulty_score()
            );
            verify_no_guess_playable_human(&board);
        }
    }
}
