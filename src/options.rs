//! Solver depth, execution options, resource budgets, and error types.

use std::{error::Error, fmt, time::Duration};

use crate::time::Instant;

use crate::{
    BoardConfig, Dimensions, LevelGranularity, Point,
    mine_field::{DEFAULT_MINE_DENSITY, MAX_SIZE, normalize_fallback_density},
    partition,
};
#[allow(unused_imports)]
use crate::{DifficultyLevel, MineField};

/// Deterministic work and wall-clock duration limits for bounded
/// [`BoardHunter`](crate::BoardHunter) or [`MineField`] operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[must_use]
pub struct SolveLimits {
    max_work: Option<u64>,
    max_duration: Option<Duration>,
}

impl SolveLimits {
    /// Creates an unbounded [`SolveLimits`] with no work or duration limit.
    #[inline]
    pub const fn new() -> Self {
        Self {
            max_work: None,
            max_duration: None,
        }
    }

    /// Caps deterministic work units consumed by the operation.
    #[inline]
    pub const fn with_max_work(mut self, max_work: u64) -> Self {
        self.max_work = Some(max_work);
        self
    }

    /// Caps wall-clock duration for the operation.
    #[inline]
    pub const fn with_max_duration(mut self, max_duration: Duration) -> Self {
        self.max_duration = Some(max_duration);
        self
    }

    /// Returns the configured work-unit cap, if any.
    #[inline]
    pub const fn max_work(&self) -> Option<u64> {
        self.max_work
    }

    /// Returns the configured wall-clock duration cap, if any.
    #[inline]
    pub const fn max_duration(&self) -> Option<Duration> {
        self.max_duration
    }
}

impl From<SolveLimits> for SolveOptions {
    #[inline]
    fn from(limits: SolveLimits) -> Self {
        let mut opts = Self::new();
        opts.max_work = limits.max_work;
        opts.max_duration = limits.max_duration;
        opts
    }
}

/// Configuration and execution budgets for bounded [`MineField`] solver calls.
///
/// Combines the solver pass cap ([`SolveOptions::with_solve_depth`]), wall-clock timeouts
/// ([`SolveOptions::with_max_duration`]), deterministic algorithmic work limits
/// ([`SolveOptions::with_max_work`]), early exit on finding a safe cell
/// ([`SolveOptions::with_return_early`]), difficulty attribution granularity
/// ([`SolveOptions::with_level_granularity`]), and the prior mine density used when estimating
/// uncertain probabilities ([`SolveOptions::with_fallback_density`]).
///
/// # Zero-Budget Semantics (`max_work(0)` / `Duration::ZERO`)
///
/// Already-settled `O(1)` results—such as an already-inferred safe cell under
/// `solve_until_safe_*` / `return_early` or cached results matching the requested probability
/// settings—complete with `0` work and report `was_interrupted() == false`. Whenever uncached
/// solving, global deduction, or probability computation remains, `max_work(0)` or
/// `Duration::ZERO` stops without producing additional inferences and reports
/// `was_interrupted() == true`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct SolveOptions {
    pub(crate) solve_depth: SolveDepth,
    pub(crate) return_early: bool,
    max_work: Option<u64>,
    max_duration: Option<Duration>,
    pub(crate) fallback_density: f64,
    pub(crate) level_granularity: LevelGranularity,
}

impl Default for SolveOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SolveOptions {
    /// Extracts the work and duration limits into a [`SolveLimits`].
    #[inline]
    pub const fn limits(&self) -> SolveLimits {
        SolveLimits {
            max_work: self.max_work,
            max_duration: self.max_duration,
        }
    }
    /// Creates default options with [`SolveDepth::Complete`], no budget limits,
    /// `return_early = false`, [`LevelGranularity::Fast`], and the default `0.20` fallback mine
    /// density.
    #[inline]
    pub const fn new() -> Self {
        Self {
            solve_depth: SolveDepth::Complete,
            return_early: false,
            max_work: None,
            max_duration: None,
            fallback_density: DEFAULT_MINE_DENSITY,
            level_granularity: LevelGranularity::Fast,
        }
    }

    /// Limits [`MineField::solve_with_options`] to at most `depth` ([`SolveDepth::Basic`],
    /// [`SolveDepth::Pair`], or [`SolveDepth::Complete`]; defaults to [`SolveDepth::Complete`]).
    ///
    /// Ignored by [`MineField::calculate_probabilities_with_options`], which always evaluates the
    /// complete board.
    #[inline]
    pub const fn with_solve_depth(mut self, depth: SolveDepth) -> Self {
        self.solve_depth = depth;
        self
    }

    /// When `true`, skips higher solver passes ([`SolveDepth::Pair`], [`SolveDepth::Complete`])
    /// as soon as at least one safe cell is available after draining [`SolveDepth::Basic`] across
    /// the board (ignored by [`MineField::calculate_probabilities_with_options`], which populates
    /// probabilities across the full board).
    #[inline]
    pub const fn with_return_early(mut self, return_early: bool) -> Self {
        self.return_early = return_early;
        self
    }

    /// Limits solver execution to at most `work` deterministic work units.
    ///
    /// One work unit represents an abstract, time-equalized measure of solver effort calibrated to
    /// roughly a single [`DifficultyLevel::Basic`] opened-cell check (~10–20 CPU cycles, or ~2.5–3
    /// ns in optimized release builds on modern desktop CPUs):
    /// - `Basic`: `1` unit per opened-cell queue check plus `2` units per newly inferred neighbor.
    /// - `Pair`: `1` unit per opened-cell queue check, `1` unit per overlapping sibling comparison,
    ///   plus `2` units per newly inferred neighbor.
    /// - Partition DFS: `16` units per constraint-search DFS step (since one DFS pop costs ~40 ns
    ///   on average).
    /// - [`BoardHunter`](crate::BoardHunter): `16` units per candidate board reset + initial
    ///   reveal, plus solver work.
    ///
    /// Unlike [`SolveOptions::with_max_duration`], work units are **deterministic across builds,
    /// CPU speeds, and system load**, making them ideal for reproducible client tests, fuzzing,
    /// and benchmarks. Actual wall-clock time per unit varies across debug vs. release builds and
    /// board structure—for real-time latency bounds in production, prefer
    /// [`SolveOptions::with_max_duration`] or the `_with_timeout` methods.
    #[inline]
    pub const fn with_max_work(mut self, work: u64) -> Self {
        self.max_work = Some(work);
        self
    }

    /// Limits solver execution to approximately `duration` of wall-clock time.
    #[inline]
    pub const fn with_max_duration(mut self, duration: Duration) -> Self {
        self.max_duration = Some(duration);
        self
    }

    /// Sets the [`DifficultyLevel`] attribution granularity used when labeling complex forced
    /// deductions (defaults to [`LevelGranularity::Fast`]).
    #[inline]
    pub const fn with_level_granularity(mut self, granularity: LevelGranularity) -> Self {
        self.level_granularity = granularity;
        self
    }

    /// Sets the prior mine density (clamped to `0.0..=1.0`, defaulting to `0.20` if `NaN`) used
    /// when estimating probabilities without a known [`MineField::mine_count`] or after an
    /// interrupted search.
    #[inline]
    pub fn with_fallback_density(mut self, density: f64) -> Self {
        self.fallback_density = normalize_fallback_density(density);
        self
    }

    /// Returns the configured maximum [`SolveDepth`].
    #[inline]
    pub const fn solve_depth(&self) -> SolveDepth {
        self.solve_depth
    }

    /// Returns whether early exit on the first safe cell is enabled.
    #[inline]
    pub const fn return_early(&self) -> bool {
        self.return_early
    }

    /// Returns the configured work-unit cap, if any.
    #[inline]
    pub const fn max_work(&self) -> Option<u64> {
        self.max_work
    }

    /// Returns the configured wall-clock duration cap, if any.
    #[inline]
    pub const fn max_duration(&self) -> Option<Duration> {
        self.max_duration
    }

    /// Returns the configured difficulty-attribution granularity.
    #[inline]
    pub const fn level_granularity(&self) -> LevelGranularity {
        self.level_granularity
    }

    /// Returns the fallback mine density prior.
    #[inline]
    pub const fn fallback_density(&self) -> f64 {
        self.fallback_density
    }

    #[inline]
    pub(crate) fn normalize(self) -> Self {
        Self {
            fallback_density: normalize_fallback_density(self.fallback_density),
            ..self
        }
    }
}

/// Completion summary and remaining budget returned by [`MineField::solve_with_options`] and
/// [`MineField::calculate_probabilities_with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveOutcome {
    complete: bool,
    pub(crate) interrupted: bool,
    skipped_too_large: bool,
    has_safe_cell: bool,
    remaining_work: Option<u64>,
    remaining_duration: Option<Duration>,
    options: SolveOptions,
}

impl SolveOutcome {
    /// Returns `true` if all requested work up to the target level completed without hitting a
    /// budget limit or skipping an oversized region (`128` opened or `128` unknown cells).
    #[inline]
    pub const fn is_complete(&self) -> bool {
        self.complete
    }

    /// Returns `true` if solving stopped early because `max_work` or `max_duration` expired.
    #[inline]
    pub const fn was_interrupted(&self) -> bool {
        self.interrupted
    }

    /// Returns `true` if at least one active frontier region exceeded the solver's size limit
    /// (`128` opened or `128` unknown cells) and was skipped.
    #[inline]
    pub const fn has_skipped_too_large(&self) -> bool {
        self.skipped_too_large
    }

    /// Returns `true` if at least one safe cell is currently known via
    /// [`MineField::inferred_safe_cells`].
    #[inline]
    pub const fn has_safe_cell(&self) -> bool {
        self.has_safe_cell
    }

    /// Returns remaining work units if `max_work` was set, or `None` when unlimited.
    #[inline]
    pub const fn remaining_work(&self) -> Option<u64> {
        self.remaining_work
    }

    /// Returns remaining wall-clock duration if `max_duration` was set, or `None` when unlimited.
    #[inline]
    pub const fn remaining_duration(&self) -> Option<Duration> {
        self.remaining_duration
    }

    /// Returns a [`SolveOptions`] carrying the remaining work and duration budgets (alongside the
    /// previous `solve_depth`, `return_early`, `level_granularity`, and `fallback_density`
    /// settings) for reuse on a subsequent call.
    #[inline]
    pub const fn remaining_options(&self) -> SolveOptions {
        self.options
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SolveBudget {
    max_work: Option<u64>,
    remaining_work: u64,
    work_used: u64,
    max_duration: Option<Duration>,
    start: Option<Instant>,
    pub(crate) deadline: Option<Instant>,
    pub(crate) timed_out: bool,
    pub(crate) work_exhausted: bool,
    clock_countdown: u32,
}

impl SolveBudget {
    const CLOCK_CHECK_WORK_INTERVAL: u32 =
        (partition::DFS_CLOCK_CHECK_INTERVAL * partition::WORK_PER_DFS_STEP) as u32;

    #[cfg(test)]
    pub(crate) fn unlimited() -> Self {
        Self {
            max_work: None,
            remaining_work: u64::MAX,
            work_used: 0,
            max_duration: None,
            start: None,
            deadline: None,
            timed_out: false,
            work_exhausted: false,
            clock_countdown: Self::CLOCK_CHECK_WORK_INTERVAL,
        }
    }

    pub(crate) fn from_options(options: SolveOptions) -> Self {
        let max_work = options.max_work;
        let remaining_work = max_work.unwrap_or(u64::MAX);
        let work_exhausted = remaining_work == 0;
        let (start, deadline, timed_out) = if let Some(dur) = options.max_duration {
            let now = Instant::now();
            if dur.is_zero() {
                (Some(now), Some(now), true)
            } else {
                (Some(now), now.checked_add(dur), false)
            }
        } else {
            (None, None, false)
        };
        Self {
            max_work,
            remaining_work,
            work_used: 0,
            max_duration: options.max_duration,
            start,
            deadline,
            timed_out,
            work_exhausted,
            clock_countdown: Self::CLOCK_CHECK_WORK_INTERVAL,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_work(work: u64) -> Self {
        Self::from_options(SolveOptions::new().with_max_work(work))
    }

    #[inline]
    pub(crate) fn is_limited(&self) -> bool {
        self.max_work.is_some() || self.deadline.is_some()
    }

    #[inline]
    pub(crate) fn remaining_work_limit(&self) -> u64 {
        self.remaining_work
    }

    #[inline]
    pub(crate) fn check_exhausted(&self) -> bool {
        self.work_exhausted || self.timed_out
    }

    #[inline]
    pub(crate) const fn work_used(&self) -> u64 {
        self.work_used
    }

    #[inline]
    pub(crate) fn consume_work_only(&mut self, work: u64) {
        self.work_used = self.work_used.saturating_add(work);
        if self.max_work.is_some() {
            self.remaining_work = self.remaining_work.saturating_sub(work);
            if self.remaining_work == 0 {
                self.work_exhausted = true;
            }
        }
    }

    #[inline]
    pub(crate) fn consume_work(&mut self, work: u64) {
        self.consume_work_only(work);
        if self.deadline.is_some() && !self.timed_out {
            let step = work.min(u64::from(u32::MAX)) as u32;
            if self.clock_countdown <= step {
                self.clock_countdown = Self::CLOCK_CHECK_WORK_INTERVAL;
                if let Some(deadline) = self.deadline
                    && Instant::now() >= deadline
                {
                    self.timed_out = true;
                }
            } else {
                self.clock_countdown -= step;
            }
        }
    }

    #[inline]
    pub(crate) fn mark_timed_out(&mut self) {
        self.timed_out = true;
    }

    pub(crate) fn remaining_options_for(&self, options: SolveOptions) -> SolveOptions {
        SolveOptions {
            max_work: self.max_work.map(|_| self.remaining_work),
            max_duration: self.remaining_duration_opt(),
            ..options
        }
    }

    fn remaining_duration_opt(&self) -> Option<Duration> {
        match (self.max_duration, self.start) {
            (Some(dur), Some(start)) => {
                if self.timed_out {
                    Some(Duration::ZERO)
                } else {
                    Some(dur.saturating_sub(start.elapsed()))
                }
            }
            _ => None,
        }
    }

    pub(crate) fn into_outcome(
        self,
        options: SolveOptions,
        complete: bool,
        interrupted: bool,
        skipped_too_large: bool,
        has_safe_cell: bool,
    ) -> SolveOutcome {
        let next_options = self.remaining_options_for(options);
        SolveOutcome {
            complete,
            interrupted,
            skipped_too_large,
            has_safe_cell,
            remaining_work: next_options.max_work,
            remaining_duration: next_options.max_duration,
            options: next_options,
        }
    }
}

/// Maximum algorithmic pass depth for [`MineField::solve_with_options`].
///
/// Distinct from [`DifficultyLevel`], which classifies the human difficulty tier of each deduced
/// cell (including post-hoc [`DifficultyLevel::TripleLinear`] and
/// [`DifficultyLevel::TripleCoupled`] attribution produced inside [`SolveDepth::Complete`] under
/// [`LevelGranularity::Detailed`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SolveDepth {
    /// Single-clue neighbor reductions (`Basic`) only.
    Basic = 1,
    /// Single-clue (`Basic`) and overlapping two-clue (`Pair`) reductions.
    Pair = 2,
    /// Exhaustive frontier partition solving and global `mine_count` deductions in addition to
    /// `Basic` and `Pair` (default).
    #[default]
    Complete = 3,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BasicPassOutcome {
    pub(crate) found_safe: bool,
    pub(crate) made_progress: bool,
    pub(crate) interrupted: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefixOutcome {
    pub(crate) found_safe: bool,
    pub(crate) made_progress: bool,
    pub(crate) interrupted: bool,
    pub(crate) exited_early: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SolvePassOutcome {
    pub(crate) found_safe: bool,
    pub(crate) made_progress: bool,
    pub(crate) exited_early: bool,
    pub(crate) summary: PartitionSolveSummary,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PartitionSolveSummary {
    pub(crate) interrupted: usize,
    pub(crate) skipped_too_large: usize,
}

impl PartitionSolveSummary {
    pub(crate) fn is_complete(&self) -> bool {
        self.interrupted == 0 && self.skipped_too_large == 0
    }
}

/// Errors that can occur when constructing, updating, or hunting a Minesweeper board.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SolverError {
    /// The requested board dimensions exceed the maximum supported cell count.
    AreaTooLarge {
        /// Requested board dimensions.
        dimensions: Dimensions,
    },
    /// The requested board dimensions include a zero width or height.
    AreaTooSmall,
    /// The requested mine count is greater than the total number of cells.
    MineCountTooLarge {
        /// Board Config, containing width, height, and mine_count.
        board_config: BoardConfig,
    },
    /// The requested mine count exceeds the cells available outside the reserved safe/zero region.
    TooManyMinesForReservedRegion {
        /// Number of playable cells available outside the reserved safe/zero region.
        available: u32,
        /// Requested total mine count.
        mine_count: u32,
        /// Board dimensions.
        dimensions: Dimensions,
    },
    /// The requested minimum inference count exceeds the playable cells outside the reserved
    /// safe/zero region.
    TooManyInferencesForReservedRegion {
        /// Total minimum inferences required across all [`DifficultyLevel`]s.
        required: u32,
        /// Maximum inferable cells outside the reserved safe/zero region.
        available: u32,
        /// Board dimensions.
        dimensions: Dimensions,
    },
    /// A cell coordinate lies outside the board's `width` and `height`.
    CoordinatesOutOfBounds {
        /// Out-of-bounds cell coordinate.
        point: Point,
        /// Board dimensions.
        dimensions: Dimensions,
    },
    /// An opened cell count exceeds the maximum possible 8 neighbors.
    InvalidOpenedCount {
        /// Coordinate of the cell with the invalid count.
        point: Point,
        /// Invalid adjacent mine count (`> 8`).
        count: u8,
    },
    /// An ASCII board or field specification could not be parsed or failed consistency checks.
    InvalidSpec {
        /// Human-readable description of the parse or validation failure.
        message: String,
    },
    /// No valid board satisfies the current mine field constraints.
    Unsatisfiable,
    /// The solver exhausted its configured work or time budget before completing.
    BudgetExhausted,
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolverError::AreaTooLarge { dimensions } => write!(
                f,
                "The mine field area ({dimensions}) must be below {} (with a little padding for borders).",
                MAX_SIZE
            ),
            SolverError::AreaTooSmall => write!(f, "The width and height must both be >= 1"),
            SolverError::MineCountTooLarge {
                board_config:
                    BoardConfig {
                        dimensions,
                        mine_count,
                    },
            } => {
                write!(
                    f,
                    "The mine count ({mine_count}) must be less than or equal to the area of the mine field ({dimensions})."
                )
            }
            SolverError::TooManyMinesForReservedRegion {
                mine_count,
                available,
                dimensions,
            } => write!(
                f,
                "The mine count ({mine_count}) exceeds the {available} cells available outside the reserved region on a {dimensions} board."
            ),
            SolverError::TooManyInferencesForReservedRegion {
                required,
                available,
                dimensions,
            } => write!(
                f,
                "The required inference count ({required}) exceeds the {available} inferable cells available outside the reserved region on a {dimensions} board."
            ),
            SolverError::CoordinatesOutOfBounds {
                point: p,
                dimensions,
            } => write!(
                f,
                "The provided coordinates {p} are outside the mine field ({dimensions})."
            ),
            SolverError::InvalidOpenedCount { point: p, count } => write!(
                f,
                "The opened cell count ({count}) at {p} must be in 0..=8."
            ),
            SolverError::InvalidSpec { message } => f.write_str(message),
            SolverError::Unsatisfiable => {
                f.write_str("No valid board satisfies the current mine field constraints.")
            }
            SolverError::BudgetExhausted => {
                f.write_str("The solver exceeded its work or time budget before completing.")
            }
        }
    }
}

impl Error for SolverError {}
