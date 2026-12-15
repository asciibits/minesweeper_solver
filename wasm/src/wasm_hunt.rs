use std::ops::ControlFlow;

use js_sys::Function;
use minesweeper_solver::{
    Board as CoreBoard, BoardHunter as CoreBoardHunter, HuntCriteria as CoreHuntCriteria,
    HuntEstimate as CoreHuntEstimate, HuntOutcome as CoreHuntOutcome,
    HuntProgress as CoreHuntProgress, HuntStart as CoreHuntStart, HuntStrategy as CoreHuntStrategy,
    HuntedBoard as CoreHuntedBoard, StartConstraint as CoreStartConstraint,
};
use wasm_bindgen::prelude::*;

use crate::{
    wasm_board::{Board, impl_board_read_methods},
    wasm_cell::{DifficultyLevel, InferenceStats},
    wasm_game::Game,
    wasm_grid::{BoardConfig, Dimensions, Point},
    wasm_options::SolveLimits,
    wasm_utils::{
        buffered_entropy_from_js, duration_from_ms, duration_to_ms, f64_range, to_js_err, u32_range,
    },
};

fn call_progress(on_progress: &Function, progress: &CoreHuntProgress) -> ControlFlow<()> {
    let js_progress = HuntProgress {
        attempts: progress.attempts() as f64,
        best_score: progress.best_score(),
        best_so_far_score: progress.best_so_far_score(),
        criteria_distance: progress.criteria_distance(),
        has_new_best: progress.has_new_best(),
        work_used: progress.work_used() as f64,
        best_so_far: progress.best_so_far().cloned(),
    };
    let keep_going = on_progress
        .call1(&JsValue::NULL, &JsValue::from(js_progress))
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    if keep_going {
        ControlFlow::Continue(())
    } else {
        ControlFlow::Break(())
    }
}

/// Strategy used by [`BoardHunter`] when a candidate board stalls on a guess.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HuntStrategy {
    /// Discard any stalled candidate and sample a fresh random board.
    UniformRejection = 0,
    /// Relocate a frontier mine to an unrevealed exterior safe cell when stalled >= 70% solved.
    GuidedRepair = 1,
}

impl From<CoreHuntStrategy> for HuntStrategy {
    fn from(s: CoreHuntStrategy) -> Self {
        match s {
            CoreHuntStrategy::UniformRejection => Self::UniformRejection,
            CoreHuntStrategy::GuidedRepair => Self::GuidedRepair,
        }
    }
}

impl From<HuntStrategy> for CoreHuntStrategy {
    fn from(s: HuntStrategy) -> Self {
        match s {
            HuntStrategy::UniformRejection => Self::UniformRejection,
            HuntStrategy::GuidedRepair => Self::GuidedRepair,
        }
    }
}

/// Rough heuristic estimate of candidate attempts and duration for a hunt.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuntEstimate {
    inner: CoreHuntEstimate,
}

#[wasm_bindgen]
impl HuntEstimate {
    /// Estimated mean number of candidate boards required.
    pub fn expected_attempts(&self) -> f64 {
        self.inner.expected_attempts()
    }

    /// Rough wall-clock duration estimate in milliseconds, or `undefined` if unsatisfiable.
    pub fn expected_duration_ms(&self) -> Option<f64> {
        self.inner.expected_duration().map(duration_to_ms)
    }

    /// Estimated probability in `[0.0, 1.0]` that a random board satisfies the criteria.
    pub fn pass_probability(&self) -> f64 {
        self.inner.pass_probability()
    }

    /// Formats the estimate as a human-readable summary.
    pub fn to_string(&self) -> String {
        self.inner.to_string()
    }
}

/// Criteria controlling which boards [`BoardHunter`] accepts.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuntCriteria {
    inner: CoreHuntCriteria,
}

#[wasm_bindgen]
impl HuntCriteria {
    /// Creates unbounded criteria allowing any number of guesses (`0..=u32::MAX`).
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: CoreHuntCriteria::new(),
        }
    }

    /// Requires boards completely solvable without guessing (`max_guesses == 0`).
    pub fn no_guess() -> Self {
        Self {
            inner: CoreHuntCriteria::no_guess(),
        }
    }

    /// A `no_guess` config rejecting any deductions beyond [`DifficultyLevel::Basic`].
    pub fn trivial() -> Self {
        Self {
            inner: CoreHuntCriteria::trivial(),
        }
    }

    /// A `no_guess` config rejecting any deductions beyond [`DifficultyLevel::Pair`].
    pub fn easy() -> Self {
        Self {
            inner: CoreHuntCriteria::easy(),
        }
    }

    /// Sets inclusive `[min, max]` guess-count bounds (`undefined` = unbounded).
    pub fn with_guesses(&mut self, min: Option<u32>, max: Option<u32>) {
        self.inner = self.inner.with_guesses(u32_range(min, max));
    }

    /// Returns the configured minimum guess count.
    pub fn min_guesses(&self) -> u32 {
        self.inner.min_guesses()
    }

    /// Returns the configured maximum guess count (`u32::MAX` when unbounded).
    pub fn max_guesses(&self) -> u32 {
        self.inner.max_guesses()
    }

    /// Sets inclusive `[min, max]` cell inference count bounds at `level` (`undefined` =
    /// unbounded).
    pub fn with_inferences(&mut self, level: DifficultyLevel, min: Option<u32>, max: Option<u32>) {
        self.inner = self
            .inner
            .with_inferences(level.into(), u32_range(min, max));
    }

    /// Returns the configured minimum inference count at `level`.
    pub fn min_inferences(&self, level: DifficultyLevel) -> u32 {
        self.inner.min_inferences(level.into())
    }

    /// Returns the configured maximum inference count at `level`.
    pub fn max_inferences(&self, level: DifficultyLevel) -> u32 {
        self.inner.max_inferences(level.into())
    }

    /// Sets inclusive `[min, max]` escalation wave count bounds at `level` (`undefined` =
    /// unbounded).
    pub fn with_waves(&mut self, level: DifficultyLevel, min: Option<u32>, max: Option<u32>) {
        self.inner = self.inner.with_waves(level.into(), u32_range(min, max));
    }

    /// Returns the configured minimum wave count at `level`.
    pub fn min_waves(&self, level: DifficultyLevel) -> u32 {
        self.inner.min_waves(level.into())
    }

    /// Returns the configured maximum wave count at `level`.
    pub fn max_waves(&self, level: DifficultyLevel) -> u32 {
        self.inner.max_waves(level.into())
    }

    /// Sets inclusive `[min, max]` difficulty score bounds (`undefined` = unbounded).
    ///
    /// Typical Expert (`30x16/99`) no-guess scores: median `3.53`, p90 `7.04`, p99 `10.79`.
    /// Rule-of-thumb bands: Easy `0..=2.0`, Medium `2.0..=6.0`, Hard `6.0..=10.0`, Very Hard
    /// `10.0..=16.0`, Insane `>= 16.0`.
    pub fn with_difficulty_score(&mut self, min: Option<f64>, max: Option<f64>) {
        self.inner = self.inner.with_difficulty_score(f64_range(min, max));
    }

    /// Returns the configured minimum difficulty score, if any.
    pub fn min_difficulty_score(&self) -> Option<f64> {
        self.inner.min_difficulty_score()
    }

    /// Returns the configured maximum difficulty score, if any.
    pub fn max_difficulty_score(&self) -> Option<f64> {
        self.inner.max_difficulty_score()
    }

    /// Sets inclusive `[min, max]` 3BV bounds (`undefined` = unbounded).
    pub fn with_bbbv(&mut self, min: Option<u32>, max: Option<u32>) {
        self.inner = self.inner.with_bbbv(u32_range(min, max));
    }

    /// Returns the configured minimum 3BV bound.
    pub fn min_bbbv(&self) -> u32 {
        self.inner.min_bbbv()
    }

    /// Returns the configured maximum 3BV bound (`u32::MAX` when unbounded).
    pub fn max_bbbv(&self) -> u32 {
        self.inner.max_bbbv()
    }

    /// Configures the [`HuntStrategy`] used when a candidate stalls on a guess.
    pub fn with_strategy(&mut self, strategy: HuntStrategy) {
        self.inner = self.inner.with_strategy(strategy.into());
    }

    /// Returns the configured [`HuntStrategy`].
    pub fn strategy(&self) -> HuntStrategy {
        self.inner.strategy().into()
    }

    /// Picks a random starting cell per candidate with a mine-free 3×3 region (default).
    pub fn with_random_zero_region(&mut self) {
        self.inner = self.inner.with_start(CoreHuntStart::RandomZeroRegion);
    }

    /// Picks a random starting cell per candidate guaranteed to be mine-free.
    pub fn with_random_safe_cell(&mut self) {
        self.inner = self.inner.with_start(CoreHuntStart::RandomSafeCell);
    }

    /// Uses a fixed starting `point` with a mine-free 3×3 neighborhood.
    pub fn with_fixed_zero_region(&mut self, point: &Point) {
        self.inner = self
            .inner
            .with_start_constraint(CoreStartConstraint::ZeroRegion(point.into()));
    }

    /// Uses a fixed starting `point` guaranteed to be mine-free.
    pub fn with_fixed_safe_cell(&mut self, point: &Point) {
        self.inner = self
            .inner
            .with_start_constraint(CoreStartConstraint::SafeCell(point.into()));
    }

    /// Leaves starting mine placement unconstrained (`start()` on [`HuntedBoard`] will be
    /// `undefined`).
    pub fn with_unconstrained_start(&mut self) {
        self.inner = self
            .inner
            .with_start_constraint(CoreStartConstraint::Unconstrained);
    }

    /// Returns the fixed starting coordinate if a fixed `ZeroRegion` or `SafeCell` start is set.
    pub fn fixed_start_point(&self) -> Option<Point> {
        match self.inner.start() {
            CoreHuntStart::Fixed(
                CoreStartConstraint::ZeroRegion(pt) | CoreStartConstraint::SafeCell(pt),
            ) => Some(pt.into()),
            _ => None,
        }
    }

    /// Returns a heuristic estimate of attempts and time required to satisfy these criteria.
    pub fn estimate_for(&self, config: &BoardConfig) -> HuntEstimate {
        HuntEstimate {
            inner: self.inner.estimate_for(config.inner),
        }
    }

    /// Like `estimate_for()`, using a caller-supplied `us_per_cell` speed calibration (e.g. from
    /// `BoardHunter.calibrate()`).
    pub fn estimate_for_with_us_per_cell(
        &self,
        config: &BoardConfig,
        us_per_cell: f64,
    ) -> HuntEstimate {
        HuntEstimate {
            inner: self
                .inner
                .estimate_for_with_us_per_cell(config.inner, us_per_cell),
        }
    }
}

impl Default for HuntCriteria {
    fn default() -> Self {
        Self::new()
    }
}

/// Progress snapshot passed to `on_progress` callbacks during a hunt.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq)]
pub struct HuntProgress {
    /// Candidate boards evaluated so far.
    #[wasm_bindgen(readonly)]
    pub attempts: f64,
    /// Best difficulty score among qualifying boards found so far (`hunt_hardest*`), or
    /// `undefined`.
    #[wasm_bindgen(readonly)]
    pub best_score: Option<f64>,
    /// Difficulty score of the best candidate seen so far (either qualifying or closest
    /// guess-compliant near-miss), or `undefined`.
    #[wasm_bindgen(readonly)]
    pub best_so_far_score: Option<f64>,
    /// Monotonic criteria closeness of [`Self::best_so_far`] (`0.0` when qualifying, smaller
    /// `> 0.0` values are closer near-misses), or `undefined`.
    #[wasm_bindgen(readonly)]
    pub criteria_distance: Option<f64>,
    /// Returns `true` when [`Self::best_so_far`] improved since the previous `on_progress` call.
    #[wasm_bindgen(readonly)]
    pub has_new_best: bool,
    /// Deterministic solver work units consumed so far.
    #[wasm_bindgen(readonly)]
    pub work_used: f64,
    best_so_far: Option<CoreHuntedBoard>,
}

#[wasm_bindgen]
impl HuntProgress {
    /// Returns `true` if a qualifying or near-miss `best_so_far` board has been recorded so far.
    pub fn has_best_so_far(&self) -> bool {
        self.best_so_far.is_some()
    }

    /// Returns a clone of the best [`HuntedBoard`] seen so far, or `undefined`.
    pub fn best_so_far(&self) -> Option<HuntedBoard> {
        self.best_so_far.clone().map(|inner| HuntedBoard { inner })
    }

    /// Moves the best [`HuntedBoard`] seen so far out of this progress snapshot without cloning,
    /// leaving `undefined` on subsequent calls.
    pub fn take_best_so_far(&mut self) -> Option<HuntedBoard> {
        self.best_so_far.take().map(|inner| HuntedBoard { inner })
    }
}

/// Qualifying board returned by [`BoardHunter`].
#[wasm_bindgen]
#[derive(Clone)]
pub struct HuntedBoard {
    inner: CoreHuntedBoard,
}

impl HuntedBoard {
    fn board_ref(&self) -> &CoreBoard {
        self.inner.board()
    }
}

#[wasm_bindgen]
impl HuntedBoard {
    /// Returns a clone of the underlying ground-truth [`Board`].
    pub fn board(&self) -> Board {
        Board {
            inner: self.inner.board().clone(),
        }
    }

    /// Consumes `self` and returns the underlying ground-truth [`Board`] without cloning.
    pub fn into_board(self) -> Board {
        Board {
            inner: self.inner.into_board(),
        }
    }

    /// Dimensions of the generated board.
    pub fn dimensions(&self) -> Dimensions {
        self.inner.dimensions().into()
    }

    /// Number of mines placed on the generated board.
    pub fn mine_count(&self) -> u32 {
        self.inner.mine_count()
    }

    /// Starting cell coordinate to open first, or `undefined` if unconstrained.
    pub fn start(&self) -> Option<Point> {
        self.inner.start().map(Into::into)
    }

    /// Number of candidate boards evaluated to find this board.
    pub fn attempts(&self) -> f64 {
        self.inner.attempts() as f64
    }

    /// Number of guesses required when solving from `start()`.
    pub fn guesses(&self) -> u32 {
        self.inner.guesses()
    }

    /// Per-[`DifficultyLevel`] inference statistics recorded while solving from `start()`.
    pub fn inference_stats(&self) -> InferenceStats {
        (*self.inner.inference_stats()).into()
    }

    /// Composite difficulty score of the board.
    pub fn difficulty_score(&self) -> f64 {
        self.inner.difficulty_score()
    }

    /// Monotonic distance from satisfying all configured [`HuntCriteria`] bounds (`0.0` when
    /// qualifying, `> 0.0` for near-misses where smaller values are closer).
    pub fn criteria_distance(&self) -> f64 {
        self.inner.criteria_distance()
    }

    /// Creates a playable [`Game`] from a clone of this board.
    pub fn to_game(&self) -> Game {
        Game {
            inner: self.inner.to_game(),
        }
    }

    /// Consumes this [`HuntedBoard`] into a playable [`Game`] without cloning.
    pub fn into_game(self) -> Game {
        Game {
            inner: self.inner.into_game(),
        }
    }

    /// Formats the underlying ground-truth board as an ASCII spec string.
    pub fn to_spec(&self) -> String {
        self.inner.to_string()
    }
}

impl_board_read_methods!(HuntedBoard, board_ref);

/// Result of a bounded or progress-monitored [`BoardHunter`] search.
#[wasm_bindgen]
pub struct HuntOutcome {
    inner: CoreHuntOutcome,
}

#[wasm_bindgen]
impl HuntOutcome {
    /// Returns `true` if a qualifying [`HuntedBoard`] was found.
    pub fn has_board(&self) -> bool {
        self.inner.has_board()
    }

    /// Returns a clone of the qualifying [`HuntedBoard`], if one was found.
    pub fn board(&self) -> Option<HuntedBoard> {
        self.inner
            .board()
            .cloned()
            .map(|inner| HuntedBoard { inner })
    }

    /// Moves the qualifying [`HuntedBoard`] out of this [`HuntOutcome`] without invalidating `self`
    /// (safe to call before [`Self::take_best_so_far`], [`Self::attempts`], or `free()`).
    pub fn take_board(&mut self) -> Option<HuntedBoard> {
        self.inner.take_board().map(|inner| HuntedBoard { inner })
    }

    /// Consumes this [`HuntOutcome`] and returns the qualifying [`HuntedBoard`] without cloning.
    ///
    /// **JS warning:** `into_*` consumes `self` unconditionally even when returning `undefined`,
    /// freeing the wrapper pointer. Prefer [`Self::take_board`] unless `self` will not be used
    /// afterwards.
    pub fn into_board(self) -> Option<HuntedBoard> {
        self.inner.into_board().map(|inner| HuntedBoard { inner })
    }

    /// Returns `true` if either [`Self::board`] or a near-miss [`Self::best_so_far`] is present.
    pub fn has_best_so_far(&self) -> bool {
        self.inner.has_best_so_far()
    }

    /// Returns a clone of the best [`HuntedBoard`] found so far: the qualifying [`Self::board`] if
    /// found, or the closest guess-compliant candidate seen before early termination.
    pub fn best_so_far(&self) -> Option<HuntedBoard> {
        self.inner
            .best_so_far()
            .cloned()
            .map(|inner| HuntedBoard { inner })
    }

    /// Moves [`Self::best_so_far`] out of this [`HuntOutcome`] without invalidating remaining
    /// metadata fields (`attempts()`, `was_interrupted()`, `remaining_limits()`, `free()`).
    pub fn take_best_so_far(&mut self) -> Option<HuntedBoard> {
        self.inner
            .take_best_so_far()
            .map(|inner| HuntedBoard { inner })
    }

    /// Consumes this [`HuntOutcome`] and returns [`Self::best_so_far`] without cloning.
    ///
    /// **JS warning:** `into_*` consumes `self` unconditionally even when returning `undefined`.
    /// Prefer [`Self::take_best_so_far`] if you still need to inspect or `free()` this outcome.
    pub fn into_best_so_far(self) -> Option<HuntedBoard> {
        self.inner
            .into_best_so_far()
            .map(|inner| HuntedBoard { inner })
    }

    /// Monotonic [`HuntedBoard::criteria_distance`] of [`Self::best_so_far`], or `undefined`.
    pub fn criteria_distance(&self) -> Option<f64> {
        self.inner.criteria_distance()
    }

    /// Total candidate boards evaluated during this hunt call.
    pub fn attempts(&self) -> f64 {
        self.inner.attempts() as f64
    }

    /// Returns `true` if the hunt stopped due to `max_work`, `max_duration_ms`, or cancellation.
    pub fn was_interrupted(&self) -> bool {
        self.inner.was_interrupted()
    }

    /// Returns remaining work units if `max_work` was configured, or `undefined`.
    pub fn remaining_work(&self) -> Option<f64> {
        self.inner.remaining_work().map(|w| w as f64)
    }

    /// Returns remaining wall-clock duration in milliseconds if `max_duration_ms` was configured.
    pub fn remaining_duration_ms(&self) -> Option<f64> {
        self.inner.remaining_duration().map(duration_to_ms)
    }

    /// Returns [`SolveLimits`] carrying the remaining work and duration budgets.
    pub fn remaining_limits(&self) -> SolveLimits {
        self.inner.remaining_limits().into()
    }
}

/// Reusable board hunter backed by [`CoreBoardHunter`].
#[wasm_bindgen]
pub struct BoardHunter {
    inner: CoreBoardHunter,
}

impl BoardHunter {
    fn run_hunt(
        &mut self,
        limits: &SolveLimits,
        fill_random: Function,
        on_progress: Option<&Function>,
        hardest: bool,
    ) -> Result<HuntOutcome, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        let mut cb = |progress: &CoreHuntProgress| match on_progress {
            Some(f) => call_progress(f, progress),
            None => ControlFlow::Continue(()),
        };
        let outcome = if hardest {
            self.inner
                .hunt_hardest_with_progress(limits.inner, entropy, &mut cb)
        } else {
            self.inner
                .hunt_with_progress(limits.inner, entropy, &mut cb)
        }
        .map_err(to_js_err)?;
        Ok(HuntOutcome { inner: outcome })
    }

    fn run_hunt_seeded(
        &mut self,
        limits: &SolveLimits,
        seed: u32,
        on_progress: Option<&Function>,
        hardest: bool,
    ) -> Result<HuntOutcome, JsError> {
        let mut cb = |progress: &CoreHuntProgress| match on_progress {
            Some(f) => call_progress(f, progress),
            None => ControlFlow::Continue(()),
        };
        let outcome = if hardest {
            self.inner
                .hunt_hardest_with_progress(limits.inner, seed as u64, &mut cb)
        } else {
            self.inner
                .hunt_with_progress(limits.inner, seed as u64, &mut cb)
        }
        .map_err(to_js_err)?;
        Ok(HuntOutcome { inner: outcome })
    }
}

#[wasm_bindgen]
impl BoardHunter {
    /// Creates a new [`BoardHunter`] for `config` matching `criteria`.
    #[wasm_bindgen(constructor)]
    pub fn new(config: &BoardConfig, criteria: &HuntCriteria) -> Result<BoardHunter, JsError> {
        CoreBoardHunter::try_new(config.inner, criteria.inner)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Creates a new [`BoardHunter`] targeting [`HuntCriteria::no_guess`] boards for `config`.
    pub fn no_guess(config: &BoardConfig) -> Result<BoardHunter, JsError> {
        CoreBoardHunter::try_no_guess(config.inner)
            .map(|inner| Self { inner })
            .map_err(to_js_err)
    }

    /// Dimensions of candidate boards.
    pub fn dimensions(&self) -> Dimensions {
        self.inner.dimensions().into()
    }

    /// Board configuration for candidate boards.
    pub fn board_config(&self) -> BoardConfig {
        BoardConfig {
            inner: self.inner.board_config(),
        }
    }

    /// Width of candidate boards in cells.
    pub fn width(&self) -> u32 {
        self.inner.width()
    }

    /// Height of candidate boards in cells.
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    /// Target mine count for candidate boards.
    pub fn mine_count(&self) -> u32 {
        self.inner.mine_count()
    }

    /// Qualification criteria checked for each candidate board.
    pub fn criteria(&self) -> HuntCriteria {
        HuntCriteria {
            inner: self.inner.criteria(),
        }
    }

    /// Updates `mine_count` for future hunts while preserving internal allocations.
    pub fn set_mine_count(&mut self, mine_count: u32) -> Result<(), JsError> {
        self.inner.set_mine_count(mine_count).map_err(to_js_err)
    }

    /// Updates the qualification criteria checked for future hunts.
    pub fn set_criteria(&mut self, criteria: &HuntCriteria) {
        self.inner.set_criteria(criteria.inner);
    }

    /// Returns a heuristic estimate of attempts and duration for this hunter's config & criteria.
    pub fn estimate(&self) -> HuntEstimate {
        HuntEstimate {
            inner: self.inner.estimate(),
        }
    }

    /// Like `estimate()`, using a caller-supplied `us_per_cell` speed calibration (e.g. from
    /// `calibrate()`).
    pub fn estimate_with_us_per_cell(&self, us_per_cell: f64) -> HuntEstimate {
        HuntEstimate {
            inner: self.inner.estimate_with_us_per_cell(us_per_cell),
        }
    }

    /// Runs a brief (~15 ms) benchmark on `board_config()` to measure `us_per_cell` speed for
    /// `estimate_with_us_per_cell()`.
    pub fn calibrate(&mut self) -> f64 {
        self.inner.calibrate()
    }

    /// Searches random boards using `fill_random: (byteCount: number) => Uint8Array` until one
    /// qualifies.
    pub fn hunt(&mut self, fill_random: Function) -> Result<HuntedBoard, JsError> {
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .hunt(entropy)
            .map(|inner| HuntedBoard { inner })
            .map_err(to_js_err)
    }

    /// Hunts deterministically from a `u32` `seed`.
    pub fn hunt_seeded(&mut self, seed: u32) -> Result<HuntedBoard, JsError> {
        self.inner
            .hunt(seed as u64)
            .map(|inner| HuntedBoard { inner })
            .map_err(to_js_err)
    }

    /// Hunts using `fill_random` until a board qualifies or `limits` expire.
    pub fn hunt_with_limits(
        &mut self,
        limits: &SolveLimits,
        fill_random: Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt(limits, fill_random, None, false)
    }

    /// Hunts deterministically from `seed` until a board qualifies or `limits` expire.
    pub fn hunt_with_limits_seeded(
        &mut self,
        limits: &SolveLimits,
        seed: u32,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt_seeded(limits, seed, None, false)
    }

    /// Hunts using `fill_random` until a board qualifies, `limits` expire, or
    /// `on_progress(progress)` returns `false`.
    pub fn hunt_with_progress(
        &mut self,
        limits: &SolveLimits,
        fill_random: Function,
        on_progress: &Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt(limits, fill_random, Some(on_progress), false)
    }

    /// Hunts deterministically from `seed` until a board qualifies, `limits` expire, or
    /// `on_progress(progress)` returns `false`.
    pub fn hunt_with_progress_seeded(
        &mut self,
        limits: &SolveLimits,
        seed: u32,
        on_progress: &Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt_seeded(limits, seed, Some(on_progress), false)
    }

    /// Searches using `fill_random` for up to `max_duration_ms` milliseconds and returns the
    /// highest-scoring qualifying board found.
    pub fn hunt_hardest(
        &mut self,
        max_duration_ms: f64,
        fill_random: Function,
    ) -> Result<HuntOutcome, JsError> {
        let dur = duration_from_ms(max_duration_ms, "max_duration_ms")?;
        let entropy = buffered_entropy_from_js(fill_random);
        self.inner
            .hunt_hardest(dur, entropy)
            .map(|inner| HuntOutcome { inner })
            .map_err(to_js_err)
    }

    /// Searches deterministically from `seed` for up to `max_duration_ms` milliseconds and returns
    /// the highest-scoring qualifying board found.
    pub fn hunt_hardest_seeded(
        &mut self,
        max_duration_ms: f64,
        seed: u32,
    ) -> Result<HuntOutcome, JsError> {
        let dur = duration_from_ms(max_duration_ms, "max_duration_ms")?;
        self.inner
            .hunt_hardest(dur, seed as u64)
            .map(|inner| HuntOutcome { inner })
            .map_err(to_js_err)
    }

    /// Searches using `fill_random` until `limits` expire, returning the highest-scoring
    /// qualifying board found.
    pub fn hunt_hardest_with_limits(
        &mut self,
        limits: &SolveLimits,
        fill_random: Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt(limits, fill_random, None, true)
    }

    /// Searches deterministically from `seed` until `limits` expire, returning the highest-scoring
    /// qualifying board found.
    pub fn hunt_hardest_with_limits_seeded(
        &mut self,
        limits: &SolveLimits,
        seed: u32,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt_seeded(limits, seed, None, true)
    }

    /// Searches using `fill_random` until `limits` expire or `on_progress(progress)` returns
    /// `false`, returning the highest-scoring qualifying board found.
    pub fn hunt_hardest_with_progress(
        &mut self,
        limits: &SolveLimits,
        fill_random: Function,
        on_progress: &Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt(limits, fill_random, Some(on_progress), true)
    }

    /// Searches deterministically from `seed` until `limits` expire or `on_progress(progress)`
    /// returns `false`, returning the highest-scoring qualifying board found.
    pub fn hunt_hardest_with_progress_seeded(
        &mut self,
        limits: &SolveLimits,
        seed: u32,
        on_progress: &Function,
    ) -> Result<HuntOutcome, JsError> {
        self.run_hunt_seeded(limits, seed, Some(on_progress), true)
    }
}
