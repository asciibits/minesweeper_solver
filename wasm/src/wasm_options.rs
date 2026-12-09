use minesweeper_solver::{
    SolveDepth as CoreSolveDepth, SolveLimits as CoreSolveLimits, SolveOptions as CoreSolveOptions,
    SolveOutcome as CoreSolveOutcome,
};
use wasm_bindgen::prelude::*;

use crate::{
    wasm_cell::LevelGranularity,
    wasm_utils::{duration_from_ms, duration_to_ms, work_from_f64},
};

/// Maximum algorithmic pass depth for [`MineField::solve_with_options`](crate::MineField::solve_with_options).
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveDepth {
    /// Single-clue neighbor reductions (`Basic`) only.
    Basic = 1,
    /// Single-clue (`Basic`) and overlapping two-clue (`Pair`) reductions.
    Pair = 2,
    /// Exhaustive frontier partition solving and global `mine_count` deductions (default).
    Complete = 3,
}

impl From<CoreSolveDepth> for SolveDepth {
    fn from(d: CoreSolveDepth) -> Self {
        match d {
            CoreSolveDepth::Basic => Self::Basic,
            CoreSolveDepth::Pair => Self::Pair,
            CoreSolveDepth::Complete => Self::Complete,
            _ => Self::Complete,
        }
    }
}

impl From<SolveDepth> for CoreSolveDepth {
    fn from(d: SolveDepth) -> Self {
        match d {
            SolveDepth::Basic => Self::Basic,
            SolveDepth::Pair => Self::Pair,
            SolveDepth::Complete => Self::Complete,
        }
    }
}

/// Deterministic work and wall-clock duration limits for bounded
/// [`BoardHunter`](crate::BoardHunter) or [`MineField`](crate::MineField) operations.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SolveLimits {
    pub(crate) inner: CoreSolveLimits,
}

#[wasm_bindgen]
impl SolveLimits {
    /// Creates an unbounded [`SolveLimits`] with no work or duration limit.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: CoreSolveLimits::new(),
        }
    }

    /// Caps deterministic work units consumed by the operation.
    pub fn with_max_work(&mut self, max_work: f64) -> Result<(), JsError> {
        let work = work_from_f64(max_work)?;
        self.inner = self.inner.with_max_work(work);
        Ok(())
    }

    /// Caps wall-clock duration in milliseconds for the operation.
    pub fn with_max_duration_ms(&mut self, max_duration_ms: f64) -> Result<(), JsError> {
        let dur = duration_from_ms(max_duration_ms, "max_duration_ms")?;
        self.inner = self.inner.with_max_duration(dur);
        Ok(())
    }

    /// Returns the configured work-unit cap, if any.
    pub fn max_work(&self) -> Option<f64> {
        self.inner.max_work().map(|w| w as f64)
    }

    /// Returns the configured wall-clock duration cap in milliseconds, if any.
    pub fn max_duration_ms(&self) -> Option<f64> {
        self.inner.max_duration().map(duration_to_ms)
    }
}

impl From<CoreSolveLimits> for SolveLimits {
    fn from(inner: CoreSolveLimits) -> Self {
        Self { inner }
    }
}

/// Execution options governing solver depth, early exit, difficulty attribution, and budgets.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveOptions {
    pub(crate) inner: CoreSolveOptions,
}

#[wasm_bindgen]
impl SolveOptions {
    /// Creates default options (`Complete`, no budget limits, `return_early = false`, `Fast`).
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: CoreSolveOptions::new(),
        }
    }

    /// Limits [`MineField::solve_with_options`](crate::MineField::solve_with_options) to at most
    /// `depth`.
    pub fn with_solve_depth(&mut self, depth: SolveDepth) {
        self.inner = self.inner.with_solve_depth(depth.into());
    }

    /// When `true`, skips higher passes once a safe cell is available after `Basic`.
    pub fn with_return_early(&mut self, return_early: bool) {
        self.inner = self.inner.with_return_early(return_early);
    }

    /// Limits solver execution to at most `work` deterministic work units.
    pub fn with_max_work(&mut self, work: f64) -> Result<(), JsError> {
        let work = work_from_f64(work)?;
        self.inner = self.inner.with_max_work(work);
        Ok(())
    }

    /// Limits solver execution to approximately `duration_ms` milliseconds of wall-clock time.
    pub fn with_max_duration_ms(&mut self, duration_ms: f64) -> Result<(), JsError> {
        let dur = duration_from_ms(duration_ms, "duration_ms")?;
        self.inner = self.inner.with_max_duration(dur);
        Ok(())
    }

    /// Sets the [`DifficultyLevel`](crate::DifficultyLevel) attribution granularity.
    pub fn with_level_granularity(&mut self, granularity: LevelGranularity) {
        self.inner = self.inner.with_level_granularity(granularity.into());
    }

    /// Sets the prior mine density (clamped to `0.0..=1.0`, default `0.20`).
    pub fn with_fallback_density(&mut self, density: f64) {
        self.inner = self.inner.with_fallback_density(density);
    }

    /// Returns the configured maximum [`SolveDepth`].
    pub fn solve_depth(&self) -> SolveDepth {
        self.inner.solve_depth().into()
    }

    /// Returns whether early exit on the first safe cell is enabled.
    pub fn return_early(&self) -> bool {
        self.inner.return_early()
    }

    /// Returns the configured work-unit cap, if any.
    pub fn max_work(&self) -> Option<f64> {
        self.inner.max_work().map(|w| w as f64)
    }

    /// Returns the configured wall-clock duration cap in milliseconds, if any.
    pub fn max_duration_ms(&self) -> Option<f64> {
        self.inner.max_duration().map(duration_to_ms)
    }

    /// Returns the configured difficulty-attribution granularity.
    pub fn level_granularity(&self) -> LevelGranularity {
        self.inner.level_granularity().into()
    }

    /// Returns the fallback mine density prior.
    pub fn fallback_density(&self) -> f64 {
        self.inner.fallback_density()
    }

    /// Extracts the work and duration limits into a [`SolveLimits`].
    pub fn limits(&self) -> SolveLimits {
        self.inner.limits().into()
    }
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Completion summary and remaining budget returned by
/// [`MineField::solve_with_options`](crate::MineField::solve_with_options) and
/// [`MineField::calculate_probabilities_with_options`](crate::MineField::calculate_probabilities_with_options).
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveOutcome {
    pub(crate) inner: CoreSolveOutcome,
}

#[wasm_bindgen]
impl SolveOutcome {
    /// Returns `true` if all requested work completed without interruption or oversized skips.
    pub fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }

    /// Returns `true` if solving stopped early because `max_work` or `max_duration_ms` expired.
    pub fn was_interrupted(&self) -> bool {
        self.inner.was_interrupted()
    }

    /// Returns `true` if at least one active frontier region exceeded size limits and was skipped.
    pub fn has_skipped_too_large(&self) -> bool {
        self.inner.has_skipped_too_large()
    }

    /// Returns `true` if at least one safe cell is currently known.
    pub fn has_safe_cell(&self) -> bool {
        self.inner.has_safe_cell()
    }

    /// Returns remaining work units if `max_work` was set, or `undefined`.
    pub fn remaining_work(&self) -> Option<f64> {
        self.inner.remaining_work().map(|w| w as f64)
    }

    /// Returns remaining wall-clock duration in milliseconds if `max_duration_ms` was set.
    pub fn remaining_duration_ms(&self) -> Option<f64> {
        self.inner.remaining_duration().map(duration_to_ms)
    }

    /// Returns [`SolveOptions`] carrying the remaining budgets for reuse on a subsequent call.
    pub fn remaining_options(&self) -> SolveOptions {
        SolveOptions {
            inner: self.inner.remaining_options(),
        }
    }
}
