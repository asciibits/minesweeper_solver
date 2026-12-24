use minesweeper_solver::{
    BudgetPhase as CoreBudgetPhase, DiagnoseOptions as CoreDiagnoseOptions,
    DiagnosisStatus as CoreDiagnosisStatus, InvalidConflict as CoreInvalidConflict,
    InvalidDiagnosis as CoreInvalidDiagnosis,
};
use wasm_bindgen::prelude::*;

use crate::{wasm_grid::Point, wasm_options::SolveLimits, wasm_utils::duration_from_ms};

/// Configuration for `MineField.diagnose_invalid_with_options()`.
///
/// By default (`include_mines_as_suspect = false`), explicit `Mine` cells are treated as fixed
/// ground truth matching `MineField`'s contract. Set `with_include_mines_as_suspect(true)` in
/// editor/debugging tools where user-entered mines may themselves be incorrect.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DiagnoseOptions {
    pub(crate) inner: CoreDiagnoseOptions,
}

#[wasm_bindgen]
impl DiagnoseOptions {
    /// Creates default diagnostic options (`include_mines_as_suspect = false`, unlimited budget).
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: CoreDiagnoseOptions::new(),
        }
    }

    /// Controls whether explicit `Mine` cells may be removed as suspect constraints during MUS
    /// extraction.
    pub fn with_include_mines_as_suspect(&mut self, include: bool) {
        self.inner = self.inner.with_include_mines_as_suspect(include);
    }

    /// Returns whether explicit `Mine` cells are treated as suspect constraints.
    pub fn include_mines_as_suspect(&self) -> bool {
        self.inner.include_mines_as_suspect()
    }

    /// Applies work and duration limits bounding diagnostic search.
    pub fn with_limits(&mut self, limits: &SolveLimits) {
        self.inner = self.inner.with_limits(limits.inner);
    }

    /// Bounds diagnostic search duration in milliseconds.
    pub fn with_max_duration_ms(&mut self, max_duration_ms: f64) -> Result<(), JsError> {
        let dur = duration_from_ms(max_duration_ms, "max_duration_ms")?;
        self.inner = self.inner.with_max_duration(dur);
        Ok(())
    }
}

/// Pipeline stage where diagnostic limits were exhausted, if any.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetPhase {
    /// All stages completed within the configured limits.
    None = 0,
    /// Limits expired while checking whether a connected component is satisfiable.
    ComponentCheck = 1,
    /// A contradiction was proven, and limits expired while shrinking its conflict set with
    /// QuickXplain (`status()` remains `Contradiction` and the conflict has `is_minimal() ==
    /// false`).
    MusShrinking = 2,
    /// All components were individually satisfiable, and limits expired while computing global
    /// mine-count bounds or verifying reachability.
    GlobalMineCount = 3,
}

/// High-level classification returned by `InvalidDiagnosis.status()`.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosisStatus {
    /// No local, partition-level, or global mine-count contradiction exists.
    Valid = 0,
    /// One or more connected frontier components are unsatisfiable; inspect `conflicts()`.
    ///
    /// If limits expired during QuickXplain shrinking, `status()` remains `Contradiction`,
    /// `budget_phase()` reports `BudgetPhase.MusShrinking`, and the affected conflict has
    /// `is_minimal() == false`.
    Contradiction = 1,
    /// Every connected component is individually satisfiable, but no combination of valid
    /// partition mine counts plus exterior unknowns can match `required_mines()`.
    GlobalMineCount = 2,
    /// Work or duration limits expired before any contradiction was proven.
    BudgetExhausted = 3,
}

/// A single isolated contradiction inside one connected frontier component.
///
/// # Subtle Cases
/// - **Non-uniqueness:** A component can admit multiple valid MUS sets; QuickXplain returns one.
/// - **Multiple conflicts in one component:** At most one MUS is returned per unsatisfiable
///   component. Re-run diagnosis after fixing/clearing a cell in `clues()` to uncover any remaining
///   overlapping conflicts.
/// - **Partial results on budget exhaustion:** If `is_minimal()` is `false`, `clues()` is still
///   unsatisfiable, but may contain extra cells because shrinking stopped early.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidConflict {
    inner: CoreInvalidConflict,
}

#[wasm_bindgen]
impl InvalidConflict {
    /// Conflicting clue coordinates (plus suspect `Mine` cells when
    /// `include_mines_as_suspect` is `true`). When `is_minimal()` is `true`, modifying or clearing
    /// any single cell in `clues()` resolves this contradiction.
    pub fn clues(&self) -> Vec<Point> {
        self.inner.clues().iter().copied().map(Into::into).collect()
    }

    /// Subset of `clues()` that are explicit `Mine` cells (non-empty only when
    /// `include_mines_as_suspect` is `true`).
    pub fn suspect_mines(&self) -> Vec<Point> {
        self.inner
            .suspect_mines()
            .iter()
            .copied()
            .map(Into::into)
            .collect()
    }

    /// Cell coordinates where basic unit propagation directly collided, when available.
    pub fn witness_cells(&self) -> Vec<Point> {
        self.inner
            .witness_cells()
            .iter()
            .copied()
            .map(Into::into)
            .collect()
    }

    /// Returns `true` when `clues()` was proven strictly minimal within budget.
    pub fn is_minimal(&self) -> bool {
        self.inner.is_minimal()
    }

    /// Returns `true` if clearing all cells in `clues()` still leaves a *disjoint* conflict in
    /// the same connected component.
    pub fn has_additional_conflicts(&self) -> bool {
        self.inner.has_additional_conflicts()
    }
}

/// Diagnostic report returned by `MineField.diagnose_invalid*()`.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidDiagnosis {
    inner: CoreInvalidDiagnosis,
}

impl From<CoreInvalidDiagnosis> for InvalidDiagnosis {
    fn from(inner: CoreInvalidDiagnosis) -> Self {
        Self { inner }
    }
}

#[wasm_bindgen]
impl InvalidDiagnosis {
    /// Overall diagnostic status.
    pub fn status(&self) -> DiagnosisStatus {
        match self.inner.status() {
            CoreDiagnosisStatus::Valid => DiagnosisStatus::Valid,
            CoreDiagnosisStatus::Contradiction => DiagnosisStatus::Contradiction,
            CoreDiagnosisStatus::GlobalMineCount { .. } => DiagnosisStatus::GlobalMineCount,
            CoreDiagnosisStatus::BudgetExhausted => DiagnosisStatus::BudgetExhausted,
        }
    }

    /// Returns `true` when no contradiction was found.
    pub fn is_valid(&self) -> bool {
        self.inner.is_valid()
    }

    /// Isolated conflicts (one per unsatisfiable connected component).
    pub fn conflicts(&self) -> Vec<InvalidConflict> {
        self.inner
            .conflicts()
            .iter()
            .cloned()
            .map(|inner| InvalidConflict { inner })
            .collect()
    }

    /// Configured total mine count when `status() == DiagnosisStatus.GlobalMineCount`.
    pub fn required_mines(&self) -> Option<u32> {
        self.inner.required_mines()
    }

    /// Minimum achievable total mines when available (populated for both
    /// `DiagnosisStatus.Valid` and `DiagnosisStatus.GlobalMineCount`).
    pub fn min_possible_mines(&self) -> Option<u32> {
        self.inner.min_possible_mines()
    }

    /// Maximum achievable total mines when available (populated for both
    /// `DiagnosisStatus.Valid` and `DiagnosisStatus.GlobalMineCount`).
    pub fn max_possible_mines(&self) -> Option<u32> {
        self.inner.max_possible_mines()
    }

    /// Pipeline stage where work or duration limits expired, or `BudgetPhase.None`.
    pub fn budget_phase(&self) -> BudgetPhase {
        match self.inner.budget_phase() {
            CoreBudgetPhase::None => BudgetPhase::None,
            CoreBudgetPhase::ComponentCheck => BudgetPhase::ComponentCheck,
            CoreBudgetPhase::MusShrinking => BudgetPhase::MusShrinking,
            CoreBudgetPhase::GlobalMineCount => BudgetPhase::GlobalMineCount,
        }
    }

    /// Returns `true` if any stage hit its configured work or duration limit.
    pub fn timed_out(&self) -> bool {
        self.inner.timed_out()
    }
}
