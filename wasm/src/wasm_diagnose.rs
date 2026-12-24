use minesweeper_solver::{
    DiagnoseOptions as CoreDiagnoseOptions, DiagnosisStatus as CoreDiagnosisStatus,
    InvalidConflict as CoreInvalidConflict, InvalidDiagnosis as CoreInvalidDiagnosis,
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

/// High-level classification returned by `InvalidDiagnosis.status()`.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosisStatus {
    /// No local, partition-level, or global mine-count contradiction exists.
    Valid = 0,
    /// One or more connected frontier components are unsatisfiable; inspect `conflicts()`.
    Contradiction = 1,
    /// Every connected component is individually satisfiable, but no combination of valid
    /// partition mine counts plus exterior unknowns can match `required_mines()`.
    GlobalMineCount = 2,
    /// Work or duration limits expired before satisfiability or MUS minimality could be proven.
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
        match self.inner.status() {
            CoreDiagnosisStatus::GlobalMineCount { required, .. } => Some(required),
            _ => None,
        }
    }

    /// Minimum achievable total mines when `status() == DiagnosisStatus.GlobalMineCount`.
    pub fn min_possible_mines(&self) -> Option<u32> {
        match self.inner.status() {
            CoreDiagnosisStatus::GlobalMineCount { min_possible, .. } => Some(min_possible),
            _ => None,
        }
    }

    /// Maximum achievable total mines when `status() == DiagnosisStatus.GlobalMineCount`.
    pub fn max_possible_mines(&self) -> Option<u32> {
        match self.inner.status() {
            CoreDiagnosisStatus::GlobalMineCount { max_possible, .. } => Some(max_possible),
            _ => None,
        }
    }
}
