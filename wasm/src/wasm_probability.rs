use minesweeper_solver::{
    CellProbability as CoreCellProbability, FrontierCell as CoreFrontierCell,
};
use wasm_bindgen::prelude::*;

use crate::wasm_grid::Point;

/// Calculated mine probability state for a cell on a [`MineField`](crate::MineField).
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellProbability {
    inner: CoreCellProbability,
}

#[wasm_bindgen]
impl CellProbability {
    /// Returns the numeric probability in `0.0..=1.0`, or `undefined` if not calculated.
    pub fn value(&self) -> Option<f64> {
        self.inner.value()
    }

    /// Returns `true` when a numeric probability is available.
    pub fn is_calculated(&self) -> bool {
        self.inner.is_calculated()
    }

    /// Returns `true` when the probability is exact (not density-estimated or interrupted).
    pub fn is_exact(&self) -> bool {
        self.inner.is_exact()
    }
}

impl From<CoreCellProbability> for CellProbability {
    fn from(inner: CoreCellProbability) -> Self {
        Self { inner }
    }
}

/// An un-inferred unknown cell on the active frontier paired with its [`CellProbability`].
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrontierCell {
    inner: CoreFrontierCell,
}

#[wasm_bindgen]
impl FrontierCell {
    /// Board coordinates of the frontier cell.
    pub fn point(&self) -> Point {
        self.inner.point.into()
    }

    /// Calculated mine probability for this cell.
    pub fn probability(&self) -> CellProbability {
        self.inner.probability.into()
    }
}

impl From<CoreFrontierCell> for FrontierCell {
    fn from(inner: CoreFrontierCell) -> Self {
        Self { inner }
    }
}
