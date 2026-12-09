use minesweeper_solver::{
    BoardConfig as CoreBoardConfig, Dimensions as CoreDimensions, Point as CorePoint,
};
use wasm_bindgen::prelude::*;

/// 2D integer grid coordinate `(x, y)` with `(0, 0)` at the top-left corner.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Point {
    /// Zero-based column index from the left edge.
    pub x: u32,
    /// Zero-based row index from the top edge.
    pub y: u32,
}

#[wasm_bindgen]
impl Point {
    /// Creates a new [`Point`] at `(x, y)`.
    #[wasm_bindgen(constructor)]
    pub fn new(x: u32, y: u32) -> Self {
        Self { x, y }
    }

    /// Formats the point as `(x, y)`.
    pub fn to_string(&self) -> String {
        CorePoint::from(*self).to_string()
    }
}

impl From<CorePoint> for Point {
    fn from(pt: CorePoint) -> Self {
        Self { x: pt.x, y: pt.y }
    }
}

impl From<Point> for CorePoint {
    fn from(pt: Point) -> Self {
        Self::new(pt.x, pt.y)
    }
}

impl From<&Point> for CorePoint {
    fn from(pt: &Point) -> Self {
        Self::new(pt.x, pt.y)
    }
}

/// Width and height of a Minesweeper grid.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimensions {
    /// Grid width in cells.
    pub width: u32,
    /// Grid height in cells.
    pub height: u32,
}

#[wasm_bindgen]
impl Dimensions {
    /// Standard Beginner grid dimensions (`9×9`).
    pub fn beginner() -> Self {
        CoreDimensions::BEGINNER.into()
    }

    /// Standard Intermediate grid dimensions (`16×16`).
    pub fn intermediate() -> Self {
        CoreDimensions::INTERMEDIATE.into()
    }

    /// Standard Expert grid dimensions (`30×16`).
    pub fn expert() -> Self {
        CoreDimensions::EXPERT.into()
    }

    /// Generic Large grid dimensions (`100×100`).
    pub fn large() -> Self {
        CoreDimensions::LARGE.into()
    }

    /// Creates a new [`Dimensions`] with the given `width` and `height`.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Returns the total number of cells (`width * height`).
    pub fn area(&self) -> u32 {
        CoreDimensions::from(*self).area()
    }

    /// Returns the grid perimeter (`(width + height) * 2`).
    pub fn perimeter(&self) -> u32 {
        CoreDimensions::from(*self).perimeter()
    }

    /// Returns `true` if `point` lies within `0..width` and `0..height`.
    pub fn contains(&self, point: &Point) -> bool {
        CoreDimensions::from(*self).contains(point.into())
    }

    /// Returns all coordinates in row-major order.
    pub fn points(&self) -> Vec<Point> {
        CoreDimensions::from(*self)
            .points()
            .map(Into::into)
            .collect()
    }

    /// Formats the dimensions as `<width> x <height>`.
    pub fn to_string(&self) -> String {
        CoreDimensions::from(*self).to_string()
    }
}

impl From<CoreDimensions> for Dimensions {
    fn from(d: CoreDimensions) -> Self {
        Self {
            width: d.width,
            height: d.height,
        }
    }
}

impl From<Dimensions> for CoreDimensions {
    fn from(d: Dimensions) -> Self {
        Self::new(d.width, d.height)
    }
}

impl From<&Dimensions> for CoreDimensions {
    fn from(d: &Dimensions) -> Self {
        Self::new(d.width, d.height)
    }
}

/// Grid dimensions and total mine count for a Minesweeper board.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoardConfig {
    pub(crate) inner: CoreBoardConfig,
}

#[wasm_bindgen]
impl BoardConfig {
    /// Standard Beginner board (`9×9`, `10` mines).
    pub fn beginner() -> Self {
        Self {
            inner: CoreBoardConfig::BEGINNER,
        }
    }

    /// Standard Intermediate board (`16×16`, `40` mines).
    pub fn intermediate() -> Self {
        Self {
            inner: CoreBoardConfig::INTERMEDIATE,
        }
    }

    /// Standard Expert board (`30×16`, `99` mines).
    pub fn expert() -> Self {
        Self {
            inner: CoreBoardConfig::EXPERT,
        }
    }

    /// Generic Large board (`100×100`, `1700` mines).
    pub fn large() -> Self {
        Self {
            inner: CoreBoardConfig::LARGE,
        }
    }

    /// Creates a new [`BoardConfig`] from `width`, `height`, and `mine_count`.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, mine_count: u32) -> Self {
        Self {
            inner: CoreBoardConfig::new(width, height, mine_count),
        }
    }

    /// Creates a new [`BoardConfig`] from [`Dimensions`] and `mine_count`.
    pub fn from_dimensions(dimensions: &Dimensions, mine_count: u32) -> Self {
        Self {
            inner: CoreBoardConfig::from_dimensions(dimensions.into(), mine_count),
        }
    }

    /// Returns the grid dimensions.
    pub fn dimensions(&self) -> Dimensions {
        self.inner.dimensions().into()
    }

    /// Returns the grid width in cells.
    pub fn width(&self) -> u32 {
        self.inner.width()
    }

    /// Returns the grid height in cells.
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    /// Returns the grid area.
    pub fn area(&self) -> u32 {
        self.inner.area()
    }

    /// Returns the total number of mines.
    pub fn mine_count(&self) -> u32 {
        self.inner.mine_count()
    }

    /// Formats the config as `<width> x <height>/<mines>`.
    pub fn to_string(&self) -> String {
        self.inner.to_string()
    }
}
