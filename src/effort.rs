//! Centralized difficulty-score effort weights and pattern modifiers.
//!
//! All integer effort weights are expressed in hundredths of a score unit. Scores normalize raw
//! wave effort by `SQRT_DIVISOR_SCALE * sqrt(playable_cells)` (`20.0 * sqrt(playable_cells)`),
//! keeping difficulty scores consistent across board sizes from Beginner (`9×9`) to Large
//! (`30×24+`). Keeping weights and normalization in one place makes score tuning straightforward
//! across the solver, [`InferenceStats`](crate::InferenceStats), and
//! [`hunt_estimate`](crate::hunt_estimate).

use crate::{
    DifficultyLevel,
    cell::Cell,
    grid::{BitBoard, BitBoardIdx},
};

// ---------------------------------------------------------------------------
// Base wave efforts by DifficultyLevel (hundredths)
// ---------------------------------------------------------------------------

pub(crate) const BASIC_BASE: u64 = 0;
pub(crate) const PAIR_BASE: u64 = 100;
pub(crate) const ENDGAME_MINE_COUNT_BASE: u64 = 200;
pub(crate) const TRIPLE_LINEAR_BASE: u64 = 350;
pub(crate) const TRIPLE_COUPLED_BASE: u64 = 450;
pub(crate) const CONTRADICTION_BASE: u64 = 700;
pub(crate) const MINE_COUNT_BASE: u64 = 500;
pub(crate) const COMPLEX_BASE: u64 = 1200;

/// Blended base effort assigned to non-`Basic`/`Pair` waves under `LevelGranularity::Fast`.
pub(crate) const FAST_COMPLEX_BASE: u64 = 450;

// ---------------------------------------------------------------------------
// Pair sub-pattern modifiers and thresholds (additive on top of PAIR_BASE)
// ---------------------------------------------------------------------------

/// Extra effort when either clue in a `Pair` is reduced by at least one known/inferred mine.
pub(crate) const PAIR_REDUCED_BONUS: u64 = 35;

/// Geometry bonus for holes (`opened().len() >= PAIR_HOLE_MIN_OPENED`) or distance-2 pairs
/// (`|dx| == 2 || |dy| == 2`).
pub(crate) const PAIR_HOLE_BONUS: u64 = 65;

/// Geometry bonus for diagonal triangle pairs (`|dx| == 1 && |dy| == 1`), e.g. `T1`–`T4`.
pub(crate) const PAIR_TRIANGLE_BONUS: u64 = 55;

/// Geometry bonus for corner-anchored or non-collinear `Pair` patterns.
pub(crate) const PAIR_CORNER_BONUS: u64 = 35;

/// Minimum opened neighbors around a deduced target cell for it to qualify as a hole pattern.
pub(crate) const PAIR_HOLE_MIN_OPENED: u8 = 5;

/// Minimum wall neighbors around either clue in a `Pair` to classify as corner-anchored.
pub(crate) const PAIR_CORNER_MIN_WALLS: u8 = 5;

// ---------------------------------------------------------------------------
// TripleLinear sub-pattern modifiers (additive on top of TRIPLE_LINEAR_BASE)
// ---------------------------------------------------------------------------

/// Extra effort when any clue in a `TripleLinear` pattern touches a known/inferred mine.
pub(crate) const TRIPLE_LINEAR_REDUCED_BONUS: u64 = 125;

/// Extra effort when the sibling clues in `TripleLinear` are non-collinear around the hub
/// (e.g., T-patterns).
pub(crate) const TRIPLE_LINEAR_NON_COLLINEAR_BONUS: u64 = 200;

// ---------------------------------------------------------------------------
// Multi-cell dependency chain modifiers (TripleCoupled, Contradiction, MineCount, Complex)
// ---------------------------------------------------------------------------

/// Minimum resolved cells in a single wave before chain bonuses begin accruing.
pub(crate) const CHAIN_CELL_THRESHOLD: usize = 2;

/// Maximum extra resolved cells (beyond [`CHAIN_CELL_THRESHOLD`]) counted toward a wave bonus.
pub(crate) const CHAIN_MAX_EXTRA_CELLS: usize = 10;

/// Bonus hundredths added per extra resolved cell in a multi-cell dependency wave.
pub(crate) const CHAIN_CELL_BONUS: u64 = 100;

/// Multiplier on `sqrt(playable_cells)` used to normalize raw `effort_hundredths` into
/// [`InferenceStats::difficulty_score`](crate::InferenceStats::difficulty_score).
///
/// Anchored so Expert (`30×16/99`) aligns `0..=2 / 2..=6 / 6..=10 / 10..=16 / >= 16` with
/// empirical percentiles (`P50 ≈ 2.0`, `P95 ≈ 5.9`, `P99 ≈ 8.4`, `P99.99 ≈ 16.4`, `P99.999 ≈ 20`).
pub(crate) const SQRT_DIVISOR_SCALE: f64 = 20.0;

/// Maximum normalized [`InferenceStats::difficulty_score`](crate::InferenceStats::difficulty_score)
/// contribution credited to a single [`DifficultyLevel`] (capping repetitive low/mid-tier
/// density).
#[inline]
pub(crate) const fn level_score_cap(level: DifficultyLevel) -> f64 {
    match level {
        DifficultyLevel::Basic => 0.0,
        DifficultyLevel::Pair => 6.0,
        DifficultyLevel::EndgameMineCount => 2.0,
        DifficultyLevel::TripleLinear => 8.0,
        DifficultyLevel::TripleCoupled => 16.0,
        DifficultyLevel::Contradiction => 18.0,
        DifficultyLevel::MineCount => 8.0,
        DifficultyLevel::Complex => f64::INFINITY,
    }
}

/// Normalizes a raw `effort_hundredths` value by `SQRT_DIVISOR_SCALE * sqrt(playable_cells)`
/// without per-level caps.
#[inline]
pub(crate) fn raw_difficulty_score(effort_hundredths: u64, playable_cells: u32) -> f64 {
    let denom = SQRT_DIVISOR_SCALE * (playable_cells.max(1) as f64).sqrt();
    effort_hundredths as f64 / denom
}

/// Normalizes per-level wave `effort_by_level` by `SQRT_DIVISOR_SCALE * sqrt(playable_cells)`,
/// smoothly saturating each [`DifficultyLevel`]'s contribution toward [`level_score_cap`] via
/// `cap * raw / (cap + raw)`.
#[inline]
pub(crate) fn difficulty_score(
    effort_by_level: &[u64; DifficultyLevel::COUNT],
    playable_cells: u32,
) -> f64 {
    let denom = SQRT_DIVISOR_SCALE * (playable_cells.max(1) as f64).sqrt();
    let mut total = 0.0;
    for level in DifficultyLevel::ALL {
        let raw = effort_by_level[level.index()] as f64 / denom;
        let cap = level_score_cap(level);
        total += if cap.is_finite() {
            if raw <= 0.0 {
                0.0
            } else {
                cap * raw / (cap + raw)
            }
        } else {
            raw
        };
    }
    total
}

/// Returns the default base wave effort (in hundredths) for `level`.
#[inline]
pub(crate) const fn base_wave_effort(level: DifficultyLevel) -> u64 {
    match level {
        DifficultyLevel::Basic => BASIC_BASE,
        DifficultyLevel::Pair => PAIR_BASE,
        DifficultyLevel::EndgameMineCount => ENDGAME_MINE_COUNT_BASE,
        DifficultyLevel::TripleLinear => TRIPLE_LINEAR_BASE,
        DifficultyLevel::TripleCoupled => TRIPLE_COUPLED_BASE,
        DifficultyLevel::Contradiction => CONTRADICTION_BASE,
        DifficultyLevel::MineCount => MINE_COUNT_BASE,
        DifficultyLevel::Complex => COMPLEX_BASE,
    }
}

/// Returns `true` if a deduced cell sits inside an opened-frontier cavity / hole.
#[inline]
pub(crate) fn is_hole_target(cell: Cell) -> bool {
    cell.neighbors.opened().len() >= PAIR_HOLE_MIN_OPENED
}

/// Computes human-effort score (in hundredths) for a `Pair` deduction between `cell` and
/// `sibling`.
#[inline]
pub(crate) fn pair_pattern_effort(
    cell: Cell,
    sibling: Cell,
    sibling_grid_idx: BitBoardIdx,
    u_a: BitBoard,
    u_b: BitBoard,
    has_hole_target: bool,
) -> u64 {
    let mut effort = PAIR_BASE;
    if !cell.neighbors.mines().is_empty() || !sibling.neighbors.mines().is_empty() {
        effort += PAIR_REDUCED_BONUS;
    }
    let (dx, dy) = sibling_grid_idx.center_delta();
    let geometry_bonus = if has_hole_target || dx.abs() == 2 || dy.abs() == 2 {
        PAIR_HOLE_BONUS
    } else if dx.abs() == 1 && dy.abs() == 1 {
        PAIR_TRIANGLE_BONUS
    } else if cell.neighbors.walls().len() >= PAIR_CORNER_MIN_WALLS
        || sibling.neighbors.walls().len() >= PAIR_CORNER_MIN_WALLS
        || !(u_a | u_b).is_axis_collinear()
    {
        PAIR_CORNER_BONUS
    } else {
        0
    };
    effort + geometry_bonus
}

/// Computes human-effort score (in hundredths) for a `TripleLinear` deduction around `c_cell`
/// with siblings `s1_cell` and `s2_cell`.
#[inline]
pub(crate) fn triple_linear_pattern_effort(
    c_cell: Cell,
    s1_cell: Cell,
    s2_cell: Cell,
    s1_grid_idx: BitBoardIdx,
    s2_grid_idx: BitBoardIdx,
) -> u64 {
    let mut effort = TRIPLE_LINEAR_BASE;
    if !c_cell.neighbors.mines().is_empty()
        || !s1_cell.neighbors.mines().is_empty()
        || !s2_cell.neighbors.mines().is_empty()
    {
        effort += TRIPLE_LINEAR_REDUCED_BONUS;
    }
    let (dx1, dy1) = s1_grid_idx.center_delta();
    let (dx2, dy2) = s2_grid_idx.center_delta();
    if dx1 * dy2 != dy1 * dx2 {
        effort += TRIPLE_LINEAR_NON_COLLINEAR_BONUS;
    }
    effort
}

/// Returns the extra effort bonus (in hundredths) for resolving `committed_count` cells in one
/// multi-cell wave.
#[inline]
pub(crate) fn chain_effort_bonus(committed_count: usize) -> u64 {
    (committed_count
        .saturating_sub(CHAIN_CELL_THRESHOLD)
        .min(CHAIN_MAX_EXTRA_CELLS) as u64)
        * CHAIN_CELL_BONUS
}

/// Combines a wave's pattern effort with any multi-cell dependency chain bonus applicable to
/// `level`.
#[inline]
pub(crate) fn wave_effort(
    level: DifficultyLevel,
    max_pattern_effort: u64,
    committed_count: usize,
) -> u64 {
    if matches!(
        level,
        DifficultyLevel::TripleCoupled
            | DifficultyLevel::Contradiction
            | DifficultyLevel::MineCount
            | DifficultyLevel::Complex
    ) {
        max_pattern_effort + chain_effort_bonus(committed_count)
    } else {
        max_pattern_effort
    }
}
