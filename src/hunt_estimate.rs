//! Pre-flight search-effort estimation for [`BoardHunter`] and [`HuntCriteria`].
//!
//! Uses empirical baseline curves calibrated from random no-guess sampling to approximate the
//! expected number of candidate boards and release-build wall-clock time needed to satisfy a
//! [`HuntCriteria`] configuration.
//!
//! To recalibrate or re-validate after changing [`effort`](crate::effort) weights or solver
//! rules, see `examples/recalibrate_hunt_estimate.rs` (`--fit` / `--expert-tail`) and
//! `examples/validate_hunt_estimate.rs`.

use std::{
    fmt::{self, Display, Formatter},
    time::Duration,
};

use crate::{BoardConfig, DifficultyLevel, HuntCriteria, LevelGranularity, effort};

/// Reference calibration anchors measured across Beginner (`9×9/10`), Intermediate
/// (`16×16/40`), Expert (`30×16/99`), and Dense Expert (`30×16/120`, 25%) with
/// [`LevelGranularity::Detailed`].
///
/// Order of rates matches `DifficultyLevel::index()`:
/// `[Basic, Pair, EndgameMineCount, TripleLinear, TripleCoupled, MineCount, Contradiction,
/// Complex]`.
#[derive(Clone, Copy)]
struct CalibrationPoint {
    density: f64,
    wave_rates: [f64; DifficultyLevel::COUNT],
}

const CALIBRATION: [CalibrationPoint; 4] = [
    // Beginner: 9x9/10 (playable=72, density=0.1235, ng=89.87%)
    CalibrationPoint {
        density: 10.0 / 81.0,
        wave_rates: [
            4.2897,   // Basic
            1.0431,   // Pair (single-cell easiest_hint steps)
            0.0089,   // EndgameMineCount
            0.0035,   // TripleLinear
            0.00002,  // TripleCoupled (rare prior)
            0.0680,   // MineCount
            0.0002,   // Contradiction
            0.000005, // Complex (rare prior)
        ],
    },
    // Intermediate: 16x16/40 (playable=247, density=0.15625, ng=70.04%)
    CalibrationPoint {
        density: 40.0 / 256.0,
        wave_rates: [
            11.3129, // Basic
            2.8403,  // Pair
            0.0296,  // EndgameMineCount
            0.0176,  // TripleLinear
            0.00004, // TripleCoupled (rare prior)
            0.1411,  // MineCount
            0.0018,  // Contradiction
            0.00004, // Complex
        ],
    },
    // Expert: 30x16/99 (playable=471, density=0.20625, ng=15.14%)
    CalibrationPoint {
        density: 99.0 / 480.0,
        wave_rates: [
            32.8392,  // Basic
            15.0469,  // Pair
            0.1061,   // EndgameMineCount
            0.1358,   // TripleLinear
            0.00033,  // TripleCoupled
            0.3667,   // MineCount
            0.0077,   // Contradiction
            0.000133, // Complex
        ],
    },
    // Dense Expert: 30x16/120 (playable=471, density=0.2500, ng=0.330%)
    CalibrationPoint {
        density: 120.0 / 480.0,
        wave_rates: [
            46.7970,  // Basic
            28.0524,  // Pair
            0.2486,   // EndgameMineCount
            0.3484,   // TripleLinear
            0.000355, // TripleCoupled
            0.6739,   // MineCount
            0.0213,   // Contradiction
            0.000355, // Complex
        ],
    },
];

const REFERENCE_AREAS: [f64; 4] = [81.0, 256.0, 480.0, 480.0];

/// Sublinear area-scaling exponents per `DifficultyLevel` (matching empirical scaling across
/// `81 -> 256 -> 480 -> 720 -> 2500` cells: `Basic`/`Pair` grow with frontier length `~A^0.75`,
/// `Triple`/`Contradiction`/`Complex` grow as `~A^0.50`, `MineCount` grows weakly as `~A^0.34`,
/// and `EndgameMineCount` is at most once per board).
const LEVEL_AREA_EXPONENTS: [f64; DifficultyLevel::COUNT] = [
    0.78, // Basic
    0.73, // Pair
    0.22, // EndgameMineCount
    0.45, // TripleLinear
    0.50, // TripleCoupled
    0.34, // MineCount
    0.40, // Contradiction
    0.50, // Complex
];

/// Approximate expected hunt effort returned by
/// [`BoardHunter::estimate`](crate::BoardHunter::estimate) and [`HuntCriteria::estimate_for`].
///
/// # Limitations
/// - **Heuristic approximation:** Calibrated against standard `9×9/10`, `16×16/40`, and `30×16/99`
///   distributions and interpolated by area and mine density; custom dimensions or extreme
///   densities are approximate.
/// - **Independence assumption:** Treats per-[`DifficultyLevel`] bounds as independent, which can
///   slightly overestimate attempts when multiple hard tiers co-occur or underestimate when bounds
///   conflict (e.g., high `difficulty_score` combined with `Pair` capped at `0`).
/// - **Geometric variance:** Even an accurate mean `N` has standard deviation `≈ N` across
///   individual seeds (10% of runs exceed `~2.3 * N` attempts).
/// - **Release-mode timing:** `expected_duration` assumes release optimization (`--release`);
///   unoptimized debug builds are substantially slower.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HuntEstimate {
    expected_attempts: f64,
    expected_duration: Option<Duration>,
    pass_probability: f64,
}

impl HuntEstimate {
    /// Estimated mean number of candidate boards that must be evaluated before one qualifies
    /// (`1.0 / pass_probability`, or `f64::INFINITY` when `pass_probability == 0.0`).
    #[inline]
    pub const fn expected_attempts(&self) -> f64 {
        self.expected_attempts
    }

    /// Rough wall-clock duration estimate assuming release optimization (`--release`), or `None`
    /// if the criteria appear unsatisfiable or overflow [`Duration`].
    #[inline]
    pub const fn expected_duration(&self) -> Option<Duration> {
        self.expected_duration
    }

    /// Estimated probability in `[0.0, 1.0]` that a single randomly sampled board satisfies the
    /// configured criteria.
    #[inline]
    pub const fn pass_probability(&self) -> f64 {
        self.pass_probability
    }
}

impl Display for HuntEstimate {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if !self.expected_attempts.is_finite() || self.pass_probability <= 0.0 {
            return write!(f, "unsatisfiable (pass probability = 0%)");
        }
        match self.expected_duration {
            Some(dur) => write!(
                f,
                "~{:.0} attempts (~{dur:.2?}, {:.3}% pass rate)",
                self.expected_attempts,
                self.pass_probability * 100.0
            ),
            None => write!(
                f,
                "~{:.2e} attempts ({:.3e}% pass rate)",
                self.expected_attempts,
                self.pass_probability * 100.0
            ),
        }
    }
}

pub(crate) const DEFAULT_US_PER_CELL: f64 = 0.035;

pub(crate) fn estimate_hunt(config: BoardConfig, criteria: HuntCriteria) -> HuntEstimate {
    estimate_hunt_inner(config, criteria, None)
}

pub(crate) fn estimate_hunt_with_us_per_cell(
    config: BoardConfig,
    criteria: HuntCriteria,
    us_per_cell: f64,
) -> HuntEstimate {
    estimate_hunt_inner(config, criteria, Some(us_per_cell))
}

fn estimate_hunt_inner(
    config: BoardConfig,
    criteria: HuntCriteria,
    custom_us_per_cell: Option<f64>,
) -> HuntEstimate {
    let area_u32 = config.area();
    if area_u32 == 0 || config.mine_count > area_u32 {
        return impossible_estimate();
    }
    if has_invalid_criteria(config, criteria) {
        return impossible_estimate();
    }

    let area = area_u32 as f64;
    let playable = area_u32.saturating_sub(9.min(area_u32)) as f64;
    let density = config.mine_count as f64 / area;

    // Trivial zero-mine or all-neighborhood-reserved boards have fixed deterministic stats:
    // 0 guesses, 0 inferences, 0 waves, and score 0.0.
    if config.mine_count == 0 || playable == 0.0 {
        let passes = trivial_board_matches(criteria);
        return if passes {
            HuntEstimate {
                expected_attempts: 1.0,
                expected_duration: Some(Duration::from_micros(5)),
                pass_probability: 1.0,
            }
        } else {
            impossible_estimate()
        };
    }

    let (p_no_guess, wave_rates) = interpolate_rates(area, playable, density);

    let p_guesses = estimate_guess_prob(
        p_no_guess,
        playable,
        density,
        criteria.min_guesses(),
        criteria.max_guesses(),
    );
    if p_guesses <= 0.0 {
        return impossible_estimate();
    }

    let mut p_levels = 1.0f64;
    let mut wave_bounds = [(0u32, u32::MAX); DifficultyLevel::COUNT];
    for level in DifficultyLevel::ALL {
        let (min_w, max_w) = effective_wave_bounds(criteria, level);
        wave_bounds[level.index()] = (min_w, max_w);
        if min_w > max_w {
            return impossible_estimate();
        }
        if min_w == 0 && max_w == u32::MAX {
            continue;
        }
        let lambda = wave_rates[level.index()];
        let p_level = match level {
            DifficultyLevel::Pair => {
                // Pair waves cluster compared to pure Poisson, with shape growing gently with area.
                let shape = pair_dispersion_shape(density, area);
                neg_binom_range_prob(lambda, shape, min_w, max_w)
            }
            DifficultyLevel::Basic => {
                normal_wave_range_prob(lambda, (lambda * 1.5).max(1.0).sqrt(), min_w, max_w)
            }
            DifficultyLevel::EndgameMineCount => bernoulli_range_prob(lambda, min_w, max_w),
            DifficultyLevel::TripleLinear => neg_binom_range_prob(lambda, 0.14, min_w, max_w),
            DifficultyLevel::Contradiction => neg_binom_range_prob(lambda, 0.06, min_w, max_w),
            DifficultyLevel::MineCount => neg_binom_range_prob(lambda, 1.5, min_w, max_w),
            _ => poisson_range_prob(lambda, min_w, max_w),
        };
        p_levels *= p_level;
    }

    let p_score = estimate_score_prob(
        &wave_rates,
        &wave_bounds,
        area,
        density,
        criteria.min_difficulty_score(),
        criteria.max_difficulty_score(),
    );

    let pass_probability = (p_guesses * p_levels * p_score).clamp(0.0, 1.0);
    if pass_probability <= 1e-18 {
        return impossible_estimate();
    }

    let expected_attempts = (1.0 / pass_probability).max(1.0);
    let secs_per_attempt = estimate_secs_per_attempt(area, criteria, custom_us_per_cell);
    let expected_secs = expected_attempts * secs_per_attempt;
    let expected_duration = if expected_secs.is_finite() && expected_secs < u64::MAX as f64 {
        Duration::try_from_secs_f64(expected_secs).ok()
    } else {
        None
    };

    HuntEstimate {
        expected_attempts,
        expected_duration,
        pass_probability,
    }
}

#[inline]
const fn impossible_estimate() -> HuntEstimate {
    HuntEstimate {
        expected_attempts: f64::INFINITY,
        expected_duration: None,
        pass_probability: 0.0,
    }
}

fn has_invalid_criteria(config: BoardConfig, criteria: HuntCriteria) -> bool {
    if criteria.min_guesses() > criteria.max_guesses() {
        return true;
    }
    for level in DifficultyLevel::ALL {
        if criteria.min_inferences(level) > criteria.max_inferences(level)
            || criteria.min_waves(level) > criteria.max_waves(level)
        {
            return true;
        }
    }
    if let Some(min_s) = criteria.min_difficulty_score()
        && min_s.is_nan()
    {
        return true;
    }
    if let Some(max_s) = criteria.max_difficulty_score()
        && max_s.is_nan()
    {
        return true;
    }
    if let (Some(min_s), Some(max_s)) = (
        criteria.min_difficulty_score(),
        criteria.max_difficulty_score(),
    ) && min_s > max_s
    {
        return true;
    }
    let area = config.area();
    let inferable = if config.mine_count == 0 {
        0
    } else {
        area.saturating_sub(9.min(area))
    };
    criteria.total_min_inferences() > inferable
}

fn trivial_board_matches(criteria: HuntCriteria) -> bool {
    if criteria.min_guesses() > 0 {
        return false;
    }
    if criteria.min_difficulty_score().is_some_and(|s| s > 0.0)
        || criteria.max_difficulty_score().is_some_and(|s| s < 0.0)
    {
        return false;
    }
    DifficultyLevel::ALL
        .into_iter()
        .all(|l| criteria.min_inferences(l) == 0 && criteria.min_waves(l) == 0)
}

fn interpolate_rates(
    area: f64,
    playable: f64,
    density: f64,
) -> (f64, [f64; DifficultyLevel::COUNT]) {
    let (i0, i1, t) = if density <= CALIBRATION[1].density {
        let span = CALIBRATION[1].density - CALIBRATION[0].density;
        let t = ((density - CALIBRATION[0].density) / span).clamp(-1.0, 1.0);
        (0usize, 1usize, t)
    } else if density <= CALIBRATION[2].density {
        let span = CALIBRATION[2].density - CALIBRATION[1].density;
        let t = ((density - CALIBRATION[1].density) / span).clamp(0.0, 1.0);
        (1usize, 2usize, t)
    } else {
        let span = CALIBRATION[3].density - CALIBRATION[2].density;
        let t = ((density - CALIBRATION[2].density) / span).clamp(0.0, 1.5);
        (2usize, 3usize, t)
    };

    let c0 = CALIBRATION[i0];
    let c1 = CALIBRATION[i1];
    let ref_area =
        REFERENCE_AREAS[i0] + t.clamp(0.0, 1.0) * (REFERENCE_AREAS[i1] - REFERENCE_AREAS[i0]);
    let area_ratio = (area / ref_area).max(0.05);

    // Smooth power-law no-guess log-hazard fitted across 15 empirical points (9x9..=50x50,
    // 12.3%..=27.1% density): H(P, d) = exp(3.390) * d^2.974 * P^k(d), where k(d) increases
    // smoothly with mine density so smaller high-density boards (e.g. 12x12/30) and dense boards
    // (e.g. 30x16/120) both track closely and extrapolate monotonically.
    let edge_taper = if density > 0.45 {
        ((1.0 - density) / 0.55).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let k = (-0.103 + 2.020 * density).clamp(0.15, 0.85);
    let total_hazard =
        (3.390_f64.exp() * density.max(1e-6).powf(2.974) * playable.max(1.0).powf(k)) * edge_taper;
    let p_no_guess = (-total_hazard).exp().clamp(1e-12, 1.0);

    let mut wave_rates = [0.0f64; DifficultyLevel::COUNT];
    for i in 0..DifficultyLevel::COUNT {
        let r0 = c0.wave_rates[i];
        let r1 = c1.wave_rates[i];
        let base_rate = if t <= 0.0 {
            let density_ratio = (density / c0.density).clamp(0.0, 1.0);
            r0 * density_ratio
        } else {
            let log_r0 = r0.max(1e-9).ln();
            let log_r1 = r1.max(1e-9).ln();
            (log_r0 + t * (log_r1 - log_r0)).exp()
        };
        let scaled = base_rate * area_ratio.powf(LEVEL_AREA_EXPONENTS[i]);
        wave_rates[i] = scaled.clamp(0.0, playable);
    }

    (p_no_guess, wave_rates)
}

fn estimate_guess_prob(
    p_no_guess: f64,
    playable: f64,
    density: f64,
    min_guesses: u32,
    max_guesses: u32,
) -> f64 {
    if min_guesses == 0 && max_guesses == 0 {
        return p_no_guess;
    }
    if min_guesses == 0 && max_guesses == u32::MAX {
        return 1.0;
    }

    // Conditional on stalling (prob 1 - p_no_guess), model extra guesses geometrically
    // with mean 1 / q growing mildly with density * playable.
    let extra_mean = 0.25 + (playable * density) / 120.0;
    let q = (1.0 / (1.0 + extra_mean)).clamp(0.05, 0.9);
    let p_stall = 1.0 - p_no_guess;

    let mut prob = 0.0;
    if min_guesses == 0 {
        prob += p_no_guess;
    }
    if max_guesses >= 1 {
        let k_lo = min_guesses.max(1);
        let cdf_up = if max_guesses == u32::MAX {
            1.0
        } else {
            1.0 - (1.0 - q).powi(max_guesses.min(1000) as i32)
        };
        let cdf_lo = 1.0 - (1.0 - q).powi((k_lo - 1).min(1000) as i32);
        prob += p_stall * (cdf_up - cdf_lo).max(0.0);
    }
    prob.clamp(0.0, 1.0)
}

fn effective_wave_bounds(criteria: HuntCriteria, level: DifficultyLevel) -> (u32, u32) {
    let mut min_w = criteria.min_waves(level);
    let mut max_w = criteria.max_waves(level);

    let cells_per_wave = match level {
        DifficultyLevel::Basic => 2.0,
        DifficultyLevel::Pair | DifficultyLevel::EndgameMineCount | DifficultyLevel::MineCount => {
            1.5
        }
        DifficultyLevel::TripleLinear
        | DifficultyLevel::TripleCoupled
        | DifficultyLevel::Contradiction
        | DifficultyLevel::Complex => 1.2,
    };

    let min_inf = criteria.min_inferences(level);
    if min_inf > 0 {
        let approx_waves = (min_inf as f64 / cells_per_wave).ceil().max(1.0) as u32;
        min_w = min_w.max(approx_waves);
    }

    let max_inf = criteria.max_inferences(level);
    if max_inf == 0 {
        max_w = 0;
    } else if max_inf < u32::MAX {
        let approx_max_waves = (max_inf as f64 / cells_per_wave).floor().max(1.0) as u32;
        max_w = max_w.min(approx_max_waves);
    }

    (min_w, max_w)
}

fn pair_dispersion_shape(density: f64, area: f64) -> f64 {
    const SHAPES: [f64; 4] = [0.22, 0.58, 2.39, 3.50];
    let (base, ref_area) = if density <= CALIBRATION[0].density {
        (SHAPES[0], REFERENCE_AREAS[0])
    } else if density <= CALIBRATION[1].density {
        let t =
            (density - CALIBRATION[0].density) / (CALIBRATION[1].density - CALIBRATION[0].density);
        (
            SHAPES[0] + t * (SHAPES[1] - SHAPES[0]),
            REFERENCE_AREAS[0] + t * (REFERENCE_AREAS[1] - REFERENCE_AREAS[0]),
        )
    } else if density <= CALIBRATION[2].density {
        let t =
            (density - CALIBRATION[1].density) / (CALIBRATION[2].density - CALIBRATION[1].density);
        (
            SHAPES[1] + t * (SHAPES[2] - SHAPES[1]),
            REFERENCE_AREAS[1] + t * (REFERENCE_AREAS[2] - REFERENCE_AREAS[1]),
        )
    } else if density <= CALIBRATION[3].density {
        let t =
            (density - CALIBRATION[2].density) / (CALIBRATION[3].density - CALIBRATION[2].density);
        (
            SHAPES[2] + t * (SHAPES[3] - SHAPES[2]),
            REFERENCE_AREAS[2] + t * (REFERENCE_AREAS[3] - REFERENCE_AREAS[2]),
        )
    } else {
        (SHAPES[3], REFERENCE_AREAS[3])
    };
    base * (area / ref_area).max(0.1).powf(0.42)
}

fn bernoulli_range_prob(p_hit: f64, min_k: u32, max_k: u32) -> f64 {
    if min_k > max_k {
        return 0.0;
    }
    if min_k == 0 && max_k == u32::MAX {
        return 1.0;
    }
    if min_k > 1 {
        return 1e-18;
    }
    let p = p_hit.clamp(0.0, 0.999);
    let q = 1.0 - p;
    let mut prob = 0.0;
    if min_k == 0 {
        prob += q;
    }
    if max_k >= 1 {
        prob += p;
    }
    prob.clamp(0.0, 1.0)
}

fn poisson_range_prob(lambda: f64, min_k: u32, max_k: u32) -> f64 {
    if min_k > max_k {
        return 0.0;
    }
    if min_k == 0 && max_k == u32::MAX {
        return 1.0;
    }
    if lambda <= 0.0 {
        return if min_k == 0 { 1.0 } else { 0.0 };
    }

    let cap = max_k.min(200).max(min_k.min(200));
    if min_k > 200 {
        // Negligible tail beyond 200 waves for Poisson rates in Minesweeper.
        return 1e-18;
    }
    let mut term = (-lambda).exp();
    let mut cdf_below_min = 0.0;
    let mut cdf_up_to_max = 0.0;
    for k in 0..=cap {
        if k > 0 {
            term *= lambda / k as f64;
        }
        if k < min_k {
            cdf_below_min += term;
        }
        if k <= max_k {
            cdf_up_to_max += term;
        }
    }
    if max_k == u32::MAX {
        (1.0 - cdf_below_min).clamp(0.0, 1.0)
    } else {
        (cdf_up_to_max - cdf_below_min).clamp(0.0, 1.0)
    }
}

fn neg_binom_range_prob(mean: f64, shape: f64, min_k: u32, max_k: u32) -> f64 {
    if min_k > max_k {
        return 0.0;
    }
    if min_k == 0 && max_k == u32::MAX {
        return 1.0;
    }
    if mean <= 0.0 {
        return if min_k == 0 { 1.0 } else { 0.0 };
    }

    // NegBin(r = shape, p = r / (r + mean)) has mean = r*(1-p)/p = mean.
    let r = shape;
    let p = r / (r + mean);
    let q = 1.0 - p;
    let mut term = p.powf(r);
    let cap = max_k.min(200).max(min_k.min(200));
    let mut cdf_below_min = 0.0;
    let mut cdf_up_to_max = 0.0;
    for k in 0..=cap {
        if k > 0 {
            term *= (k as f64 - 1.0 + r) * q / k as f64;
        }
        if k < min_k {
            cdf_below_min += term;
        }
        if k <= max_k {
            cdf_up_to_max += term;
        }
    }
    if max_k == u32::MAX {
        (1.0 - cdf_below_min).clamp(0.0, 1.0)
    } else {
        (cdf_up_to_max - cdf_below_min).clamp(0.0, 1.0)
    }
}

fn normal_wave_range_prob(mean: f64, stdev: f64, min_k: u32, max_k: u32) -> f64 {
    if min_k > max_k {
        return 0.0;
    }
    if min_k == 0 && max_k == u32::MAX {
        return 1.0;
    }
    let lo = if min_k == 0 {
        f64::NEG_INFINITY
    } else {
        min_k as f64 - 0.5
    };
    let hi = if max_k == u32::MAX {
        f64::INFINITY
    } else {
        max_k as f64 + 0.5
    };
    normal_interval_cdf(lo, hi, mean, stdev)
}

/// Expected score contribution `(mean_hundredths, var_hundredths_sq)` per wave of `level`,
/// accounting for pattern bonuses (`Pair`/`TripleLinear`) and multi-cell chain bonuses.
fn effective_level_score_moments(level: DifficultyLevel, density: f64) -> (f64, f64) {
    let base = effort::base_wave_effort(level) as f64;
    let density_t = ((density - CALIBRATION[0].density)
        / (CALIBRATION[2].density - CALIBRATION[0].density))
        .clamp(0.0, 1.0);
    match level {
        DifficultyLevel::Basic => (0.0, 0.0),
        DifficultyLevel::Pair => {
            // Corners, reductions, triangles, and holes raise mean Pair effort ~1.27..1.33x.
            let mean = base
                + (0.20 + 0.15 * density_t) * effort::PAIR_REDUCED_BONUS as f64
                + 0.25 * effort::PAIR_CORNER_BONUS as f64
                + 0.15 * effort::PAIR_TRIANGLE_BONUS as f64
                + 0.05 * effort::PAIR_HOLE_BONUS as f64;
            let stdev = 0.25 * base;
            (mean, stdev * stdev)
        }
        DifficultyLevel::EndgameMineCount => (base, 0.0),
        DifficultyLevel::TripleLinear => {
            let mean = base
                + 0.30 * effort::TRIPLE_LINEAR_REDUCED_BONUS as f64
                + 0.45 * effort::TRIPLE_LINEAR_NON_COLLINEAR_BONUS as f64;
            let stdev = 0.30 * base;
            (mean, stdev * stdev)
        }
        DifficultyLevel::TripleCoupled => {
            let mean = base + 1.5 * effort::CHAIN_CELL_BONUS as f64;
            let stdev = 1.5 * effort::CHAIN_CELL_BONUS as f64;
            (mean, stdev * stdev)
        }
        DifficultyLevel::Contradiction => {
            let mean = base + 1.5 * effort::CHAIN_CELL_BONUS as f64;
            let stdev = 2.0 * effort::CHAIN_CELL_BONUS as f64;
            (mean, stdev * stdev)
        }
        DifficultyLevel::MineCount => {
            let extra_cells = 3.0 + 3.5 * density_t;
            let mean = base + extra_cells * effort::CHAIN_CELL_BONUS as f64;
            let stdev = 4.5 * effort::CHAIN_CELL_BONUS as f64;
            (mean, stdev * stdev)
        }
        DifficultyLevel::Complex => {
            let mean = base + 3.0 * effort::CHAIN_CELL_BONUS as f64;
            let stdev = 3.0 * effort::CHAIN_CELL_BONUS as f64;
            (mean, stdev * stdev)
        }
    }
}

fn estimate_score_prob(
    wave_rates: &[f64; DifficultyLevel::COUNT],
    wave_bounds: &[(u32, u32); DifficultyLevel::COUNT],
    area: f64,
    density: f64,
    min_score: Option<f64>,
    max_score: Option<f64>,
) -> f64 {
    if min_score.is_none() && max_score.is_none() {
        return 1.0;
    }
    let norm = effort::SQRT_DIVISOR_SCALE * area.max(1.0).sqrt();

    let mut mean = 0.0f64;
    let mut var = 0.0f64;
    let mut max_possible = 0.0f64;
    let pair_r = pair_dispersion_shape(density, area);
    for level in DifficultyLevel::ALL {
        let (min_w, max_w) = wave_bounds[level.index()];
        if max_w == 0 {
            continue;
        }
        let cap = effort::level_score_cap(level);
        max_possible += cap;
        let lambda = wave_rates[level.index()];
        let (cond_mean_n, cond_var_n) = if min_w > 0 {
            let lo = min_w as f64;
            if max_w <= min_w {
                (lo, 0.0)
            } else {
                // Rare conditioned tiers (e.g. TripleLinear >= 1) typically add ~1 wave.
                let m = lo + (lambda / (lo + 1.0)).min(0.5 * lambda + 0.2);
                (m, (lambda * 0.5).max(0.05))
            }
        } else if level == DifficultyLevel::Pair {
            (lambda, lambda + (lambda * lambda) / pair_r)
        } else if matches!(
            level,
            DifficultyLevel::EndgameMineCount | DifficultyLevel::MineCount
        ) {
            let p = lambda.min(0.99);
            (p, p * (1.0 - p))
        } else {
            (lambda, lambda)
        };

        let (eff_mean, eff_var) = effective_level_score_moments(level, density);
        let w = eff_mean / norm;
        let w_var = eff_var / (norm * norm);
        let raw_mean = w * cond_mean_n;
        let raw_var = w * w * cond_var_n + cond_mean_n * w_var;
        if cap.is_finite() {
            if raw_mean > 0.0 {
                let sat = cap / (cap + raw_mean);
                mean += raw_mean * sat;
                // Delta-method variance scaling: d/ds [cap*s/(cap+s)] = (cap / (cap + s))^2.
                var += raw_var * sat * sat;
            }
        } else {
            mean += raw_mean;
            var += raw_var;
        }
    }
    if let Some(min_s) = min_score
        && max_possible.is_finite()
        && min_s >= max_possible
    {
        return 0.0;
    }
    let stdev = var.sqrt().max(0.25);

    let lo = min_score.unwrap_or(f64::NEG_INFINITY);
    let hi = max_score.unwrap_or(f64::INFINITY);
    if lo > hi {
        return 0.0;
    }
    let cdf_lo = skewed_score_cdf(lo, mean, stdev, area, density);
    let cdf_hi = skewed_score_cdf(hi, mean, stdev, area, density);
    (cdf_hi - cdf_lo).clamp(0.0, 1.0)
}

fn skewed_score_cdf(x: f64, mean: f64, stdev: f64, area: f64, density: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return 1.0;
    }
    let z = (x - mean) / stdev;
    if z <= 0.05 {
        normal_cdf(z)
    } else {
        let base_tail = 1.0 - normal_cdf(0.05);
        let u = z - 0.05;
        let expert_density = CALIBRATION[2].density;
        let d_delta = density - expert_density;
        let low_d = (expert_density - density).max(0.0);
        let log_area_ratio = (area / REFERENCE_AREAS[2]).max(0.05).ln();
        // Smooth Weibull-quadratic tail centered on Expert (30x16/99): smaller or lower-density
        // boards exhibit heavier rare-tier tails (gamma < 1), while larger boards tighten toward
        // Gaussian (gamma > 1). Monotonically decreasing for all z > 0.05.
        let a = (1.77 - 2.5 * d_delta - 0.25 * log_area_ratio).clamp(1.05, 2.45);
        let gamma = (0.98 + 0.12 * log_area_ratio - 2.4 * low_d).clamp(0.72, 1.25);
        let b = 0.012 * (1.0 - low_d / 0.03).max(0.0);
        let tail = base_tail * (-(a * u.powf(gamma) + b * u * u)).exp();
        (1.0 - tail).clamp(0.0, 1.0)
    }
}

fn normal_interval_cdf(lo: f64, hi: f64, mean: f64, stdev: f64) -> f64 {
    if lo > hi {
        return 0.0;
    }
    let cdf_lo = if lo.is_infinite() {
        0.0
    } else {
        normal_cdf((lo - mean) / stdev)
    };
    let cdf_hi = if hi.is_infinite() {
        1.0
    } else {
        normal_cdf((hi - mean) / stdev)
    };
    (cdf_hi - cdf_lo).clamp(0.0, 1.0)
}

/// Standard normal CDF approximation (Abramowitz & Stegun 7.1.26, error < 1.5e-7).
fn normal_cdf(z: f64) -> f64 {
    let x = z / std::f64::consts::SQRT_2;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = sign * (1.0 - poly * (-ax * ax).exp());
    0.5 * (1.0 + erf)
}

fn estimate_secs_per_attempt(
    area: f64,
    criteria: HuntCriteria,
    custom_us_per_cell: Option<f64>,
) -> f64 {
    // Release-mode empirical attempt cost scales sublinearly (~A^0.72) because early candidate
    // rejection stops after the first stall (~3.9 us at 81, ~11.2 us at 256, ~16.8 us at 480,
    // ~23.2 us at 720, ~50.5 us at 2500).
    let mut us_per_attempt = match custom_us_per_cell {
        Some(us) if us.is_finite() && us > 0.0 => us * area,
        _ => DEFAULT_US_PER_CELL * 480.0 * (area / 480.0).max(0.02).powf(0.72),
    };
    if criteria.level_granularity() == LevelGranularity::Detailed {
        us_per_attempt *= 1.02;
    }
    if criteria.max_guesses() > 0 {
        us_per_attempt *= 2.0;
    }
    us_per_attempt * 1e-6
}

#[cfg(test)]
mod tests {
    use crate::{BoardConfig, BoardHunter, DifficultyLevel, HuntCriteria};

    #[test]
    fn test_estimate_standard_no_guess_baselines() {
        let beg = BoardHunter::no_guess(BoardConfig::BEGINNER).estimate();
        let int = BoardHunter::no_guess(BoardConfig::INTERMEDIATE).estimate();
        let exp = BoardHunter::no_guess(BoardConfig::EXPERT).estimate();

        assert!((beg.expected_attempts() - 1.11).abs() < 0.05, "{beg:?}");
        assert!((int.expected_attempts() - 1.43).abs() < 0.05, "{int:?}");
        assert!((exp.expected_attempts() - 6.60).abs() < 0.25, "{exp:?}");

        let large_50 = BoardConfig::new(50, 50, 525);
        let ng_50 = HuntCriteria::no_guess().estimate_for(large_50);
        let easy_50 = HuntCriteria::easy().estimate_for(large_50);
        assert!(
            (20.0..=45.0).contains(&ng_50.expected_attempts()),
            "{ng_50:?}"
        );
        assert!(
            (50.0..=110.0).contains(&easy_50.expected_attempts()),
            "{easy_50:?}"
        );

        assert!(beg.expected_attempts() < int.expected_attempts());
        assert!(int.expected_attempts() < exp.expected_attempts());
        assert!(beg.expected_duration().is_some());
        assert!(exp.expected_duration().is_some());
        assert!(format!("{exp}").contains("attempts"));
    }

    #[test]
    fn test_estimate_rare_levels_and_monotonicity() {
        let base = HuntCriteria::no_guess().estimate_for(BoardConfig::EXPERT);
        let with_mine_count = HuntCriteria::no_guess()
            .with_waves(DifficultyLevel::MineCount, 1..)
            .estimate_for(BoardConfig::EXPERT);
        let with_triple = HuntCriteria::no_guess()
            .with_waves(DifficultyLevel::TripleLinear, 1..)
            .estimate_for(BoardConfig::EXPERT);
        let with_bif = HuntCriteria::no_guess()
            .with_waves(DifficultyLevel::Contradiction, 1..)
            .estimate_for(BoardConfig::EXPERT);
        let with_two_bif = HuntCriteria::no_guess()
            .with_waves(DifficultyLevel::Contradiction, 2..)
            .estimate_for(BoardConfig::EXPERT);

        assert!(base.expected_attempts() < with_mine_count.expected_attempts());
        assert!(with_mine_count.expected_attempts() < with_triple.expected_attempts());
        assert!(with_triple.expected_attempts() < with_bif.expected_attempts());
        assert!(with_bif.expected_attempts() < with_two_bif.expected_attempts());

        // Capping Pair == 0 on Expert should be much rarer than unconstrained no-guess.
        let no_pair = HuntCriteria::no_guess()
            .with_waves(DifficultyLevel::Pair, ..=0)
            .estimate_for(BoardConfig::EXPERT);
        assert!(no_pair.expected_attempts() > base.expected_attempts() * 10.0);

        // Higher difficulty score monotonically increases estimated attempts.
        let score_5 = HuntCriteria::no_guess()
            .with_difficulty_score(5.0..)
            .estimate_for(BoardConfig::EXPERT);
        let score_10 = HuntCriteria::no_guess()
            .with_difficulty_score(10.0..)
            .estimate_for(BoardConfig::EXPERT);
        assert!(score_5.expected_attempts() > base.expected_attempts());
        assert!(score_10.expected_attempts() > score_5.expected_attempts());
    }

    #[test]
    fn test_estimate_guesses_and_edge_cases() {
        let unbounded_guesses = HuntCriteria::new().estimate_for(BoardConfig::EXPERT);
        let some_guesses = HuntCriteria::new()
            .with_guesses(1..=2)
            .estimate_for(BoardConfig::EXPERT);

        assert!((unbounded_guesses.expected_attempts() - 1.0).abs() < 1e-9);
        assert!(some_guesses.expected_attempts() > 1.0);

        // Invalid and zero-mine / impossible cases.
        let invalid_range = HuntCriteria::new()
            .with_guesses(3..3)
            .estimate_for(BoardConfig::BEGINNER);
        assert_eq!(invalid_range.pass_probability(), 0.0);
        assert!(invalid_range.expected_attempts().is_infinite());
        assert_eq!(invalid_range.expected_duration(), None);
        assert!(format!("{invalid_range}").contains("unsatisfiable"));

        let nan_score = HuntCriteria::no_guess()
            .with_difficulty_score(f64::NAN..)
            .estimate_for(BoardConfig::BEGINNER);
        assert_eq!(nan_score.pass_probability(), 0.0);

        let zero_mines_ok = HuntCriteria::no_guess().estimate_for(BoardConfig::new(4, 4, 0));
        assert_eq!(zero_mines_ok.pass_probability(), 1.0);
        assert_eq!(zero_mines_ok.expected_attempts(), 1.0);

        let zero_mines_pair = HuntCriteria::no_guess()
            .with_waves(DifficultyLevel::Pair, 1..)
            .estimate_for(BoardConfig::new(4, 4, 0));
        assert_eq!(zero_mines_pair.pass_probability(), 0.0);
    }

    #[test]
    fn test_calibrate_and_custom_us_per_cell() {
        let mut hunter = BoardHunter::no_guess(BoardConfig::BEGINNER);
        let us_per_cell = hunter.calibrate();
        assert!(us_per_cell.is_finite() && us_per_cell > 0.0);

        let default_est = hunter.estimate();
        let custom_est = hunter.estimate_with_us_per_cell(us_per_cell);
        assert_eq!(
            default_est.expected_attempts(),
            custom_est.expected_attempts()
        );
        assert_eq!(
            default_est.pass_probability(),
            custom_est.pass_probability()
        );
        assert!(custom_est.expected_duration().is_some());

        // Non-positive or NaN speed falls back to default.
        assert_eq!(
            hunter.estimate_with_us_per_cell(0.0).expected_duration(),
            default_est.expected_duration()
        );
        assert_eq!(
            hunter
                .estimate_with_us_per_cell(f64::NAN)
                .expected_duration(),
            default_est.expected_duration()
        );
    }
}
