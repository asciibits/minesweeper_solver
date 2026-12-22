//! Recalibration and cross-configuration validation harness for `src/hunt_estimate.rs`.
//!
//! # When to Run This
//! Re-run this example whenever any of the following change:
//! - Difficulty score weights, pattern bonuses, or per-level caps in `src/effort.rs`
//! - `DifficultyLevel` ordering or solver deduction rules / wave granularity behavior
//! - `HuntCriteria` / `BoardHunter` qualification semantics (e.g. human-playthrough bottlenecks)
//!
//! # Quick Start for a Future Agent (Zero Prior Context)
//!
//! 1. **Check the mirrored effort constants below (`EFFORT_BASES`, `LEVEL_SCORE_CAPS`, pattern
//!    bonuses, `SQRT_DIVISOR_SCALE`)** against `src/effort.rs` and `effective_level_score_moments`
//!    in `src/hunt_estimate.rs`. Because `src/effort.rs` items are `pub(crate)`, this standalone
//!    example keeps a local copy so the fitting step matches `estimate_score_prob`'s exact `(mean,
//!    stdev)` moments. Update the copy if you changed `src/effort.rs`.
//!
//! 2. **Run the full sweep + parameter fitter (release mode required for realistic throughput):**
//!    ```text cargo run --release --example recalibrate_hunt_estimate -- --fit ``` Optional flags:
//!    - `--expert-tail [SCORE]` : Also run a deep multi-threaded Expert (`30x16/99`) scan until at
//!      least one board hits `score >= SCORE` (default `20.0`, capped by `--max-secs`, default
//!      `120`). Combine with `--fit` to include the deep Expert tail in the Weibull-quadratic fit.
//!    - `--scale FACTOR`        : Multiply all per-config time budgets (e.g. `--scale 2.0` for
//!      tighter upper-tail counts, or `--scale 0.15` for a fast smoke test).
//!    - `--threads N`           : Override worker thread count (defaults to all available cores).
//!
//! 3. **Apply the printed Rust blocks to `src/hunt_estimate.rs`:**
//!    - Replace `CALIBRATION` (4 anchors: Beginner, Intermediate, Expert, Dense Expert `30x16/120`)
//!      with the printed `const CALIBRATION: [CalibrationPoint; 4] = ...` block.
//!      - Only update `CALIBRATION` when solver rules / wave counts changed; pure `src/effort.rs`
//!        weight tweaks do not change empirical `wave_rates` or no-guess survival `H(P, d)`.
//!    - Replace the 4-parameter power-law hazard constants in `interpolate_rates` (`c0.exp() *
//!      density.max(1e-6).powf(alpha) * playable.max(1.0).powf(k)`) if no-guess survival changed.
//!    - Replace the Weibull-quadratic tail constants `(a0, a_d, a_A, g0, g_A, g_low, b0)` in
//!      `skewed_score_cdf`.
//!    - If Expert's `no_guess` baseline shifted outside `6.60 ± 0.25`, verify and update the
//!      baseline assertion in `hunt_estimate::tests::test_estimate_standard_no_guess_baselines`.
//!
//! 4. **Verify after applying changes:** ```text cargo run --release --example
//!    recalibrate_hunt_estimate cargo run --release --example validate_hunt_estimate cargo test
//!    --workspace ```
//!
//! # Target Drift Bands
//! - **Expert (`30x16/99`, primary):** `est/act` ≈ `0.75×–1.35×` from `P50` through `score >= 19`.
//! - **Other standard / large / practice configs (`9x9` to `50x50`, `12%–21%`):** ≈ `0.55×–1.50×`.
//! - **Dense (`30x16/120`, `25%`):** ≈ `0.65×–1.30×` for `no_guess`, `easy`, and `P50..P99.95`.
//!
//! # Notes on Model Behavior
//! - `no_guess` hazard uses `H(P, d) = exp(c0) * d^alpha * P^clamp(k0 + k1 * d, 0.15, 0.85)`, which
//!   is strictly monotone in both playable cells `P` and mine density `d` and avoids the older
//!   linear extrapolation collapse above `21%` density or over-penalty on `12x12/30`.
//! - `skewed_score_cdf` uses a Weibull-quadratic tail centered on Expert (`30x16/99`): `tail =
//!   base_tail * exp(-(a * u^gamma + b * u^2))`, where `gamma < 1` captures heavier rare-tier tails
//!   on smaller/lower-density boards and `gamma > 1` captures CLT tightening on larger boards.
//! - Minimum/maximum `3BV` bounds are **not** modeled in `hunt_estimate.rs`; for typical Expert
//!   searches like `min_bbbv = 100`, ~99.998% of no-guess boards already pass.

use std::env;
use std::thread;
use std::time::{Duration, Instant};

use minesweeper_solver::{
    BoardConfig, BoardHunter, DifficultyLevel, HuntCriteria, HuntStart, SolveLimits,
};

// ---------------------------------------------------------------------------
// Mirrored constants from `src/effort.rs` (keep in sync if effort.rs changes)
// ---------------------------------------------------------------------------
const EFFORT_BASES: [f64; 8] = [0.0, 100.0, 200.0, 350.0, 450.0, 500.0, 700.0, 1200.0];
const LEVEL_SCORE_CAPS: [f64; 8] = [0.0, 6.0, 2.0, 8.0, 16.0, 8.0, 18.0, f64::INFINITY];
const PAIR_REDUCED_BONUS: f64 = 35.0;
const PAIR_HOLE_BONUS: f64 = 65.0;
const PAIR_TRIANGLE_BONUS: f64 = 55.0;
const PAIR_CORNER_BONUS: f64 = 35.0;
const TRIPLE_LINEAR_REDUCED_BONUS: f64 = 125.0;
const TRIPLE_LINEAR_NON_COLLINEAR_BONUS: f64 = 200.0;
const CHAIN_CELL_BONUS: f64 = 100.0;
const SQRT_DIVISOR_SCALE: f64 = 20.0;

const LEVELS: [DifficultyLevel; 8] = [
    DifficultyLevel::Basic,
    DifficultyLevel::Pair,
    DifficultyLevel::EndgameMineCount,
    DifficultyLevel::TripleLinear,
    DifficultyLevel::TripleCoupled,
    DifficultyLevel::MineCount,
    DifficultyLevel::Contradiction,
    DifficultyLevel::Complex,
];

const EXPERT_DENSITY: f64 = 99.0 / 480.0;
const EXPERT_AREA: f64 = 480.0;
const BEGINNER_DENSITY: f64 = 10.0 / 81.0;

struct ConfigSpec {
    label: &'static str,
    config: BoardConfig,
    max_secs: f64,
    max_ng: usize,
    anchor: bool,
    fit_tail: bool,
    abs_scores: &'static [f64],
}

struct SampleResult {
    attempts: u64,
    easy: u64,
    trivial: u64,
    wave_means: [f64; 8],
    scores: Vec<f64>,
}

struct CliArgs {
    fit: bool,
    expert_tail: Option<f64>,
    max_tail_secs: f64,
    scale: f64,
    threads: usize,
}

fn parse_args() -> CliArgs {
    let default_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut cli = CliArgs {
        fit: false,
        expert_tail: None,
        max_tail_secs: 120.0,
        scale: 1.0,
        threads: default_threads,
    };

    let mut args = env::args().skip(1).peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--fit" => cli.fit = true,
            "--expert-tail" => {
                let target = args
                    .peek()
                    .and_then(|s| s.parse::<f64>().ok())
                    .inspect(|_| {
                        let _ = args.next();
                    })
                    .unwrap_or(20.0);
                cli.expert_tail = Some(target);
            }
            "--max-secs" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<f64>().ok()) {
                    cli.max_tail_secs = v.max(1.0);
                }
            }
            "--scale" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<f64>().ok()) {
                    cli.scale = v.max(0.05);
                }
            }
            "--threads" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<usize>().ok()) {
                    cli.threads = v.max(1);
                }
            }
            "--help" | "-h" => {
                println!(
                    "Usage: cargo run --release --example recalibrate_hunt_estimate -- [OPTIONS]"
                );
                println!(
                    "  --fit                  Run 15-config sweep and print fitted Rust constants"
                );
                println!(
                    "  --expert-tail [SCORE]  Scan Expert until score >= SCORE (default: 20.0)"
                );
                println!("  --max-secs SECS        Time cap for --expert-tail (default: 120)");
                println!(
                    "  --scale FACTOR         Multiply per-config time budgets (default: 1.0)"
                );
                println!("  --threads N            Worker thread count (default: available cores)");
                std::process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {other} (use --help)");
                std::process::exit(2);
            }
        }
    }
    cli
}

fn sample_config(spec: &ConfigSpec, threads: usize, scale: f64) -> SampleResult {
    let max_secs = (spec.max_secs * scale).max(0.25);
    let max_ng = ((spec.max_ng as f64) * scale).max(500.0) as usize;
    let deadline = Instant::now() + Duration::from_secs_f64(max_secs);
    let per_thread_ng = max_ng.div_ceil(threads);

    let results = thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|tid| {
                let config = spec.config;
                s.spawn(move || {
                    let criteria = HuntCriteria::no_guess()
                        .with_difficulty_score(0.0..)
                        .with_start(HuntStart::RandomZeroRegion);
                    let mut hunter = BoardHunter::new(config, criteria);
                    let mut attempts = 0u64;
                    let mut easy = 0u64;
                    let mut trivial = 0u64;
                    let mut wave_sums = [0u64; 8];
                    let mut scores = Vec::new();
                    let seed_base = (tid as u64 + 1)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add((config.width() as u64) << 32)
                        .wrapping_add((config.height() as u64) << 16)
                        .wrapping_add(config.mine_count() as u64)
                        .wrapping_add(0xCA11_B8A7);
                    let mut iter = 0u64;
                    while Instant::now() < deadline && scores.len() < per_thread_ng {
                        let rem = deadline.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            break;
                        }
                        let outcome = hunter
                            .hunt_with_limits(
                                SolveLimits::new().with_max_duration(rem),
                                seed_base.wrapping_add(iter),
                            )
                            .unwrap();
                        iter += 1;
                        attempts += outcome.attempts();
                        if let Some(hunted) = outcome.board() {
                            let st = hunted.inference_stats();
                            scores.push(hunted.difficulty_score());
                            match st.peak_level() {
                                None => {
                                    trivial += 1;
                                    easy += 1;
                                }
                                Some(peak) => {
                                    if peak <= DifficultyLevel::Basic {
                                        trivial += 1;
                                    }
                                    if peak <= DifficultyLevel::Pair {
                                        easy += 1;
                                    }
                                }
                            }
                            for (i, &lv) in LEVELS.iter().enumerate() {
                                wave_sums[i] += u64::from(st.wave_count(lv));
                            }
                        } else {
                            break;
                        }
                    }
                    (attempts, easy, trivial, wave_sums, scores)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });

    let mut attempts = 0u64;
    let mut easy = 0u64;
    let mut trivial = 0u64;
    let mut wave_sums = [0u64; 8];
    let mut scores = Vec::new();
    for (att, e, t, ws, sc) in results {
        attempts += att;
        easy += e;
        trivial += t;
        for i in 0..8 {
            wave_sums[i] += ws[i];
        }
        scores.extend(sc);
    }
    scores.sort_by(f64::total_cmp);
    let denom = scores.len().max(1) as f64;
    let wave_means = wave_sums.map(|s| s as f64 / denom);
    SampleResult {
        attempts,
        easy,
        trivial,
        wave_means,
        scores,
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn count_ge(sorted: &[f64], threshold: f64) -> usize {
    sorted.len() - sorted.partition_point(|&s| s < threshold)
}

fn normal_cdf(z: f64) -> f64 {
    let x = z / std::f64::consts::SQRT_2;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    0.5 * (1.0 + sign * (1.0 - poly * (-ax * ax).exp()))
}

fn effective_moments(level: usize, density: f64) -> (f64, f64) {
    let density_t =
        ((density - BEGINNER_DENSITY) / (EXPERT_DENSITY - BEGINNER_DENSITY)).clamp(0.0, 1.0);
    let base = EFFORT_BASES[level];
    match level {
        0 => (0.0, 0.0),
        1 => {
            let mean = base
                + (0.20 + 0.15 * density_t) * PAIR_REDUCED_BONUS
                + 0.25 * PAIR_CORNER_BONUS
                + 0.15 * PAIR_TRIANGLE_BONUS
                + 0.05 * PAIR_HOLE_BONUS;
            let stdev = 0.25 * base;
            (mean, stdev * stdev)
        }
        2 => (base, 0.0),
        3 => {
            let mean = base
                + 0.30 * TRIPLE_LINEAR_REDUCED_BONUS
                + 0.45 * TRIPLE_LINEAR_NON_COLLINEAR_BONUS;
            let stdev = 0.30 * base;
            (mean, stdev * stdev)
        }
        4 => {
            let mean = base + 1.5 * CHAIN_CELL_BONUS;
            let stdev = 1.5 * CHAIN_CELL_BONUS;
            (mean, stdev * stdev)
        }
        5 => {
            let mean = base + (3.0 + 3.5 * density_t) * CHAIN_CELL_BONUS;
            let stdev = 4.5 * CHAIN_CELL_BONUS;
            (mean, stdev * stdev)
        }
        6 => {
            let mean = base + 1.5 * CHAIN_CELL_BONUS;
            let stdev = 2.0 * CHAIN_CELL_BONUS;
            (mean, stdev * stdev)
        }
        _ => {
            let mean = base + 3.0 * CHAIN_CELL_BONUS;
            let stdev = 3.0 * CHAIN_CELL_BONUS;
            (mean, stdev * stdev)
        }
    }
}

fn pair_shape(density: f64, area: f64) -> f64 {
    const DS: [f64; 4] = [10.0 / 81.0, 40.0 / 256.0, 99.0 / 480.0, 120.0 / 480.0];
    const AS: [f64; 4] = [81.0, 256.0, 480.0, 480.0];
    const SHAPES: [f64; 4] = [0.22, 0.58, 2.39, 3.50];
    let (base, ref_area) = if density <= DS[0] {
        (SHAPES[0], AS[0])
    } else if density <= DS[1] {
        let t = (density - DS[0]) / (DS[1] - DS[0]);
        (
            SHAPES[0] + t * (SHAPES[1] - SHAPES[0]),
            AS[0] + t * (AS[1] - AS[0]),
        )
    } else if density <= DS[2] {
        let t = (density - DS[1]) / (DS[2] - DS[1]);
        (
            SHAPES[1] + t * (SHAPES[2] - SHAPES[1]),
            AS[1] + t * (AS[2] - AS[1]),
        )
    } else if density <= DS[3] {
        let t = (density - DS[2]) / (DS[3] - DS[2]);
        (
            SHAPES[2] + t * (SHAPES[3] - SHAPES[2]),
            AS[2] + t * (AS[3] - AS[2]),
        )
    } else {
        (SHAPES[3], AS[3])
    };
    base * (area / ref_area).max(0.1).powf(0.42)
}

fn model_mean_stdev(waves: &[f64; 8], area: f64, density: f64) -> (f64, f64) {
    let norm = SQRT_DIVISOR_SCALE * area.max(1.0).sqrt();
    let pr = pair_shape(density, area);
    let mut mean = 0.0;
    let mut var = 0.0;
    for (lv, &lam) in waves.iter().enumerate() {
        let cap = LEVEL_SCORE_CAPS[lv];
        let (cn, cv) = match lv {
            1 => (lam, lam + (lam * lam) / pr),
            2 | 5 => {
                let p = lam.min(0.99);
                (p, p * (1.0 - p))
            }
            _ => (lam, lam),
        };
        let (em, ev) = effective_moments(lv, density);
        let w = em / norm;
        let wv = ev / (norm * norm);
        let rm = w * cn;
        let rv = w * w * cv + cn * wv;
        if cap.is_finite() {
            if rm > 0.0 {
                let sat = cap / (cap + rm);
                mean += rm * sat;
                var += rv * sat * sat;
            }
        } else {
            mean += rm;
            var += rv;
        }
    }
    (mean, var.sqrt().max(0.25))
}

fn solve_wls_4(rows: &[(f64, f64, f64, f64)], ys: &[f64], ws: &[f64]) -> Option<[f64; 4]> {
    let mut a = [[0.0f64; 4]; 4];
    let mut b = [0.0f64; 4];
    for (row, (&y, &w)) in rows.iter().zip(ys.iter().zip(ws.iter())) {
        let x = [row.0, row.1, row.2, row.3];
        for j in 0..4 {
            b[j] += w * x[j] * y;
            for k in 0..4 {
                a[j][k] += w * x[j] * x[k];
            }
        }
    }
    for i in 0..4 {
        let mut piv = i;
        for r in (i + 1)..4 {
            if a[r][i].abs() > a[piv][i].abs() {
                piv = r;
            }
        }
        if a[piv][i].abs() < 1e-12 {
            return None;
        }
        a.swap(i, piv);
        b.swap(i, piv);
        let diag = a[i][i];
        for val in &mut a[i] {
            *val /= diag;
        }
        b[i] /= diag;
        for r in 0..4 {
            if r != i {
                let f = a[r][i];
                for c in 0..4 {
                    a[r][c] -= f * a[i][c];
                }
                b[r] -= f * b[i];
            }
        }
    }
    Some(b)
}

fn print_validation(spec: &ConfigSpec, res: &SampleResult) {
    let ng = res.scores.len();
    let est_ng = HuntCriteria::no_guess()
        .estimate_for(spec.config)
        .expected_attempts();
    let act_ng = res.attempts as f64 / ng.max(1) as f64;
    let est_easy = HuntCriteria::easy()
        .estimate_for(spec.config)
        .expected_attempts();
    let act_easy = if res.easy > 0 {
        res.attempts as f64 / res.easy as f64
    } else {
        f64::INFINITY
    };
    let est_triv = HuntCriteria::trivial()
        .estimate_for(spec.config)
        .expected_attempts();
    let act_triv = if res.trivial > 0 {
        res.attempts as f64 / res.trivial as f64
    } else {
        f64::INFINITY
    };
    println!(
        "=== {} | att={} ng={} ({:.2}%) ===",
        spec.label,
        res.attempts,
        ng,
        100.0 * ng as f64 / res.attempts.max(1) as f64
    );
    println!(
        "  ng: {est_ng:.2}/{act_ng:.2} ({:.2}x) | easy: {est_easy:.2}/{act_easy:.2} ({:.2}x) | triv: {est_triv:.1}/{act_triv:.1} ({:.2}x)",
        est_ng / act_ng,
        est_easy / act_easy,
        est_triv / act_triv
    );
    let mut pct_line = Vec::new();
    for (pname, p) in [
        ("P50", 0.50),
        ("P75", 0.75),
        ("P90", 0.90),
        ("P95", 0.95),
        ("P99", 0.99),
        ("P99.5", 0.995),
        ("P99.9", 0.999),
        ("P99.95", 0.9995),
    ] {
        let s = percentile(&res.scores, p);
        if s <= 0.0 {
            continue;
        }
        let hits = count_ge(&res.scores, s);
        if hits < 5 {
            continue;
        }
        let act = res.attempts as f64 / hits as f64;
        let est = HuntCriteria::no_guess()
            .with_difficulty_score(s..)
            .estimate_for(spec.config)
            .expected_attempts();
        pct_line.push(format!("{pname}({s:.2}):{:.2}x", est / act));
    }
    println!("  pcts: {}", pct_line.join("  "));
    let mut abs_line = Vec::new();
    for &s in spec.abs_scores {
        let hits = count_ge(&res.scores, s);
        if hits < 5 {
            continue;
        }
        let act = res.attempts as f64 / hits as f64;
        let est = HuntCriteria::no_guess()
            .with_difficulty_score(s..)
            .estimate_for(spec.config)
            .expected_attempts();
        abs_line.push(format!(">={s:.0}({hits}):{:.2}x", est / act));
    }
    if !abs_line.is_empty() {
        println!("  abs : {}", abs_line.join("  "));
    }
}

struct ExpertTailScan {
    attempts: u64,
    no_guess_est: f64,
    max_score: f64,
    hits: Vec<(f64, u64)>,
}

fn run_expert_tail_scan(target: f64, max_secs: f64, threads: usize) -> ExpertTailScan {
    let thresholds: Vec<f64> = vec![
        12.0, 14.0, 15.0, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0,
    ];
    println!(
        "\n=== Deep Expert (30x16/99) scan: target score >= {target:.2} (max {max_secs:.0}s, {threads} threads) ==="
    );
    let t0 = Instant::now();
    let deadline = t0 + Duration::from_secs_f64(max_secs);
    let found = std::sync::atomic::AtomicBool::new(false);
    let found_ref = &found;
    let thresh_ref = &thresholds;

    let results = thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|tid| {
                s.spawn(move || {
                    let config = BoardConfig::EXPERT;
                    let criteria = HuntCriteria::no_guess()
                        .with_difficulty_score(12.0..)
                        .with_start(HuntStart::RandomZeroRegion);
                    let mut hunter = BoardHunter::new(config, criteria);
                    let mut attempts = 0u64;
                    let mut counts = vec![0u64; thresh_ref.len()];
                    let mut max_score = 0.0f64;
                    let seed_base = (tid as u64 + 1)
                        .wrapping_mul(0xD1B5_4A32_D192_ED03)
                        .wrapping_add(0xE8F3_7A11);
                    let mut iter = 0u64;
                    while Instant::now() < deadline
                        && !found_ref.load(std::sync::atomic::Ordering::Relaxed)
                    {
                        let rem = deadline
                            .saturating_duration_since(Instant::now())
                            .min(Duration::from_millis(250));
                        if rem.is_zero() {
                            break;
                        }
                        let outcome = hunter
                            .hunt_with_limits(
                                SolveLimits::new().with_max_duration(rem),
                                seed_base.wrapping_add(iter),
                            )
                            .unwrap();
                        iter += 1;
                        attempts += outcome.attempts();
                        if let Some(hunted) = outcome.board() {
                            let sc = hunted.difficulty_score();
                            if sc > max_score {
                                max_score = sc;
                            }
                            for (idx, &t) in thresh_ref.iter().enumerate() {
                                if sc >= t {
                                    counts[idx] += 1;
                                }
                            }
                            if sc >= target {
                                found_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                                println!(
                                    "  FOUND score={sc:.3} (bbbv={}) on thread {tid} after {:.2}s",
                                    hunted.board().bbbv(),
                                    t0.elapsed().as_secs_f64()
                                );
                            }
                        }
                    }
                    (attempts, counts, max_score)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });

    let mut total_att = 0u64;
    let mut total_counts = vec![0u64; thresholds.len()];
    let mut max_score = 0.0f64;
    for (att, counts, ms) in results {
        total_att += att;
        if ms > max_score {
            max_score = ms;
        }
        for i in 0..thresholds.len() {
            total_counts[i] += counts[i];
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "  Scanned {total_att} attempts in {elapsed:.2}s ({:.0} att/s) | max_score={max_score:.3}",
        total_att as f64 / elapsed.max(1e-6)
    );
    let hits: Vec<(f64, u64)> = thresholds
        .into_iter()
        .zip(total_counts)
        .filter(|&(_, c)| c > 0)
        .collect();
    for &(s, c) in &hits {
        let act = total_att as f64 / c as f64;
        let est = HuntCriteria::no_guess()
            .with_difficulty_score(s..)
            .estimate_for(BoardConfig::EXPERT)
            .expected_attempts();
        println!(
            "  score>={s:4.1} | hits={c:4} | act={act:12.1} | est={est:12.1} | est/act={:.2}x",
            est / act
        );
    }
    let no_guess_est = 1.0
        / HuntCriteria::no_guess()
            .estimate_for(BoardConfig::EXPERT)
            .expected_attempts();
    ExpertTailScan {
        attempts: total_att,
        no_guess_est,
        max_score,
        hits,
    }
}

fn fit_and_print(
    specs: &[ConfigSpec],
    samples: &[SampleResult],
    expert_tail: Option<&ExpertTailScan>,
) {
    // 1. Print ready-to-paste CALIBRATION anchors
    println!("\n// === Ready-to-paste CALIBRATION block for src/hunt_estimate.rs ===");
    println!("const CALIBRATION: [CalibrationPoint; 4] = [");
    for (spec, res) in specs.iter().zip(samples.iter()) {
        if !spec.anchor {
            continue;
        }
        let cfg = spec.config;
        let playable = cfg.area().saturating_sub(9.min(cfg.area()));
        let ng_pct = 100.0 * res.scores.len() as f64 / res.attempts.max(1) as f64;
        println!(
            "    // {}: {}x{}/{} (playable={playable}, density={:.5}, ng={ng_pct:.2}%)",
            spec.label,
            cfg.width(),
            cfg.height(),
            cfg.mine_count(),
            cfg.mine_count() as f64 / cfg.area() as f64,
        );
        println!("    CalibrationPoint {{");
        println!(
            "        density: {:.1} / {:.1},",
            cfg.mine_count() as f64,
            cfg.area() as f64
        );
        println!("        wave_rates: [");
        for (i, &w) in res.wave_means.iter().enumerate() {
            println!("            {w:.6}, // {:?}", LEVELS[i]);
        }
        println!("        ],");
        println!("    }},");
    }
    println!("];");

    // 2. Fit 4-parameter power-law no-guess hazard: ln H = c0 + alpha * ln d + (k0 + k1 * d) * ln P
    let mut x_rows = Vec::new();
    let mut ys = Vec::new();
    let mut ws = Vec::new();
    for (spec, res) in specs.iter().zip(samples.iter()) {
        let ng = res.scores.len();
        if ng < 20 {
            continue;
        }
        let cfg = spec.config;
        let area = cfg.area() as f64;
        let playable = cfg.area().saturating_sub(9.min(cfg.area())) as f64;
        let density = cfg.mine_count() as f64 / area;
        let p_ng = (ng as f64 / res.attempts.max(1) as f64).clamp(1e-12, 0.999999);
        let h = -p_ng.ln();
        let mut w = h.max(0.25).powf(1.4);
        if matches!(
            spec.label,
            "Beginner (9x9/10, 12.3%)"
                | "Intermediate (16x16/40, 15.6%)"
                | "Expert (30x16/99, 20.6%)"
                | "24x30/151 (21.0%)"
                | "Large (50x50/525, 21.0%)"
        ) {
            w *= 2.5;
        }
        x_rows.push((1.0, density.ln(), playable.ln(), density * playable.ln()));
        ys.push(h.ln());
        ws.push(w);
    }
    if let Some(coef) = solve_wls_4(&x_rows, &ys, &ws) {
        let [c0, alpha, k0, k1] = coef;
        println!("\n// === Fitted 4-parameter power-law no-guess hazard (interpolate_rates) ===");
        println!("let k = ({k0:.3} + {k1:.3} * density).clamp(0.15, 0.85);");
        println!(
            "let total_hazard = ({c0:.3}_f64.exp() * density.max(1e-6).powf({alpha:.3}) * playable.max(1.0).powf(k)) * edge_taper;"
        );
        for (spec, res) in specs.iter().zip(samples.iter()) {
            let ng = res.scores.len();
            if ng < 20 {
                continue;
            }
            let cfg = spec.config;
            let area = cfg.area() as f64;
            let playable = cfg.area().saturating_sub(9.min(cfg.area())) as f64;
            let d = cfg.mine_count() as f64 / area;
            let h_act = -(ng as f64 / res.attempts.max(1) as f64).ln();
            let k = (k0 + k1 * d).clamp(0.15, 0.85);
            let h_pred = c0.exp() * d.powf(alpha) * playable.powf(k);
            println!(
                "  // {:<32} H_act={h_act:6.3} H_pred={h_pred:6.3} est_ng/act_ng={:.3}x",
                spec.label,
                (h_pred - h_act).exp()
            );
        }
    }

    // 3. Fit smooth Weibull-quadratic tail: tail = base_tail * exp(-(a * u^gamma + b * u^2))
    let base_tail = 1.0 - normal_cdf(0.05);
    let mut tail_pts: Vec<(f64, f64, f64, f64, f64)> = Vec::new(); // (d, log_area_ratio, u, ln_p, w)
    for (spec, res) in specs.iter().zip(samples.iter()) {
        if !spec.fit_tail || res.scores.len() < 1000 {
            continue;
        }
        let cfg = spec.config;
        let area = cfg.area() as f64;
        let density = cfg.mine_count() as f64 / area;
        let log_area_ratio = (area / EXPERT_AREA).max(0.05).ln();
        let (mean, stdev) = model_mean_stdev(&res.wave_means, area, density);
        let ng = res.scores.len() as f64;
        let weight_cfg = if spec.label.starts_with("Expert") {
            3.0
        } else {
            1.5
        };
        for s_int in 2..=20 {
            let s = s_int as f64;
            let hits = count_ge(&res.scores, s);
            if hits < 5 {
                continue;
            }
            let u = (s - mean) / stdev - 0.05;
            let p = hits as f64 / ng;
            if u > 0.25 && p > 0.0 && p < base_tail * 0.95 {
                tail_pts.push((
                    density,
                    log_area_ratio,
                    u,
                    p.ln(),
                    weight_cfg * (hits as f64 + 2.0).ln(),
                ));
            }
        }
    }
    if let Some(deep) = expert_tail
        && let Some(exp_idx) = specs.iter().position(|s| s.label.starts_with("Expert"))
    {
        let (mean, stdev) =
            model_mean_stdev(&samples[exp_idx].wave_means, EXPERT_AREA, EXPERT_DENSITY);
        let est_ng_total = deep.attempts as f64 * deep.no_guess_est;
        for &(s, hits) in &deep.hits {
            if hits < 2 {
                continue;
            }
            let u = (s - mean) / stdev - 0.05;
            let p = hits as f64 / est_ng_total.max(1.0);
            if u > 0.25 && p > 0.0 && p < base_tail * 0.95 {
                tail_pts.push((
                    EXPERT_DENSITY,
                    0.0,
                    u,
                    p.ln(),
                    4.0 * (hits as f64 + 2.0).ln(),
                ));
            }
        }
        let _ = deep.max_score;
    }

    let loss = |p: &[f64; 7]| -> f64 {
        let [a0, a_d, a_a, g0, g_a, g_low, b0] = *p;
        let mut sse = 0.0;
        let mut sw = 0.0;
        for &(d, l_a, u, ln_p, w) in &tail_pts {
            let d_delta = d - EXPERT_DENSITY;
            let low_d = (EXPERT_DENSITY - d).max(0.0);
            let a = (a0 + a_d * d_delta + a_a * l_a).clamp(1.05, 2.45);
            let gamma = (g0 + g_a * l_a - g_low * low_d).clamp(0.72, 1.25);
            let b = b0.max(0.0) * (1.0 - low_d / 0.03).max(0.0);
            let pred_ln = base_tail.ln() - (a * u.powf(gamma) + b * u * u);
            let diff = ln_p - pred_ln;
            sse += w * diff * diff;
            sw += w;
        }
        if sw > 0.0 {
            (sse / sw).sqrt()
        } else {
            f64::INFINITY
        }
    };

    let mut p = [1.77, -2.5, -0.25, 0.98, 0.12, 2.4, 0.012];
    for step in [0.15, 0.05, 0.02, 0.005] {
        for _ in 0..6 {
            for i in 0..7 {
                let s = if i == 6 { step * 0.02 } else { step };
                let mut best_v = p[i];
                let mut best_l = loss(&p);
                for delta in [-s, s] {
                    let mut cand = p;
                    cand[i] += delta;
                    let l = loss(&cand);
                    if l < best_l {
                        best_l = l;
                        best_v = cand[i];
                    }
                }
                p[i] = best_v;
            }
        }
    }
    let [a0, a_d, a_a, g0, g_a, g_low, b0] = p;
    println!(
        "\n// === Fitted Weibull-quadratic tail (skewed_score_cdf, rms_ln_err={:.4}) ===",
        loss(&p)
    );
    println!(
        "let a = ({a0:.2} {:+.2} * d_delta {:+.2} * log_area_ratio).clamp(1.05, 2.45);",
        a_d, a_a
    );
    println!(
        "let gamma = ({g0:.2} {:+.2} * log_area_ratio - {:.2} * low_d).clamp(0.72, 1.25);",
        g_a,
        g_low.max(0.0)
    );
    println!(
        "let b = {:.4} * (1.0 - low_d / 0.03).max(0.0);",
        b0.max(0.0)
    );
    println!("let tail = base_tail * (-(a * u.powf(gamma) + b * u * u)).exp();");
}

fn main() {
    let cli = parse_args();
    println!(
        "Running recalibrate_hunt_estimate (fit={}, scale={:.2}, threads={})...\n",
        cli.fit, cli.scale, cli.threads
    );

    let specs = if cli.fit {
        vec![
            ConfigSpec {
                label: "Beginner (9x9/10, 12.3%)",
                config: BoardConfig::BEGINNER,
                max_secs: 2.5,
                max_ng: 1_500_000,
                anchor: true,
                fit_tail: true,
                abs_scores: &[4.0, 6.0, 8.0, 10.0, 12.0],
            },
            ConfigSpec {
                label: "9x9/17 (21.0%)",
                config: BoardConfig::new(9, 9, 17),
                max_secs: 2.0,
                max_ng: 100_000,
                anchor: false,
                fit_tail: false,
                abs_scores: &[],
            },
            ConfigSpec {
                label: "Practice (12x12/30, 20.8%)",
                config: BoardConfig::new(12, 12, 30),
                max_secs: 3.0,
                max_ng: 350_000,
                anchor: false,
                fit_tail: true,
                abs_scores: &[4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            },
            ConfigSpec {
                label: "Intermediate (16x16/40, 15.6%)",
                config: BoardConfig::INTERMEDIATE,
                max_secs: 4.0,
                max_ng: 600_000,
                anchor: true,
                fit_tail: true,
                abs_scores: &[4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            },
            ConfigSpec {
                label: "16x16/53 (20.7%)",
                config: BoardConfig::new(16, 16, 53),
                max_secs: 2.5,
                max_ng: 100_000,
                anchor: false,
                fit_tail: true,
                abs_scores: &[6.0, 8.0, 10.0, 12.0],
            },
            ConfigSpec {
                label: "16x16/64 (25.0%)",
                config: BoardConfig::new(16, 16, 64),
                max_secs: 3.0,
                max_ng: 20_000,
                anchor: false,
                fit_tail: true,
                abs_scores: &[6.0, 8.0, 10.0, 12.0],
            },
            ConfigSpec {
                label: "20x20/82 (20.5%)",
                config: BoardConfig::new(20, 20, 82),
                max_secs: 2.5,
                max_ng: 60_000,
                anchor: false,
                fit_tail: false,
                abs_scores: &[],
            },
            ConfigSpec {
                label: "30x16/75 (15.6%)",
                config: BoardConfig::new(30, 16, 75),
                max_secs: 2.0,
                max_ng: 50_000,
                anchor: false,
                fit_tail: true,
                abs_scores: &[4.0, 6.0, 8.0, 10.0],
            },
            ConfigSpec {
                label: "Expert (30x16/99, 20.6%)",
                config: BoardConfig::EXPERT,
                max_secs: 3.5,
                max_ng: 100_000,
                anchor: true,
                fit_tail: true,
                abs_scores: &[6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
            },
            ConfigSpec {
                label: "30x16/108 (22.5%)",
                config: BoardConfig::new(30, 16, 108),
                max_secs: 2.5,
                max_ng: 50_000,
                anchor: false,
                fit_tail: true,
                abs_scores: &[6.0, 8.0, 10.0, 12.0],
            },
            ConfigSpec {
                label: "30x16/115 (24.0%)",
                config: BoardConfig::new(30, 16, 115),
                max_secs: 3.0,
                max_ng: 20_000,
                anchor: false,
                fit_tail: true,
                abs_scores: &[6.0, 8.0, 10.0, 12.0],
            },
            ConfigSpec {
                label: "Dense Expert (30x16/120, 25.0%)",
                config: BoardConfig::new(30, 16, 120),
                max_secs: 5.0,
                max_ng: 15_000,
                anchor: true,
                fit_tail: true,
                abs_scores: &[6.0, 8.0, 10.0, 12.0, 14.0],
            },
            ConfigSpec {
                label: "30x16/130 (27.1%)",
                config: BoardConfig::new(30, 16, 130),
                max_secs: 5.0,
                max_ng: 5_000,
                anchor: false,
                fit_tail: false,
                abs_scores: &[],
            },
            ConfigSpec {
                label: "24x30/151 (21.0%)",
                config: BoardConfig::new(24, 30, 151),
                max_secs: 3.5,
                max_ng: 60_000,
                anchor: false,
                fit_tail: true,
                abs_scores: &[6.0, 8.0, 10.0, 12.0, 14.0],
            },
            ConfigSpec {
                label: "Large (50x50/525, 21.0%)",
                config: BoardConfig::new(50, 50, 525),
                max_secs: 5.0,
                max_ng: 15_000,
                anchor: false,
                fit_tail: true,
                abs_scores: &[6.0, 8.0, 10.0],
            },
        ]
    } else {
        vec![
            ConfigSpec {
                label: "Beginner (9x9/10, 12.3%)",
                config: BoardConfig::BEGINNER,
                max_secs: 2.5,
                max_ng: 1_500_000,
                anchor: false,
                fit_tail: false,
                abs_scores: &[4.0, 6.0, 8.0, 10.0, 12.0],
            },
            ConfigSpec {
                label: "Practice (12x12/30, 20.8%)",
                config: BoardConfig::new(12, 12, 30),
                max_secs: 3.5,
                max_ng: 400_000,
                anchor: false,
                fit_tail: false,
                abs_scores: &[4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            },
            ConfigSpec {
                label: "Intermediate (16x16/40, 15.6%)",
                config: BoardConfig::INTERMEDIATE,
                max_secs: 4.0,
                max_ng: 600_000,
                anchor: false,
                fit_tail: false,
                abs_scores: &[4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            },
            ConfigSpec {
                label: "Expert (30x16/99, 20.6%)",
                config: BoardConfig::EXPERT,
                max_secs: 4.0,
                max_ng: 120_000,
                anchor: false,
                fit_tail: false,
                abs_scores: &[6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
            },
            ConfigSpec {
                label: "24x30/151 (21.0%)",
                config: BoardConfig::new(24, 30, 151),
                max_secs: 4.0,
                max_ng: 60_000,
                anchor: false,
                fit_tail: false,
                abs_scores: &[6.0, 8.0, 10.0, 12.0, 14.0],
            },
            ConfigSpec {
                label: "Dense Expert (30x16/120, 25.0%)",
                config: BoardConfig::new(30, 16, 120),
                max_secs: 6.0,
                max_ng: 15_000,
                anchor: false,
                fit_tail: false,
                abs_scores: &[6.0, 8.0, 10.0, 12.0, 14.0],
            },
            ConfigSpec {
                label: "Large (50x50/525, 21.0%)",
                config: BoardConfig::new(50, 50, 525),
                max_secs: 6.0,
                max_ng: 15_000,
                anchor: false,
                fit_tail: false,
                abs_scores: &[6.0, 8.0, 10.0],
            },
        ]
    };

    let mut samples = Vec::with_capacity(specs.len());
    for spec in &specs {
        let res = sample_config(spec, cli.threads, cli.scale);
        print_validation(spec, &res);
        samples.push(res);
    }

    let deep_tail = cli
        .expert_tail
        .map(|target| run_expert_tail_scan(target, cli.max_tail_secs, cli.threads));

    if cli.fit {
        fit_and_print(&specs, &samples, deep_tail.as_ref());
    }
}
