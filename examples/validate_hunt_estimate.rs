//! Single-threaded smoke validation for `hunt_estimate` (`easy`, `trivial`, Expert percentiles,
//! and hard-tier combinations).
//!
//! For full multi-threaded cross-configuration validation (`9x9`–`50x50`, `12%–25%` density),
//! deep Expert tail scanning, and refitting constants in `src/hunt_estimate.rs`, run:
//! `cargo run --release --example recalibrate_hunt_estimate -- --help`

use std::time::{Duration, Instant};

use minesweeper_solver::{
    BoardConfig, BoardHunter, DifficultyLevel, HuntCriteria, HuntEstimate, HuntStart, SolveLimits,
};

const LEVELS: [(&str, DifficultyLevel); 8] = [
    ("Basic", DifficultyLevel::Basic),
    ("Pair", DifficultyLevel::Pair),
    ("EndgameMineCount", DifficultyLevel::EndgameMineCount),
    ("TripleLinear", DifficultyLevel::TripleLinear),
    ("TripleCoupled", DifficultyLevel::TripleCoupled),
    ("MineCount", DifficultyLevel::MineCount),
    ("Contradiction", DifficultyLevel::Contradiction),
    ("Complex", DifficultyLevel::Complex),
];

struct EmpiricalBoardStats {
    attempts: u64,
    no_guess: u64,
    easy: u64,
    trivial: u64,
    wave_sums: [u64; 8],
    boards_with_wave: [u64; 8],
    ng_records: Vec<(f64, [u32; 8])>,
    us_per_att_fast: f64,
    us_per_att_detailed: f64,
}

fn measure_config(
    label: &str,
    config: BoardConfig,
    max_ng_boards: u64,
    max_duration: Duration,
) -> EmpiricalBoardStats {
    let mut wave_sums = [0u64; 8];
    let mut boards_with_wave = [0u64; 8];
    let mut ng_records = Vec::new();
    let mut attempts = 0u64;
    let mut no_guess = 0u64;
    let mut easy = 0u64;
    let mut trivial = 0u64;

    // Measure actual BoardHunter Fast and Detailed attempt speed (unsatisfiable wave count so
    // it runs continuously for the full 200ms probe).
    let mut fast_hunter = BoardHunter::new(
        config,
        HuntCriteria::no_guess().with_waves(DifficultyLevel::Pair, 999_999..),
    );
    let fast_probe = fast_hunter
        .hunt_with_limits(
            SolveLimits::new().with_max_duration(Duration::from_millis(200)),
            1u64,
        )
        .unwrap();
    let us_per_att_fast = if fast_probe.attempts() > 0 {
        200_000.0 / fast_probe.attempts() as f64
    } else {
        0.0
    };

    let mut det_hunter = BoardHunter::new(
        config,
        HuntCriteria::no_guess().with_difficulty_score(f64::INFINITY..),
    );
    let det_probe = det_hunter
        .hunt_with_limits(
            SolveLimits::new().with_max_duration(Duration::from_millis(250)),
            1u64,
        )
        .unwrap();
    let us_per_att_detailed = if det_probe.attempts() > 0 {
        250_000.0 / det_probe.attempts() as f64
    } else {
        0.0
    };

    let criteria = HuntCriteria::no_guess()
        .with_difficulty_score(0.0..)
        .with_start(HuntStart::RandomZeroRegion);
    let mut hunter = BoardHunter::new(config, criteria);

    let t0 = Instant::now();
    for i in 0..max_ng_boards {
        let rem = max_duration.saturating_sub(t0.elapsed());
        if rem.is_zero() {
            break;
        }
        let outcome = hunter
            .hunt_with_limits(SolveLimits::new().with_max_duration(rem), i + 1)
            .unwrap();
        attempts += outcome.attempts();
        let Some(hunted) = outcome.board() else {
            break;
        };
        no_guess += 1;
        let stats = hunted.inference_stats();
        let score = hunted.difficulty_score();
        let mut waves = [0u32; 8];
        match stats.peak_level() {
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
        for (idx, &(_, level)) in LEVELS.iter().enumerate() {
            let w = stats.wave_count(level);
            waves[idx] = w;
            if w > 0 {
                boards_with_wave[idx] += 1;
                wave_sums[idx] += u64::from(w);
            }
        }
        ng_records.push((score, waves));
    }
    let elapsed = t0.elapsed();

    println!(
        "\n=== {label} ({config}) | {attempts} attempts in {elapsed:.2?} ({no_guess} ng = {ng_pct:.2}%) | fast={us_per_att_fast:.1} us/att, detailed={us_per_att_detailed:.1} us/att ===",
        ng_pct = if attempts > 0 {
            100.0 * no_guess as f64 / attempts as f64
        } else {
            0.0
        },
    );
    println!(
        "  easy={easy} ({:.3}%), trivial={trivial} ({:.4}%)",
        100.0 * easy as f64 / attempts.max(1) as f64,
        100.0 * trivial as f64 / attempts.max(1) as f64,
    );
    if !ng_records.is_empty() {
        let mut scores: Vec<f64> = ng_records.iter().map(|r| r.0).collect();
        scores.sort_by(f64::total_cmp);
        let mean_s = scores.iter().sum::<f64>() / scores.len() as f64;
        let p = |pct: f64| {
            let idx =
                (((pct / 100.0) * scores.len() as f64).floor() as usize).min(scores.len() - 1);
            scores[idx]
        };
        println!(
            "  score_ng: mean={mean_s:.2}, p50={:.2}, p75={:.2}, p90={:.2}, p99={:.2}",
            p(50.0),
            p(75.0),
            p(90.0),
            p(99.0),
        );
    }
    for (idx, &(name, _)) in LEVELS.iter().enumerate() {
        let mean = if no_guess > 0 {
            wave_sums[idx] as f64 / no_guess as f64
        } else {
            0.0
        };
        let pct_ng = if no_guess > 0 {
            100.0 * boards_with_wave[idx] as f64 / no_guess as f64
        } else {
            0.0
        };
        println!(
            "  {name:<16}: mean_ng={mean:>7.4}, has_wave_ng={pct_ng:>6.2}% ({}/{no_guess})",
            boards_with_wave[idx]
        );
    }

    EmpiricalBoardStats {
        attempts,
        no_guess,
        easy,
        trivial,
        wave_sums,
        boards_with_wave,
        ng_records,
        us_per_att_fast,
        us_per_att_detailed,
    }
}

fn report_comparison(
    name: &str,
    est: HuntEstimate,
    actual_prob: f64,
    actual_us_per_att: Option<f64>,
) {
    let est_att = est.expected_attempts();
    let act_att = if actual_prob > 0.0 {
        1.0 / actual_prob
    } else {
        f64::INFINITY
    };
    let ratio = if act_att.is_finite() && est_att.is_finite() {
        est_att / act_att
    } else {
        f64::NAN
    };
    let est_dur = est
        .expected_duration()
        .map(|d| format!("{d:.2?}"))
        .unwrap_or_else(|| "None".into());
    let act_dur = actual_us_per_att
        .filter(|_| act_att.is_finite())
        .map(|us| format!("{:.2?}", Duration::from_secs_f64(act_att * us * 1e-6)))
        .unwrap_or_else(|| "-".into());
    println!(
        "  {name:<42} | est: {est_att:>10.1} att ({est_dur:>9}) | act: {act_att:>10.1} att ({act_dur:>9}) | ratio(est/act)={ratio:>7.2}x"
    );
}

fn main() {
    let expert = BoardConfig::EXPERT;
    let medium_large = BoardConfig::new(24, 30, 151); // 720 cells, 20.97%
    let huge = BoardConfig::new(50, 50, 525); // 2500 cells, 21.00%

    println!("Running empirical ground-truth measurements (release build recommended)...");
    let s_beg = measure_config(
        "Beginner",
        BoardConfig::BEGINNER,
        10_000,
        Duration::from_secs(2),
    );
    let s_int = measure_config(
        "Intermediate",
        BoardConfig::INTERMEDIATE,
        10_000,
        Duration::from_secs(2),
    );
    let s_exp = measure_config("Expert", expert, 15_000, Duration::from_secs(4));
    let s_24x30 = measure_config(
        "24x30 / 151 (21%)",
        medium_large,
        3_000,
        Duration::from_secs(4),
    );
    let s_50x50 = measure_config("50x50 / 525 (21%)", huge, 1_500, Duration::from_secs(4));

    // Validation 1 & 2: easy() and trivial() across Expert, 24x30, 50x50 (+ Beginner/Int sanity)
    println!("\n=== Validation 1 & 2: easy() and trivial() ===");
    for (label, cfg, st) in [
        ("Beginner", BoardConfig::BEGINNER, &s_beg),
        ("Intermediate", BoardConfig::INTERMEDIATE, &s_int),
        ("Expert", expert, &s_exp),
        ("24x30/151", medium_large, &s_24x30),
        ("50x50/525", huge, &s_50x50),
    ] {
        let fast_us = Some(st.us_per_att_fast);
        report_comparison(
            &format!("{label} no_guess"),
            HuntCriteria::no_guess().estimate_for(cfg),
            st.no_guess as f64 / st.attempts as f64,
            fast_us,
        );
        report_comparison(
            &format!("{label} easy"),
            HuntCriteria::easy().estimate_for(cfg),
            st.easy as f64 / st.attempts as f64,
            fast_us,
        );
        report_comparison(
            &format!("{label} trivial"),
            HuntCriteria::trivial().estimate_for(cfg),
            st.trivial as f64 / st.attempts as f64,
            fast_us,
        );
    }

    // Validation 3: Expert percentile score hunts (P50..P99.99)
    let mut exp_scores: Vec<f64> = s_exp.ng_records.iter().map(|r| r.0).collect();
    exp_scores.sort_by(f64::total_cmp);
    let n_ng = exp_scores.len();
    let pct_val = |p: f64| -> f64 {
        let idx = (((p / 100.0) * n_ng as f64).floor() as usize).min(n_ng - 1);
        exp_scores[idx]
    };
    let p50 = pct_val(50.0);
    let p75 = pct_val(75.0);
    let p90 = pct_val(90.0);
    let p95 = pct_val(95.0);
    let p99 = pct_val(99.0);
    let p999 = pct_val(99.9);
    let p9999 = pct_val(99.99);
    println!(
        "\n=== Validation 3: Expert score thresholds (observed among {n_ng} no-guess of {}) ===",
        s_exp.attempts
    );
    println!(
        "  Observed Expert scores: P50={p50:.2}, P75={p75:.2}, P90={p90:.2}, P95={p95:.2}, P99={p99:.2}, P99.9={p999:.2}, P99.99={p9999:.2}"
    );
    let det_us_exp = Some(s_exp.us_per_att_detailed);
    for (name, thresh, p_frac) in [
        ("Expert >= P50", p50, 0.50),
        ("Expert >= P75", p75, 0.25),
        ("Expert >= P90", p90, 0.10),
        ("Expert >= P95", p95, 0.05),
        ("Expert >= P99", p99, 0.01),
        ("Expert >= P99.9", p999, 0.001),
        ("Expert >= P99.99", p9999, 0.0001),
    ] {
        let actual_prob = (s_exp.no_guess as f64 / s_exp.attempts as f64) * p_frac;
        report_comparison(
            &format!("{name} ({thresh:.2}..)"),
            HuntCriteria::no_guess()
                .with_difficulty_score(thresh..)
                .estimate_for(expert),
            actual_prob,
            det_us_exp,
        );
    }

    // Validation 4: Up to P99.9 score + required TripleLinear / Contradiction / Complex
    println!("\n=== Validation 4: Expert ..={p999:.2} (P99.9) + required hard tier ===");
    let triple_cnt = s_exp
        .ng_records
        .iter()
        .filter(|(sc, w)| *sc <= p999 && (w[3] > 0 || w[4] > 0))
        .count() as f64;
    let contra_cnt = s_exp
        .ng_records
        .iter()
        .filter(|(sc, w)| *sc <= p999 && w[6] > 0)
        .count() as f64;
    let complex_cnt = s_exp
        .ng_records
        .iter()
        .filter(|(sc, w)| *sc <= p999 && w[7] > 0)
        .count() as f64;
    let _ = (
        &s_beg.wave_sums,
        &s_int.wave_sums,
        &s_24x30.boards_with_wave,
        &s_50x50.boards_with_wave,
    );
    report_comparison(
        "Expert <=P99.9 + TripleLinear>=1",
        HuntCriteria::no_guess()
            .with_difficulty_score(..=p999)
            .with_waves(DifficultyLevel::TripleLinear, 1..)
            .estimate_for(expert),
        triple_cnt / s_exp.attempts as f64,
        det_us_exp,
    );
    report_comparison(
        "Expert <=P99.9 + Contradiction>=1",
        HuntCriteria::no_guess()
            .with_difficulty_score(..=p999)
            .with_waves(DifficultyLevel::Contradiction, 1..)
            .estimate_for(expert),
        contra_cnt / s_exp.attempts as f64,
        det_us_exp,
    );
    report_comparison(
        "Expert <=P99.9 + Complex>=1",
        HuntCriteria::no_guess()
            .with_difficulty_score(..=p999)
            .with_waves(DifficultyLevel::Complex, 1..)
            .estimate_for(expert),
        complex_cnt / s_exp.attempts as f64,
        det_us_exp,
    );
}
