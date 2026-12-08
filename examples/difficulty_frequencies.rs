use std::time::Instant;

use minesweeper_solver::{
    BoardConfig, BoardHunter, DifficultyLevel, HuntCriteria, Point, StartConstraint,
};

const LEVELS: [(&str, DifficultyLevel); 8] = [
    ("Basic", DifficultyLevel::Basic),
    ("Pair", DifficultyLevel::Pair),
    ("EndgameMineCount", DifficultyLevel::EndgameMineCount),
    ("TripleLinear", DifficultyLevel::TripleLinear),
    ("TripleCoupled", DifficultyLevel::TripleCoupled),
    ("Bifurcation", DifficultyLevel::Bifurcation),
    ("MineCount", DifficultyLevel::MineCount),
    ("Complex", DifficultyLevel::Complex),
];

fn sample_config(label: &str, config: BoardConfig, start: Point, target_boards: usize) {
    // Setting a trivial difficulty_score range enables `LevelGranularity::Detailed`
    // while accepting all no-guess boards.
    let criteria = HuntCriteria::no_guess()
        .with_difficulty_score(0.0..)
        .with_start_constraint(StartConstraint::ZeroRegion(start));
    let mut hunter = BoardHunter::new(config, criteria);

    let mut boards_with_wave = [0usize; LEVELS.len()];
    let mut boards_peaking_at = [0usize; LEVELS.len()];
    let mut total_waves = [0u64; LEVELS.len()];
    let mut scores = Vec::with_capacity(target_boards);
    let mut total_attempts = 0u64;

    let t0 = Instant::now();
    for i in 0..target_boards {
        let seed = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul((i as u64) + 1);
        let hunted = hunter.hunt(seed).unwrap();
        total_attempts += hunted.attempts();
        scores.push(hunted.difficulty_score());

        let stats = hunted.inference_stats();
        let peak = stats.peak_level();
        for (idx, &(_, level)) in LEVELS.iter().enumerate() {
            let waves = stats.wave_count(level);
            if waves > 0 {
                boards_with_wave[idx] += 1;
                total_waves[idx] += u64::from(waves);
            }
            if peak == Some(level) {
                boards_peaking_at[idx] += 1;
            }
        }
    }
    let elapsed = t0.elapsed();

    let n = target_boards as f64;
    let ng_rate = 100.0 * n / total_attempts as f64;
    scores.sort_by(f64::total_cmp);
    let score_mean = scores.iter().sum::<f64>() / n;
    let p50 = scores[target_boards / 2];
    let p90 = scores[(target_boards * 90) / 100];
    let p99 = scores[(target_boards * 99) / 100];
    let score_max = scores[target_boards - 1];
    println!(
        "\n=== {label} ({config}, start {start}): {target_boards} no-guess boards in {total_attempts} attempts ({ng_rate:.2}% no-guess, {elapsed:.2?}) ==="
    );
    println!(
        "Score: mean {score_mean:.2}, median {p50:.2}, p90 {p90:.2}, p99 {p99:.2}, max {score_max:.2}"
    );
    println!(
        "{:<18} {:>9} {:>8} {:>9} {:>8} {:>10} {:>12} {:>12}",
        "DifficultyLevel",
        "Wave>=1",
        "NG %",
        "Peak",
        "Peak %",
        "MeanWaves",
        "E[no-guess]",
        "E[attempts]"
    );

    for (idx, &(name, _)) in LEVELS.iter().enumerate() {
        let with_wave = boards_with_wave[idx];
        let peak_cnt = boards_peaking_at[idx];
        let ng_pct = 100.0 * with_wave as f64 / n;
        let peak_pct = 100.0 * peak_cnt as f64 / n;
        let mean_waves = total_waves[idx] as f64 / n;
        let expected_ng = if with_wave > 0 {
            format!("{:.1}", n / with_wave as f64)
        } else {
            "-".to_string()
        };
        let expected_attempts = if with_wave > 0 {
            format!("{:.1}", total_attempts as f64 / with_wave as f64)
        } else {
            "-".to_string()
        };
        println!(
            "{name:<18} {with_wave:>9} {ng_pct:>7.2}% {peak_cnt:>9} {peak_pct:>7.2}% {mean_waves:>10.3} {expected_ng:>12} {expected_attempts:>12}"
        );
    }
}

fn main() {
    sample_config("Beginner", BoardConfig::BEGINNER, Point::new(4, 4), 10_000);
    sample_config(
        "Intermediate",
        BoardConfig::INTERMEDIATE,
        Point::new(8, 8),
        5_000,
    );
    sample_config("Expert", BoardConfig::EXPERT, Point::new(15, 7), 2_000);
}
