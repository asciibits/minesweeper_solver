use minesweeper_solver::{
    AggregatedMetrics, BoardConfig, CellValue, Dimensions, Game, LevelGranularity, Point,
    SolveOptions, StartConstraint,
};
use rand::{Rng, RngExt, SeedableRng, rng, rngs::StdRng};

#[derive(Clone, Copy)]
#[allow(dead_code)]
enum StartMode {
    /// Picks a random cell and guarantees its 3×3 neighborhood is mine-free so the first click
    /// expands a zero region.
    RandomZeroRegion,
    /// Opens the top-left corner `(0, 0)` with only that cell guaranteed mine-free.
    SafeCorner,
    /// Picks a random cell with only that cell guaranteed mine-free.
    RandomSafeCell,
}

#[derive(Clone, Copy)]
struct PlaythroughConfig {
    board_config: BoardConfig,
    start_mode: StartMode,
    continue_after_loss: bool,
    tally_guess_boards: bool,
}

fn main() {
    let rng = &mut rng();

    let mut metrics = AggregatedMetrics::default();

    let config = PlaythroughConfig {
        board_config: BoardConfig::EXPERT,
        start_mode: StartMode::RandomZeroRegion,
        continue_after_loss: true,
        tally_guess_boards: true,
    };

    let warmup_count = 200;
    let count = 10000;

    let mut warmup_metrics = AggregatedMetrics::default();
    let mut game = Game::empty(config.board_config.dimensions);
    for _ in 0..warmup_count {
        let seed = rng.next_u64();
        test_single_random_incremental_play_through(
            &mut game,
            config,
            &mut warmup_metrics,
            &mut StdRng::seed_from_u64(seed),
        );
    }
    std::hint::black_box(&warmup_metrics);

    let mut wins = 0;

    for _seed in 0..count {
        // Uncomment below for some determinism
        let seed = rng.next_u64(); // use _seed for determinism
        // eprintln!("Using random seed: {seed}");
        if test_single_random_incremental_play_through(
            &mut game,
            config,
            &mut metrics,
            &mut StdRng::seed_from_u64(seed),
        ) {
            wins += 1;
        }
    }

    println!("For incremental:\n{metrics:#}");
    println!(
        "Real win rate: {wins}/{count}: {:.2}%",
        wins as f64 / count as f64 * 100.0
    );
}

fn test_single_random_incremental_play_through(
    game: &mut Game,
    config: PlaythroughConfig,
    metrics: &mut AggregatedMetrics,
    rng: &mut impl Rng,
) -> bool {
    let PlaythroughConfig {
        board_config:
            BoardConfig {
                dimensions: Dimensions { width, height },
                mine_count,
            },
        start_mode,
        continue_after_loss,
        tally_guess_boards,
    } = config;
    let start_pt = match start_mode {
        StartMode::SafeCorner => Point { x: 0, y: 0 },
        StartMode::RandomZeroRegion | StartMode::RandomSafeCell => Point {
            x: rng.random_range(0..width),
            y: rng.random_range(0..height),
        },
    };
    match start_mode {
        StartMode::RandomZeroRegion => {
            game.reset_random(mine_count, StartConstraint::ZeroRegion(start_pt), || {
                rng.next_u64()
            })
            .unwrap();
        }
        StartMode::SafeCorner | StartMode::RandomSafeCell => {
            game.reset_random(mine_count, StartConstraint::SafeCell(start_pt), || {
                rng.next_u64()
            })
            .unwrap();
        }
    }
    game.expand_points([start_pt]);

    let mut loop_count = 0;
    let mut lost = false;
    let mut has_guess = false;
    loop {
        game.mine_field_mut().solve_with_options(
            SolveOptions::new()
                .with_return_early(true)
                .with_level_granularity(LevelGranularity::Detailed),
        );
        if !game.expand_inferred_safe() {
            has_guess = true;
            if let Some(hint) = game.mine_field_mut().hint() {
                let mut pt = hint.point();
                if game.cell_value(pt) == CellValue::Mine {
                    lost = true;
                    if !continue_after_loss {
                        break;
                    }
                    let Some(safe_pt) = game
                        .mine_field()
                        .frontier_cells()
                        .map(|fc| fc.point)
                        .chain(game.mine_field().exterior_cells())
                        .find(|&p| game.cell_value(p) != CellValue::Mine)
                    else {
                        break;
                    };
                    pt = safe_pt;
                }
                game.expand_points([pt]);
            } else {
                break;
            }
        }

        if game.mine_field().is_won() {
            break;
        }

        loop_count += 1;
        if loop_count >= width * height {
            panic!("Loop count exceeded limit: {loop_count}");
        }
    }
    if tally_guess_boards || !has_guess {
        metrics.apply_metrics(&game.mine_field().metrics());
    }
    !lost
}
