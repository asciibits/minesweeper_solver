use std::assert_matches;

use minesweeper_solver::{AggregatedMetrics, CellValue, Game, Point, StartConstraint};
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
    width: u32,
    height: u32,
    mine_count: u32,
    start_mode: StartMode,
    continue_after_loss: bool,
}

fn main() {
    let rng = &mut rng();

    let mut metrics = AggregatedMetrics::default();
    let mut validation_metrics = AggregatedMetrics::default();

    let config = PlaythroughConfig {
        width: 30,
        height: 16,
        mine_count: 99,
        start_mode: StartMode::RandomZeroRegion,
        continue_after_loss: true,
    };

    let warmup_count = 200;
    let count = 1000;

    let mut warmup_metrics = AggregatedMetrics::default();
    let mut warmup_validation = AggregatedMetrics::default();
    let mut game = Game::empty(config.width, config.height).unwrap();
    for _ in 0..warmup_count {
        let seed = rng.next_u64();
        test_single_random_incremental_play_through(
            &mut game,
            config,
            &mut warmup_metrics,
            &mut warmup_validation,
            &mut StdRng::seed_from_u64(seed),
        );
    }
    std::hint::black_box(&warmup_metrics);

    for _seed in 0..count {
        // Uncomment below for some determinism
        let seed = rng.next_u64(); // use _seed for determinism
        // eprintln!("Using random seed: {seed}");
        test_single_random_incremental_play_through(
            &mut game,
            config,
            &mut metrics,
            &mut validation_metrics,
            &mut StdRng::seed_from_u64(seed),
        );
    }

    println!("For incremental:\n{metrics:#}");
    if !validation_metrics.is_empty() {
        println!("For validation:\n{validation_metrics:#}");
    }
}

fn test_single_random_incremental_play_through(
    game: &mut Game,
    config: PlaythroughConfig,
    metrics: &mut AggregatedMetrics,
    _validation_metrics: &mut AggregatedMetrics,
    rng: &mut impl Rng,
) {
    let PlaythroughConfig {
        width,
        height,
        mine_count,
        start_mode,
        continue_after_loss,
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
    loop {
        game.mine_field_mut().solve_until_safe();
        #[cfg(feature = "debug-playthrough")]
        {
            // DetailMineField::eprintln(&builder.field);
            eprintln!("{}", game.mine_field().colored());
        }
        let inferred: Vec<_> = game.mine_field().inferred_safe_cells().collect();
        if inferred.is_empty() {
            if let Some(mut pt) = game.mine_field().best_guess() {
                if game.cell_value(pt) == CellValue::Mine {
                    if !continue_after_loss {
                        break;
                    }
                    let Some(hint_pt) = game.hint() else {
                        break;
                    };
                    pt = hint_pt;
                }
                assert_eq!(game.mine_field().cell(pt).value, CellValue::Unknown);
                game.expand_points([pt]);
                assert_ne!(game.mine_field().cell(pt).value, CellValue::Unknown);
            } else {
                break;
            }
        } else {
            for &p in inferred.iter() {
                assert_matches!(game.board().cell_value(p), CellValue::Opened(_));
            }
            game.expand_points(inferred);
        }

        // compare against a fresh (non incremental) MineField
        // validate_incremental_field(&builder.field, _validation_metrics);

        loop_count += 1;
        if loop_count >= width * height {
            panic!("Loop count exceeded limit: {loop_count}");
        }
    }
    metrics.apply_metrics(&game.mine_field().metrics());
}
