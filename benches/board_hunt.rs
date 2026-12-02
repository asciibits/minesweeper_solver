#![feature(test)]

extern crate test;

use minesweeper_solver::{FieldBuilder, Point};
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::hint::black_box;
use test::Bencher;

const EXPERT_WIDTH: u32 = 30;
const EXPERT_HEIGHT: u32 = 16;
const EXPERT_MINES: u32 = 99;
const HUNT_SEED: u64 = 0;
const TARGET_NO_GUESS_BOARDS: usize = 20;

fn is_no_guess_board(
    builder: &mut FieldBuilder,
    start_pt: Point,
    width: u32,
    height: u32,
    inferred: &mut Vec<Point>,
) -> bool {
    builder.expand_points([start_pt]);
    let max_steps = (width * height) as usize;
    for _ in 0..max_steps {
        let field = builder.mine_field();
        if field.is_won() {
            return true;
        }

        inferred.clear();
        inferred.extend(field.cleared_cells());
        if inferred.is_empty() {
            if !field.solve_until_cleared() {
                return false;
            }
            inferred.extend(field.cleared_cells());
            if inferred.is_empty() {
                return false;
            }
        }

        builder.expand_points(inferred.drain(..));
    }
    false
}

fn hunt_no_guess_boards(
    seed: u64,
    target_boards: usize,
    width: u32,
    height: u32,
    mine_count: u32,
) -> (usize, usize) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut inferred = Vec::with_capacity((width * height) as usize);
    let mut builder: Option<FieldBuilder> = None;
    let mut found = 0usize;
    let mut attempts = 0usize;

    while found < target_boards {
        attempts += 1;
        let start_pt = Point {
            x: rng.random_range(0..width),
            y: rng.random_range(0..height),
        };
        let b = match builder.as_mut() {
            Some(b) => {
                b.reset_random_with_zero_region(width, height, mine_count, start_pt, |cells| {
                    cells.shuffle(&mut rng)
                });
                b
            }
            None => builder.insert(FieldBuilder::random_with_zero_region(
                width,
                height,
                mine_count,
                start_pt,
                |cells| cells.shuffle(&mut rng),
            )),
        };
        if is_no_guess_board(b, start_pt, width, height, &mut inferred) {
            found += 1;
            black_box(b.mine_field());
        }
    }

    (found, attempts)
}

#[bench]
fn bench_hunt_no_guess_expert_20_boards(b: &mut Bencher) {
    let (found, attempts) = hunt_no_guess_boards(
        HUNT_SEED,
        TARGET_NO_GUESS_BOARDS,
        EXPERT_WIDTH,
        EXPERT_HEIGHT,
        EXPERT_MINES,
    );
    let rate = 100.0 * found as f64 / attempts as f64;
    eprintln!(
        "[hunt no-guess expert {EXPERT_WIDTH}x{EXPERT_HEIGHT}/{EXPERT_MINES}] found {found}/{attempts} boards ({rate:.1}%)"
    );

    b.iter(|| {
        black_box(hunt_no_guess_boards(
            HUNT_SEED,
            TARGET_NO_GUESS_BOARDS,
            EXPERT_WIDTH,
            EXPERT_HEIGHT,
            EXPERT_MINES,
        ))
    });
}
