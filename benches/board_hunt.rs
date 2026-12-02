#![feature(test)]

extern crate test;

use minesweeper_solver::{BoardHunter, HuntConfig, Point};
use std::hint::black_box;
use test::Bencher;

const EXPERT_WIDTH: u32 = 30;
const EXPERT_HEIGHT: u32 = 16;
const EXPERT_MINES: u32 = 99;
const EXPERT_START: Point = Point::new(15, 8);
const HUNT_SEED: u64 = 0;
const TARGET_NO_GUESS_BOARDS: usize = 20;

fn hunt_no_guess_boards(seed: u64, target_boards: usize, config: &HuntConfig) -> (usize, u64) {
    let mut hunter = BoardHunter::new();
    let mut state = seed;
    let mut total_attempts = 0u64;

    for _ in 0..target_boards {
        state = state.wrapping_add(1);
        let board = hunter
            .hunt_with_seed(config, state)
            .expect("valid expert hunt config");
        total_attempts += board.attempts();
        black_box(board);
    }

    (target_boards, total_attempts)
}

#[bench]
fn bench_hunt_no_guess_expert_20_boards(b: &mut Bencher) {
    let config = HuntConfig::no_guess(EXPERT_WIDTH, EXPERT_HEIGHT, EXPERT_MINES, EXPERT_START);
    let (found, attempts) = hunt_no_guess_boards(HUNT_SEED, TARGET_NO_GUESS_BOARDS, &config);
    let rate = 100.0 * found as f64 / attempts as f64;
    eprintln!(
        "[hunt no-guess expert {EXPERT_WIDTH}x{EXPERT_HEIGHT}/{EXPERT_MINES}] found {found}/{attempts} boards ({rate:.1}%)"
    );

    b.iter(|| {
        black_box(hunt_no_guess_boards(
            HUNT_SEED,
            TARGET_NO_GUESS_BOARDS,
            &config,
        ))
    });
}
