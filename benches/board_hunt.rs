#![feature(test)]

extern crate test;

use minesweeper_solver::{BoardConfig, BoardHunter, HuntCriteria, HuntStrategy, Point};
use std::hint::black_box;
use test::Bencher;

const EXPERT_START: Point = Point::new(15, 8);
const HUNT_SEED: u64 = 0;

fn hunt_no_guess_boards(
    seed: u64,
    hunt_criteria: HuntCriteria,
    target_boards: usize,
) -> (usize, u64) {
    let mut hunter = BoardHunter::new(BoardConfig::EXPERT, hunt_criteria);
    let mut state = seed;
    let mut total_attempts = 0u64;

    for _ in 0..target_boards {
        state = state.wrapping_add(1);
        let board = hunter
            .hunt(EXPERT_START, state)
            .expect("valid expert hunt start");
        total_attempts += board.attempts();
        black_box(board);
    }

    (target_boards, total_attempts)
}

#[bench]
fn bench_hunt_no_guess_expert_25_boards(b: &mut Bencher) {
    let board_count = 25;
    let hunt_strategy = HuntCriteria::no_guess();
    let (found, attempts) = hunt_no_guess_boards(HUNT_SEED, hunt_strategy, board_count);
    let rate = 100.0 * found as f64 / attempts as f64;
    eprintln!(
        "[hunt no-guess expert {}] found {found}/{attempts} boards ({rate:.1}%)",
        BoardConfig::EXPERT
    );

    b.iter(|| black_box(hunt_no_guess_boards(HUNT_SEED, hunt_strategy, board_count)));
}

#[bench]
fn bench_hunt_no_guess_expert_25_boards_guided_repair(b: &mut Bencher) {
    let board_count = 25;
    let hunt_strategy = HuntCriteria::no_guess().with_strategy(HuntStrategy::GuidedRepair);
    let (found, attempts) = hunt_no_guess_boards(HUNT_SEED, hunt_strategy, board_count);
    let rate = 100.0 * found as f64 / attempts as f64;
    eprintln!(
        "[hunt no-guess expert {}] found {found}/{attempts} boards ({rate:.1}%)",
        BoardConfig::EXPERT
    );

    b.iter(|| black_box(hunt_no_guess_boards(HUNT_SEED, hunt_strategy, board_count)));
}

#[bench]
fn bench_hunt_hard_expert_2_boards_guided_repair(b: &mut Bencher) {
    let board_count = 2;
    let hunt_strategy = HuntCriteria::no_guess()
        .with_min_difficulty_score(7.0)
        .with_strategy(HuntStrategy::GuidedRepair);
    let (found, attempts) = hunt_no_guess_boards(HUNT_SEED, hunt_strategy, board_count);
    let rate = 100.0 * found as f64 / attempts as f64;
    eprintln!(
        "[hunt insane expert {}] found {found}/{attempts} boards ({rate:.1}%)",
        BoardConfig::EXPERT
    );

    b.iter(|| black_box(hunt_no_guess_boards(HUNT_SEED, hunt_strategy, board_count)));
}
