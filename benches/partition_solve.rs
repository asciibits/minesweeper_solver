#![feature(test)]

extern crate test;

use minesweeper_solver::{FieldBuilder, MineField, Point};
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::hint::black_box;
use test::Bencher;

fn create_opened_boards(count: usize, width: u32, height: u32, mine_count: u32) -> Vec<MineField> {
    let mut boards = Vec::with_capacity(count);
    let mut seed = 0u64;
    while boards.len() < count {
        let mut rng = StdRng::seed_from_u64(seed);
        seed += 1;
        let start_pt = Point {
            x: rng.random_range(0..width),
            y: rng.random_range(0..height),
        };
        let mut builder =
            FieldBuilder::random_with_zero_region(width, height, mine_count, start_pt, |cells| {
                cells.shuffle(&mut rng)
            });
        builder.expand_points([start_pt]);
        if builder.safe_frontier_hint(|_| 0).is_some() {
            boards.push(builder.into_mine_field());
        }
    }
    boards
}

#[bench]
fn bench_partition_solve_30x24_1000_boards(b: &mut Bencher) {
    let templates = create_opened_boards(1000, 30, 24, 130);

    b.iter(|| {
        for template in &templates {
            let mut field = template.clone();
            field.solve_partitions();
            black_box(field);
        }
    });
}

#[bench]
fn bench_partition_solve_100x100_100_boards(b: &mut Bencher) {
    let templates = create_opened_boards(100, 100, 100, 1806);

    b.iter(|| {
        for template in &templates {
            let mut field = template.clone();
            field.solve_partitions();
            black_box(field);
        }
    });
}
