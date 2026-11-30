#![feature(test)]

extern crate test;

use minesweeper_solver::{CellValue, FieldBuilder, InferredValue, MineField, Point};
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

fn count_active_frontier_cells(field: &MineField) -> (usize, usize) {
    let width = field.width();
    let height = field.height();
    let mut opened = 0usize;
    let mut unknown = 0usize;

    for y in 0..height {
        for x in 0..width {
            let entry = field.cell(Point { x, y });
            let (want_opened, is_candidate) = match entry.value {
                CellValue::Unknown if entry.inferred == InferredValue::None => (true, true),
                CellValue::Opened(1..=8) => (false, true),
                _ => (false, false),
            };
            if !is_candidate {
                continue;
            }

            let mut matches_neighbor = false;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || nx >= width as i32 || ny < 0 || ny >= height as i32 {
                        continue;
                    }
                    let n = field.cell(Point {
                        x: nx as u32,
                        y: ny as u32,
                    });
                    let hit = if want_opened {
                        matches!(n.value, CellValue::Opened(_))
                    } else {
                        n.value == CellValue::Unknown && n.inferred == InferredValue::None
                    };
                    if hit {
                        matches_neighbor = true;
                        break;
                    }
                }
                if matches_neighbor {
                    break;
                }
            }
            if matches_neighbor {
                if want_opened {
                    unknown += 1;
                } else {
                    opened += 1;
                }
            }
        }
    }

    (opened, unknown)
}

fn create_random_strip_boards(
    count: usize,
    width: u32,
    height: u32,
    mine_count: u32,
) -> Vec<MineField> {
    let mut candidates: Vec<Point> = (2..height)
        .flat_map(|y| (0..width).map(move |x| Point { x, y }))
        .collect();
    let mut boards = Vec::with_capacity(count);
    let mut seed = 0u64;

    while boards.len() < count {
        let mut rng = StdRng::seed_from_u64(seed);
        seed += 1;
        candidates.shuffle(&mut rng);
        let mut builder = FieldBuilder::from_points(
            width,
            height,
            candidates[..mine_count as usize].iter().copied(),
        );
        // Rows 0 and 1 are mine-free, so expanding (0, 0) reveals the full top strip plus any
        // connected zero pockets extending into rows 2+.
        builder.expand_points([Point { x: 0, y: 0 }]);

        let (opened, unknown) = count_active_frontier_cells(builder.mine_field());
        if opened <= 128 && unknown <= 128 && builder.safe_frontier_hint(|_| 0).is_some() {
            boards.push(builder.into_mine_field());
        }
    }

    boards
}

fn create_midgame_dense_boards(
    count: usize,
    width: u32,
    height: u32,
    mine_count: u32,
    min_frontier_unknowns: usize,
) -> Vec<MineField> {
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

        while boards.len() < count {
            let inferred: Vec<Point> = {
                let field = builder.mine_field();
                field
                    .recent_inferred()
                    .filter(|&pt| field.cell(pt).inferred == InferredValue::Safe)
                    .collect()
            };
            if !inferred.is_empty() {
                builder.expand_points(inferred);
                continue;
            }

            if count_active_frontier_cells(builder.mine_field()).1 >= min_frontier_unknowns
                && builder.safe_frontier_hint(|_| 0).is_some()
            {
                boards.push(builder.mine_field().clone());
            }

            builder.mine_field().solve_partitions();
            let partition_safe: Vec<Point> = {
                let field = builder.mine_field();
                field
                    .recent_inferred()
                    .filter(|&pt| field.cell(pt).inferred == InferredValue::Safe)
                    .collect()
            };
            if !partition_safe.is_empty() {
                builder.expand_points(partition_safe);
            } else if let Some(pt) = builder.safe_frontier_hint(|max| rng.random_range(0..max)) {
                builder.expand_points([pt]);
            } else {
                break;
            }
        }
    }

    boards
}

fn create_u128_complex_boards() -> Vec<MineField> {
    let mut boards = Vec::new();

    // 1. Coupled multi-pocket + 1/2-bridge ladders (114 unknowns, 37 opened clues -> u128).
    for variant in 0..4usize {
        let width = 39usize;
        let mut rows = vec![vec!['@'; width]; 7];
        for k in 0..19usize {
            let c = 2 * k + 1;
            if k % 2 == 0 {
                for dx in [0isize, 1, 2] {
                    rows[0][(c as isize + dx - 1) as usize] = '.';
                }
                rows[1][c - 1] = '.';
                rows[1][c] = if (k + variant) % 3 == 0 { '3' } else { '2' };
                rows[1][c + 1] = '.';
                rows[2][c] = '.';
            } else {
                rows[4][c] = '.';
                rows[5][c - 1] = '.';
                rows[5][c] = if (k + variant) % 4 == 1 { '2' } else { '3' };
                rows[5][c + 1] = '.';
                for dx in [0isize, 1, 2] {
                    rows[6][(c as isize + dx - 1) as usize] = '.';
                }
            }
            if k < 18 {
                rows[3][c + 1] = if (k + variant) % 3 == 0 { '2' } else { '1' };
            }
        }
        let ladder_spec: String = rows
            .into_iter()
            .map(|r| r.into_iter().collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        let field = MineField::create(&ladder_spec);
        boards.push(field);
    }

    // 2. Coupled 2-edge unknown waves (35..44 clues, 70..88 unknowns > 64 -> u128):
    // top/bottom unknown rows share clue columns of multi-cell groups with periodic branching.
    for variant in 0..6usize {
        let wave_w = 35 + variant * 2; // 70..=90 unknowns (> 64, <= 128)
        let wave_clues: String = (0..wave_w)
            .map(|i| match (i + variant) % 4 {
                1 | 2 => '2',
                3 if (i / 4) % 2 == 0 => '2',
                _ => '1',
            })
            .collect();
        let wave_unknown: String = ".".repeat(wave_w);
        let wave_spec = format!("{wave_unknown}\n{wave_clues}\n{wave_unknown}");
        let field = MineField::create(&wave_spec);
        boards.push(field);
    }

    boards
}

fn create_u128_strip_boards(count: usize, width: u32, height: u32) -> Vec<MineField> {
    debug_assert!((65..=128).contains(&width) && height >= 3);
    let w = width as usize;
    let mut boards = Vec::with_capacity(count);

    for seed in 0..count as u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut row2 = vec![false; w];
        row2[0] = rng.random_bool(0.5);
        row2[1] = !row2[0];
        for x in 2..w - 1 {
            row2[x] = if row2[x - 2] == row2[x - 1] {
                !row2[x - 1]
            } else {
                rng.random_bool(0.5)
            };
        }
        row2[w - 1] = !row2[w - 2];

        let mut mines: Vec<Point> = (0..w)
            .filter(|&x| row2[x])
            .map(|x| Point { x: x as u32, y: 2 })
            .collect();
        for y in 3..height {
            for x in 0..width {
                if rng.random_bool(0.4) {
                    mines.push(Point { x, y });
                }
            }
        }

        let mut builder = FieldBuilder::from_points(width, height, mines);
        builder.expand_points([Point { x: 0, y: 0 }]);
        boards.push(builder.into_mine_field());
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

#[bench]
fn bench_partition_solve_midgame_30x24_200_boards(b: &mut Bencher) {
    let templates = create_midgame_dense_boards(200, 30, 24, 170, 25);

    b.iter(|| {
        for template in &templates {
            let mut field = template.clone();
            field.solve_partitions();
            black_box(field);
        }
    });
}

#[bench]
fn bench_partition_solve_midgame_30x24_hard_50_boards(b: &mut Bencher) {
    let templates = create_midgame_dense_boards(50, 30, 24, 180, 50);

    b.iter(|| {
        for template in &templates {
            let mut field = template.clone();
            field.solve_partitions();
            black_box(field);
        }
    });
}

#[bench]
fn bench_partition_solve_u128_complex_boards(b: &mut Bencher) {
    let templates = create_u128_complex_boards();

    b.iter(|| {
        for template in &templates {
            let mut field = template.clone();
            field.solve_partitions();
            black_box(field);
        }
    });
}

#[bench]
fn bench_partition_solve_strip_5x100_200_boards(b: &mut Bencher) {
    // 5-tall x 100-wide boards: top 2 rows empty, bottom 3 rows dense (~37% mines -> 110 mines).
    let templates = create_random_strip_boards(200, 100, 5, 110);

    b.iter(|| {
        for template in &templates {
            let mut field = template.clone();
            field.solve_partitions();
            black_box(field);
        }
    });
}

#[bench]
fn bench_partition_solve_u128_strip_5x100_100_boards(b: &mut Bencher) {
    // 5-tall x 100-wide contiguous strips (no 0/3 breaks along y=1):
    // guarantees a single 100-opened x 100-unknown BitSetPartitionSolver<u128> partition per board.
    let templates = create_u128_strip_boards(100, 100, 5);

    b.iter(|| {
        for template in &templates {
            let mut field = template.clone();
            field.solve_partitions();
            black_box(field);
        }
    });
}
