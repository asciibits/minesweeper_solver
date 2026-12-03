#![feature(test)]

extern crate test;

use minesweeper_solver::{
    Board, Cell, CellValue, InferredValue, MineField, Point, SolveLevel, SolveOptions,
};
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};
use std::hint::black_box;
use test::Bencher;

const EXPERT_WIDTH: u32 = 30;
const EXPERT_HEIGHT: u32 = 16;
const EXPERT_MINES: u32 = 99;

const LARGE_WIDTH: u32 = 100;
const LARGE_HEIGHT: u32 = 100;
// This density yields roughly a 50% win rate, similar to the Expert board, but with a much larger
// area and more mines.
const LARGE_EXPERT_DENSITY_MINES: u32 = 1700;

// Large enough to cover all observed practical Expert / 100x100 games while bounding pathological
// constraint snakes.
const SOLVE_WORK_LIMIT: u64 = 500_000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum GameOutcome {
    Win,
    Loss,
}

#[derive(Default, Clone, Copy)]
struct WinLossStats {
    wins: u64,
    losses: u64,
}

impl WinLossStats {
    fn record(&mut self, outcome: GameOutcome) {
        match outcome {
            GameOutcome::Win => self.wins += 1,
            GameOutcome::Loss => self.losses += 1,
        }
    }

    fn report(self, label: &str) {
        let total = self.wins + self.losses;
        let pct = if total > 0 {
            100.0 * self.wins as f64 / total as f64
        } else {
            0.0
        };
        eprintln!("[{label}] wins: {}/{} ({pct:.1}%)", self.wins, total);
    }
}

struct PreparedBoard {
    values: Box<[CellValue]>,
    start_pt: Point,
}

struct RevealScratch {
    width: u32,
    height: u32,
    visited_epoch: Vec<u32>,
    epoch: u32,
    queue: Vec<u32>,
    batch: Vec<Cell>,
    inferred: Vec<Point>,
}

impl RevealScratch {
    fn new(width: u32, height: u32) -> Self {
        let area = (width * height) as usize;
        Self {
            width,
            height,
            visited_epoch: vec![0; area],
            epoch: 0,
            queue: Vec::with_capacity(area),
            batch: Vec::with_capacity(area),
            inferred: Vec::with_capacity(area / 4),
        }
    }

    fn reset_game(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.visited_epoch.fill(0);
            self.epoch = 1;
        }
    }

    /// Reveals `points` (flood-filling `0` cells) directly into `field` using pre-allocated
    /// scratch buffers. Returns `true` immediately if any newly revealed cell is a mine.
    fn expand_and_reveal(
        &mut self,
        field: &mut MineField,
        values: &[CellValue],
        from_inferred: bool,
        single_point: Option<Point>,
        remaining_safe: &mut usize,
    ) -> bool {
        self.batch.clear();
        self.queue.clear();
        let width = self.width;
        let height = self.height;
        let epoch = self.epoch;

        let initial = if from_inferred {
            &self.inferred[..]
        } else {
            single_point.as_slice()
        };

        for &pt in initial {
            let idx = (pt.x + pt.y * width) as usize;
            if self.visited_epoch[idx] != epoch {
                self.visited_epoch[idx] = epoch;
                let value = values[idx];
                if value == CellValue::Mine {
                    return true;
                }
                *remaining_safe -= 1;
                self.batch.push(Cell { point: pt, value });
                if value == CellValue::Opened(0) {
                    self.queue.push(idx as u32);
                }
            }
        }

        let mut cursor = 0;
        while cursor < self.queue.len() {
            let idx = self.queue[cursor];
            cursor += 1;
            let x = idx % width;
            let y = idx / width;
            let x_lo = x.saturating_sub(1);
            let x_hi = (x + 1).min(width - 1);
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(height - 1);
            for ny in y_lo..=y_hi {
                let row_off = ny * width;
                for nx in x_lo..=x_hi {
                    let n_idx = (row_off + nx) as usize;
                    if self.visited_epoch[n_idx] != epoch {
                        self.visited_epoch[n_idx] = epoch;
                        let value = values[n_idx];
                        *remaining_safe -= 1;
                        self.batch.push(Cell {
                            point: Point { x: nx, y: ny },
                            value,
                        });
                        if value == CellValue::Opened(0) {
                            self.queue.push(n_idx as u32);
                        }
                    }
                }
            }
        }

        field.set_cells(self.batch.iter().copied()).unwrap();
        false
    }
}

fn best_guess(field: &MineField) -> Option<Point> {
    let mut best = field
        .frontier_cells()
        .next()
        .map(|fc| (fc.point, fc.probability.value().unwrap_or(1.0)));

    let width = field.width();
    let height = field.height();
    for y in 0..height {
        for x in 0..width {
            let pt = Point { x, y };
            let info = field.cell(pt);
            if info.value != CellValue::Unknown || info.inferred != InferredValue::None {
                continue;
            }
            let x_lo = x.saturating_sub(1);
            let x_hi = (x + 1).min(width - 1);
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(height - 1);
            let mut touches_opened = false;
            'nbr: for ny in y_lo..=y_hi {
                for nx in x_lo..=x_hi {
                    if (nx != x || ny != y)
                        && matches!(
                            field.cell(Point { x: nx, y: ny }).value,
                            CellValue::Opened(_)
                        )
                    {
                        touches_opened = true;
                        break 'nbr;
                    }
                }
            }
            if !touches_opened {
                let ext_prob = field.cell_probability(pt).value().unwrap_or(1.0);
                if best.is_none_or(|(_, bp)| ext_prob < bp) {
                    best = Some((pt, ext_prob));
                }
                return best.map(|(p, _)| p);
            }
        }
    }

    best.map(|(p, _)| p)
}

fn play_board(
    field: &mut MineField,
    board: &PreparedBoard,
    mine_count: u32,
    scratch: &mut RevealScratch,
) -> GameOutcome {
    scratch.reset_game();
    let mut remaining_safe = (scratch.width * scratch.height - mine_count) as usize;
    if scratch.expand_and_reveal(
        field,
        &board.values,
        false,
        Some(board.start_pt),
        &mut remaining_safe,
    ) {
        return GameOutcome::Loss;
    }

    loop {
        if remaining_safe == 0 {
            return GameOutcome::Win;
        }

        scratch.inferred.clear();
        scratch.inferred.extend(field.inferred_safe_cells());
        if scratch.inferred.is_empty() && field.solve_until_safe(SolveLevel::Complete) {
            scratch.inferred.extend(field.inferred_safe_cells());
        }

        if !scratch.inferred.is_empty() {
            if scratch.expand_and_reveal(field, &board.values, true, None, &mut remaining_safe) {
                return GameOutcome::Loss;
            }
            continue;
        }

        field.calculate_probabilities_with_options(
            SolveOptions::new().with_max_work(SOLVE_WORK_LIMIT),
        );
        scratch.inferred.extend(field.inferred_safe_cells());
        if !scratch.inferred.is_empty() {
            if scratch.expand_and_reveal(field, &board.values, true, None, &mut remaining_safe) {
                return GameOutcome::Loss;
            }
            continue;
        }

        let Some(guess_pt) = best_guess(field) else {
            return GameOutcome::Win;
        };
        if scratch.expand_and_reveal(
            field,
            &board.values,
            false,
            Some(guess_pt),
            &mut remaining_safe,
        ) {
            return GameOutcome::Loss;
        }
    }
}

fn create_prepared_board(seed: u64, width: u32, height: u32, mine_count: u32) -> PreparedBoard {
    let mut rng = StdRng::seed_from_u64(seed);
    let start_pt = Point {
        x: rng.random_range(0..width),
        y: rng.random_range(0..height),
    };
    let board =
        Board::random_with_zero_region(width, height, mine_count, start_pt, || rng.next_u64())
            .unwrap();
    let mut values = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            values.push(board.cell_value(Point { x, y }));
        }
    }
    PreparedBoard {
        values: values.into_boxed_slice(),
        start_pt,
    }
}

fn bench_replay(
    b: &mut Bencher,
    label: &str,
    game_count: u64,
    width: u32,
    height: u32,
    mine_count: u32,
) {
    let boards: Vec<PreparedBoard> = (0..game_count)
        .map(|seed| {
            create_prepared_board(
                seed * std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis() as u64,
                width,
                height,
                mine_count,
            )
        })
        .collect();
    let mut scratch = RevealScratch::new(width, height);

    let mut preview_stats = WinLossStats::default();
    for board in &boards {
        let mut field = MineField::with_mine_count(width, height, mine_count).unwrap();
        preview_stats.record(play_board(&mut field, board, mine_count, &mut scratch));
    }
    preview_stats.report(label);

    b.iter(|| {
        let mut stats = WinLossStats::default();
        for board in &boards {
            let mut field = MineField::with_mine_count(width, height, mine_count).unwrap();
            stats.record(play_board(&mut field, board, mine_count, &mut scratch));
            black_box(field);
        }
        black_box(stats)
    });
}

#[bench]
fn bench_solver_incremental_replay_expert_200_games(b: &mut Bencher) {
    bench_replay(
        b,
        "replay expert 30x16/99",
        200,
        EXPERT_WIDTH,
        EXPERT_HEIGHT,
        EXPERT_MINES,
    );
}

#[bench]
fn bench_solver_incremental_replay_100x100_20_games(b: &mut Bencher) {
    bench_replay(
        b,
        "replay 100x100/2063",
        20,
        LARGE_WIDTH,
        LARGE_HEIGHT,
        LARGE_EXPERT_DENSITY_MINES,
    );
}
