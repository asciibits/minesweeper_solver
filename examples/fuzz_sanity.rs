use minesweeper_solver::{
    Board, BoardConfig, Cell, CellValue, Game, HintOptions, LevelGranularity, MineField, OsRandom,
    Point, SolveOptions, SolverError, StartConstraint,
};
use std::env;
use std::time::{Duration, Instant};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }
}

fn verify_board_matches_field(board: &Board, field: &MineField) {
    assert_eq!(board.dimensions(), field.dimensions());
    if let Some(mc) = field.mine_count() {
        assert_eq!(board.mine_count(), mc, "sampled board mine_count mismatch");
    }
    for pt in field.dimensions().points() {
        match field.cell(pt).value {
            CellValue::Wall => assert!(board.is_wall(pt), "missing wall at {pt}"),
            CellValue::Mine => assert!(board.is_mine(pt), "missing mine at {pt}"),
            CellValue::Opened(n) => {
                assert_eq!(
                    board.cell_value(pt),
                    CellValue::Opened(n),
                    "opened clue mismatch at {pt}"
                );
            }
            CellValue::Unknown => assert!(!board.is_wall(pt), "unexpected wall leak at {pt}"),
        }
    }
}

fn verify_field_matches_board(field: &MineField, board: &Board) {
    for pt in field.dimensions().points() {
        let cell = field.cell(pt);
        match cell.value {
            CellValue::Opened(n) => {
                assert_eq!(board.cell_value(pt), CellValue::Opened(n));
            }
            CellValue::Mine => assert!(board.is_mine(pt)),
            CellValue::Wall => assert!(board.is_wall(pt)),
            CellValue::Unknown => match cell.inferred {
                minesweeper_solver::InferredValue::Safe(_) => {
                    assert!(!board.is_mine(pt), "inferred safe {pt} was a mine!");
                }
                minesweeper_solver::InferredValue::Mine(_) => {
                    assert!(board.is_mine(pt), "inferred mine {pt} was NOT a mine!");
                }
                minesweeper_solver::InferredValue::None => {}
            },
        }
    }
}

fn make_random_board(rng: &mut Rng, idx: usize) -> (Board, Point, bool) {
    let kind = idx % 6;
    let (w, h, mines, with_walls) = match kind {
        0 => {
            let w = 4 + rng.next_usize(4) as u32;
            let h = 4 + rng.next_usize(4) as u32;
            let m = 2 + rng.next_usize(((w * h) / 2).max(2) as usize) as u32;
            (w, h, m, false)
        }
        1 => (9, 9, 10, false),   // Beginner
        2 => (16, 16, 40, false), // Intermediate
        3 => (30, 16, 99, false), // Expert
        4 => {
            // Board with internal walls
            let w = 8 + rng.next_usize(5) as u32;
            let h = 8 + rng.next_usize(5) as u32;
            let m = ((w * h) / 5).max(3);
            (w, h, m, true)
        }
        _ => (12, 12, 36, false), // Dense
    };

    let start = Point::new(
        rng.next_usize(w as usize) as u32,
        rng.next_usize(h as usize) as u32,
    );

    if with_walls {
        let wall_count = 3 + rng.next_usize(8);
        let mut walls = Vec::new();
        for _ in 0..wall_count {
            let p = Point::new(
                rng.next_usize(w as usize) as u32,
                rng.next_usize(h as usize) as u32,
            );
            if p != start && !walls.contains(&p) {
                walls.push(p);
            }
        }
        let mut mine_pts = Vec::new();
        let mut attempts = 0;
        while mine_pts.len() < mines as usize && attempts < 1000 {
            attempts += 1;
            let p = Point::new(
                rng.next_usize(w as usize) as u32,
                rng.next_usize(h as usize) as u32,
            );
            if p != start && !walls.contains(&p) && !mine_pts.contains(&p) {
                mine_pts.push(p);
            }
        }
        let board = Board::from_points_with_walls(
            minesweeper_solver::Dimensions::new(w, h),
            mine_pts,
            walls,
        );
        return (board, start, true);
    }

    let constraint = if rng.next_usize(4) == 0 {
        StartConstraint::SafeCell(start)
    } else {
        StartConstraint::ZeroRegion(start)
    };
    let board = Board::try_random(BoardConfig::new(w, h, mines), constraint, rng.next_u64())
        .unwrap_or_else(|_| {
            Board::random(
                BoardConfig::new(w, h, mines),
                StartConstraint::SafeCell(start),
                rng.next_u64(),
            )
        });
    (board, start, false)
}

fn main() {
    let mut num_boards = 3_000usize;
    let mut seed: Option<u64> = env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok());

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--seed" {
            if let Some(v) = args.next() {
                seed = Some(v.parse().expect("invalid --seed u64"));
            }
        } else if arg == "--boards"
            && let Some(v) = args.next()
        {
            num_boards = v.parse().expect("invalid --boards usize");
        }
    }

    let seed = seed.unwrap_or_else(|| {
        let mut os = OsRandom;
        use minesweeper_solver::EntropySource;
        os.next_u64()
    });
    println!("fuzz_sanity starting: seed={seed}, boards={num_boards}");
    println!(
        "To reproduce: cargo run --release --example fuzz_sanity -- --seed {seed} --boards {num_boards}"
    );

    let mut rng = Rng(seed);
    let t_all = Instant::now();
    let mut total_steps = 0u64;
    let mut total_samples = 0u64;
    let mut total_ensures = 0u64;

    for board_idx in 0..num_boards {
        let board_seed = rng.next_u64();
        let mut b_rng = Rng(board_seed);
        let (board, start, _has_walls) = make_random_board(&mut b_rng, board_idx);
        let mut game = Game::from_board(board);
        game.expand_points([start]);

        let max_steps = (game.board().width() * game.board().height()) as usize;
        for step in 0..max_steps {
            if game.mine_field().is_won() {
                break;
            }
            total_steps += 1;

            // 1. Test `hint_with_timeout` never hangs and stays sound.
            let t0 = Instant::now();
            let hint = game.hint_with_timeout(Duration::from_millis(50));
            let elapsed = t0.elapsed();
            assert!(
                elapsed < Duration::from_millis(500),
                "hint_with_timeout hung ({elapsed:?}) on seed={seed} board={board_idx} (board_seed={board_seed}) step={step}\n{}",
                game
            );

            let Some(hint) = hint else {
                panic!(
                    "hint returned None on unsolved board seed={seed} board={board_idx} step={step}\n{}",
                    game
                );
            };
            if hint.is_logical() && !hint.is_chord() {
                assert!(
                    !game.board().is_mine(hint.point()),
                    "logical hint picked a mine at {} on seed={seed} board={board_idx} step={step}\n{}",
                    hint.point(),
                    game
                );
            }
            if !hint.is_chord() {
                assert_eq!(
                    game.mine_field().cell(hint.point()).value,
                    CellValue::Unknown,
                    "open hint returned non-Unknown cell {} on seed={seed} board={board_idx} step={step}",
                    hint.point()
                );
            }

            // 2. Test partial work budgets and strategies on hint_with_options every few steps.
            if step % 7 == 0 {
                let work = [0, 1, 16, 256, 2048][b_rng.next_usize(5)];
                let bounded = game.hint_with_options(
                    HintOptions::easiest().with_solve_options(
                        SolveOptions::new()
                            .with_max_work(work)
                            .with_fallback_density(0.25),
                    ),
                );
                if let Some(bh) = bounded
                    && bh.is_logical()
                {
                    assert!(!game.board().is_mine(bh.point()));
                }
            }

            // 3. Full solve + probability soundness check.
            if step % 5 == 0 {
                let mut mf = game.mine_field().clone();
                let _ = mf.solve_with_options(
                    SolveOptions::new()
                        .with_max_duration(Duration::from_millis(50))
                        .with_level_granularity(LevelGranularity::Detailed),
                );
                assert!(
                    mf.invalid_cells().next().is_none(),
                    "invalid cells detected on consistent game seed={seed} board={board_idx} step={step}"
                );
                verify_field_matches_board(&mf, game.board());

                let _ = mf.calculate_probabilities_with_options(
                    SolveOptions::new()
                        .with_max_duration(Duration::from_millis(50))
                        .with_level_granularity(LevelGranularity::Detailed),
                );
                let _ = mf.hint_with_timeout(Duration::from_millis(50));
            }

            // 4. Test `sample_board`, `from_mine_field`, `ensure_safe`, and `ensure_mine`.
            if step % 11 == 2 {
                let mut mf_copy = game.mine_field().clone();
                match mf_copy.sample_board_with_timeout(Duration::from_millis(50), b_rng.next_u64())
                {
                    Ok(sampled) => {
                        total_samples += 1;
                        verify_board_matches_field(&sampled, game.mine_field());
                        let g2 = Game::from_mine_field_with_timeout(
                            game.mine_field().clone(),
                            Duration::from_millis(50),
                            b_rng.next_u64(),
                        )
                        .expect("from_mine_field should succeed when sample_board succeeded");
                        verify_board_matches_field(g2.board(), g2.mine_field());
                    }
                    Err(SolverError::BudgetExhausted) => {}
                    Err(e) => panic!(
                        "unexpected sample_board error {e:?} on seed={seed} board={board_idx} step={step}\nfield:\n{}\ngame:\n{}",
                        game.mine_field(),
                        game
                    ),
                }

                // Also test `MineField` without `mine_count`.
                let mut uncounted = MineField::new(game.board().dimensions());
                let vis: Vec<Cell> = game
                    .board()
                    .dimensions()
                    .points()
                    .filter_map(|pt| {
                        let v = game.mine_field().cell(pt).value;
                        (!matches!(v, CellValue::Unknown)).then_some(Cell {
                            point: pt,
                            value: v,
                        })
                    })
                    .collect();
                uncounted.set_cells(vis).unwrap();
                let _ = uncounted.hint_with_timeout(Duration::from_millis(50));
                if let Ok(b_unc) =
                    uncounted.sample_board_with_timeout(Duration::from_millis(50), b_rng.next_u64())
                {
                    verify_board_matches_field(&b_unc, &uncounted);
                }

                // Pick a random unknown cell and test ensure_safe / ensure_mine.
                let unknowns: Vec<Point> = game
                    .board()
                    .dimensions()
                    .points()
                    .filter(|&pt| game.mine_field().cell(pt).value == CellValue::Unknown)
                    .collect();
                if !unknowns.is_empty() {
                    let pick = unknowns[b_rng.next_usize(unknowns.len())];
                    let want_mine = b_rng.next_usize(2) == 0;
                    total_ensures += 1;
                    let res = if want_mine {
                        game.ensure_mine_with_timeout(
                            pick,
                            Duration::from_millis(50),
                            b_rng.next_u64(),
                        )
                    } else {
                        game.ensure_safe_with_timeout(
                            pick,
                            Duration::from_millis(50),
                            b_rng.next_u64(),
                        )
                    };
                    match res {
                        Ok(()) => {
                            assert_eq!(game.board().is_mine(pick), want_mine);
                            verify_board_matches_field(game.board(), game.mine_field());
                        }
                        Err(SolverError::Unsatisfiable | SolverError::BudgetExhausted) => {
                            verify_board_matches_field(game.board(), game.mine_field());
                        }
                        Err(e) => panic!(
                            "unexpected ensure error {e:?} on seed={seed} board={board_idx} step={step}"
                        ),
                    }
                }
            }

            // 5. Advance gameplay using `HintOptions::easiest()`, ensuring probabilistic guesses
            //    are safe via `ensure_safe` since `hint` no longer peeks at the hidden board.
            let next_pt = if let Some(h) =
                game.hint_with_options(HintOptions::easiest().with_solve_options(
                    SolveOptions::new().with_max_duration(Duration::from_millis(50)),
                )) {
                if !h.is_logical() {
                    let _ = game.ensure_safe_with_timeout(
                        h.point(),
                        Duration::from_millis(50),
                        b_rng.next_u64(),
                    );
                    if game.board().is_mine(h.point()) {
                        break;
                    }
                } else {
                    assert!(
                        !game.board().is_mine(h.point()),
                        "logical hint returned mine! seed={seed} board={board_idx} step={step}"
                    );
                }
                h.point()
            } else {
                break;
            };
            game.expand_points([next_pt]);
            assert!(
                game.mine_field().invalid_cells().next().is_none(),
                "invalid cells after expand! seed={seed} board={board_idx} step={step}"
            );
        }
    }

    println!(
        "fuzz_sanity PASSED in {:.2}s: {num_boards} boards, {total_steps} steps, {total_samples} board samples, {total_ensures} ensure_safe/mine checks (seed={seed})",
        t_all.elapsed().as_secs_f64()
    );
}
