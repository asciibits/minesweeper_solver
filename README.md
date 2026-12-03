# minesweeper_solver

An incremental constraint-based Minesweeper solver, probability calculator, and no-guess board generator written in Rust with zero runtime dependencies.

## Features

- **`MineField`** — Incremental visible board state tracking with single-clue deductions (`set_cell`, `set_cells`, `update`), fast forced-safe frontier solving (`solve_until_safe`), and exact/estimated mine probability calculation (`solve`, `solve_with_step_limit`, `frontier_cells`, `exterior_probability`).
- **`Board`** — Ground-truth mine layouts with lazy clue computation, deterministic seeded generators (`random_with_seed`, `random_with_zero_region_seed`, `random_with_safe_cell_seed`), and reusable reset methods.
- **`Game`** — Pairs a `Board` with a live `MineField` for progressive reveals, zero-region flood fills (`expand_points`), and replay testing.
- **`BoardHunter`** — Reusable hunter that searches random boards satisfying `HuntConfig` criteria (currently `HuntCriteria::no_guess()`), reusing internal solver buffers across attempts.

## Quick Start

```rust
use minesweeper_solver::{BoardHunter, HuntConfig, Point};

let mut hunter = BoardHunter::new();
let hunted = hunter
    .hunt_with_seed(&HuntConfig::no_guess(9, 9, 10, Point::new(4, 4)), 42)
    .unwrap();

let start = hunted.start();
let mut game = hunted.into_game();
game.expand_points([start]);
while !game.mine_field().is_won() {
    assert!(game.mine_field().solve_until_safe());
    let safe: Vec<_> = game.mine_field().inferred_safe_cells().collect();
    game.expand_points(safe);
}
```

## Development

```bash
cargo test
cargo doc --no-deps --open
cargo bench --bench board_hunt
```
