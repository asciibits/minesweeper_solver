# minesweeper_solver

An incremental constraint-based Minesweeper solver, probability calculator, and no-guess board generator written in Rust with zero runtime dependencies.

## Features

- **`MineField`** — Incremental visible board state indexing (`set_cell`, `set_cells`, `update`) with explicit solving levels (`SolveLevel::Basic`, `Subset`, `Complete`) via `solve` / `solve_until_safe`, deterministic work and timeout budgets (`SolveOptions`, `SolveOutcome`), and exact/estimated mine probability calculation (`calculate_probabilities`, `frontier_cells`, `exterior_probability`).
- **`Board`** — Ground-truth mine layouts with lazy adjacent mine count computation, deterministic seeded generators (`random_with_seed`, `random_with_zero_region_seed`, `random_with_safe_cell_seed`), and in-place reset methods.
- **`Game`** — Pairs a `Board` with a live `MineField` for progressive reveals, zero-region flood fills (`expand_points`), and replay testing.
- **`BoardHunter`** — Fixed-dimension reusable hunter that searches random boards satisfying `HuntCriteria` (currently `HuntCriteria::no_guess()`), reusing internal allocations and supporting `SolveOptions` work/timeout budgets.

## Quick Start

```rust
use minesweeper_solver::{BoardHunter, Point, SolveLevel};

let mut hunter = BoardHunter::no_guess(9, 9, 10).unwrap();
let hunted = hunter.hunt_with_seed(Point::new(4, 4), 42).unwrap();

let start = hunted.start();
let mut game = hunted.into_game();
game.expand_points([start]);
while !game.mine_field().is_won() {
    assert!(game.mine_field().solve_until_safe(SolveLevel::Complete));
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
