# minesweeper_solver

An incremental constraint-based Minesweeper solver, probability calculator, and no-guess board generator written in Rust with zero runtime dependencies.

## Features

- **`MineField`** — Incremental visible board state indexing (`set_cell`, `set_cells`, `update`) with explicit solving passes (`SolveDepth::Basic`, `Pair`, `Complete`) via `solve`, `solve_until_safe`, and `solve_with_options`, per-level difficulty attribution (`DifficultyLevel`, `LevelGranularity`, `InferenceStats`), deterministic work and timeout budgets (`SolveOptions`, `SolveOutcome`), and exact/estimated mine probability calculation (`calculate_probabilities`, `frontier_cells`, `exterior_probability`).
- **`Board`** — Ground-truth mine and interior wall (`@`) layouts with lazy adjacent mine count computation, configurable [`StartConstraint`] / [`EntropySource`] generators, and in-place reset methods.
- **`Game`** — Pairs a `Board` with a live `MineField` for progressive reveals, zero-region flood fills (`expand_points`), and replay testing.
- **`BoardHunter`** — Fixed-dimension reusable hunter that searches random boards satisfying `HuntCriteria` (`HuntCriteria::no_guess()` plus optional per-`DifficultyLevel` minimum inference counts via `with_min_inferences`), reusing internal allocations and supporting `SolveOptions` work/timeout budgets.

## Quick Start

```rust
use minesweeper_solver::{BoardHunter, Point};

let mut hunter = BoardHunter::no_guess(9, 9, 10).unwrap();
let hunted = hunter.hunt(Point::new(4, 4), 42u64).unwrap();

let start = hunted.start();
let mut game = hunted.into_game();
game.expand_points([start]);
while !game.mine_field().is_won() {
    assert!(game.mine_field_mut().solve_until_safe());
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
