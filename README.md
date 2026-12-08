# minesweeper_solver

An incremental constraint-based Minesweeper solver, probability calculator, and board generator written in Rust with zero runtime dependencies.

GitHub project page: https://github.com/asciibits/minesweeper_solver

Rust Docs: https://asciibits.github.io/minesweeper_solver/

## Features

- **`MineField`** — Incremental visible board state indexing (`set_cell`, `set_cells`, `update`) with explicit solving passes (`SolveDepth::Basic`, `Pair`, `Complete`) via `solve`, `solve_until_safe`, and `solve_with_options`, per-level difficulty attribution (`DifficultyLevel`, `LevelGranularity`, `InferenceStats`), deterministic work and timeout budgets (`SolveOptions`, `SolveOutcome`), and exact/estimated mine probability calculation (`calculate_probabilities`, `frontier_cells`, `exterior_probability`).
- **`Board`** — Ground-truth mine and interior wall (`@`) layouts with lazy adjacent mine count computation, configurable [`StartConstraint`] / [`EntropySource`] generators, and in-place reset methods.
- **`Game`** — Pairs a `Board` with a live `MineField` for progressive reveals, zero-region flood fills (`expand_points`), and replay testing.
- **`BoardHunter`** — Fixed-dimension reusable hunter (`BoardConfig`) that searches random boards satisfying `HuntCriteria` (guess-count bounds such as `HuntCriteria::no_guess()`, plus optional inference, wave, and `difficulty_score` bounds), or finds the highest-scoring board within a budget via `hunt_hardest`, reusing internal allocations and supporting `SolveLimits` work/timeout budgets.

## Quick Start

```rust
use minesweeper_solver::{BoardConfig, BoardHunter};

let mut hunter = BoardHunter::no_guess(BoardConfig::BEGINNER);
let hunted = hunter.hunt(42u64).unwrap();

let start = hunted.start();
let mut game = hunted.into_game();
if let Some(start) = start {
    game.expand_points([start]);
}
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

## References & Acknowledgments

Thank you to the researchers, solver authors, and Minesweeper community members whose work and documentation informed the algorithms, difficulty attribution, and terminology used in this project:

- **Richard Kaye (2000)**, *"Minesweeper is NP-complete"*, *The Mathematical Intelligencer*, 22(2), 9–15 — Foundational proof of Minesweeper consistency complexity.
- **Allan Scott, Ulrike Stege, & Iris van Rooij (2011)**, *"Minesweeper may not be NP-complete but is hard nonetheless"*, *The Mathematical Intelligencer*, 33(4), 5–17 — Parameterized and inferential complexity analysis.
- **David N. Hill (JSMinesweeper)** & **LuckyToilet ("Tank Solver")** — Open-source solver architectures and writeups on connected-component (partition) decomposition and global mine-count probability calculation.
- **Authoritative Minesweeper (`minesweeper.info`)** & **Minesweeper Online (`minesweeper.online`)** — Community pattern guides, no-guess terminology, and human difficulty classifications (subset/reduction logic, mine-count deductions, and bifurcation).
- **Stephan Bechtel (2002)** — **3BV** (Bechtel's Board Benchmark Value) for board difficulty benchmarking.
