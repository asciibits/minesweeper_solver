# minesweeper_solver

An incremental constraint-based Minesweeper solver, probability calculator, and board generator written in Rust with zero runtime dependencies.

The primary focus of this project is raw speed.

GitHub project page: <https://github.com/asciibits/minesweeper_solver>

Rust Docs: <https://asciibits.github.io/minesweeper_solver/>

Benchmarks: <https://asciibits.github.io/minesweeper_benchmarks/>

## Features

- **`MineField`** — Incremental visible board state indexing (`set_cell`, `set_cells`, `update`)
with explicit solving passes (`SolveDepth::Basic`, `Pair`, `Complete`) via `solve`,
`solve_until_safe`, and `solve_with_options`, per-level difficulty attribution (`DifficultyLevel`,
`LevelGranularity`, `InferenceStats`), deterministic work and timeout budgets (`SolveOptions`,
`SolveOutcome`), and exact/estimated mine probability calculation (`calculate_probabilities`,
`frontier_cells`, `exterior_probability`).
- **`Board`** — Ground-truth mine and interior wall (`@`) layouts with lazy adjacent mine count computation, configurable `StartConstraint` / `EntropySource` generators, in-place reset methods, and single-cell difficulty scoring (`evaluate_difficulty`).
- **`Game`** — Pairs a `Board` with a live `MineField` for progressive reveals, zero-region flood fills (`expand_points`), skilled-player hints (`hint`, `HintOptions`, `ChordStrategy`), practice helpers (`advance_to_level`, `verify_practice_level`), and "never hit a mine" resampling (`ensure_safe`, `ensure_mine`).
- **`MineField::sample_board`** — Samples a random board consistent with the current clues, walls, and optional mine count.
- **`BoardHunter`** — Fixed-dimension reusable hunter (`BoardConfig`) that searches random boards satisfying `HuntCriteria` (guess-count bounds such as `HuntCriteria::no_guess()`, plus optional inference, wave, and `difficulty_score` bounds), or finds the highest-scoring board within a budget via `hunt_hardest`, reusing internal allocations and supporting `SolveLimits` work/timeout budgets.

## Difficulty Levels & Score Bands

For players and UIs, the solver labels deductions from simplest to hardest:

| Level | Plain-Language Meaning |
| :--- | :--- |
| **Basic** (`1`) | A single number already has all its mines found (remaining neighbors are safe) or has only as many hidden neighbors left as mines remaining (all are mines). |
| **Pair** (`2`) | Comparing two nearby numbers shows that the extra hidden cells belonging to one of them must all be safe or all be mines (e.g., `1-2` patterns, corners, triangles, holes). |
| **Endgame Mine Count** (`3`) | Near the end of a game, the remaining total mine count alone tells you every leftover unrevealed cell is safe or every leftover cell is a mine. |
| **Triple Linear** (`4`) | Combining three overlapping numbers in a straightforward way (subtracting two smaller regions from a larger one) forces a safe cell or mine. |
| **Triple Coupled** (`5`) | Combining three overlapping numbers in a tighter loop (such as a 3-way cycle or parity check) forces a cell. |
| **Mine Count** (`6`) | Combining the total remaining mine count with unsolved pockets on the frontier rules out impossible arrangements. |
| **Contradiction** (`7`) | Temporarily assuming a cell is a mine (or safe) and following ordinary Basic/Pair logic hits an impossible number, proving the opposite must be true. |
| **Complex** (`8`) | Harder multi-clue deductions that go beyond the categories above (4+ interacting numbers or multi-step reasoning). |

Rule-of-thumb **difficulty score** bands (`LevelGranularity::Detailed`, normalized across board sizes):

- **Trivial (`0.0`):** Basic logic only (`HuntCriteria::trivial()`).
- **Easy (`0.0–2.0`):** Light Pair logic (most Beginner/Intermediate boards and the easiest Expert boards).
- **Medium (`2.0–6.0`):** Moderate Pair / reduction / corner / hole patterns or occasional Endgame Mine Count / Triple Linear steps.
- **Hard (`6.0–10.0`):** Heavy Pair / Triple Linear / Mine Count / Contradiction deductions.
- **Very Hard (`10.0–16.0`):** Multiple hard tiers or Complex multi-clue solves.
- **Insane (`16.0+`):** Extreme multi-tier or Complex dependency chains.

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

## AI usage

You may be wondering: Is this project a bunch of AI slop? The short answer is: some of it, yeah. I
started with (what I thought was) a clever idea on how to index neighboring cells on a minesweeper
board using 8-bit bit masks. And how to keep them updated super fast using SIMD vectors. And I
wanted to learn Rust.

### How it started

So, with that, I set out to accomplish all of those things, and in the beginning I used AI as a
very good code reviewer (and documentor. And test writer). I implemented my really cool indexing
strategy, then I implemented the basic solve pass. Next up was the partitioning logic (breaking up
remaining cells into smaller groups to be solved independently), and then I implemented the
brute-force mine enumeration that is the heart of the probability engine. After that I finished
up the pair-wise constraint solver (the one that handles all the 1-2 patterns logically rather
than relying on the brute-force approach).

The whole time, I was fighting Rust's borrow checker (as all Rust noobs are supposed to do), I was
using println debugging to dig into bugs (creating a really neat colored console printer along the
way - it looks like a real minesweeper game! On the terminal!), was learning as much as I could
about how canonical Rust is supposed to look, and just generally doing some good old fashioned
hacking.

### Getting tired

It was at this point that I started leaning on the AI coder a bit more. You see, typically with
these projects, I start out with a cool idea, but as soon as that is out of my system, my interest
fades as I stare at the mountain of gruntwork needed to finish the project off. Enter stage left:
My AI coding assistant! (I happened to use Gemini for this. Claude was considered better during
most of the coding, but Google pays my salary, so I figured I'd stick with the hand that feeds me)

The AI managed most of the Difficulty Level evaluation, all of the probability convolution (it
didn't even occur to me to work out all the probabilities in Log space - damn did that make things
quick and easy!), and most importantly, it helped me track down and iteratively improve performance
bottlenecks. It was the AI that suggested maybe SIMD wasn't the fastest way to do neighbor updates
(it hurt to delete the first bit of SIMD code I ever wrote, but the benchmarks don't lie). It was
the AI that helped me get rid of all heap allocations on the hot path. It was the AI that conviced
me that yes, it really is faster to use a const 4k lookup table just to save a handful of
single-cpu cycle operations. The AI helped me migrate the Vec and HashSet brute force algorithm
into one that uses a 64-bit or 128-bit bitset to make set operations super fast. And one really
cool idea: The AI had a super clever way to optimize sorting prospective mine locations.

### Quick aside on optimization

Ok, feel free to skip this section, but: My brute-force mine enumeration algorithm is optimized
to try and get to a failed solution quickly. So, rather than really searching all possible mine
placements, I abandon a failed path as early as possible, pruning off as many search branches as
possible. To do this, I sorted all the clue cells - the ones with a number showing their mine_count
\- by how many possible solutions they have. I.e. the binomial coefficient of
\#neighboring-unknowns-cells vs \#remaining-mines. So, for example, a "4" with one neighboring
mine, and 5 free spaces around it, has "5 choose 3" (aka: 5C3) ways to arrange its mines. In this
case, that's 10 ways.

I started by throwing all the cells into a sorted Set; that worked but wasn't super speedy.
I eventually moved on to a Vec that I had to keep sorted as I popped and pushed elements. The AI
recognized that really, we were just working with a small set of possible solutions. The max
unknown-cell-count was 8, so you only need to work with the solution counts: 0C0, 1C0, 1C1, 2C0,
2C1, ... 8C7, 8C8. Nice, so tally those all up, and you get 45 different combinations.

But wait, there's more! If you actually work those values out, there's a lot of duplication.
(ex: 1C0, 1C1, 2C0, 2C2, 3C0, 3C3, ... 8C0, 8C8 - those all have the same solution count: 1). If
you actually work out all the values of those combinations, there are only 16 distinct solution
counts that any single minesweeper cell can have. That small number of values opens the door to a
Bucketed priority queue where all operations (insert, query, and removal) all happen in O(1) time.
That cut the brute-force path time in half.

### In conclusion

Anyway, my point is: Yes, I used AI. But that does not take away from the real work I did, or the
(IMO) fantastic results I got. I truly believe this is the fastest minesweeper solver ever created.
(I asked my AI assistant if it was, but it kept saying "There's no way to know!" I say fooey, until
proven otherwise, I will claim that mountain!) Some evidence supporting that is in the `Benchmarks`
link above. I also think it's the most comprehensive... it handles invalid cell placements, inline
board adjustments, exact probability calculations, an extensive "Board Hunting" capability for
finding random boards that meet your specifications. And though it doesn't have the highest
win-rate of all the open source solvers (hats off to
[DavidNHill/Minesweeper](https://github.com/DavidNHill/Minesweeper)), I am really close and
catching up fast.

This project has been a ton of fun, and really the AI let me offload the less fun parts. So, yeah -
there's some slop in this code base. And I think that's ok!

## References & Acknowledgments

Thank you to the researchers, solver authors, and Minesweeper community members whose work and documentation informed the algorithms, difficulty attribution, and terminology used in this project:

- **Richard Kaye (2000)**, *"Minesweeper is NP-complete"*, *The Mathematical Intelligencer*, 22(2), 9–15 — Foundational proof of Minesweeper consistency complexity.
- **Allan Scott, Ulrike Stege, & Iris van Rooij (2011)**, *"Minesweeper may not be NP-complete but is hard nonetheless"*, *The Mathematical Intelligencer*, 33(4), 5–17 — Parameterized and inferential complexity analysis.
- **David N. Hill (JSMinesweeper)** & **LuckyToilet ("Tank Solver")** — Open-source solver architectures and writeups on connected-component (partition) decomposition and global mine-count probability calculation.
- **Authoritative Minesweeper (`minesweeper.info`)** & **Minesweeper Online (`minesweeper.online`)** — Community pattern guides, no-guess terminology, and human difficulty classifications (subset/reduction logic, mine-count deductions, and proof by contradiction).
- **Stephan Bechtel (2002)** — **3BV** (Bechtel's Board Benchmark Value) for board difficulty benchmarking.

## License

This project is licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE). Per the AGPL-3.0 (GPLv3) license, this source code is free for anyone to use, modify, and distribute (including over a network) as long as they also make their source code free and available under the same license.

If you have commercial interest and require a separate licensing agreement, please contact me.
