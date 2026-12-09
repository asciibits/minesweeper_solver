import init, {
  BoardConfig,
  BoardHunter,
  Cell,
  DifficultyLevel,
  Dimensions,
  HuntCriteria,
  HuntProgress,
  HuntStrategy,
  MineField,
  Point,
  SolveLimits,
} from "./pkg/minesweeper_solver_wasm.js";

function fillRandomBytes(byteCount: number): Uint8Array {
  const buf = new Uint8Array(byteCount);
  crypto.getRandomValues(buf);
  return buf;
}

async function main(): Promise<void> {
  await init();

  // 1. Hunt a no-guess Expert (30x16, 99 mines) board with criteria, limits, and progress
  const config = BoardConfig.expert();
  const criteria = HuntCriteria.no_guess();
  criteria.with_strategy(HuntStrategy.GuidedRepair);
  criteria.with_waves(DifficultyLevel.Pair, 1, undefined);

  const limits = new SolveLimits();
  limits.with_max_duration_ms(10_000);
  limits.with_max_work(50_000_000);

  const hunter = new BoardHunter(config, criteria);
  const outcome = hunter.hunt_with_progress(
    limits,
    fillRandomBytes,
    (progress: HuntProgress) => {
      console.log(`Hunting... attempts=${progress.attempts}, workUsed=${progress.work_used}`);
      return true; // return false to cancel
    }
  );

  const hunted = outcome.into_board();
  if (!hunted) {
    console.log(`Hunt stopped before finding a board (attempts=${outcome.attempts()}).`);
    return;
  }

  const start = hunted.start();
  console.log(
    `Found board in ${hunted.attempts()} attempts (score=${hunted.difficulty_score().toFixed(2)}, guesses=${hunted.guesses()})`
  );

  // 2. Play/solve the hunted board via Game
  const game = hunted.into_game();
  if (start) {
    console.log(`Starting cell ground-truth: ${game.board_cell(start).to_string()}`);
    game.expand_points([start]);
  }
  while (!game.is_won()) {
    if (game.solve_until_safe()) {
      const safe = game.inferred_safe_cells();
      if (safe.length > 0) {
        const first = game.cell(safe[0]);
        console.log(
          `Inferred safe (${first.point().x}, ${first.point().y}) at level=${first.inferred().level()}`
        );
      }
      game.expand_inferred_safe();
    } else {
      const guess = game.best_guess();
      if (!guess) break;
      game.expand_points([guess]);
    }
  }
  console.log(`Game won: ${game.is_won()}`);

  // 3. Standalone probability/guess query via MineField
  const field = MineField.from_cells(new Dimensions(4, 2), 2, [
    Cell.opened(new Point(3, 1), 1),
  ]);
  field.set_cell(Cell.opened(new Point(2, 1), 1));
  field.solve();
  const guess = field.best_guess();
  if (guess) {
    console.log(
      `Best guess: (${guess.x}, ${guess.y}), p_mine=${field.cell_probability(guess).value()}`
    );
  }
}

void main();
