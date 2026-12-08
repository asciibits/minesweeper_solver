import init, {
  WasmBoardHunter,
  WasmMineField,
} from "./pkg/minesweeper_solver_wasm.js";

function fillRandomBytes(byteCount: number): Uint8Array {
  const buf = new Uint8Array(byteCount);
  crypto.getRandomValues(buf);
  return buf;
}

async function main(): Promise<void> {
  await init();

  // 1. Hunt a no-guess Expert (30x16, 99 mines) board with chunked Web Crypto entropy
  const hunter = new WasmBoardHunter(30, 16, 99, true, true);
  const hunted = hunter.hunt(
    fillRandomBytes,
    undefined,
    (attempts: number, _best: number | undefined, workUsed: number) => {
      console.log(`Hunting... attempts=${attempts}, workUsed=${workUsed}`);
      return true; // return false to cancel
    }
  );

  if (!hunted) {
    console.log("Hunt canceled before finding a board.");
    return;
  }

  const start = hunted.start();
  console.log(
    `Found board in ${hunted.attempts()} attempts (score=${hunted.difficulty_score().toFixed(2)}, guesses=${hunted.guesses()})`
  );

  // 2. Play/solve the hunted board via WasmGame
  const game = hunted.into_game();
  if (start) {
    game.click(start.x, start.y);
  }
  while (!game.is_won()) {
    if (game.solve_until_safe()) {
      game.expand_inferred_safe();
    } else {
      const guess = game.best_guess();
      if (!guess) break;
      game.click(guess.x, guess.y);
    }
  }
  console.log(`Game won: ${game.is_won()}`);

  // 3. Standalone probability/guess query via WasmMineField
  const field = WasmMineField.from_spec("mines: 2\n....\n...1");
  const guess = field.best_guess();
  if (guess) {
    console.log(
      `Best guess: (${guess.x}, ${guess.y}), p_mine=${field.cell_probability(guess.x, guess.y)}`
    );
  }
}

void main();
