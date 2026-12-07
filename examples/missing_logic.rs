use minesweeper_solver::{
    BoardConfig, Dimensions, Game, LevelGranularity, Point, SolveDepth, SolveOptions,
    StartConstraint,
};
use rand::{Rng, rng};

fn main() {
    let pt = Point::new(5, 5);
    let mut game = Game::empty(Dimensions::EXPERT).unwrap();
    let mut inferred = Vec::with_capacity(48);

    'game: loop {
        let seed = rng().next_u64();
        game.reset_random(
            BoardConfig::EXPERT.mine_count(),
            StartConstraint::ZeroRegion(pt),
            seed,
        )
        .unwrap();
        game.expand_points([pt]);
        loop {
            game.mine_field_mut()
                .solve_with_options(SolveOptions::new().with_solve_depth(SolveDepth::Pair));
            if game.mine_field().is_won() {
                // completed without finding candidate - keep searching
                continue 'game;
            }
            inferred.clear();
            inferred.extend(game.mine_field().inferred_safe_cells());
            if inferred.is_empty() {
                // at a point where Pair solving is insufficient. Check complete
                game.mine_field_mut().solve_with_options(
                    SolveOptions::new().with_level_granularity(LevelGranularity::Detailed),
                );
                inferred.extend(game.mine_field().inferred_safe_cells());
                if !inferred.is_empty() {
                    // got a viable no-guess board - print it and exit
                    eprintln!("Seed: {seed}");
                    break 'game;
                } else {
                    // stuck in a no-win game. Abandon
                    continue 'game;
                }
            } else {
                game.expand_points(inferred.drain(..));
            }
        }
    }

    // got a viable cadidate. Print and exit
    eprintln!("The game with the hard solve shown:");
    eprintln!("{}", game.mine_field().colored());

    for &pt in inferred.iter() {
        let cell = game.mine_field().cell(pt);
        eprintln!(
            "Inferred cell: {pt}, level: {:?}",
            cell.inferred.level().unwrap()
        );
    }
    // now desolve the newly inferred and print
    game.hide_points(inferred.drain(..));
    inferred.clear();
    inferred.extend(game.mine_field().inferred_mine_cells());
    game.hide_points(inferred.drain(..));
    eprintln!("The game without the hard solve shown:");
    eprintln!("{}", game.mine_field().colored());
}
