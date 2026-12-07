use std::time::{Duration, SystemTime, UNIX_EPOCH};

use minesweeper_solver::{BoardConfig, BoardHunter, HuntCriteria, HuntStrategy, Point};

fn main() {
    let hunt_criteria = HuntCriteria::no_guess().with_strategy(HuntStrategy::GuidedRepair);
    let mut board_hunter = BoardHunter::new(BoardConfig::EXPERT, hunt_criteria);

    let hard = board_hunter
        .hunt_hardest(
            Point::new(14, 7),
            Duration::new(5, 0),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64,
        )
        .unwrap();

    let board = hard.board().unwrap();
    eprintln!("Hardest mine field:\n{}", board.board());
    eprintln!("InferenceStats:\n{:?}", board.inference_stats());
    eprintln!("Difficulty level: {:.2}", board.difficulty_score());
}
