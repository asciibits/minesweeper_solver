//! WebAssembly (`wasm-bindgen`) bindings for [`minesweeper_solver`].

#![allow(clippy::inherent_to_string)]

mod wasm_board;
mod wasm_cell;
mod wasm_diagnose;
mod wasm_game;
mod wasm_grid;
mod wasm_hunt;
mod wasm_mine_field;
mod wasm_options;
mod wasm_probability;
mod wasm_utils;

pub use wasm_board::{Board, BoardDifficulty};
pub use wasm_cell::{
    BoardCell, Cell, CellKind, CellValue, DifficultyLevel, InferenceStats, InferredKind,
    InferredValue, LevelGranularity,
};
pub use wasm_diagnose::{
    BudgetPhase, DiagnoseOptions, DiagnosisStatus, InvalidConflict, InvalidDiagnosis,
};
pub use wasm_game::{AdvanceResult, AdvanceStop, Game};
pub use wasm_grid::{BoardConfig, Dimensions, Point};
pub use wasm_hunt::{
    BoardHunter, HuntCriteria, HuntEstimate, HuntOutcome, HuntProgress, HuntedBoard,
};
pub use wasm_mine_field::{ChordStrategy, Hint, HintOptions, MineField};
pub use wasm_options::{SolveDepth, SolveLimits, SolveOptions, SolveOutcome};
pub use wasm_probability::{CellProbability, FrontierCell};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hunt_criteria_and_limits_seeded_hunt_flow() {
        let config = BoardConfig::beginner();
        let mut criteria = HuntCriteria::no_guess();
        criteria.with_guesses(Some(0), Some(0));
        criteria.with_waves(DifficultyLevel::Pair, Some(0), Some(5));
        criteria.with_inferences(DifficultyLevel::Complex, Some(0), Some(10));
        criteria.with_difficulty_score(Some(0.0), Some(50.0));
        criteria.with_fixed_zero_region(&Point::new(0, 0));

        assert_eq!(criteria.min_guesses(), 0);
        assert_eq!(criteria.max_guesses(), 0);
        assert_eq!(criteria.fixed_start_point(), Some(Point::new(0, 0)));
        assert!(criteria.estimate_for(&config).pass_probability() > 0.0);

        let mut limits = SolveLimits::new();
        limits.with_max_work(5_000_000.0).unwrap();
        limits.with_max_duration_ms(5_000.0).unwrap();
        assert_eq!(limits.max_work(), Some(5_000_000.0));
        assert_eq!(limits.max_duration_ms(), Some(5_000.0));

        let mut hunter = BoardHunter::new(&config, &criteria).unwrap();
        let outcome = hunter.hunt_with_limits_seeded(&limits, 42).unwrap();
        let hunted = outcome.into_board().expect("seed 42 should qualify");
        assert_eq!(hunted.start(), Some(Point::new(0, 0)));

        let mut game = hunted.into_game();
        let start = Point::new(0, 0);
        assert!(game.board_cell(&start).unwrap().is_opened());
        assert!(!game.is_mine(&start).unwrap());
        game.expand_points(vec![start]).unwrap();
        while !game.is_won() {
            assert!(game.solve_until_safe());
            assert!(game.expand_inferred_safe());
        }
        assert!(game.is_won());
    }

    #[test]
    fn mine_field_solver_and_probabilities() {
        let mut field = MineField::from_cells(
            &Dimensions::new(4, 2),
            Some(2),
            vec![Cell::opened(&Point::new(3, 1), 1).unwrap()],
        )
        .unwrap();
        field
            .set_cell(&Cell::opened(&Point::new(2, 1), 1).unwrap())
            .unwrap();
        assert!(field.solve());
        let logical_hint = field.hint().unwrap();
        assert!(logical_hint.is_logical());
        assert!(!field.cells().is_empty());

        let mut guess_field = MineField::from_cells(
            &Dimensions::new(2, 2),
            Some(1),
            vec![Cell::opened(&Point::new(0, 0), 1).unwrap()],
        )
        .unwrap();
        assert!(guess_field.solve());
        let guess = guess_field.hint().unwrap();
        assert!(!guess.is_logical());
        assert!(guess.probability().is_some());

        let board = Board::from_points(&Dimensions::new(3, 2), vec![Point::new(0, 0)]).unwrap();
        assert_eq!(board.mine_map(), vec![1, 0, 0, 0, 0, 0]);
        assert!(board.is_mine_at(0, 0).unwrap());
        assert!(!board.is_mine_at(1, 0).unwrap());

        let mut game = Game::from_board_with_exposed(board, vec![Point::new(1, 0)]).unwrap();
        assert_eq!(
            game.cell(&Point::new(1, 0)).unwrap().value().opened_count(),
            Some(1)
        );
        assert_eq!(game.visible_cells(), vec![-1, 1, -1, -1, -1, -1]);
        game.expand_point(2, 0).unwrap();
        assert_eq!(game.visible_cells(), vec![-1, 1, 0, -1, 1, 0]);
    }

    #[test]
    fn hunt_outcome_take_and_criteria_distance() {
        let config = BoardConfig::beginner();
        let mut criteria = HuntCriteria::no_guess();
        criteria.with_difficulty_score(Some(50.0), None);
        let mut hunter = BoardHunter::new(&config, &criteria).unwrap();
        let mut limits = SolveLimits::new();
        limits.with_max_work(120_000.0).unwrap();

        let mut outcome = hunter.hunt_with_limits_seeded(&limits, 19).unwrap();
        assert!(outcome.was_interrupted());
        assert!(!outcome.has_board());
        assert!(outcome.has_best_so_far());
        assert!(outcome.criteria_distance().is_some_and(|d| d > 0.0));
        assert!(outcome.take_board().is_none());
        assert!(outcome.has_best_so_far());
        let fallback = outcome.take_best_so_far().expect("expected fallback board");
        assert!(fallback.criteria_distance() > 0.0);
        assert!(!outcome.has_best_so_far());
        assert!(outcome.take_best_so_far().is_none());

        let mut qualifying_hunter = BoardHunter::new(&config, &HuntCriteria::no_guess()).unwrap();
        let mut ok_outcome = qualifying_hunter
            .hunt_with_limits_seeded(&SolveLimits::new(), 1)
            .unwrap();
        assert!(ok_outcome.has_board());
        assert_eq!(ok_outcome.criteria_distance(), Some(0.0));
        let ok_board = ok_outcome.take_board().expect("expected qualifying board");
        assert_eq!(ok_board.criteria_distance(), 0.0);
        assert!(!ok_outcome.has_board());
        assert!(!ok_outcome.has_best_so_far());
    }

    #[test]
    fn hint_options_and_wasm_round_trip() {
        let dims = Dimensions::new(6, 2);
        let board = Board::from_points_with_walls(
            &dims,
            vec![Point::new(0, 0), Point::new(2, 0), Point::new(5, 0)],
            vec![
                Point::new(3, 0),
                Point::new(4, 0),
                Point::new(3, 1),
                Point::new(4, 1),
            ],
        )
        .unwrap();
        let mut game = Game::from_board_with_exposed(
            board,
            vec![
                Point::new(0, 1),
                Point::new(1, 1),
                Point::new(2, 1),
                Point::new(5, 1),
            ],
        )
        .unwrap();

        assert_eq!(game.direct_basic_mines(), vec![Point::new(5, 0)]);

        let hint = game.hint().expect("expected Pair opening");
        assert!(!hint.is_chord());
        assert!(hint.is_logical());
        assert_eq!(hint.level(), Some(DifficultyLevel::Pair));
        assert_eq!(hint.point(), Point::new(1, 0));

        let with_opts = game.hint_with_options(&HintOptions::skilled()).unwrap();
        assert_eq!(with_opts.point(), Point::new(1, 0));

        let mut custom = HintOptions::easiest();
        custom.with_chord_strategy(ChordStrategy::Local);
        assert_eq!(custom.chord_strategy(), ChordStrategy::Local);
        assert!(!custom.include_mines());
    }

    #[test]
    fn board_evaluate_difficulty_wasm() {
        let dims = Dimensions::new(2, 2);
        let board =
            Board::from_points_with_walls(&dims, vec![Point::new(1, 1)], vec![Point::new(0, 1)])
                .unwrap();
        let eval = board
            .evaluate_difficulty(&Point::new(0, 0))
            .unwrap()
            .expect("expected evaluation");
        assert!(eval.guesses() > 0);
        assert!(eval.difficulty_score() >= 0.0);
        let _ = eval.peak_level();
        let _ = eval.inference_stats();

        assert!(
            board
                .evaluate_difficulty(&Point::new(1, 1))
                .unwrap()
                .is_none()
        );
        assert!(
            board
                .evaluate_difficulty(&Point::new(0, 1))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn game_advance_to_level_wasm() {
        let dims = Dimensions::new(3, 2);
        let board = Board::from_points(&dims, vec![Point::new(0, 0), Point::new(2, 0)]).unwrap();
        let mut game = Game::from_board_with_exposed(
            board,
            vec![Point::new(0, 1), Point::new(1, 1), Point::new(2, 1)],
        )
        .unwrap();
        let res = game.advance_to_level(DifficultyLevel::Pair);
        assert!(res.reached_target());
        assert_eq!(res.stop(), AdvanceStop::ReachedTarget);
        assert_eq!(res.steps(), 0);
        assert_eq!(res.next_hint_point(), Some(Point::new(1, 0)));
        assert_eq!(res.next_hint_level(), Some(DifficultyLevel::Pair));
        assert!(!game.verify_practice_level(DifficultyLevel::TripleLinear));
    }

    #[test]
    fn mine_field_invalid_cells_unit_propagation_wasm() {
        let field = MineField::from_spec("0.1").unwrap();
        let invalid = field.invalid_cells();
        assert_eq!(invalid, vec![Point::new(2, 0)]);

        let valid = MineField::from_spec("0.1.").unwrap();
        assert!(valid.invalid_cells().is_empty());
    }

    #[test]
    fn mine_field_diagnose_invalid_wasm() {
        let field = MineField::from_spec("*1*").unwrap();
        let fixed = field.diagnose_invalid();
        assert_eq!(fixed.status(), DiagnosisStatus::Contradiction);
        assert_eq!(fixed.conflicts()[0].clues(), vec![Point::new(1, 0)]);
        assert!(fixed.conflicts()[0].is_minimal());

        let mut opts = DiagnoseOptions::new();
        opts.with_include_mines_as_suspect(true);
        let suspect = field.diagnose_invalid_with_options(&opts);
        assert_eq!(
            suspect.conflicts()[0].clues(),
            vec![Point::new(0, 0), Point::new(1, 0), Point::new(2, 0)]
        );
        assert_eq!(
            suspect.conflicts()[0].suspect_mines(),
            vec![Point::new(0, 0), Point::new(2, 0)]
        );

        let global = MineField::from_spec("mines:3\n1.@1.\n@@@@@").unwrap();
        let gd = global.diagnose_invalid();
        assert_eq!(gd.status(), DiagnosisStatus::GlobalMineCount);
        assert_eq!(gd.required_mines(), Some(3));
        assert_eq!(gd.min_possible_mines(), Some(2));
        assert_eq!(gd.max_possible_mines(), Some(2));
        assert_eq!(gd.budget_phase(), BudgetPhase::None);
        assert!(!gd.timed_out());

        let ok = MineField::from_spec("0.1.\n..22\n...1").unwrap();
        let ok_diag = ok.diagnose_invalid();
        assert!(ok_diag.is_valid());
        assert_eq!(ok_diag.min_possible_mines(), Some(2));
        assert_eq!(ok_diag.max_possible_mines(), Some(3));
    }
}
