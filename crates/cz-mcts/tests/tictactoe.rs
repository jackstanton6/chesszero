//! Tic-tac-toe: a game small enough that we know the right answers, so search bugs
//! (especially sign/perspective bugs in backup) show up immediately.

use cz_mcts::{Game, Search, SearchConfig, UniformEvaluator, Wdl};

#[derive(Clone, Debug, Default)]
struct TicTacToe {
    /// 0 = empty, 1 = X, 2 = O. Squares 0..9, row-major.
    cells: [u8; 9],
    /// 1 or 2: player to move.
    to_move: u8,
}

const LINES: [[usize; 3]; 8] = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
];

impl TicTacToe {
    fn new() -> Self {
        Self {
            cells: [0; 9],
            to_move: 1,
        }
    }

    fn parse(s: &str, to_move: u8) -> Self {
        let mut g = Self::new();
        for (i, c) in s.chars().enumerate() {
            g.cells[i] = match c {
                'X' => 1,
                'O' => 2,
                _ => 0,
            };
        }
        g.to_move = to_move;
        g
    }

    fn winner(&self) -> Option<u8> {
        LINES.iter().find_map(|l| {
            let a = self.cells[l[0]];
            (a != 0 && a == self.cells[l[1]] && a == self.cells[l[2]]).then_some(a)
        })
    }
}

impl Game for TicTacToe {
    type Move = u8;

    fn legal_moves(&self) -> Vec<u8> {
        if self.winner().is_some() {
            return vec![];
        }
        (0..9).filter(|&i| self.cells[i as usize] == 0).collect()
    }

    fn play(&mut self, mv: u8) {
        self.cells[mv as usize] = self.to_move;
        self.to_move = 3 - self.to_move;
    }

    fn terminal(&self) -> Option<Wdl> {
        match self.winner() {
            // The player who just moved won, so the side to move lost.
            Some(_) => Some(Wdl::LOSS),
            None if self.cells.iter().all(|&c| c != 0) => Some(Wdl::DRAW),
            None => None,
        }
    }
}

#[test]
fn rules_sanity() {
    let g = TicTacToe::parse("XXXOO    ", 2);
    assert_eq!(g.terminal(), Some(Wdl::LOSS));
    assert!(g.legal_moves().is_empty());
    assert_eq!(TicTacToe::new().legal_moves().len(), 9);
}

#[test]
#[ignore = "phase1: implement Search::select_leaf / apply / root_visits"]
fn phase1_search_finds_the_winning_move() {
    // X to move; X wins immediately at square 2.
    let g = TicTacToe::parse("XX OO    ", 1);
    let mut search = Search::new(g, SearchConfig::default());
    search.run(&mut UniformEvaluator, 400);
    let best = search
        .root_visits()
        .into_iter()
        .max_by_key(|&(_, v)| v)
        .unwrap();
    assert_eq!(best.0, 2);
}

#[test]
#[ignore = "phase1: implement Search::select_leaf / apply / root_visits"]
fn phase1_search_blocks_the_opponent() {
    // O to move; X threatens 0-1-2, so O must play 2.
    let g = TicTacToe::parse("XX  O    ", 2);
    let mut search = Search::new(g, SearchConfig::default());
    search.run(&mut UniformEvaluator, 2_000);
    let best = search
        .root_visits()
        .into_iter()
        .max_by_key(|&(_, v)| v)
        .unwrap();
    assert_eq!(best.0, 2);
}
