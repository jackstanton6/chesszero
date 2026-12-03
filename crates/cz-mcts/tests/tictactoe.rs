//! Tic-tac-toe: a game small enough that we know the right answers, so search bugs
//! (especially sign/perspective bugs in backup) show up immediately.

use cz_mcts::{Game, RolloutEvaluator, Search, SearchConfig, UniformEvaluator, Wdl};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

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

fn most_visited(search: &Search<TicTacToe>) -> u8 {
    search
        .root_visits()
        .into_iter()
        .max_by_key(|&(_, v)| v)
        .unwrap()
        .0
}

#[test]
fn phase1_backup_flips_perspective() {
    // X to move and X wins at once by playing 2: that child's value, stored from X's
    // point of view (X made the move into it), must be a certain win.
    let g = TicTacToe::parse("XX OO    ", 1);
    let mut search = Search::new(g, SearchConfig::default());
    search.run(&mut UniformEvaluator, 200);
    let win = search
        .tree
        .children(0)
        .find(|&c| search.tree.nodes[c as usize].mv == Some(2))
        .unwrap();
    assert_eq!(search.tree.nodes[win as usize].q(), Some(1.0));
    // The root's statistics are from O's point of view (O moved into it), so they are
    // negative: O is losing.
    assert!(search.tree.root().q().unwrap() < -0.5);
    let total: u32 = search.root_visits().iter().map(|&(_, v)| v).sum();
    assert_eq!(total + 1, search.tree.root().visits);
}

#[test]
fn phase1_rollouts_find_the_winning_move() {
    let g = TicTacToe::parse("XX OO    ", 1);
    let mut search = Search::new(g, SearchConfig::default());
    let mut eval = RolloutEvaluator {
        rng: StdRng::seed_from_u64(7),
        max_plies: 9,
    };
    search.run(&mut eval, 200);
    assert_eq!(most_visited(&search), 2);
}

#[test]
fn phase1_mcts_never_loses_to_random() {
    let mut rng = StdRng::seed_from_u64(2024);
    let (mut wins, mut draws) = (0, 0);
    for game_no in 0..200 {
        let mcts_player = if game_no % 2 == 0 { 1 } else { 2 };
        let mut g = TicTacToe::new();
        while g.terminal().is_none() {
            let mv = if g.to_move == mcts_player {
                let mut search = Search::new(g.clone(), SearchConfig::default());
                search.run(&mut UniformEvaluator, 1_000);
                most_visited(&search)
            } else {
                let moves = g.legal_moves();
                moves[rng.random_range(0..moves.len())]
            };
            g.play(mv);
        }
        match g.winner() {
            Some(w) if w == mcts_player => wins += 1,
            Some(_) => panic!("MCTS lost game {game_no}: {:?}", g.cells),
            None => draws += 1,
        }
    }
    assert_eq!(wins + draws, 200);
    assert!(
        wins > 150,
        "MCTS should usually beat a random mover, won {wins}"
    );
}
