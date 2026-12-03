//! Plug chess into the generic search: `impl cz_mcts::Game for Position`.

use cozy_chess::Move;
use cz_mcts::{Game, Wdl};

use crate::{Outcome, Position};

impl Game for Position {
    type Move = Move;

    fn legal_moves(&self) -> Vec<Move> {
        Position::legal_moves(self)
    }

    fn play(&mut self, mv: Move) {
        Position::play(self, mv).expect("search only plays legal moves");
    }

    fn terminal(&self) -> Option<Wdl> {
        self.outcome().map(|o| match o {
            // Whoever is to move in a finished decisive game has just been mated.
            Outcome::Decisive { .. } => Wdl::LOSS,
            Outcome::Draw(_) => Wdl::DRAW,
        })
    }
}
