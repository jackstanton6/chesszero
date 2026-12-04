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

    /// Checkmate in one. Works on a copy of the bare board (no history to clone), and
    /// most moves are rejected after one `play` because they do not give check.
    fn is_winning_move(&self, mv: Move) -> bool {
        let mut board = self.board().clone();
        board.play_unchecked(mv);
        !board.checkers().is_empty() && !board.generate_moves(|_| true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cz_mcts::{Search, SearchConfig, UniformEvaluator};

    fn pos(fen: &str) -> Position {
        Position::from_fen(fen).unwrap()
    }

    #[test]
    fn phase2_winning_move_is_exactly_checkmate() {
        let p = pos("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2");
        let wins: Vec<String> = p
            .legal_moves()
            .into_iter()
            .filter(|&m| p.is_winning_move(m))
            .map(|m| p.to_uci(m))
            .collect();
        assert_eq!(wins, ["d8h4"]); // fool's mate; other checks are not mate
        // Stalemating is not winning.
        let p = pos("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1");
        let g1g6 = p.parse_uci("g1g6").unwrap();
        assert!(!p.is_winning_move(g1g6));
    }

    #[test]
    fn phase2_search_finds_a_low_prior_mate_with_few_simulations() {
        // Back-rank mate Re8#, among ~30 moves, with a uniform (know-nothing) evaluator
        // and only 3 simulations: expansion spots the mate, selection and the final
        // choice take it.
        let p = pos("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");
        let mut search = Search::new(p.clone(), SearchConfig::default());
        search.run(&mut UniformEvaluator, 3);
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0);
        assert_eq!(p.to_uci(search.choose_move(1.0, &mut rng)), "e1e8");
        let root = search.tree.root();
        assert!(
            root.q().unwrap() < -0.3,
            "root value turns towards the proven win"
        );
    }

    #[test]
    fn phase3_solver_propagates_mate_in_two() {
        // White to move (Kb6, Rb1 vs Ka8): any non-stalemate waiting rook move on the
        // first rank (Ra1+, Rd1, Re1, ...) forces Kb8 followed by back-rank mate.
        let p = pos("k7/8/1K6/8/8/8/8/1R6 w - - 0 1");
        let mut search = Search::new(p.clone(), SearchConfig::default());
        search.run(&mut UniformEvaluator, 120);
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0);
        let mv = search.choose_move(0.0, &mut rng);
        let child = search
            .tree
            .children(0)
            .find(|&c| search.tree.nodes[c as usize].mv == Some(mv))
            .unwrap();
        assert_eq!(
            search.tree.nodes[child as usize].proven,
            cz_mcts::Proven::Win
        );
        let mut after = p.clone();
        after.play(mv).unwrap();
        let replies = after.legal_moves();
        assert!(!replies.is_empty(), "must not be stalemate");
        for reply in replies {
            let mut next = after.clone();
            next.play(reply).unwrap();
            assert!(
                next.legal_moves()
                    .into_iter()
                    .any(|m| next.is_winning_move(m)),
                "reply {} must allow mate in 1",
                after.to_uci(reply)
            );
        }
    }
}
