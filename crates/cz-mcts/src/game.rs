//! The interface a game must provide to be searched.

/// Win / draw / loss probabilities, **always from the point of view of the side to move**
/// in the position they describe. They sum to 1.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Wdl {
    pub win: f32,
    pub draw: f32,
    pub loss: f32,
}

impl Wdl {
    pub const WIN: Wdl = Wdl {
        win: 1.0,
        draw: 0.0,
        loss: 0.0,
    };
    pub const DRAW: Wdl = Wdl {
        win: 0.0,
        draw: 1.0,
        loss: 0.0,
    };
    pub const LOSS: Wdl = Wdl {
        win: 0.0,
        draw: 0.0,
        loss: 1.0,
    };

    /// Expected score in [-1, 1]: `win - loss`. This is the "Q" used by PUCT.
    pub fn q(&self) -> f32 {
        self.win - self.loss
    }

    /// The same outcome seen by the opponent (swap win and loss). Needed at every level
    /// of backup, because the players alternate.
    pub fn flip(&self) -> Wdl {
        Wdl {
            win: self.loss,
            draw: self.draw,
            loss: self.win,
        }
    }
}

/// A deterministic, perfect-information, two-player, alternating-move game.
pub trait Game: Clone + Send {
    /// A move. Small and copyable (chess: `cozy_chess::Move`).
    type Move: Copy + Eq + std::fmt::Debug + Send;

    /// Legal moves in a fixed, deterministic order. Priors from the evaluator are given in
    /// this same order.
    fn legal_moves(&self) -> Vec<Self::Move>;

    /// Apply a legal move.
    fn play(&mut self, mv: Self::Move);

    /// `Some(result)` if the game is over, from the side-to-move's point of view
    /// (e.g. checkmated side to move -> `Wdl::LOSS`).
    fn terminal(&self) -> Option<Wdl>;

    /// Does playing `mv` win the game on the spot (chess: deliver checkmate)?
    ///
    /// The search calls this for every move of a node it expands and treats such moves
    /// as proven wins: always selected, always played (see `Search::choose_move`).
    /// Without it, a mating move with a low prior may never be visited in a small
    /// search, and even when visited late it can lose the "most visits" vote. Return
    /// `false` if you cannot tell cheaply; that only disables the shortcut.
    fn is_winning_move(&self, _mv: Self::Move) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flip_swaps_win_and_loss() {
        let w = Wdl {
            win: 0.6,
            draw: 0.3,
            loss: 0.1,
        };
        assert_eq!(w.flip().win, 0.1);
        assert_eq!(w.flip().flip(), w);
        assert!((w.q() - 0.5).abs() < 1e-6);
    }
}
