//! A chess position plus the history needed for draw rules.
//!
//! `cozy_chess::Board` knows the pieces, castling rights, en-passant square and the
//! halfmove (rule-50) clock, but not *repetitions*: those need the history of earlier
//! positions. [`Position`] adds that history as a list of Zobrist hashes.
//!
//! **Gotcha:** cozy-chess writes castling as "king captures own rook" (`e1h1`), the
//! Chess960 convention. Standard UCI and our policy map use `e1g1`. Convert at the
//! boundary: [`Position::to_uci`] and [`Position::parse_uci`].

use cozy_chess::{Board, Color, Move};
use thiserror::Error;

/// Errors from parsing or playing moves.
#[derive(Debug, Error)]
pub enum ChessError {
    #[error("invalid FEN: {0}")]
    InvalidFen(String),
    #[error("illegal or malformed move: {0}")]
    IllegalMove(String),
}

/// Why a game was drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawReason {
    Stalemate,
    InsufficientMaterial,
    FiftyMoveRule,
    ThreefoldRepetition,
    /// Self-play safety valve: the game hit `max_plies` (see configs). Not a chess rule.
    MaxPlies,
}

/// The result of a finished game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// `winner` delivered checkmate (or the opponent resigned).
    Decisive {
        winner: Color,
    },
    Draw(DrawReason),
}

/// A position plus the hashes of every earlier position in the game.
#[derive(Debug, Clone)]
pub struct Position {
    board: Board,
    /// Zobrist hashes of positions *before* the current one, oldest first.
    history: Vec<u64>,
}

impl Position {
    /// The standard starting position.
    pub fn startpos() -> Self {
        Self {
            board: Board::default(),
            history: Vec::new(),
        }
    }

    /// Parse a FEN string. History starts empty, so repetitions are counted from here.
    pub fn from_fen(fen: &str) -> Result<Self, ChessError> {
        let board = fen
            .parse::<Board>()
            .map_err(|_| ChessError::InvalidFen(fen.to_string()))?;
        Ok(Self {
            board,
            history: Vec::new(),
        })
    }

    /// The current position as FEN.
    pub fn fen(&self) -> String {
        format!("{}", self.board)
    }

    /// Read-only access to the underlying cozy-chess board.
    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn side_to_move(&self) -> Color {
        self.board.side_to_move()
    }

    /// Number of plies played since this `Position` was created.
    pub fn ply(&self) -> usize {
        self.history.len()
    }

    /// All legal moves (cozy-chess castling convention: king-takes-rook).
    pub fn legal_moves(&self) -> Vec<Move> {
        let mut moves = Vec::with_capacity(64);
        self.board.generate_moves(|piece_moves| {
            moves.extend(piece_moves);
            false
        });
        moves
    }

    /// Play a legal move, recording history for repetition detection.
    pub fn play(&mut self, mv: Move) -> Result<(), ChessError> {
        let before = self.board.hash();
        self.board
            .try_play(mv)
            .map_err(|_| ChessError::IllegalMove(format!("{mv}")))?;
        self.history.push(before);
        Ok(())
    }

    /// How many times the current position occurred earlier in the game (0, 1, 2, ...).
    ///
    /// TODO(phase1): count hashes in `history` equal to `self.board.hash()`. Only
    /// positions since the last irreversible move (capture/pawn move, i.e. within the
    /// last `halfmove_clock` plies) can repeat, so you only need to scan that far back.
    pub fn repetitions(&self) -> u8 {
        todo!("phase1: repetition counting")
    }

    /// `Some(outcome)` if the game is over by the rules of chess, else `None`.
    ///
    /// TODO(phase1): checkmate, stalemate, insufficient material (K vs K, K+minor vs K),
    /// fifty-move rule (halfmove clock >= 100) and threefold repetition
    /// (`repetitions() >= 2`). `MaxPlies` is applied by the self-play driver, not here.
    pub fn outcome(&self) -> Option<Outcome> {
        todo!("phase1: game-end detection")
    }

    /// Standard UCI notation (`e1g1` for castling, `e7e8q` for promotion).
    ///
    /// TODO(phase1): convert cozy-chess king-takes-rook castling to king-two-squares.
    pub fn to_uci(&self, mv: Move) -> String {
        todo!("phase1: cozy-chess -> standard UCI")
    }

    /// Parse standard UCI notation into a legal move of this position.
    ///
    /// TODO(phase1): the inverse of [`Position::to_uci`]; reject illegal moves.
    pub fn parse_uci(&self, uci: &str) -> Result<Move, ChessError> {
        todo!("phase1: standard UCI -> cozy-chess")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_has_twenty_moves() {
        assert_eq!(Position::startpos().legal_moves().len(), 20);
    }

    #[test]
    fn fen_round_trip() {
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        assert_eq!(Position::from_fen(fen).unwrap().fen(), fen);
    }

    #[test]
    fn bad_fen_is_an_error() {
        assert!(Position::from_fen("not a fen").is_err());
    }

    #[test]
    #[ignore = "phase1: implement repetitions() and outcome()"]
    fn phase1_threefold_repetition_is_a_draw() {
        let mut pos = Position::startpos();
        for uci in [
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        ] {
            let mv = pos.parse_uci(uci).unwrap();
            pos.play(mv).unwrap();
        }
        assert_eq!(pos.repetitions(), 2);
        assert_eq!(
            pos.outcome(),
            Some(Outcome::Draw(DrawReason::ThreefoldRepetition))
        );
    }

    #[test]
    #[ignore = "phase1: implement to_uci()"]
    fn phase1_castling_uses_standard_uci() {
        let pos = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let ucis: Vec<String> = pos.legal_moves().iter().map(|m| pos.to_uci(*m)).collect();
        assert!(ucis.contains(&"e1g1".to_string()));
        assert!(ucis.contains(&"e1c1".to_string()));
        assert!(!ucis.contains(&"e1h1".to_string()));
    }
}
