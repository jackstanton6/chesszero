//! A chess position plus the history needed for draw rules.
//!
//! `cozy_chess::Board` knows the pieces, castling rights, en-passant square and the
//! halfmove (rule-50) clock, but not *repetitions*: those need the history of earlier
//! positions. [`Position`] adds that history as a list of Zobrist hashes.
//!
//! **Gotcha:** cozy-chess writes castling as "king captures own rook" (`e1h1`), the
//! Chess960 convention. Standard UCI and our policy map use `e1g1`. Convert at the
//! boundary: [`Position::to_uci`] and [`Position::parse_uci`].

use cozy_chess::{Board, Color, File, Move, Piece, Rank, Square};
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

/// Inline-first repetition history since the last irreversible move (pawn push or
/// capture). Most chess positions have `halfmove_clock <= 16`, so cloning a `Position`
/// inside MCTS `select_leaf` avoids any heap allocation in the common case, spilling to
/// a `Vec` only during long quiet sequences.
#[derive(Debug, Clone)]
enum RepHistory {
    Inline { buf: [u64; 16], len: u8 },
    Heap(Vec<u64>),
}

impl RepHistory {
    fn new() -> Self {
        Self::Inline {
            buf: [0; 16],
            len: 0,
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            // Back to the inline buffer: a cleared heap vector would keep every later
            // `Position::clone` (one per MCTS simulation) allocating for the rest of the game.
            Self::Heap(_) => *self = Self::new(),
        }
    }

    fn push(&mut self, hash: u64) {
        match self {
            Self::Inline { buf, len } if (*len as usize) < buf.len() => {
                buf[*len as usize] = hash;
                *len += 1;
            }
            Self::Inline { buf, len } => {
                let mut v = Vec::with_capacity(32);
                v.extend_from_slice(&buf[..*len as usize]);
                v.push(hash);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(hash),
        }
    }

    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline { buf, len } => &buf[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// A position plus the hashes of earlier positions since the last irreversible move.
#[derive(Debug, Clone)]
pub struct Position {
    board: Board,
    /// [`repetition_key`]s of positions *before* the current one since the last
    /// irreversible move, oldest first.
    history: RepHistory,
    /// Total plies played since this `Position` was created.
    ply: u32,
}

impl Position {
    /// The standard starting position.
    pub fn startpos() -> Self {
        Self {
            board: Board::default(),
            history: RepHistory::new(),
            ply: 0,
        }
    }

    /// Parse a FEN string. History starts empty, so repetitions are counted from here.
    pub fn from_fen(fen: &str) -> Result<Self, ChessError> {
        let board = fen
            .parse::<Board>()
            .map_err(|_| ChessError::InvalidFen(fen.to_string()))?;
        Ok(Self {
            board,
            history: RepHistory::new(),
            ply: 0,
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
        self.ply as usize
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
        let before = repetition_key(&self.board);
        self.board
            .try_play(mv)
            .map_err(|_| ChessError::IllegalMove(format!("{mv}")))?;
        self.ply += 1;
        // Pawn moves and captures reset halfmove_clock to 0 and are irreversible:
        // no earlier position can ever recur.
        if self.board.halfmove_clock() == 0 {
            self.history.clear();
        } else {
            self.history.push(before);
        }
        Ok(())
    }

    /// How many times the current position occurred earlier in the game (0, 1, 2, ...).
    ///
    /// Positions are compared by [`repetition_key`], which follows the FIDE definition:
    /// same pieces, same side to move, same castling rights, and the same en-passant
    /// *possibilities*. Only positions since the last irreversible move (capture, pawn
    /// move, i.e. within the last `halfmove_clock` plies) can repeat, and only every
    /// second one has the same side to move, so that is all we scan.
    pub fn repetitions(&self) -> u8 {
        let slice = self.history.as_slice();
        let window = (self.board.halfmove_clock() as usize).min(slice.len());
        if window < 2 {
            return 0;
        }
        let key = repetition_key(&self.board);
        let count = slice
            .iter()
            .rev()
            .take(window)
            .skip(1) // one ply ago the *other* side was to move
            .step_by(2)
            .filter(|&&h| h == key)
            .count();
        count.min(u8::MAX as usize) as u8
    }

    /// `Some(outcome)` if the game is over by the rules of chess, else `None`.
    ///
    /// Checked in this order: checkmate / stalemate (a mate on the 100th halfmove still
    /// wins), insufficient material, fifty-move rule, threefold repetition. `MaxPlies` is
    /// applied by the self-play driver, not here.
    pub fn outcome(&self) -> Option<Outcome> {
        let has_move = self.board.generate_moves(|_| true);
        if !has_move {
            return Some(if self.board.checkers().is_empty() {
                Outcome::Draw(DrawReason::Stalemate)
            } else {
                Outcome::Decisive {
                    winner: !self.side_to_move(),
                }
            });
        }
        if insufficient_material(&self.board) {
            return Some(Outcome::Draw(DrawReason::InsufficientMaterial));
        }
        if self.board.halfmove_clock() >= 100 {
            return Some(Outcome::Draw(DrawReason::FiftyMoveRule));
        }
        if self.repetitions() >= 2 {
            return Some(Outcome::Draw(DrawReason::ThreefoldRepetition));
        }
        None
    }

    /// Standard UCI notation (`e1g1` for castling, `e7e8q` for promotion).
    pub fn to_uci(&self, mv: Move) -> String {
        self.to_standard(mv).to_string()
    }

    /// Standard Algebraic Notation (`Nf3`, `exd5`, `O-O`, `e8=Q+`, `Qh4#`), as used in PGN.
    ///
    /// Disambiguation follows the PGN standard: add the origin file if that is enough to
    /// tell two same-type pieces apart, else the rank, else both.
    pub fn to_san(&self, mv: Move) -> String {
        let board = &self.board;
        let us = self.side_to_move();
        let piece = board.piece_on(mv.from).expect("move starts on a piece");
        let mut san = String::new();

        if piece == Piece::King && board.colored_pieces(us, Piece::Rook).has(mv.to) {
            san.push_str(if mv.to.file() > mv.from.file() {
                "O-O"
            } else {
                "O-O-O"
            });
        } else {
            let capture = board.colors(!us).has(mv.to)
                || (piece == Piece::Pawn && mv.from.file() != mv.to.file());
            if piece == Piece::Pawn {
                if capture {
                    san.push_str(&mv.from.file().to_string());
                }
            } else {
                san.push_str(&piece.to_string().to_uppercase());
                let mut rivals = Vec::new();
                board.generate_moves_for(board.colored_pieces(us, piece), |piece_moves| {
                    if piece_moves.from != mv.from && piece_moves.to.has(mv.to) {
                        rivals.push(piece_moves.from);
                    }
                    false
                });
                if !rivals.is_empty() {
                    let file_unique = rivals.iter().all(|s| s.file() != mv.from.file());
                    let rank_unique = rivals.iter().all(|s| s.rank() != mv.from.rank());
                    if file_unique {
                        san.push_str(&mv.from.file().to_string());
                    } else if rank_unique {
                        san.push_str(&mv.from.rank().to_string());
                    } else {
                        san.push_str(&mv.from.to_string());
                    }
                }
            }
            if capture {
                san.push('x');
            }
            san.push_str(&mv.to.to_string());
            if let Some(promo) = mv.promotion {
                san.push('=');
                san.push_str(&promo.to_string().to_uppercase());
            }
        }

        let mut after = self.board.clone();
        after.play(mv);
        if !after.checkers().is_empty() {
            let mated = !after.generate_moves(|_| true);
            san.push(if mated { '#' } else { '+' });
        }
        san
    }

    /// The same move with castling written as the king's two-square move (`e1g1`)
    /// instead of cozy-chess's king-takes-rook (`e1h1`). Other moves are unchanged.
    pub(crate) fn to_standard(&self, mv: Move) -> Move {
        let us = self.side_to_move();
        let is_castle = self.board.piece_on(mv.from) == Some(Piece::King)
            && self.board.colored_pieces(us, Piece::Rook).has(mv.to);
        if !is_castle {
            return mv;
        }
        let file = if mv.to.file() > mv.from.file() {
            File::G
        } else {
            File::C
        };
        Move {
            from: mv.from,
            to: Square::new(file, mv.from.rank()),
            promotion: None,
        }
    }

    /// Parse standard UCI notation into a legal move of this position.
    ///
    /// A king move of two files along its rank is read as castling and converted to
    /// cozy-chess's king-takes-rook form. (The cozy-chess form itself is accepted too.)
    pub fn parse_uci(&self, uci: &str) -> Result<Move, ChessError> {
        let illegal = || ChessError::IllegalMove(uci.to_string());
        let mut mv: Move = uci.parse().map_err(|_| illegal())?;
        let us = self.side_to_move();
        let king_two_files = self.board.piece_on(mv.from) == Some(Piece::King)
            && self.board.color_on(mv.from) == Some(us)
            && mv.from.rank() == mv.to.rank()
            && (mv.from.file() as i8 - mv.to.file() as i8).abs() == 2;
        if king_two_files {
            let rights = self.board.castle_rights(us);
            let rook_file = if mv.to.file() > mv.from.file() {
                rights.short
            } else {
                rights.long
            }
            .ok_or_else(illegal)?;
            mv.to = Square::new(rook_file, mv.from.rank());
        }
        if self.board.is_legal(mv) {
            Ok(mv)
        } else {
            Err(illegal())
        }
    }
}

/// Hash used to detect repetitions, following FIDE: two positions are the same if the
/// pieces, side to move, castling rights *and en-passant possibilities* match.
///
/// cozy-chess records an en-passant file after *every* double pawn push and includes it
/// in [`Board::hash`]. Using that hash directly would miss repetitions such as
/// `1.e4 Nf6 2.Nf3 Ng8 3.Ng1 Nf6 ...` where the first occurrence carried an en-passant
/// file that no pawn could use. So we include it only when the capture is legal.
pub fn repetition_key(board: &Board) -> u64 {
    if ep_capture_square(board).is_some() {
        board.hash()
    } else {
        board.hash_without_ep()
    }
}

/// The en-passant target square, but only if an en-passant capture is actually legal.
pub(crate) fn ep_capture_square(board: &Board) -> Option<Square> {
    let file = board.en_passant()?;
    let us = board.side_to_move();
    let target = Square::new(file, Rank::Sixth.relative_to(us));
    let capturers = board.colored_pieces(us, Piece::Pawn)
        & file.adjacent()
        & Rank::Fifth.relative_to(us).bitboard();
    let mut legal = false;
    board.generate_moves_for(capturers, |moves| {
        legal = moves.to.has(target);
        legal // stop early once found
    });
    legal.then_some(target)
}

/// No sequence of legal moves can produce mate: K v K, K + one minor v K, or only
/// bishops left and all on squares of one colour (covers KB v KB same-coloured).
fn insufficient_material(board: &Board) -> bool {
    let heavy = board.pieces(Piece::Pawn) | board.pieces(Piece::Rook) | board.pieces(Piece::Queen);
    if !heavy.is_empty() {
        return false;
    }
    let knights = board.pieces(Piece::Knight);
    let bishops = board.pieces(Piece::Bishop);
    if knights.len() + bishops.len() <= 1 {
        return true;
    }
    const DARK: u64 = 0xAA55_AA55_AA55_AA55;
    knights.is_empty() && (bishops.0 & DARK == 0 || bishops.0 & !DARK == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase4_rep_history_clear_returns_to_inline() {
        let mut h = RepHistory::new();
        for i in 0..20 {
            h.push(i);
        }
        assert!(matches!(h, RepHistory::Heap(_)));
        h.clear();
        assert!(matches!(h, RepHistory::Inline { len: 0, .. }));
        h.push(7);
        assert_eq!(h.as_slice(), &[7]);
    }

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
    fn phase1_castling_uses_standard_uci() {
        let pos = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let ucis: Vec<String> = pos.legal_moves().iter().map(|m| pos.to_uci(*m)).collect();
        assert!(ucis.contains(&"e1g1".to_string()));
        assert!(ucis.contains(&"e1c1".to_string()));
        assert!(!ucis.contains(&"e1h1".to_string()));
    }

    fn play_all(pos: &mut Position, moves: &[&str]) {
        for uci in moves {
            let mv = pos.parse_uci(uci).unwrap();
            pos.play(mv).unwrap();
        }
    }

    #[test]
    fn phase1_castling_round_trips_through_uci() {
        let pos = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        for mv in pos.legal_moves() {
            let uci = pos.to_uci(mv);
            assert_eq!(pos.parse_uci(&uci).unwrap(), mv, "{uci}");
        }
        // Without the right, the two-square king move is illegal.
        let no_rights = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1").unwrap();
        assert!(no_rights.parse_uci("e1g1").is_err());
    }

    #[test]
    fn phase1_promotion_uci() {
        let pos = Position::from_fen("8/4P3/8/8/8/8/k7/4K3 w - - 0 1").unwrap();
        let ucis: Vec<String> = pos.legal_moves().iter().map(|m| pos.to_uci(*m)).collect();
        for promo in ["e7e8q", "e7e8r", "e7e8b", "e7e8n"] {
            assert!(ucis.contains(&promo.to_string()), "{promo}");
        }
        assert!(
            pos.parse_uci("e7e8").is_err(),
            "promotion piece is required"
        );
    }

    #[test]
    fn phase1_parse_uci_rejects_illegal_and_garbage() {
        let pos = Position::startpos();
        assert!(pos.parse_uci("e2e5").is_err());
        assert!(pos.parse_uci("e7e5").is_err(), "not our pawn");
        assert!(pos.parse_uci("zz").is_err());
    }

    #[test]
    fn phase1_checkmate_and_stalemate() {
        // Fool's mate: white is mated.
        let mut pos = Position::startpos();
        play_all(&mut pos, &["f2f3", "e7e5", "g2g4", "d8h4"]);
        assert_eq!(
            pos.outcome(),
            Some(Outcome::Decisive {
                winner: Color::Black
            })
        );
        let stalemate = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        assert_eq!(
            stalemate.outcome(),
            Some(Outcome::Draw(DrawReason::Stalemate))
        );
        assert_eq!(Position::startpos().outcome(), None);
    }

    #[test]
    fn phase1_insufficient_material() {
        let draw = |fen: &str| {
            Position::from_fen(fen).unwrap().outcome()
                == Some(Outcome::Draw(DrawReason::InsufficientMaterial))
        };
        assert!(draw("8/8/4k3/8/8/3K4/8/8 w - - 0 1")); // K v K
        assert!(draw("8/8/4k3/8/8/3KN3/8/8 w - - 0 1")); // KN v K
        assert!(draw("8/8/4kb2/8/8/3KB3/8/8 w - - 0 1")); // KB v KB, both on dark squares
        assert!(!draw("8/8/4k3/8/8/3KNN2/8/8 w - - 0 1")); // KNN v K: mate exists
        assert!(!draw("8/8/4bk2/8/8/3KB3/8/8 w - - 0 1")); // opposite-coloured bishops
        assert!(!draw("8/8/4k3/8/8/3KP3/8/8 w - - 0 1")); // a pawn can promote
    }

    #[test]
    fn phase1_fifty_move_rule() {
        let pos = Position::from_fen("8/8/4k3/8/8/R2K4/8/8 w - - 100 80").unwrap();
        assert_eq!(
            pos.outcome(),
            Some(Outcome::Draw(DrawReason::FiftyMoveRule))
        );
        let pos = Position::from_fen("8/8/4k3/8/8/R2K4/8/8 w - - 99 80").unwrap();
        assert_eq!(pos.outcome(), None);
    }

    #[test]
    fn phase1_unusable_en_passant_does_not_block_repetition() {
        // After 1.e4 cozy-chess records an en-passant file, but no black pawn can use
        // it. The same position recurs later without it: that must count.
        let mut pos = Position::startpos();
        play_all(&mut pos, &["e2e4"]);
        play_all(&mut pos, &["g8f6", "g1f3", "f6g8", "f3g1"]);
        assert_eq!(pos.repetitions(), 1);
        play_all(&mut pos, &["g8f6", "g1f3", "f6g8", "f3g1"]);
        assert_eq!(pos.repetitions(), 2);
        assert_eq!(
            pos.outcome(),
            Some(Outcome::Draw(DrawReason::ThreefoldRepetition))
        );
    }

    #[test]
    fn phase1_usable_en_passant_makes_positions_differ() {
        // Black's d7-d5 next to the e5 pawn gives white a real en-passant option, so
        // the position directly after it is different from the later "same" board.
        let mut pos =
            Position::from_fen("rnbqkbnr/pppppppp/8/4P3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2")
                .unwrap();
        play_all(&mut pos, &["d7d5"]);
        assert!(ep_capture_square(pos.board()).is_some());
        play_all(&mut pos, &["g1f3", "g8f6", "f3g1", "f6g8"]);
        assert_eq!(pos.repetitions(), 0);
    }

    #[test]
    fn phase1_irreversible_move_resets_repetition_window() {
        let mut pos = Position::startpos();
        play_all(&mut pos, &["g1f3", "g8f6", "f3g1", "f6g8"]);
        assert_eq!(pos.repetitions(), 1);
        play_all(&mut pos, &["e2e4"]);
        assert_eq!(pos.repetitions(), 0);
    }

    fn san(fen: &str, uci: &str) -> String {
        let pos = Position::from_fen(fen).unwrap();
        pos.to_san(pos.parse_uci(uci).unwrap())
    }

    #[test]
    fn phase2_san_basics() {
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        assert_eq!(san(start, "e2e4"), "e4");
        assert_eq!(san(start, "g1f3"), "Nf3");
        let castles = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
        assert_eq!(san(castles, "e1g1"), "O-O");
        assert_eq!(san(castles, "e1c1"), "O-O-O");
        // Pawn capture, en passant, promotion with check.
        let caps = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1";
        assert_eq!(san(caps, "e5d6"), "exd6");
        let promo = "8/4P3/8/8/8/8/8/k3K3 w - - 0 1";
        assert_eq!(san(promo, "e7e8q"), "e8=Q");
        assert_eq!(san("k7/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7e8q"), "e8=Q+");
        assert_eq!(san(promo, "e7e8n"), "e8=N");
    }

    #[test]
    fn phase2_san_check_mate_and_disambiguation() {
        // Fool's mate.
        let fools = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2";
        assert_eq!(san(fools, "d8h4"), "Qh4#");
        // Two knights can reach d2: file disambiguates.
        let knights = "4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1";
        assert_eq!(san(knights, "b1d2"), "Nbd2");
        // Two rooks on one file: rank disambiguates.
        let rooks = "4k3/R7/8/8/8/8/8/R3K3 w - - 0 1";
        assert_eq!(san(rooks, "a1a4"), "R1a4");
        // Three queens: neither file nor rank alone is enough.
        let queens = "8/5k2/8/8/4Q2Q/8/8/K6Q w - - 0 1";
        assert_eq!(san(queens, "h4e1"), "Qh4e1");
        // Capture by a piece.
        assert_eq!(san("4k3/8/8/3p4/8/2N5/8/4K3 w - - 0 1", "c3d5"), "Nxd5");
    }
}
