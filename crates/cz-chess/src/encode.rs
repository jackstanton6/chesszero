//! Board -> network input encoding.
//!
//! The network sees **22 planes of 8x8** (spec: docs/ARCHITECTURE.md, "Board encoding"):
//!
//! | plane | meaning |
//! |-------|---------|
//! | 0-5   | *our* pawns, knights, bishops, rooks, queens, king |
//! | 6-11  | *their* pawns, knights, bishops, rooks, queens, king |
//! | 12    | all ones if this position occurred once before |
//! | 13    | all ones if this position occurred twice or more before |
//! | 14,15 | we may castle king-side / queen-side (all ones or all zeros) |
//! | 16,17 | they may castle king-side / queen-side |
//! | 18    | en-passant target square (one-hot) |
//! | 19    | rule-50 halfmove clock / 100 (constant plane) |
//! | 20    | all ones if the side to move is black |
//! | 21    | all ones (helps convolutions find the board edge) |
//!
//! **Perspective:** "our" means the side to move. When black is to move, the board is
//! *mirrored vertically* (rank 1 <-> rank 8, i.e. `square ^ 56`) so the side to move
//! always plays "up the board". We mirror instead of rotating because castling is not
//! left-right symmetric.
//!
//! [`EncodedPosition`] is the compact form (~100 bytes) stored in training data;
//! [`EncodedPosition::write_planes`] expands it into floats for the network.

use cozy_chess::{Color, Piece};

use crate::Position;
use crate::board::ep_capture_square;

/// Number of input planes. Must match `chesszero.NUM_PLANES` in Python.
pub const NUM_PLANES: usize = 22;

/// Flag bits in [`EncodedPosition::flags`].
pub mod flags {
    pub const US_OO: u8 = 1 << 0;
    pub const US_OOO: u8 = 1 << 1;
    pub const THEM_OO: u8 = 1 << 2;
    pub const THEM_OOO: u8 = 1 << 3;
    pub const BLACK_TO_MOVE: u8 = 1 << 4;
    pub const REP_1: u8 = 1 << 5;
    pub const REP_2: u8 = 1 << 6;
}

/// Sentinel for "no en-passant square".
pub const NO_EP: u8 = 255;

/// Compact, already-oriented position: what one training sample stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EncodedPosition {
    /// Bitboards for planes 0-11 (bit `i` = square `i`, a1 = 0, h8 = 63), side-to-move view.
    pub pieces: [u64; 12],
    /// See [`flags`].
    pub flags: u8,
    /// En-passant target square (0-63, side-to-move view) or [`NO_EP`].
    pub ep_square: u8,
    /// Halfmove clock, clamped to 0-255.
    pub rule50: u8,
}

impl EncodedPosition {
    /// Build the compact encoding of `pos`.
    ///
    /// Mirroring a bitboard vertically (rank 1 <-> rank 8) is a **byte swap**: each rank
    /// is one byte of the `u64`, so reversing the byte order reverses the ranks while
    /// keeping files in place. That is the same as `square ^ 56` applied to every bit.
    ///
    /// The en-passant square is recorded only when an en-passant capture is actually
    /// legal (cozy-chess notes one after every double push). Two positions that are the
    /// same by the rules therefore always encode the same, which matches how
    /// repetitions are counted.
    pub fn from_position(pos: &Position) -> Self {
        let board = pos.board();
        let us = board.side_to_move();
        let them = !us;
        let mirror = us == Color::Black;
        let orient = |bb: u64| if mirror { bb.swap_bytes() } else { bb };

        let mut pieces = [0u64; 12];
        for (i, &piece) in Piece::ALL.iter().enumerate() {
            pieces[i] = orient(board.colored_pieces(us, piece).0);
            pieces[6 + i] = orient(board.colored_pieces(them, piece).0);
        }

        let mut f = 0u8;
        let ours = board.castle_rights(us);
        let theirs = board.castle_rights(them);
        f |= if ours.short.is_some() {
            flags::US_OO
        } else {
            0
        };
        f |= if ours.long.is_some() {
            flags::US_OOO
        } else {
            0
        };
        f |= if theirs.short.is_some() {
            flags::THEM_OO
        } else {
            0
        };
        f |= if theirs.long.is_some() {
            flags::THEM_OOO
        } else {
            0
        };
        f |= if mirror { flags::BLACK_TO_MOVE } else { 0 };
        let reps = pos.repetitions();
        f |= if reps >= 1 { flags::REP_1 } else { 0 };
        f |= if reps >= 2 { flags::REP_2 } else { 0 };

        let ep_square = ep_capture_square(board)
            .map(|sq| if mirror { sq as u8 ^ 56 } else { sq as u8 })
            .unwrap_or(NO_EP);

        Self {
            pieces,
            flags: f,
            ep_square,
            rule50: board.halfmove_clock(),
        }
    }

    /// Expand into `NUM_PLANES * 64` floats, plane-major (`out[plane * 64 + square]`).
    ///
    /// Panics if `out.len() != NUM_PLANES * 64`. Every element is overwritten.
    pub fn write_planes(&self, out: &mut [f32]) {
        assert_eq!(
            out.len(),
            NUM_PLANES * 64,
            "output buffer has the wrong size"
        );
        out.fill(0.0);
        fn plane(out: &mut [f32], p: usize) -> &mut [f32] {
            &mut out[p * 64..(p + 1) * 64]
        }

        for (p, &bb) in self.pieces.iter().enumerate() {
            let dst = plane(out, p);
            let mut bits = bb;
            while bits != 0 {
                // Index of the lowest set bit, then clear it: the classic bitboard loop.
                dst[bits.trailing_zeros() as usize] = 1.0;
                bits &= bits - 1;
            }
        }

        let flag_planes = [
            (12, flags::REP_1),
            (13, flags::REP_2),
            (14, flags::US_OO),
            (15, flags::US_OOO),
            (16, flags::THEM_OO),
            (17, flags::THEM_OOO),
            (20, flags::BLACK_TO_MOVE),
        ];
        for (p, bit) in flag_planes {
            if self.flags & bit != 0 {
                plane(out, p).fill(1.0);
            }
        }
        if self.ep_square != NO_EP {
            plane(out, 18)[self.ep_square as usize] = 1.0;
        }
        plane(out, 19).fill(self.rule50 as f32 / 100.0);
        plane(out, 21).fill(1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_count_is_stable() {
        // If this fails you changed the layout: bump ENCODING_VERSION and update docs.
        assert_eq!(NUM_PLANES, 22);
    }

    #[test]
    fn phase1_mirrored_positions_encode_identically() {
        // After 1.e4 (black to move), the side to move has its army at home and the
        // opponent has one pawn two squares up. The mirror image is white to move with
        // black's e-pawn on e5. Seen from the side to move, both must encode the same.
        let mut pos = Position::startpos();
        pos.play(pos.parse_uci("e2e4").unwrap()).unwrap();
        let black_view = EncodedPosition::from_position(&pos);
        let mirror = "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let white_view = EncodedPosition::from_position(&Position::from_fen(mirror).unwrap());
        assert_eq!(black_view.pieces, white_view.pieces);
        assert_eq!(black_view.ep_square, white_view.ep_square);
        assert_eq!(
            black_view.flags & !flags::BLACK_TO_MOVE,
            white_view.flags & !flags::BLACK_TO_MOVE
        );
        assert_eq!(
            black_view.flags & flags::BLACK_TO_MOVE,
            flags::BLACK_TO_MOVE
        );
        assert_eq!(white_view.flags & flags::BLACK_TO_MOVE, 0);
    }

    #[test]
    fn phase1_colour_flipped_fens_encode_identically() {
        for fen in crate::test_util::PERFT_FENS {
            let a = EncodedPosition::from_position(&Position::from_fen(fen).unwrap());
            let mirrored = crate::test_util::mirror_fen(fen);
            let b = EncodedPosition::from_position(&Position::from_fen(&mirrored).unwrap());
            assert_eq!(a.pieces, b.pieces, "{fen} vs {mirrored}");
            assert_eq!(a.ep_square, b.ep_square);
            assert_eq!(a.rule50, b.rule50);
            assert_eq!(a.flags ^ b.flags, flags::BLACK_TO_MOVE);
        }
    }

    fn planes(pos: &Position) -> Vec<f32> {
        let mut out = vec![f32::NAN; NUM_PLANES * 64];
        EncodedPosition::from_position(pos).write_planes(&mut out);
        out
    }

    fn plane_sum(out: &[f32], p: usize) -> f32 {
        out[p * 64..(p + 1) * 64].iter().sum()
    }

    #[test]
    fn phase1_startpos_planes() {
        let out = planes(&Position::startpos());
        assert!(
            out.iter().all(|x| x.is_finite()),
            "every element is written"
        );
        let piece_bits: f32 = (0..12).map(|p| plane_sum(&out, p)).sum();
        assert_eq!(piece_bits, 32.0);
        assert_eq!(plane_sum(&out, 0), 8.0, "our pawns");
        assert_eq!(plane_sum(&out, 5), 1.0, "our king");
        assert_eq!(out[5 * 64 + 4], 1.0, "our king on e1");
        assert_eq!(out[11 * 64 + 60], 1.0, "their king on e8");
        assert_eq!(plane_sum(&out, 21), 64.0, "all-ones plane");
        for p in 14..18 {
            assert_eq!(plane_sum(&out, p), 64.0, "castling plane {p}");
        }
        for p in [12, 13, 18, 19, 20] {
            assert_eq!(plane_sum(&out, p), 0.0, "plane {p}");
        }
    }

    #[test]
    fn phase1_black_to_move_is_mirrored() {
        let mut pos = Position::startpos();
        pos.play(pos.parse_uci("e2e4").unwrap()).unwrap();
        let out = planes(&pos);
        // Black's king (e8) appears as "our king on e1"; white's e4 pawn is "their pawn
        // on e5" (28 ^ 56 = 36).
        assert_eq!(out[5 * 64 + 4], 1.0);
        assert_eq!(out[6 * 64 + 36], 1.0);
        assert_eq!(plane_sum(&out, 20), 64.0, "black-to-move plane");
        assert_eq!(plane_sum(&out, 18), 0.0, "no usable en-passant square");
    }

    #[test]
    fn phase1_en_passant_rule50_and_repetition_planes() {
        let mut pos =
            Position::from_fen("rnbqkbnr/pppppppp/8/4P3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 7 2")
                .unwrap();
        pos.play(pos.parse_uci("d7d5").unwrap()).unwrap();
        let out = planes(&pos);
        assert_eq!(out[18 * 64 + 43], 1.0, "en-passant target d6");
        assert_eq!(plane_sum(&out, 18), 1.0);

        let pos = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w Q - 50 40").unwrap();
        let out = planes(&pos);
        assert!(out[19 * 64..20 * 64].iter().all(|&x| x == 0.5));
        assert_eq!(plane_sum(&out, 15), 64.0, "we may castle long");
        assert_eq!(plane_sum(&out, 14), 0.0);

        let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 40").unwrap();
        for uci in ["e1d1", "e8d8", "d1e1", "d8e8"] {
            pos.play(pos.parse_uci(uci).unwrap()).unwrap();
        }
        let out = planes(&pos);
        assert_eq!(plane_sum(&out, 12), 64.0, "occurred once before");
        assert_eq!(plane_sum(&out, 13), 0.0);
        for uci in ["e1d1", "e8d8", "d1e1", "d8e8"] {
            pos.play(pos.parse_uci(uci).unwrap()).unwrap();
        }
        let out = planes(&pos);
        assert_eq!(plane_sum(&out, 12), 64.0);
        assert_eq!(plane_sum(&out, 13), 64.0, "occurred twice before");
    }
}
