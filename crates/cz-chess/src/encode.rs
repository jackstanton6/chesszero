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

use crate::Position;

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
    /// TODO(phase1): fill `pieces` from `pos.board()` (mirror with `sq ^ 56` when black
    /// is to move), castling flags from `castle_rights`, `REP_*` from `repetitions()`,
    /// the en-passant square, and the halfmove clock.
    pub fn from_position(pos: &Position) -> Self {
        todo!("phase1: encode a position")
    }

    /// Expand into `NUM_PLANES * 64` floats, plane-major (`out[plane * 64 + square]`).
    ///
    /// TODO(phase1): write the table in the module docs. `out` must have length
    /// `NUM_PLANES * 64`; overwrite every element (do not assume it is zeroed).
    pub fn write_planes(&self, out: &mut [f32]) {
        todo!("phase1: expand to float planes")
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
    #[ignore = "phase1: implement EncodedPosition::from_position"]
    fn phase1_mirrored_positions_encode_identically() {
        // After 1.e4 e5 2.Ke2 (black to move) and then ...Ke7 (white to move), the two
        // positions are mirror images, so both views must match apart from BLACK_TO_MOVE.
        let mut pos = Position::startpos();
        for uci in ["e2e4", "e7e5", "e1e2"] {
            let mv = pos.parse_uci(uci).unwrap();
            pos.play(mv).unwrap();
        }
        let black_view = EncodedPosition::from_position(&pos);
        let mv = pos.parse_uci("e8e7").unwrap();
        pos.play(mv).unwrap();
        let white_view = EncodedPosition::from_position(&pos);
        assert_eq!(black_view.pieces, white_view.pieces);
        assert_eq!(
            black_view.flags & flags::BLACK_TO_MOVE,
            flags::BLACK_TO_MOVE
        );
        assert_eq!(white_view.flags & flags::BLACK_TO_MOVE, 0);
    }
}
