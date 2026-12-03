//! Perft: count leaf nodes of the legal-move tree to a fixed depth.
//!
//! Perft ("performance test") is the standard correctness test for move generators:
//! the counts for well-known positions are published (Chess Programming Wiki, "Perft
//! Results"), so any mismatch means a move-generation bug. We run it on our `Position`
//! wrapper so it also checks our own glue code.

use crate::Position;

/// Number of leaf positions after exactly `depth` plies from `pos`.
///
/// Uses *bulk counting*: at depth 1 we return the number of legal moves instead of
/// playing each one and counting depth-0 leaves. The answer is identical (each legal
/// move leads to exactly one leaf) and it skips the most numerous layer of the tree.
pub fn perft(pos: &Position, depth: u32) -> u64 {
    match depth {
        0 => 1,
        1 => count_moves(pos),
        _ => pos
            .legal_moves()
            .into_iter()
            .map(|mv| {
                let mut child = pos.clone();
                child.play(mv).expect("generated moves are legal");
                perft(&child, depth - 1)
            })
            .sum(),
    }
}

/// Legal-move count without allocating (`PieceMoves::len` expands promotions to 4).
fn count_moves(pos: &Position) -> u64 {
    let mut n = 0;
    pos.board().generate_moves(|moves| {
        n += moves.len() as u64;
        false
    });
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_zero_and_one() {
        let pos = Position::startpos();
        assert_eq!(perft(&pos, 0), 1);
        assert_eq!(perft(&pos, 1), 20);
        assert_eq!(perft(&pos, 2), 400);
    }
}
