//! Perft: count leaf nodes of the legal-move tree to a fixed depth.
//!
//! Perft ("performance test") is the standard correctness test for move generators:
//! the counts for well-known positions are published (Chess Programming Wiki, "Perft
//! Results"), so any mismatch means a move-generation bug. We run it on our `Position`
//! wrapper so it also checks our own glue code.

use crate::Position;

/// Number of leaf positions after exactly `depth` plies from `pos`.
///
/// TODO(phase1): recursive implementation: depth 0 -> 1; otherwise sum `perft` over
/// `pos.legal_moves()` applied to a clone. (Optimisation, optional: at depth 1 return
/// the move count directly; this "bulk counting" is ~20x faster.)
pub fn perft(pos: &Position, depth: u32) -> u64 {
    todo!("phase1: perft")
}
