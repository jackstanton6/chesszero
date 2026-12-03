//! What a finished self-play game produces.
//!
//! The on-disk format (one `.npz` chunk per batch of games) is specified in
//! docs/ARCHITECTURE.md, "Training data format", and implemented in
//! `python/chesszero/data/format.py`.

use cz_chess::{EncodedPosition, Outcome};

/// One training example: a position, the search's improved policy, and (once the game
/// ends) the result.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingSample {
    /// Network input, compact form.
    pub position: EncodedPosition,
    /// `(policy index, probability)` for **every legal move**, including those with zero
    /// visits (they tell the trainer which moves were legal). Probabilities sum to 1.
    pub policy: Vec<(u16, f32)>,
    /// Game result from this position's side-to-move view: +1 win, 0 draw, -1 loss.
    /// Filled in when the game ends.
    pub result: i8,
    /// Root search value (W, D, L) when the move was chosen; used for optional
    /// value-target mixing and for resign false-positive analysis.
    pub root_wdl: [f32; 3],
    /// Plies from this position until the game ended (moves-left head target).
    pub plies_left: u16,
}

/// A finished game.
#[derive(Debug, Clone, PartialEq)]
pub struct GameRecord {
    /// Moves in standard UCI notation, from the start position.
    pub moves_uci: Vec<String>,
    /// How it ended (`Decisive` also covers resignation; see `resigned`).
    pub outcome: Outcome,
    pub resigned: bool,
    /// Resignation was switched off for this game (false-positive measurement).
    pub resign_disabled: bool,
    /// Would a resignation have happened, and by which side ('w'/'b')? Lets us measure
    /// the false-positive rate on `resign_disabled` games.
    pub would_have_resigned: Option<char>,
    /// Number of uniformly random opening plies played.
    pub random_opening_plies: u32,
    /// Samples from full-search moves only.
    pub samples: Vec<TrainingSample>,
}
