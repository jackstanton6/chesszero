//! Engine vs engine: play one game between two [`Engine`]s and write it as PGN.
//!
//! Rust is the rules authority (`cz_chess`), so the game ends exactly where self-play
//! would end it: checkmate, stalemate, insufficient material, the fifty-move rule,
//! threefold repetition, or `max_plies` (adjudicated a draw).
//!
//! Two deterministic engines would play the same game every time, so the first
//! `opening_plies` moves are *sampled* in proportion to visit counts (temperature 1),
//! the same idea self-play uses for variety. After that each side plays its best move.

use std::ops::ControlFlow;

use cozy_chess::Color;
use cz_chess::{DrawReason, Outcome};
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::analysis::{
    AnalysisInfo, AnalysisRequest, Engine, EngineError, SearchLimit, position_after,
};

pub const STARTPOS: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Settings for one engine game.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GameOptions {
    pub limit: SearchLimit,
    /// Sampled (temperature 1) opening moves, for variety between games.
    pub opening_plies: u32,
    /// Adjudicate a draw after this many plies.
    pub max_plies: u32,
    pub start_fen: String,
    pub seed: u64,
}

impl Default for GameOptions {
    fn default() -> Self {
        Self {
            limit: SearchLimit::Nodes(800),
            opening_plies: 4,
            max_plies: 450,
            start_fen: STARTPOS.to_string(),
            seed: 0,
        }
    }
}

/// One move as it is played.
#[derive(Debug, Clone, Copy)]
pub struct MoveEvent<'a> {
    /// 0-based ply of this move in the game.
    pub ply: u32,
    pub uci: &'a str,
    pub san: &'a str,
    /// The mover's final analysis of the position before the move.
    pub info: &'a AnalysisInfo,
}

/// A finished (or aborted) game.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GameRecord {
    pub moves_uci: Vec<String>,
    pub moves_san: Vec<String>,
    /// "1-0", "0-1", "1/2-1/2", or "*" if aborted.
    pub result: String,
    /// "checkmate", "stalemate", "threefold repetition", ..., or "aborted".
    pub termination: String,
}

impl GameRecord {
    fn finish(&mut self, outcome: Outcome) {
        let (result, termination) = match outcome {
            Outcome::Decisive {
                winner: Color::White,
            } => ("1-0", "checkmate"),
            Outcome::Decisive {
                winner: Color::Black,
            } => ("0-1", "checkmate"),
            Outcome::Draw(reason) => (
                "1/2-1/2",
                match reason {
                    DrawReason::Stalemate => "stalemate",
                    DrawReason::InsufficientMaterial => "insufficient material",
                    DrawReason::FiftyMoveRule => "fifty-move rule",
                    DrawReason::ThreefoldRepetition => "threefold repetition",
                    DrawReason::MaxPlies => "max plies",
                },
            ),
        };
        self.result = result.to_string();
        self.termination = termination.to_string();
    }
}

/// Play one game. `on_move` sees every move; returning `ControlFlow::Break` aborts the
/// game (result "*"). To abort from another thread, stop both engines
/// ([`Engine::stop_handle`]) and have `on_move` return `Break`.
pub fn play_game(
    white: &mut Engine,
    black: &mut Engine,
    opts: &GameOptions,
    on_move: &mut dyn FnMut(&MoveEvent) -> ControlFlow<()>,
) -> Result<GameRecord, EngineError> {
    let (mut pos, _) = position_after(&opts.start_fen, &[])?;
    white.clear_tree();
    black.clear_tree();
    let mut rng = rand::rngs::StdRng::seed_from_u64(opts.seed);
    let mut record = GameRecord {
        moves_uci: Vec::new(),
        moves_san: Vec::new(),
        result: "*".to_string(),
        termination: "aborted".to_string(),
    };
    let mut ply = 0u32;
    loop {
        if let Some(outcome) = pos.outcome() {
            record.finish(outcome);
            return Ok(record);
        }
        if ply >= opts.max_plies {
            record.finish(Outcome::Draw(DrawReason::MaxPlies));
            return Ok(record);
        }
        let engine = match pos.side_to_move() {
            Color::White => &mut *white,
            Color::Black => &mut *black,
        };
        let req = AnalysisRequest {
            fen: opts.start_fen.clone(),
            moves: record.moves_uci.clone(),
            limit: opts.limit,
            multipv: 1,
        };
        let info = engine.analyse(&req, &mut |_| {})?;
        let temperature = if ply < opts.opening_plies { 1.0 } else { 0.0 };
        let Some(uci) = engine.choose_move(temperature, &mut rng) else {
            return Ok(record); // stopped before the first visit: aborted
        };
        let mv = pos.parse_uci(&uci).expect("engine plays legal moves");
        let san = pos.to_san(mv);
        pos.play(mv).expect("engine plays legal moves");
        let flow = on_move(&MoveEvent {
            ply,
            uci: &uci,
            san: &san,
            info: &info,
        });
        record.moves_uci.push(uci);
        record.moves_san.push(san);
        ply += 1;
        if flow.is_break() {
            return Ok(record);
        }
    }
}

/// Today's date (UTC) as PGN wants it: "2026.12.04".
pub fn pgn_date_today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    format!("{y:04}.{m:02}.{d:02}")
}

/// Days since 1970-01-01 -> (year, month, day), proleptic Gregorian (H. Hinnant).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// Write a game as PGN. `headers` come first in the given order (the Seven Tag Roster
/// fields the caller knows); `Result` is always added, and `SetUp`/`FEN` when the game
/// did not start from the initial position. Movetext lines wrap at 80 columns.
pub fn to_pgn(
    headers: &[(&str, String)],
    start_fen: &str,
    moves_san: &[String],
    result: &str,
) -> String {
    let mut out = String::new();
    for (k, v) in headers {
        let v = v.replace('\\', "\\\\").replace('"', "\\\"");
        out.push_str(&format!("[{k} \"{v}\"]\n"));
    }
    out.push_str(&format!("[Result \"{result}\"]\n"));
    if start_fen != STARTPOS {
        out.push_str(&format!("[SetUp \"1\"]\n[FEN \"{start_fen}\"]\n"));
    }
    out.push('\n');

    let fields: Vec<&str> = start_fen.split_whitespace().collect();
    let mut black_to_move = fields.get(1) == Some(&"b");
    let mut number: u32 = fields.get(5).and_then(|n| n.parse().ok()).unwrap_or(1);
    let mut tokens = Vec::with_capacity(moves_san.len() * 3 / 2 + 1);
    for (i, san) in moves_san.iter().enumerate() {
        if !black_to_move {
            tokens.push(format!("{number}."));
        } else if i == 0 {
            tokens.push(format!("{number}..."));
        }
        tokens.push(san.clone());
        if black_to_move {
            number += 1;
        }
        black_to_move = !black_to_move;
    }
    tokens.push(result.to_string());
    let mut line = String::new();
    for t in tokens {
        if !line.is_empty() && line.len() + 1 + t.len() > 80 {
            out.push_str(&line);
            out.push('\n');
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(&t);
    }
    out.push_str(&line);
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use cz_infer::DummyBackend;

    fn engines() -> (Engine, Engine) {
        (
            Engine::new(Box::new(DummyBackend)),
            Engine::new(Box::new(DummyBackend)),
        )
    }

    #[test]
    fn phase5_engine_game_ends_by_the_rules() {
        let (mut w, mut b) = engines();
        let opts = GameOptions {
            limit: SearchLimit::Nodes(24),
            max_plies: 60,
            ..GameOptions::default()
        };
        let mut seen = 0;
        let rec = play_game(&mut w, &mut b, &opts, &mut |e| {
            assert_eq!(e.ply, seen);
            seen += 1;
            ControlFlow::Continue(())
        })
        .unwrap();
        assert_eq!(rec.moves_uci.len(), seen as usize);
        assert_ne!(rec.result, "*");
        // Every move is legal from the start (replayed by the rules engine).
        position_after(STARTPOS, &rec.moves_uci).unwrap();
        if rec.termination == "max plies" {
            assert_eq!(rec.moves_uci.len(), 60);
            assert_eq!(rec.result, "1/2-1/2");
        }
    }

    #[test]
    fn phase5_engine_game_plays_mate_and_scores_it() {
        let (mut w, mut b) = engines();
        let opts = GameOptions {
            limit: SearchLimit::Nodes(64),
            opening_plies: 0,
            start_fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1".into(),
            ..GameOptions::default()
        };
        let rec = play_game(&mut w, &mut b, &opts, &mut |_| ControlFlow::Continue(())).unwrap();
        assert_eq!(rec.moves_san, ["Rd8#"]);
        assert_eq!(
            (rec.result.as_str(), rec.termination.as_str()),
            ("1-0", "checkmate")
        );
    }

    #[test]
    fn phase5_engine_game_can_be_aborted() {
        let (mut w, mut b) = engines();
        let opts = GameOptions {
            limit: SearchLimit::Nodes(8),
            ..GameOptions::default()
        };
        let rec = play_game(&mut w, &mut b, &opts, &mut |e| {
            if e.ply == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
        assert_eq!(rec.moves_uci.len(), 3);
        assert_eq!(
            (rec.result.as_str(), rec.termination.as_str()),
            ("*", "aborted")
        );
    }

    #[test]
    fn pgn_numbers_moves_and_wraps() {
        let sans: Vec<String> = ["e4", "e5", "Nf3", "Nc6"].map(String::from).to_vec();
        let pgn = to_pgn(&[("White", "gen 3".into())], STARTPOS, &sans, "*");
        assert!(pgn.starts_with("[White \"gen 3\"]\n[Result \"*\"]\n\n"));
        assert!(pgn.ends_with("1. e4 e5 2. Nf3 Nc6 *\n"));
        assert!(!pgn.contains("FEN"));

        let fen = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 30";
        let pgn = to_pgn(&[], fen, &["h6".into(), "Rd8+".into()], "1-0");
        assert!(pgn.contains("[FEN \"6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 30\"]"));
        assert!(pgn.ends_with("30... h6 31. Rd8+ 1-0\n"));

        let long: Vec<String> = (0..200).map(|_| "Nf3".to_string()).collect();
        let pgn = to_pgn(&[], STARTPOS, &long, "1/2-1/2");
        assert!(pgn.lines().all(|l| l.len() <= 80));
    }

    #[test]
    fn pgn_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_791), (2026, 12, 4));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert_eq!(pgn_date_today().len(), 10);
    }
}
