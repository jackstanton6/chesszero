//! Engine vs engine matches: generation A against generation B, colours alternating,
//! on a blocking worker with its own two engines (the analysis slots stay free).
//!
//! Events: `match-move` after every move, `match-end` after every game. The command's
//! result is the summary once all games are played (or the match is stopped).

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cz_engine::matchplay::{GameOptions, pgn_date_today, play_game, to_pgn};
use cz_engine::{
    DeviceChoice, Engine, EngineOptions, SearchLimit, StopHandle, default_batch_size, load_backend,
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter};

#[derive(Debug, Clone, Deserialize)]
pub struct MatchRequest {
    pub gen_a: u32,
    pub gen_b: u32,
    pub limit: SearchLimit,
    pub games: u32,
    /// Pause after each move so a person can follow (0 = full speed).
    #[serde(default)]
    pub delay_ms: u64,
    /// Sampled opening plies per game, for variety (default 4).
    pub opening_plies: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct MatchSummary {
    pub games: u32,
    pub a_wins: u32,
    pub b_wins: u32,
    pub draws: u32,
    /// All finished games, one PGN after another.
    pub pgn: String,
    pub stopped: bool,
}

#[derive(Serialize, Clone)]
struct MoveEvent<'a> {
    game: u32,
    ply: u32,
    uci: &'a str,
    san: &'a str,
    white: u32,
    black: u32,
    /// The mover's evaluation before the move, from White's view.
    cp_white: Option<i32>,
    wdl_white: Option<[f32; 3]>,
    nodes: u64,
    nodes_per_sec: u64,
}

#[derive(Serialize, Clone)]
struct EndEvent<'a> {
    game: u32,
    white: u32,
    black: u32,
    result: &'a str,
    termination: &'a str,
    pgn: &'a str,
}

struct Active {
    cancel: Arc<AtomicBool>,
    stops: Arc<Mutex<Vec<StopHandle>>>,
}

#[derive(Default)]
pub struct MatchRunner {
    active: Mutex<Option<Active>>,
}

fn load(models_dir: &Path, generation: u32, device: DeviceChoice) -> Result<Engine, String> {
    let dir = models_dir.join(format!("gen_{generation:05}"));
    let (backend, used) = load_backend(&dir, device, default_batch_size(true))
        .map_err(|e| format!("generation {generation}: {e}"))?;
    Ok(Engine::with_options(
        backend,
        EngineOptions {
            batch_size: default_batch_size(used.is_gpu()),
            ..EngineOptions::default()
        },
    ))
}

impl MatchRunner {
    pub fn stop(&self) {
        if let Some(a) = self.active.lock().expect("match lock").as_ref() {
            a.cancel.store(true, Ordering::SeqCst);
            for s in a.stops.lock().expect("stops lock").iter() {
                s.stop();
            }
        }
    }

    pub async fn run(
        &self,
        app: AppHandle,
        models_dir: PathBuf,
        device: DeviceChoice,
        req: MatchRequest,
    ) -> Result<MatchSummary, String> {
        let cancel = Arc::new(AtomicBool::new(false));
        let stops = Arc::new(Mutex::new(Vec::new()));
        {
            let mut active = self.active.lock().expect("match lock");
            if active.is_some() {
                return Err("a match is already running".to_string());
            }
            *active = Some(Active {
                cancel: cancel.clone(),
                stops: stops.clone(),
            });
        }
        let result = tauri::async_runtime::spawn_blocking(move || {
            play_match(app, &models_dir, device, req, &cancel, &stops)
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);
        *self.active.lock().expect("match lock") = None;
        result
    }
}

fn play_match(
    app: AppHandle,
    models_dir: &Path,
    device: DeviceChoice,
    req: MatchRequest,
    cancel: &AtomicBool,
    stops: &Mutex<Vec<StopHandle>>,
) -> Result<MatchSummary, String> {
    let mut a = load(models_dir, req.gen_a, device)?;
    let mut b = load(models_dir, req.gen_b, device)?;
    stops
        .lock()
        .expect("stops lock")
        .extend([a.stop_handle(), b.stop_handle()]);
    let mut summary = MatchSummary::default();
    for game in 0..req.games {
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        // A plays White in even games.
        let a_white = game % 2 == 0;
        let (white_gen, black_gen) = if a_white {
            (req.gen_a, req.gen_b)
        } else {
            (req.gen_b, req.gen_a)
        };
        let (white, black) = if a_white {
            (&mut a, &mut b)
        } else {
            (&mut b, &mut a)
        };
        let opts = GameOptions {
            limit: req.limit,
            opening_plies: req.opening_plies.unwrap_or(4),
            seed: game as u64,
            ..GameOptions::default()
        };
        let record = play_game(white, black, &opts, &mut |m| {
            let line = m.info.lines.first();
            let _ = app.emit(
                "match-move",
                MoveEvent {
                    game,
                    ply: m.ply,
                    uci: m.uci,
                    san: m.san,
                    white: white_gen,
                    black: black_gen,
                    cp_white: line.map(|l| l.cp_white),
                    wdl_white: line.map(|l| l.wdl_white),
                    nodes: m.info.nodes,
                    nodes_per_sec: m.info.nodes_per_sec,
                },
            );
            if req.delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(req.delay_ms));
            }
            if cancel.load(Ordering::SeqCst) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .map_err(|e| e.to_string())?;
        let headers = [
            ("Event", "ChessZero engine match".to_string()),
            ("Site", "ChessZero app".to_string()),
            ("Date", pgn_date_today()),
            ("Round", (game + 1).to_string()),
            ("White", format!("ChessZero gen {white_gen}")),
            ("Black", format!("ChessZero gen {black_gen}")),
            ("Termination", record.termination.clone()),
        ];
        let pgn = to_pgn(&headers, &opts.start_fen, &record.moves_san, &record.result);
        let _ = app.emit(
            "match-end",
            EndEvent {
                game,
                white: white_gen,
                black: black_gen,
                result: &record.result,
                termination: &record.termination,
                pgn: &pgn,
            },
        );
        if record.result == "*" {
            summary.stopped = true;
            break;
        }
        summary.games += 1;
        summary.pgn.push_str(&pgn);
        summary.pgn.push('\n');
        let white_won = record.result == "1-0";
        match record.result.as_str() {
            "1/2-1/2" => summary.draws += 1,
            _ if white_won == a_white => summary.a_wins += 1,
            _ => summary.b_wins += 1,
        }
    }
    summary.stopped |= cancel.load(Ordering::SeqCst);
    Ok(summary)
}
