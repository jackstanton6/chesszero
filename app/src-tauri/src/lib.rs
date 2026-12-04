//! ChessZero desktop app backend: a thin layer of Tauri commands and events over
//! `cz-engine` (docs/ARCHITECTURE.md §5 "App frontend ⇄ Tauri backend" and §14).
//!
//! * Two engine **slots** ("a", "b"), each an `Engine` on its own thread that takes jobs
//!   from a channel ([`slot`]).
//! * One engine **match** at a time, on a blocking worker with its own two engines
//!   ([`matches`]).
//! * **Settings** (models folder, device) in `settings.json` in the app config folder.

mod matches;
mod slot;

use std::path::PathBuf;
use std::sync::Mutex;

use cz_engine::{AnalysisInfo, CheckpointInfo, DeviceChoice, SearchLimit, checkpoints};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, State};

use crate::matches::{MatchRequest, MatchRunner, MatchSummary};
use crate::slot::{EngineMove, LoadedEngine, RawPolicy, Slot};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    /// A run's export folder: `models/<run>` with `gen_XXXXX/` subfolders.
    pub models_dir: PathBuf,
    pub device: DeviceChoice,
}

pub struct AppState {
    settings: Mutex<Settings>,
    settings_path: PathBuf,
    slots: [Slot; 2],
    matches: MatchRunner,
}

impl AppState {
    fn slot(&self, name: &str) -> Result<&Slot, String> {
        match name {
            "a" => Ok(&self.slots[0]),
            "b" => Ok(&self.slots[1]),
            other => Err(format!(
                "unknown engine slot {other:?} (use \"a\" or \"b\")"
            )),
        }
    }

    fn settings(&self) -> Settings {
        self.settings.lock().expect("settings lock").clone()
    }

    fn generation_dir(&self, generation: u32) -> PathBuf {
        self.settings()
            .models_dir
            .join(format!("gen_{generation:05}"))
    }
}

fn load_settings(path: &PathBuf, default_models: PathBuf) -> Settings {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(Settings {
            models_dir: default_models,
            device: DeviceChoice::Auto,
        })
}

#[tauri::command]
fn get_settings(state: State<'_, AppState>) -> Settings {
    state.settings()
}

#[tauri::command]
fn set_settings(state: State<'_, AppState>, settings: Settings) -> Result<Settings, String> {
    if let Some(dir) = state.settings_path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(&settings).map_err(|e| e.to_string())?;
    std::fs::write(&state.settings_path, json).map_err(|e| e.to_string())?;
    *state.settings.lock().expect("settings lock") = settings.clone();
    Ok(settings)
}

#[tauri::command]
fn list_checkpoints(state: State<'_, AppState>) -> Result<Vec<CheckpointInfo>, String> {
    let dir = state.settings().models_dir;
    checkpoints::scan(&dir).map_err(|e| format!("{}: {e}", dir.display()))
}

#[tauri::command]
fn get_progress(state: State<'_, AppState>) -> Option<serde_json::Value> {
    checkpoints::progress(&state.settings().models_dir)
}

#[tauri::command]
fn engine_status(state: State<'_, AppState>) -> [Option<LoadedEngine>; 2] {
    [state.slots[0].loaded(), state.slots[1].loaded()]
}

#[tauri::command]
async fn load_engine(
    app: AppHandle,
    state: State<'_, AppState>,
    slot: String,
    generation: u32,
    device: Option<DeviceChoice>,
) -> Result<LoadedEngine, String> {
    let dir = state.generation_dir(generation);
    let device = device.unwrap_or(state.settings().device);
    state
        .slot(&slot)?
        .load(app, slot, dir, generation, device)
        .await
}

#[tauri::command]
async fn start_analysis(
    state: State<'_, AppState>,
    slot: String,
    fen: String,
    moves: Vec<String>,
    limit: SearchLimit,
    multipv: u8,
) -> Result<AnalysisInfo, String> {
    let req = cz_engine::AnalysisRequest {
        fen,
        moves,
        limit,
        multipv,
    };
    state.slot(&slot)?.analyse(req).await
}

#[tauri::command]
fn stop_analysis(state: State<'_, AppState>, slot: String) -> Result<(), String> {
    state.slot(&slot)?.stop();
    Ok(())
}

#[tauri::command]
async fn engine_move(
    state: State<'_, AppState>,
    slot: String,
    fen: String,
    moves: Vec<String>,
    limit: SearchLimit,
) -> Result<EngineMove, String> {
    let req = cz_engine::AnalysisRequest {
        fen,
        moves,
        limit,
        multipv: 3,
    };
    state.slot(&slot)?.best_move(req).await
}

#[tauri::command]
async fn raw_policy(
    state: State<'_, AppState>,
    slot: String,
    fen: String,
    moves: Vec<String>,
) -> Result<RawPolicy, String> {
    state.slot(&slot)?.raw_policy(fen, moves).await
}

#[tauri::command]
async fn start_match(
    app: AppHandle,
    state: State<'_, AppState>,
    request: MatchRequest,
) -> Result<MatchSummary, String> {
    let settings = state.settings();
    state
        .matches
        .run(app, settings.models_dir, settings.device, request)
        .await
}

#[tauri::command]
fn stop_match(state: State<'_, AppState>) {
    state.matches.stop();
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let config = app.path().app_config_dir()?;
            // CHESSZERO_MODELS sets the models folder until one is saved in Settings.
            let default_models = std::env::var_os("CHESSZERO_MODELS")
                .map(PathBuf::from)
                .unwrap_or(app.path().app_data_dir()?.join("models"));
            let settings_path = config.join("settings.json");
            app.manage(AppState {
                settings: Mutex::new(load_settings(&settings_path, default_models)),
                settings_path,
                slots: [Slot::default(), Slot::default()],
                matches: MatchRunner::default(),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            set_settings,
            list_checkpoints,
            get_progress,
            engine_status,
            load_engine,
            start_analysis,
            stop_analysis,
            engine_move,
            raw_policy,
            start_match,
            stop_match,
        ])
        .run(tauri::generate_context!())
        .expect("error while running the ChessZero app");
}
