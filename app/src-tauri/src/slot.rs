//! An engine slot: one `Engine` living on its own thread, fed jobs through a channel.
//!
//! **Stopping without races.** Every job gets an increasing id. `stop()` records "stop
//! every job issued so far" (`stop_before`) and raises the engine's stop flag. Before a
//! job runs, the thread clears the flag and then re-checks `stop_before`, so a stop
//! cannot be lost whether it arrives before, during or after that moment, and a stop
//! meant for an old search never ends a newer one.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

use cz_engine::{
    AnalysisInfo, AnalysisRequest, DeviceChoice, Engine, EngineOptions, StopHandle,
    default_batch_size, load_backend,
};
use serde::Serialize;
use tauri::{AppHandle, Emitter};
use tokio::sync::oneshot;

/// What is loaded in a slot (shown in the UI header).
#[derive(Debug, Clone, Serialize)]
pub struct LoadedEngine {
    pub generation: u32,
    /// "DirectML (GPU 0)", "CPU", ...
    pub device: String,
    pub gpu: bool,
    pub batch_size: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineMove {
    /// `None` if the game is already over.
    pub uci: Option<String>,
    pub info: AnalysisInfo,
}

#[derive(Debug, Clone, Serialize)]
pub struct RawPolicy {
    /// (UCI move, probability), best first.
    pub policy: Vec<(String, f32)>,
    pub wdl_white: [f32; 3],
}

#[derive(Serialize, Clone)]
struct InfoEvent<'a> {
    slot: &'a str,
    info: &'a AnalysisInfo,
}

type Reply<T> = oneshot::Sender<Result<T, String>>;

enum Work {
    Analyse(AnalysisRequest, Reply<AnalysisInfo>),
    BestMove(AnalysisRequest, Reply<EngineMove>),
    RawPolicy(String, Vec<String>, Reply<RawPolicy>),
}

struct Job {
    id: u64,
    work: Work,
}

struct Running {
    tx: Sender<Job>,
    stop: StopHandle,
    loaded: LoadedEngine,
}

#[derive(Default)]
pub struct Slot {
    running: Mutex<Option<Running>>,
    next_id: Arc<AtomicU64>,
    stop_before: Arc<AtomicU64>,
}

impl Slot {
    pub fn loaded(&self) -> Option<LoadedEngine> {
        self.running
            .lock()
            .expect("slot lock")
            .as_ref()
            .map(|r| r.loaded.clone())
    }

    /// Load generation `generation` from `dir` on `device`, replacing whatever ran in
    /// this slot (its current search is stopped; its thread exits when idle).
    pub async fn load(
        &self,
        app: AppHandle,
        name: String,
        dir: PathBuf,
        generation: u32,
        device: DeviceChoice,
    ) -> Result<LoadedEngine, String> {
        let gpu_batch = default_batch_size(true);
        let (backend, used) =
            tauri::async_runtime::spawn_blocking(move || load_backend(&dir, device, gpu_batch))
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
        let batch_size = default_batch_size(used.is_gpu());
        let engine = Engine::with_options(
            backend,
            EngineOptions {
                batch_size,
                ..EngineOptions::default()
            },
        );
        let loaded = LoadedEngine {
            generation,
            device: used.to_string(),
            gpu: used.is_gpu(),
            batch_size,
        };
        let stop = engine.stop_handle();
        let (tx, rx) = channel();
        let stop_before = self.stop_before.clone();
        std::thread::Builder::new()
            .name(format!("engine-{name}"))
            .spawn(move || run(engine, rx, app, name, stop_before))
            .map_err(|e| e.to_string())?;
        let old = self.running.lock().expect("slot lock").replace(Running {
            tx,
            stop,
            loaded: loaded.clone(),
        });
        if let Some(old) = old {
            old.stop.stop(); // dropping `old.tx` lets that thread exit after this job
        }
        Ok(loaded)
    }

    /// Stop the running search and any queued ones.
    pub fn stop(&self) {
        self.stop_before
            .store(self.next_id.load(Ordering::SeqCst), Ordering::SeqCst);
        if let Some(r) = self.running.lock().expect("slot lock").as_ref() {
            r.stop.stop();
        }
    }

    async fn submit<T>(&self, work: impl FnOnce(Reply<T>) -> Work) -> Result<T, String> {
        let (tx, rx) = oneshot::channel();
        {
            let guard = self.running.lock().expect("slot lock");
            let r = guard
                .as_ref()
                .ok_or("no engine loaded in this slot: pick a generation first")?;
            let id = self.next_id.fetch_add(1, Ordering::SeqCst);
            r.tx.send(Job { id, work: work(tx) })
                .map_err(|_| "engine thread has stopped".to_string())?;
        }
        rx.await
            .map_err(|_| "the engine was replaced before answering".to_string())?
    }

    pub async fn analyse(&self, req: AnalysisRequest) -> Result<AnalysisInfo, String> {
        self.submit(|tx| Work::Analyse(req, tx)).await
    }

    pub async fn best_move(&self, req: AnalysisRequest) -> Result<EngineMove, String> {
        self.submit(|tx| Work::BestMove(req, tx)).await
    }

    pub async fn raw_policy(&self, fen: String, moves: Vec<String>) -> Result<RawPolicy, String> {
        self.submit(|tx| Work::RawPolicy(fen, moves, tx)).await
    }
}

fn panic_message(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "the engine crashed".to_string())
}

/// Run `f` on the engine; a failing network panics inside the search (NetEvaluator),
/// so turn a panic into an error for the caller and drop the half-updated tree.
fn guarded<T>(
    engine: &mut Engine,
    f: impl FnOnce(&mut Engine) -> Result<T, String>,
) -> Result<T, String> {
    match catch_unwind(AssertUnwindSafe(|| f(&mut *engine))) {
        Ok(r) => r,
        Err(p) => {
            engine.clear_tree();
            Err(panic_message(p))
        }
    }
}

/// The slot thread: run jobs until the slot is reloaded (the sender is dropped).
fn run(
    mut engine: Engine,
    rx: Receiver<Job>,
    app: AppHandle,
    name: String,
    stop_before: Arc<AtomicU64>,
) {
    let stop = engine.stop_handle();
    while let Ok(job) = rx.recv() {
        // Clear, then re-check: see the module docs.
        stop.reset();
        if job.id < stop_before.load(Ordering::SeqCst) {
            stop.stop();
        }
        let mut emit = |info: &AnalysisInfo| {
            let _ = app.emit("analysis-info", InfoEvent { slot: &name, info });
        };
        match job.work {
            Work::Analyse(req, reply) => {
                let r = guarded(&mut engine, |e| {
                    e.analyse(&req, &mut emit).map_err(|e| e.to_string())
                });
                let _ = reply.send(r);
            }
            Work::BestMove(req, reply) => {
                let r = guarded(&mut engine, |e| {
                    let info = e.analyse(&req, &mut emit).map_err(|e| e.to_string())?;
                    Ok(EngineMove {
                        uci: e.best_move(),
                        info,
                    })
                });
                let _ = reply.send(r);
            }
            Work::RawPolicy(fen, moves, reply) => {
                let r = guarded(&mut engine, |e| {
                    let (policy, wdl_white) =
                        e.raw_policy(&fen, &moves).map_err(|e| e.to_string())?;
                    Ok(RawPolicy { policy, wdl_white })
                });
                let _ = reply.send(r);
            }
        }
    }
}
