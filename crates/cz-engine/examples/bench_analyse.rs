//! Measure the desktop app's engine: raw network throughput per batch size, then search
//! speed (nodes/s) of `Engine::analyse` per batch size, on one device.
//!
//! ```text
//! cargo run --release -p cz-engine --features directml --example bench_analyse -- \
//!     models/small-v2/gen_00016 gpu 3000
//! ```
//! Arguments: model folder, `cpu` | `gpu` | `auto`, milliseconds per search (default 3000).
//! Results go into docs/FEASIBILITY.md ("Desktop app").

use std::path::PathBuf;
use std::time::Instant;

use cz_chess::{EncodedPosition, NUM_PLANES, Position};
use cz_engine::{AnalysisRequest, DeviceChoice, Engine, EngineOptions, SearchLimit, load_backend};

const POSITIONS: [&str; 2] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 8",
];

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .expect("usage: bench_analyse <model_dir> [cpu|gpu|auto] [ms]"),
    );
    let choice = match args.next().as_deref().unwrap_or("auto") {
        "cpu" => DeviceChoice::Cpu,
        "gpu" => DeviceChoice::Gpu,
        _ => DeviceChoice::Auto,
    };
    let ms: u64 = args
        .next()
        .map_or(3000, |s| s.parse().expect("milliseconds"));

    println!("raw network: batch -> positions/s (GPU sessions are compiled per batch)");
    let pos = Position::from_fen(POSITIONS[1]).unwrap();
    let mut one = vec![0.0; NUM_PLANES * 64];
    EncodedPosition::from_position(&pos).write_planes(&mut one);
    for batch in [1usize, 8, 16, 32, 64, 128, 256] {
        let t = Instant::now();
        let (mut backend, device) = load_backend(&dir, choice, batch).expect("load model");
        if batch == 1 {
            println!(
                "  model {} on {device} (load {:.2} s)",
                dir.display(),
                t.elapsed().as_secs_f64()
            );
        }
        let planes: Vec<f32> = one
            .iter()
            .copied()
            .cycle()
            .take(batch * one.len())
            .collect();
        for _ in 0..3 {
            backend.run(&planes).unwrap(); // warm-up (DirectML compiles per shape)
        }
        let t = Instant::now();
        let mut n = 0;
        while t.elapsed().as_secs_f64() < 1.0 {
            backend.run(&planes).unwrap();
            n += batch;
        }
        println!(
            "  {batch:>4} -> {:>8.0}",
            n as f64 / t.elapsed().as_secs_f64()
        );
    }

    println!("\nsearch ({ms} ms per position): batch -> nodes/s, depth/seldepth, best move");
    for batch in [1usize, 4, 8, 16, 32, 64] {
        let (backend, _) = load_backend(&dir, choice, batch).expect("load model");
        let mut engine = Engine::with_options(
            backend,
            EngineOptions {
                batch_size: batch,
                ..EngineOptions::default()
            },
        );
        // warm-up so first-call shape compilation is not timed
        let warm = AnalysisRequest {
            fen: POSITIONS[0].into(),
            moves: vec![],
            limit: SearchLimit::Nodes(256),
            multipv: 1,
        };
        engine.analyse(&warm, &mut |_| {}).unwrap();
        for fen in POSITIONS {
            engine.clear_tree();
            let req = AnalysisRequest {
                fen: fen.into(),
                moves: vec![],
                limit: SearchLimit::TimeMs(ms),
                multipv: 1,
            };
            let info = engine.analyse(&req, &mut |_| {}).unwrap();
            println!(
                "  {batch:>3} -> {:>7} nodes/s, depth {}/{}, {} ({:+.2})",
                info.nodes_per_sec,
                info.depth,
                info.seldepth,
                info.lines[0].moves[0],
                info.lines[0].cp_white as f64 / 100.0
            );
        }
    }
}
