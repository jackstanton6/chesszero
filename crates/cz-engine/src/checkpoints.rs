//! Find the generations available to the app.
//!
//! Layout (written by `chesszero export`, docs/ARCHITECTURE.md §13.5): one folder per
//! run, `<models_dir>/gen_00042/{model.onnx, config.json, meta.json}` (optionally
//! `model.fp16.onnx`), plus `<models_dir>/progress.json` with the run's ratings (§13.4).
//! `meta.json` is written last, so a folder without it (or without `model.onnx`) is an
//! unfinished export and is skipped.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

/// The gating match that produced a generation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GatingResult {
    pub opponent: u32,
    /// Score of this generation against `opponent` (0..1).
    pub score: f32,
    pub promoted: bool,
}

/// One playable generation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CheckpointInfo {
    pub generation: u32,
    pub dir: PathBuf,
    /// Architecture from config.json, e.g. "transformer 10x256" or "resnet 10x128".
    pub arch: String,
    /// Anchored Elo (Stockfish's UCI_Elo scale) from progress.json, if measured. The
    /// self-play Elo is deliberately not used here: it is relative and inflated.
    pub elo: Option<f32>,
    /// Self-play games played before this generation was trained.
    pub games_total: Option<u64>,
    pub gating: Option<GatingResult>,
    /// `model.fp16.onnx` exists (faster on GPU).
    pub has_fp16: bool,
    /// Why the app cannot use it (layout version mismatch), if so.
    pub error: Option<String>,
}

/// Parse `gen_00042` -> 42.
pub fn parse_generation_dir(name: &str) -> Option<u32> {
    name.strip_prefix("gen_")?.parse().ok()
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// "transformer 10x256", "resnet 10x128".
fn arch_name(config: &Value) -> String {
    let get = |k: &str| config.get(k).and_then(Value::as_u64).unwrap_or(0);
    match config.get("arch").and_then(Value::as_str) {
        Some("transformer") => format!("transformer {}x{}", get("n_layers"), get("d_model")),
        Some("resnet") => format!("resnet {}x{}", get("resnet_blocks"), get("resnet_filters")),
        Some(other) => other.to_string(),
        None => "unknown".to_string(),
    }
}

/// The checkpoint must use this build's input and policy layouts, or the network would
/// see scrambled inputs and its outputs would map to the wrong moves.
fn compatibility_error(config: &Value) -> Option<String> {
    let expected = [
        ("encoding_version", cz_chess::ENCODING_VERSION as u64),
        (
            "policy_map_version",
            cz_chess::policy_map::POLICY_MAP_VERSION as u64,
        ),
        ("num_planes", cz_chess::NUM_PLANES as u64),
        ("policy_size", cz_chess::POLICY_SIZE as u64),
    ];
    for (key, want) in expected {
        let got = config.get(key).and_then(Value::as_u64);
        if got != Some(want) {
            return Some(format!(
                "{key} is {}, this app expects {want}",
                got.map_or("missing".to_string(), |g| g.to_string())
            ));
        }
    }
    None
}

/// Anchored Elo per generation from `progress.json` (§13.4, the `anchored` list).
fn anchored_elos(models_dir: &Path) -> Vec<(u32, f32)> {
    let Some(progress) = read_json(&models_dir.join("progress.json")) else {
        return Vec::new();
    };
    progress
        .get("anchored")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|e| {
                    Some((
                        e.get("generation")?.as_u64()? as u32,
                        e.get("elo")?.as_f64()? as f32,
                    ))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// List generations under `models_dir`, sorted by generation.
pub fn scan(models_dir: &Path) -> std::io::Result<Vec<CheckpointInfo>> {
    let elos = anchored_elos(models_dir);
    let mut out = Vec::new();
    for entry in std::fs::read_dir(models_dir)? {
        let entry = entry?;
        let Some(generation) = entry.file_name().to_str().and_then(parse_generation_dir) else {
            continue;
        };
        let dir = entry.path();
        if !dir.join("model.onnx").is_file() {
            continue;
        }
        let Some(meta) = read_json(&dir.join("meta.json")) else {
            continue;
        };
        let config = read_json(&dir.join("config.json")).unwrap_or(Value::Null);
        let gating = meta.get("gating").and_then(|g| {
            Some(GatingResult {
                opponent: g.get("opponent")?.as_u64()? as u32,
                score: g.get("score")?.as_f64()? as f32,
                promoted: g.get("promoted")?.as_bool()?,
            })
        });
        out.push(CheckpointInfo {
            generation,
            arch: arch_name(&config),
            elo: elos.iter().find(|(g, _)| *g == generation).map(|&(_, e)| e),
            games_total: meta.get("games_total").and_then(Value::as_u64),
            gating,
            has_fp16: dir.join("model.fp16.onnx").is_file(),
            error: if config.is_null() {
                Some("config.json is missing or unreadable".to_string())
            } else {
                compatibility_error(&config)
            },
            dir,
        });
    }
    out.sort_by_key(|c| c.generation);
    Ok(out)
}

/// Contents of `<models_dir>/progress.json`, if any (the training-progress page).
pub fn progress(models_dir: &Path) -> Option<Value> {
    read_json(&models_dir.join("progress.json"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_generation_names() {
        assert_eq!(parse_generation_dir("gen_00042"), Some(42));
        assert_eq!(parse_generation_dir("gen_x"), None);
        assert_eq!(parse_generation_dir("latest"), None);
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    const CONFIG: &str = r#"{"arch": "transformer", "n_layers": 10, "d_model": 256,
        "encoding_version": 1, "policy_map_version": 1, "num_planes": 22, "policy_size": 1858}"#;

    #[test]
    fn phase5_scan_finds_complete_generations() {
        let dir = std::env::temp_dir().join(format!("cz-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for g in [3, 1] {
            let d = dir.join(format!("gen_{g:05}"));
            write(&d.join("model.onnx"), "");
            write(&d.join("config.json"), CONFIG);
            write(
                &d.join("meta.json"),
                r#"{"games_total": 5000, "gating": {"opponent": 0, "score": 0.6, "promoted": true}}"#,
            );
        }
        write(&dir.join("gen_00001/model.fp16.onnx"), "");
        // Unfinished export (no meta.json), a stray folder, an old layout.
        write(&dir.join("gen_00002/model.onnx"), "");
        write(&dir.join("notes/readme.txt"), "");
        let old = dir.join("gen_00004");
        write(&old.join("model.onnx"), "");
        write(&old.join("meta.json"), "{}");
        write(
            &old.join("config.json"),
            &CONFIG.replace(r#""encoding_version": 1"#, r#""encoding_version": 0"#),
        );
        write(
            &dir.join("progress.json"),
            r#"{"entries": [{"generation": 3, "elo": 2700.0, "ci95": 30}],
                "anchored": [{"generation": 3, "elo": 1620.5, "ci95": 60}]}"#,
        );

        let found = scan(&dir).unwrap();
        let gens: Vec<u32> = found.iter().map(|c| c.generation).collect();
        assert_eq!(gens, [1, 3, 4]);
        assert_eq!(found[0].arch, "transformer 10x256");
        assert!(found[0].has_fp16 && !found[1].has_fp16);
        assert_eq!(found[0].elo, None);
        assert_eq!(found[1].elo, Some(1620.5));
        assert_eq!(found[1].games_total, Some(5000));
        assert_eq!(
            found[1].gating,
            Some(GatingResult {
                opponent: 0,
                score: 0.6,
                promoted: true
            })
        );
        assert_eq!(found[0].error, None);
        let err = found[2].error.as_deref().unwrap();
        assert!(err.contains("encoding_version"), "{err}");
        assert!(progress(&dir).is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn scan_of_missing_dir_is_an_error() {
        assert!(scan(Path::new("definitely/not/here")).is_err());
    }
}
