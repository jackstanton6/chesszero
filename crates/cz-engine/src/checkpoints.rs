//! Find the generations available to the app.
//!
//! Layout (docs/ARCHITECTURE.md, "Checkpoint format"):
//! `<models_dir>/gen_00042/{model.onnx, config.json, meta.json}` plus
//! `<models_dir>/progress.json` (Elo ladder) for the training-progress page.

use std::path::{Path, PathBuf};

/// One playable generation.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointInfo {
    pub generation: u32,
    pub dir: PathBuf,
    /// Architecture name from config.json, e.g. "transformer-small".
    pub arch: String,
    /// Ladder Elo from progress.json, if rated.
    pub elo: Option<f32>,
}

/// Parse `gen_00042` -> 42.
pub fn parse_generation_dir(name: &str) -> Option<u32> {
    name.strip_prefix("gen_")?.parse().ok()
}

/// List generations under `models_dir`, sorted by generation.
///
/// TODO(phase5): read each `gen_*` directory's config.json; join Elo from progress.json.
pub fn scan(models_dir: &Path) -> std::io::Result<Vec<CheckpointInfo>> {
    todo!("phase5: scan checkpoint directory")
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
}
