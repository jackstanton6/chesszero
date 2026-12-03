# ChessZero desktop app (Phase 5)

Nothing is generated here yet, on purpose: Tauri's project template changes between
releases, so in Phase 5 you create the app with the official scaffolder instead of
inheriting a stale copy:

```sh
cd app
npm create tauri-app@latest .   # choose: TypeScript, npm, Svelte
npm install cm-chessboard chess.js
```

Then wire it to the engine. All engine logic lives in `crates/cz-engine` (unit-tested
with `cargo test`); `src-tauri` stays a thin layer of commands and events.

## Planned layout

```
app/
  package.json, vite.config.ts, svelte.config.js
  src/                         Svelte 5 + TypeScript frontend
    lib/Board.svelte           cm-chessboard wrapper: drag & drop, legal-move markers, arrows
    lib/EvalBar.svelte         vertical bar from White's expected score
    lib/EvalGraph.svelte       eval-over-time line chart (plain SVG, no chart library)
    lib/ThinkingPanel.svelte   multi-PV lines, depth, nodes, nodes/s, policy-overlay toggle
    lib/MoveList.svelte        clickable move list, PGN/FEN import & export
    routes: Play, Analyse, Engine vs Engine, Training progress
  src-tauri/                   Rust backend (separate Cargo workspace)
    Cargo.toml                 depends on ../../crates/cz-engine with features = ["ort"]
    src/main.rs                Tauri commands + events, engine threads
    tauri.conf.json
```

## Libraries and licences

| Library | Licence | Why |
|---|---|---|
| Tauri 2 | MIT / Apache-2.0 | Native window, Rust backend, small installers |
| Svelte 5 | MIT | Least boilerplate for a learner |
| cm-chessboard | MIT | SVG board with drag & drop, markers and an arrows extension |
| chess.js | BSD-2-Clause | Legal moves, SAN, PGN/FEN in the UI |
| ~~chessground~~ | GPL-3.0 | **Not used**: would force GPL on the app |

The interface contract (commands, events, payloads) is in
[docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md#desktop-app).
