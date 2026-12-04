# ChessZero desktop app

Play against any generation, analyse positions with the engine's thinking visible, watch
two generations play each other, and follow training progress. Tauri 2 (Rust backend) +
SvelteKit in SPA mode (Svelte 5, TypeScript). All engine logic lives in
`crates/cz-engine` (unit-tested with `cargo test`); `src-tauri` is a thin layer of
commands and events. Design rules and tokens: [DESIGN.md](DESIGN.md).

## Run it

```powershell
# 1. Export a run's generations to ONNX (from the repository root)
uv pip install -e ".[export]"
chesszero export --config configs/small.yaml --all --fp16     # -> models/small-v2/gen_*

# 2. Start the app (needs Node.js and the Rust toolchain; WebView2 ships with Windows 11)
cd app
npm install
$env:CHESSZERO_MODELS = "$PWD\..\models\small-v2"   # or pick the folder in Settings
npm run tauri dev
```

`npm run tauri build` makes an installer; release builds for all platforms are Phase 6.

**Devices.** On Windows the network runs on the GPU through DirectML (any DirectX 12 GPU,
no CUDA install), else on the CPU; Settings can force either, and the header shows which
is in use. Speeds with the `small` net: about 8,700 nodes/s on DirectML, 130-170 on the CPU
(docs/FEASIBILITY.md §10).

**Pages.**
- *Play*: pick a generation and a budget (nodes or ms per move); drag pieces or type moves
  (`e4`, `Nf3`, `e7e8n`); take back; optional eval bar.
- *Analyse*: live multi-PV analysis (W/D/L, centipawns, nodes, nodes/s, depth), raw-policy
  arrows next to the search's choice, whole-game analysis into the eval graph, PGN/FEN
  import and export; ← → Home End step through moves.
- *Engine match*: generation A vs B, colours alternating, live board, results with PGN.
- *Progress*: Elo by generation (ladder ratings from `progress.json`, else an estimate
  chained from gating results) and the per-generation table.
- *Settings*: models folder and device.

## Layout

```
app/
  DESIGN.md                    tokens and rules; values live once in src/app.css
  src/
    app.css                    design tokens (CSS custom properties)
    lib/api.ts                 typed Tauri commands and events
    lib/game.svelte.ts         game model on chess.js (legal targets, SAN, PGN)
    lib/store.svelte.ts        settings, generations, loaded engines
    lib/Board.svelte           cm-chessboard: drag & drop, legal-move dots, arrows
    lib/EvalBar.svelte         White's expected score W + D/2
    lib/EvalGraph.svelte       winning chances per ply (SVG, keyboard-operable)
    lib/ThinkingPanel.svelte   lines, statistics, raw policy
    lib/MoveList.svelte, MoveInput.svelte, EnginePicker.svelte
    routes/                    Play (+page), analyse/, match/, progress/, settings/
  static/cm-chessboard/        board sprites (pieces, markers, arrows)
  src-tauri/                   Rust backend: its own Cargo workspace
    src/lib.rs                 commands, settings
    src/slot.rs                engine slots: one Engine per thread, race-free stop
    src/matches.rs             engine-vs-engine matches
```

## Libraries and licences

| Library / asset | Licence | Why |
|---|---|---|
| Tauri 2 | MIT / Apache-2.0 | Native window, Rust backend, small installers |
| Svelte 5, SvelteKit | MIT | Least boilerplate for a learner |
| cm-chessboard | MIT | SVG board with drag & drop, markers and an arrows extension |
| Chess pieces (cm-chessboard `standard.svg`) | CC BY-SA 3.0, by Cburnett and Rfc1394 (Wikimedia Commons), modified by shaack | the piece set |
| chess.js | BSD-2-Clause | Legal moves, SAN, PGN/FEN in the UI |
| ONNX Runtime (via `ort`) | MIT | Runs the network (DirectML / CPU) |
| ~~chessground~~ | GPL-3.0 | **Not used**: would force GPL on the app |
| ~~cm-chessboard `staunty` pieces~~ | CC BY-NC-SA 4.0 | **Not used**: non-commercial |

`npm audit` reports SvelteKit advisories about its server features (form actions, remote
functions, prerendered cache headers). The app is a static SPA in a WebView with no server,
so they do not apply; fixing them would mean the breaking SvelteKit 3 upgrade.

The interface contract (commands, events, payloads) is in
[docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) §5 and §14.
