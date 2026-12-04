<script lang="ts">
  // Analyse positions and games: live multi-PV search, raw-policy overlay, eval graph,
  // PGN/FEN import and export.
  import { onDestroy, onMount, untrack } from "svelte";
  import { api, errorText, onAnalysisInfo, type AnalysisInfo } from "$lib/api";
  import Board, { type BoardArrow } from "$lib/Board.svelte";
  import EnginePicker from "$lib/EnginePicker.svelte";
  import EvalBar from "$lib/EvalBar.svelte";
  import EvalGraph from "$lib/EvalGraph.svelte";
  import MoveInput from "$lib/MoveInput.svelte";
  import MoveList from "$lib/MoveList.svelte";
  import ThinkingPanel from "$lib/ThinkingPanel.svelte";
  import { store } from "$lib/store.svelte";

  const game = store.analysisGame;
  let generation = $state<number | null>(null);
  let loadedGen = $state<number | null>(null);
  let engineOn = $state(false);
  let multipv = $state(3);
  let showPolicy = $state(false);
  let flipped = $state(false);
  let info = $state<AnalysisInfo | null>(null);
  let searching = $state(false);
  let error = $state("");
  let importText = $state("");
  let message = $state("");
  let gameRun = $state<{ done: number; total: number } | null>(null);
  let gameNodes = $state(400);
  /** Increases with every restart; replies from older searches are ignored. */
  let token = 0;

  $effect(() => {
    if (generation === null && store.latest !== null) generation = store.latest;
  });

  let unlisten: (() => void) | undefined;
  onMount(async () => {
    if (store.pendingPgn) {
      loadPgn(store.pendingPgn);
      store.pendingPgn = null;
    }
    unlisten = await onAnalysisInfo((slot, i) => {
      if (slot === "a" && searching) info = i;
    });
  });
  onDestroy(() => {
    unlisten?.();
    api.stopAnalysis("a").catch(() => {});
  });

  async function ensureEngine(): Promise<boolean> {
    if (generation === null) return false;
    if (loadedGen === generation && store.engines[0]?.generation === generation) return true;
    try {
      await store.load("a", generation);
      loadedGen = generation;
      return true;
    } catch (e) {
      error = errorText(e);
      return false;
    }
  }

  /** (Re)start infinite analysis of the shown position. */
  async function restart() {
    const mine = ++token;
    searching = false; // the older search's `finally` will not run this (stale token)
    await api.stopAnalysis("a").catch(() => {});
    info = null;
    if (!engineOn || gameRun) return;
    if (!(await ensureEngine()) || mine !== token) return;
    searching = true;
    const cursor = game.cursor;
    try {
      const final = await api.startAnalysis("a", game.startFen, game.movesUci, "infinite", multipv);
      if (mine !== token) return;
      info = final;
      record(cursor, final);
    } catch (e) {
      if (mine === token) error = errorText(e);
    } finally {
      if (mine === token) searching = false;
    }
  }

  function record(cursor: number, i: AnalysisInfo) {
    const best = i.lines[0];
    if (!best) return;
    if (cursor === 0) game.startCp = best.cp_white;
    else if (game.plies[cursor - 1]) {
      game.plies[cursor - 1].cp = best.cp_white;
      game.plies[cursor - 1].wdl = best.wdl_white;
    }
  }

  // Restart whenever the position, the engine switch, the generation or multi-PV change
  // (and nothing else: `untrack` keeps restart's own reads out of the dependencies).
  $effect(() => {
    void [game.fen, engineOn, generation, multipv];
    untrack(() => restart());
  });

  // Keep the shown position's graph value current while searching.
  $effect(() => {
    const i = info;
    if (i && searching) untrack(() => record(game.cursor, i));
  });

  async function analyseGame() {
    if (!(await ensureEngine())) return;
    engineOn = false;
    await api.stopAnalysis("a").catch(() => {});
    const total = game.plies.length + 1;
    gameRun = { done: 0, total };
    const moves = game.plies.map((p) => p.uci);
    for (let k = 0; k < total && gameRun; k++) {
      try {
        const i = await api.startAnalysis("a", game.startFen, moves.slice(0, k), { nodes: gameNodes }, 1);
        record(k, i);
      } catch (e) {
        error = errorText(e);
        break;
      }
      if (gameRun) gameRun = { done: k + 1, total };
    }
    gameRun = null;
  }

  function cancelGameRun() {
    gameRun = null;
    api.stopAnalysis("a").catch(() => {});
  }

  function loadPgn(text: string) {
    try {
      game.loadPgn(text);
      message = `Loaded a game of ${game.plies.length} plies.`;
      error = "";
    } catch (e) {
      error = `Not a PGN chess.js can read: ${errorText(e)}`;
    }
  }

  function importInput() {
    const t = importText.trim();
    if (!t) return;
    if (/^[pnbrqkPNBRQK1-8/]+ [wb] /.test(t)) {
      try {
        game.reset(t);
        message = "Position loaded.";
        error = "";
      } catch (e) {
        error = `Not a valid FEN: ${errorText(e)}`;
      }
    } else {
      loadPgn(t);
    }
  }

  async function copy(text: string, what: string) {
    await navigator.clipboard.writeText(text);
    message = `${what} copied to the clipboard.`;
  }

  function onkey(e: KeyboardEvent) {
    const t = e.target as HTMLElement;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName)) return;
    const moves: Record<string, number> = {
      ArrowLeft: game.cursor - 1,
      ArrowRight: game.cursor + 1,
      Home: 0,
      End: game.plies.length,
    };
    if (e.key in moves) {
      e.preventDefault();
      game.goto(moves[e.key]);
    }
  }

  let arrows = $derived.by((): BoardArrow[] => {
    const out: BoardArrow[] = [];
    if (showPolicy && info) {
      info.raw_policy.slice(0, 3).forEach(([uci], i) =>
        out.push({ from: uci.slice(0, 2), to: uci.slice(2, 4), kind: `policy-${i + 1}` as BoardArrow["kind"] }),
      );
    }
    const best = info?.lines[0]?.moves[0];
    if (engineOn && best) out.push({ from: best.slice(0, 2), to: best.slice(2, 4), kind: "search" });
    return out;
  });
  let graphValues = $derived([game.startCp ?? null, ...game.plies.map((p) => p.cp ?? null)]);
  let shown = $derived(game.cursor === 0 ? null : game.plies[game.cursor - 1]);
  let barWdl = $derived(info?.lines[0]?.wdl_white ?? shown?.wdl ?? null);
  let barCp = $derived(info?.lines[0]?.cp_white ?? shown?.cp ?? null);
</script>

<svelte:window onkeydown={onkey} />

<div class="board-page">
  <EvalBar wdl={barWdl} cp={barCp} orientation={flipped ? "b" : "w"} />
  <div class="stack">
    <Board
      fen={game.fen}
      orientation={flipped ? "b" : "w"}
      movable="both"
      legalFrom={(sq) => game.legalFrom(sq)}
      onmove={(uci) => game.play(uci) !== null}
      {arrows}
      lastMove={game.lastMove}
      label="Analysis board"
    />
    <EvalGraph values={graphValues} cursor={game.cursor} onselect={(p) => game.goto(p)} />
  </div>
  <div class="side stack">
    <section class="panel stack">
      <h1>Analyse</h1>
      <EnginePicker label="Engine" bind:generation showLimit={false} />
      <div class="row">
        <label class="row"><input type="checkbox" bind:checked={engineOn} /> Engine on</label>
        <label for="multipv">Lines</label>
        <select id="multipv" bind:value={multipv}>
          {#each [1, 2, 3, 4, 5] as n (n)}<option value={n}>{n}</option>{/each}
        </select>
        <button onclick={() => (flipped = !flipped)}>Flip board</button>
      </div>
      {#if error}<p class="error" role="alert">{error}</p>{/if}
    </section>
    <ThinkingPanel {info} fen={game.fen} bind:showPolicy thinking={searching} />
    <section class="panel stack">
      <MoveInput onmove={(t) => game.play(t)} />
      <MoveList {game} />
      <p class="muted hint">← → step through moves, Home / End jump.</p>
    </section>
    <section class="panel stack">
      <h2>Whole game</h2>
      {#if gameRun}
        <div class="row">
          <progress max={gameRun.total} value={gameRun.done}></progress>
          <span class="muted">{gameRun.done} / {gameRun.total} positions</span>
          <button onclick={cancelGameRun}>Cancel</button>
        </div>
      {:else}
        <div class="row">
          <label for="game-nodes">Nodes per position</label>
          <input id="game-nodes" type="number" min="1" bind:value={gameNodes} style:width="6em" />
          <button onclick={analyseGame} disabled={generation === null}>Analyse every move</button>
        </div>
      {/if}
    </section>
    <section class="panel stack">
      <h2>Import / export</h2>
      <label for="import">Paste a PGN or a FEN</label>
      <textarea id="import" rows="4" class="mono" bind:value={importText}></textarea>
      <div class="row">
        <button onclick={importInput}>Load</button>
        <button onclick={() => game.reset()}>New board</button>
        <button onclick={() => copy(game.pgn(), "PGN")}>Copy PGN</button>
        <button onclick={() => copy(game.fen, "FEN")}>Copy FEN</button>
      </div>
      <p class="muted" aria-live="polite">{message}</p>
    </section>
  </div>
</div>

<style>
  textarea {
    width: 100%;
    font-size: var(--text-sm);
  }
  .hint {
    font-size: var(--text-sm);
    margin: 0;
  }
</style>
