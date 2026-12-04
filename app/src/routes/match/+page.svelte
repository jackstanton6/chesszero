<script lang="ts">
  // Generation A vs generation B, colours alternating, watched live.
  import { goto } from "$app/navigation";
  import { onDestroy, onMount } from "svelte";
  import {
    api,
    errorText,
    onMatchEnd,
    onMatchMove,
    type MatchEndEvent,
    type MatchSummary,
    type SearchLimit,
    type Wdl,
  } from "$lib/api";
  import Board from "$lib/Board.svelte";
  import EnginePicker from "$lib/EnginePicker.svelte";
  import EvalBar from "$lib/EvalBar.svelte";
  import { Game } from "$lib/game.svelte";
  import { store } from "$lib/store.svelte";

  let genA = $state<number | null>(null);
  let genB = $state<number | null>(null);
  let limit = $state<SearchLimit>({ nodes: 800 });
  let games = $state(10);
  let delay = $state(300);
  let running = $state(false);
  let error = $state("");
  let summary = $state<MatchSummary | null>(null);
  let finished = $state<MatchEndEvent[]>([]);
  let current = $state<{ game: number; white: number; black: number } | null>(null);
  let wdl = $state<Wdl | null>(null);
  let cp = $state<number | null>(null);
  const board = new Game();

  $effect(() => {
    if (store.usable.length && genA === null) {
      genA = store.latest;
      genB = store.usable[0].generation;
    }
  });

  let score = $derived.by(() => {
    let a = 0;
    let b = 0;
    let d = 0;
    for (const g of finished) {
      if (g.result === "1/2-1/2") d += 1;
      else if (g.result !== "*") {
        const whiteWon = g.result === "1-0";
        if ((g.white === genA) === whiteWon) a += 1;
        else b += 1;
      }
    }
    return { a, b, d };
  });

  const unlisten: (() => void)[] = [];
  onMount(async () => {
    unlisten.push(
      await onMatchMove((e) => {
        if (!current || current.game !== e.game) {
          board.reset();
          current = { game: e.game, white: e.white, black: e.black };
        }
        if (!board.play(e.uci)) {
          error = `The UI's rules rejected ${e.uci} in game ${e.game + 1} (Rust and chess.js disagree).`;
        }
        wdl = e.wdl_white;
        cp = e.cp_white;
      }),
      await onMatchEnd((e) => {
        finished = [...finished, e];
      }),
    );
  });
  onDestroy(() => unlisten.forEach((u) => u()));

  async function start() {
    if (genA === null || genB === null) return;
    error = "";
    summary = null;
    finished = [];
    current = null;
    board.reset();
    running = true;
    try {
      summary = await api.startMatch({ gen_a: genA, gen_b: genB, limit, games, delay_ms: delay });
    } catch (e) {
      error = errorText(e);
    } finally {
      running = false;
    }
  }

  function openInAnalyse(pgn: string) {
    store.pendingPgn = pgn;
    goto("/analyse");
  }
</script>

<div class="board-page">
  <EvalBar {wdl} {cp} />
  <div class="stack">
    <p class="mono">
      {#if current}
        Game {current.game + 1}: White gen {current.white} – Black gen {current.black}
      {:else}
        &nbsp;
      {/if}
    </p>
    <Board fen={board.fen} lastMove={board.lastMove} label="Engine match board" />
  </div>
  <div class="side stack">
    <section class="panel stack">
      <h1>Engine match</h1>
      <EnginePicker label="Generation A" bind:generation={genA} bind:limit disabled={running} />
      <EnginePicker label="Generation B" bind:generation={genB} showLimit={false} disabled={running} />
      <div class="row">
        <label for="games">Games</label>
        <input id="games" type="number" min="1" bind:value={games} style:width="5em" disabled={running} />
        <label for="delay">Pause per move (ms)</label>
        <input id="delay" type="number" min="0" step="100" bind:value={delay} style:width="6em" disabled={running} />
      </div>
      <div class="row">
        <button class="primary" onclick={start} disabled={running || genA === null || genB === null}>Start</button>
        <button onclick={() => api.stopMatch()} disabled={!running}>Stop</button>
      </div>
      <p class="muted">
        Colours alternate; the first 4 plies of each game are sampled from the search's visit
        counts so games differ. Both engines use the budget set for A.
      </p>
      {#if error}<p class="error" role="alert">{error}</p>{/if}
    </section>
    <section class="panel stack">
      <h2>Score</h2>
      <p class="mono" aria-live="polite">
        gen {genA}: {score.a + score.d / 2} – gen {genB}: {score.b + score.d / 2}
        <span class="muted">(+{score.a} ={score.d} −{score.b})</span>
      </p>
      {#if finished.length}
        <table>
          <thead><tr><th>#</th><th>White</th><th>Black</th><th>Result</th><th>How</th><th></th></tr></thead>
          <tbody>
            {#each finished as g (g.game)}
              <tr>
                <td>{g.game + 1}</td>
                <td>gen {g.white}</td>
                <td>gen {g.black}</td>
                <td class="mono">{g.result}</td>
                <td>{g.termination}</td>
                <td><button onclick={() => openInAnalyse(g.pgn)}>Analyse</button></td>
              </tr>
            {/each}
          </tbody>
        </table>
      {/if}
      {#if summary}
        <div class="row">
          <span class="muted">{summary.stopped ? "Stopped" : "Finished"} after {summary.games} games.</span>
          <button onclick={() => navigator.clipboard.writeText(summary?.pgn ?? "")}>Copy all PGN</button>
        </div>
      {/if}
    </section>
  </div>
</div>
