<script lang="ts">
  // Play against a generation.
  import { onDestroy, onMount } from "svelte";
  import { api, errorText, onAnalysisInfo, type AnalysisInfo, type SearchLimit } from "$lib/api";
  import Board from "$lib/Board.svelte";
  import EnginePicker from "$lib/EnginePicker.svelte";
  import EvalBar from "$lib/EvalBar.svelte";
  import MoveInput from "$lib/MoveInput.svelte";
  import MoveList from "$lib/MoveList.svelte";
  import { store } from "$lib/store.svelte";

  const game = store.playGame;
  let generation = $state<number | null>(null);
  let limit = $state<SearchLimit>({ nodes: 800 });
  let you = $state<"w" | "b">("w");
  let showEval = $state(false);
  let thinking = $state(false);
  let live = $state<AnalysisInfo | null>(null);
  let error = $state("");
  let started = $state(false);
  /** Bumped by every new game/takeback so a late engine reply is ignored. */
  let epoch = 0;

  $effect(() => {
    if (generation === null && store.latest !== null) generation = store.latest;
  });

  let over = $derived(game.outcome());
  let lastEval = $derived(game.cursor > 0 ? game.plies[game.cursor - 1] : null);
  let canMove = $derived(started && !thinking && !over && game.atEnd && game.turn() === you);

  let unlisten: (() => void) | undefined;
  onMount(async () => {
    unlisten = await onAnalysisInfo((slot, info) => {
      if (slot === "a" && thinking) live = info;
    });
  });
  onDestroy(() => {
    unlisten?.();
    api.stopAnalysis("a").catch(() => {});
  });

  async function newGame() {
    if (generation === null) return;
    error = "";
    epoch += 1;
    await api.stopAnalysis("a").catch(() => {});
    game.reset();
    game.headers = {
      Event: "ChessZero app game",
      White: you === "w" ? "Human" : `ChessZero gen ${generation}`,
      Black: you === "b" ? "Human" : `ChessZero gen ${generation}`,
    };
    try {
      await store.load("a", generation);
      started = true;
      if (you === "b") engineTurn();
    } catch (e) {
      error = errorText(e);
    }
  }

  async function engineTurn() {
    if (game.outcome()) return;
    const mine = epoch;
    thinking = true;
    live = null;
    try {
      const reply = await api.engineMove("a", game.startFen, game.movesUci, limit);
      if (mine !== epoch || !reply.uci) return;
      if (!game.play(reply.uci)) {
        error = `The UI's rules rejected the engine move ${reply.uci} (please report this).`;
        return;
      }
      const best = reply.info.lines[0];
      if (best) {
        game.plies[game.cursor - 1].cp = best.cp_white;
        game.plies[game.cursor - 1].wdl = best.wdl_white;
      }
    } catch (e) {
      error = errorText(e);
    } finally {
      if (mine === epoch) thinking = false;
    }
  }

  function humanMove(move: string): string | null {
    if (!canMove) return null;
    const san = game.play(move);
    if (san) engineTurn();
    return san;
  }

  /** Undo back to the latest earlier position where it is your move. */
  async function takeBack() {
    epoch += 1;
    await api.stopAnalysis("a").catch(() => {});
    thinking = false;
    const whiteStarts = game.startFen.split(" ")[1] === "w";
    const toMoveAfter = (k: number) => ((k % 2 === 0) === whiteStarts ? "w" : "b");
    let n = game.plies.length - 1;
    while (n > 0 && toMoveAfter(n) !== you) n -= 1;
    game.goto(Math.max(0, n));
    game.truncate();
    if (toMoveAfter(game.cursor) !== you) engineTurn();
  }
</script>

<div class="board-page">
  <EvalBar
    wdl={showEval && lastEval?.wdl ? lastEval.wdl : null}
    cp={showEval && lastEval?.cp !== undefined ? lastEval.cp : null}
    orientation={you}
  />
  <Board
    fen={game.fen}
    orientation={you}
    movable={canMove ? you : null}
    legalFrom={(sq) => game.legalFrom(sq)}
    onmove={(uci) => humanMove(uci) !== null}
    lastMove={game.lastMove}
    label="Game board"
  />
  <div class="side stack">
    <section class="panel stack">
      <h1>Play against a generation</h1>
      <EnginePicker label="Opponent" bind:generation bind:limit disabled={thinking} />
      <div class="row">
        <label for="side">You play</label>
        <select id="side" bind:value={you} disabled={thinking}>
          <option value="w">White</option>
          <option value="b">Black</option>
        </select>
        <button class="primary" onclick={newGame} disabled={generation === null}>New game</button>
        <button onclick={takeBack} disabled={!started || game.plies.length === 0}>Take back</button>
      </div>
      <label class="row">
        <input type="checkbox" bind:checked={showEval} />
        Show the engine's evaluation
      </label>
      <p class="muted" aria-live="polite">
        {#if !started}
          Pick a generation and start a new game.
        {:else if over}
          Game over: {over.result} ({over.reason}).
        {:else if thinking}
          Gen {generation} is thinking{live ? ` · ${live.nodes} nodes` : ""}…
        {:else if !game.atEnd}
          Viewing an earlier position: go to the last move to continue.
        {:else}
          Your move.
        {/if}
      </p>
      {#if error}<p class="error" role="alert">{error}</p>{/if}
      <MoveInput onmove={humanMove} disabled={!canMove} />
    </section>
    <section class="panel">
      <MoveList {game} />
    </section>
  </div>
</div>
