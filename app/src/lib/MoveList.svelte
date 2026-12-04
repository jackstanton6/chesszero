<script lang="ts">
  // Clickable move list with first / back / forward / last buttons. The current
  // position is marked with aria-current. Arrow keys are handled by the pages.
  import { formatCp } from "./api";
  import type { Game } from "./game.svelte";

  let { game }: { game: Game } = $props();

  let rows = $derived.by(() => {
    const black = game.startFen.split(" ")[1] === "b";
    const first = Number(game.startFen.split(" ")[5] ?? 1);
    const out: { n: number; white: number | null; black: number | null }[] = [];
    game.plies.forEach((_, i) => {
      const isBlack = (i + (black ? 1 : 0)) % 2 === 1;
      if (!isBlack || out.length === 0) {
        out.push({ n: first + out.length, white: isBlack ? null : i, black: isBlack ? i : null });
      } else {
        out[out.length - 1].black = i;
      }
    });
    return out;
  });
</script>

<nav class="stack" aria-label="Moves">
  <div class="row">
    <button onclick={() => game.goto(0)} disabled={game.cursor === 0} aria-label="Start">|‹</button>
    <button onclick={() => game.goto(game.cursor - 1)} disabled={game.cursor === 0} aria-label="Back">‹</button>
    <button onclick={() => game.goto(game.cursor + 1)} disabled={game.atEnd} aria-label="Forward">›</button>
    <button onclick={() => game.goto(game.plies.length)} disabled={game.atEnd} aria-label="End">›|</button>
  </div>
  {#if game.plies.length === 0}
    <p class="muted">No moves yet.</p>
  {:else}
    <ol class="moves mono">
      {#each rows as row (row.n)}
        <li>
          <span class="num muted">{row.n}.</span>
          {#each [row.white, row.black] as ply, side (side)}
            {#if ply === null}
              <span class="empty">{side === 0 ? "…" : ""}</span>
            {:else}
              <button
                class="move"
                aria-current={game.cursor === ply + 1 ? "step" : undefined}
                onclick={() => game.goto(ply + 1)}
              >
                {game.plies[ply].san}
                {#if game.plies[ply].cp !== undefined}
                  <span class="muted cp">{formatCp(game.plies[ply].cp as number, game.plies[ply].wdl)}</span>
                {/if}
              </button>
            {/if}
          {/each}
        </li>
      {/each}
    </ol>
  {/if}
</nav>

<style>
  .moves {
    list-style: none;
    margin: 0;
    padding: 0;
    max-height: 260px;
    overflow-y: auto;
    font-size: var(--text-sm);
  }
  li {
    display: grid;
    grid-template-columns: 3em 1fr 1fr;
    align-items: center;
  }
  .move {
    min-height: 28px;
    text-align: left;
    background: none;
    border: 1px solid transparent;
    color: inherit;
    cursor: pointer;
  }
  .move[aria-current="step"] {
    border-color: var(--accent);
    font-weight: 600;
  }
  .cp {
    font-size: 0.75rem;
    margin-left: var(--space-1);
  }
</style>
