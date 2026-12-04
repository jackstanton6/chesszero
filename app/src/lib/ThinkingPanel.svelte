<script lang="ts">
  // What the engine is thinking: eval, W/D/L, search statistics, the principal
  // variations, and the raw network policy next to them (intuition vs calculation).
  import { formatCp, pct, type AnalysisInfo } from "./api";
  import { numbered, uciLineToSan } from "./game.svelte";

  interface Props {
    info: AnalysisInfo | null;
    fen: string;
    showPolicy?: boolean;
    thinking?: boolean;
  }
  let { info, fen, showPolicy = $bindable(false), thinking = false }: Props = $props();

  let best = $derived(info?.lines[0] ?? null);
  let totalVisits = $derived(info ? Math.max(1, info.lines.reduce((s, l) => s + l.visits, 0)) : 1);
  let policy = $derived(
    info
      ? info.raw_policy.slice(0, 5).map(([uci, p]) => ({ san: uciLineToSan(fen, [uci])[0] ?? uci, p }))
      : [],
  );
  const fmt = new Intl.NumberFormat();
</script>

<section class="panel stack" aria-label="Engine analysis" aria-live="off">
  {#if !info}
    <p class="muted">{thinking ? "Thinking…" : "No analysis yet."}</p>
  {:else if !best}
    <p class="muted">The game is over: nothing to search.</p>
  {:else}
    <div class="row headline">
      <span class="eval mono">{formatCp(best.cp_white, best.wdl_white)}</span>
      <span class="mono muted">
        W {pct(best.wdl_white[0])} · D {pct(best.wdl_white[1])} · L {pct(best.wdl_white[2])}
      </span>
    </div>
    <p class="mono stats muted">
      {fmt.format(info.nodes)} nodes · {fmt.format(info.nodes_per_sec)}/s · depth {info.depth}/{info.seldepth}
      · {(info.time_ms / 1000).toFixed(1)} s{thinking ? " · searching" : ""}
    </p>
    <table>
      <thead>
        <tr><th>Eval</th><th>Visits</th><th>Line</th></tr>
      </thead>
      <tbody>
        {#each info.lines as line, i (i)}
          <tr>
            <td class="mono">{formatCp(line.cp_white, line.wdl_white)}</td>
            <td class="mono">{pct(line.visits / totalVisits)}</td>
            <td class="mono pv">{numbered(fen, uciLineToSan(fen, line.moves))}</td>
          </tr>
        {/each}
      </tbody>
    </table>
    <details>
      <summary>Raw network policy (no search)</summary>
      <ol class="mono policy">
        {#each policy as p (p.san)}
          <li>{p.san} <span class="muted">{pct(p.p)}</span></li>
        {/each}
      </ol>
    </details>
  {/if}
  <label class="row">
    <input type="checkbox" bind:checked={showPolicy} />
    Show the raw policy's top 3 moves as red arrows
  </label>
</section>

<style>
  .headline {
    align-items: baseline;
  }
  .eval {
    font-size: var(--text-xl);
    font-weight: 600;
  }
  .stats {
    margin: 0;
    font-size: var(--text-sm);
  }
  .pv {
    word-break: break-word;
  }
  .policy {
    margin: var(--space-1) 0 0;
    font-size: var(--text-sm);
  }
</style>
