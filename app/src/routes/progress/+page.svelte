<script lang="ts">
  // Training progress: self-play Elo by generation (from progress.json, else chained
  // gating), the anchored (Stockfish-scale) Elo where measured, and the per-generation
  // table as the chart's table view.
  import { goto } from "$app/navigation";
  import { onMount } from "svelte";
  import { api, type Progress } from "$lib/api";
  import { store } from "$lib/store.svelte";

  let progress = $state<Progress | null>(null);
  onMount(async () => {
    progress = await api.getProgress().catch(() => null);
  });

  interface Point {
    generation: number;
    elo: number;
    ci95?: number;
    pgn?: string;
  }

  /** Elo of each generation relative to gen 0, chaining gating results:
   * elo(g) = elo(opponent) + 400 log10(s / (1 - s)). Only promoted generations feed
   * the chain. Biased upward: each promotion passed a noisy filter. */
  let gatingChain = $derived.by((): Point[] => {
    const elo = new Map<number, number>([[0, 0]]);
    const out: Point[] = store.checkpoints.some((c) => c.generation === 0) ? [{ generation: 0, elo: 0 }] : [];
    for (const c of store.checkpoints) {
      if (!c.gating || !elo.has(c.gating.opponent)) continue;
      const s = Math.min(0.99, Math.max(0.01, c.gating.score));
      const e = (elo.get(c.gating.opponent) as number) + 400 * Math.log10(s / (1 - s));
      if (c.gating.promoted) elo.set(c.generation, e);
      out.push({ generation: c.generation, elo: e });
    }
    return out;
  });

  let ladder = $derived(
    progress?.entries?.length
      ? progress.entries.map((e) => ({ generation: e.generation, elo: e.elo, ci95: e.ci95, pgn: e.sample_game_pgn }))
      : null,
  );
  let points = $derived(ladder ?? gatingChain);
  let anchored = $derived(progress?.anchored ?? []);
  let bestAnchored = $derived(anchored.length ? anchored[anchored.length - 1] : null);

  // Chart geometry
  const W = 720;
  const H = 300;
  const M = { l: 48, r: 12, t: 12, b: 32 };
  let xMax = $derived(Math.max(1, ...points.map((p) => p.generation)));
  let yLo = $derived(Math.min(0, ...points.map((p) => p.elo - (p.ci95 ?? 0))));
  let yHi = $derived(Math.max(100, ...points.map((p) => p.elo + (p.ci95 ?? 0))));
  const sx = (g: number) => M.l + (g / xMax) * (W - M.l - M.r);
  const sy = (e: number) => M.t + (1 - (e - yLo) / (yHi - yLo)) * (H - M.t - M.b);
  let yTicks = $derived.by(() => {
    const step = Math.pow(10, Math.floor(Math.log10(Math.max(1, yHi - yLo)))) / (yHi - yLo > 500 ? 1 : 2);
    const out: number[] = [];
    for (let v = Math.ceil(yLo / step) * step; v <= yHi; v += step) out.push(v);
    return out;
  });
  let path = $derived(points.map((p, i) => `${i ? "L" : "M"}${sx(p.generation)},${sy(p.elo)}`).join(""));
  let hover = $state<Point | null>(null);

  function analyse(pgn: string) {
    store.pendingPgn = pgn;
    goto("/analyse");
  }
</script>

<div class="page stack">
  <section class="panel stack">
    <h1>Self-play Elo by generation</h1>
    {#if bestAnchored}
      <p>
        Gen {bestAnchored.generation} plays at about <strong class="mono">{Math.round(bestAnchored.elo)} ± {Math.round(bestAnchored.ci95)}</strong>
        on {progress?.anchored_scale ?? "Stockfish's UCI_Elo scale"} ({bestAnchored.nodes} nodes per move,
        {bestAnchored.games} games). That scale rates engines, not people: treat it as a rough guide to human strength.
      </p>
    {/if}
    <p class="muted">
      {#if ladder}
        Every game the run's nets played against each other, fitted together ({progress?.anchor ?? "gen 0 = 0"});
        bars are 95% intervals. This scale only shows progress: nets that meet only their own family
        overrate each other, so it runs far above the anchored numbers.
      {:else}
        No ladder results (progress.json) in this models folder, so this chains each
        generation's gating score against its opponent: Elo = opponent + 400·log10(s / (1 − s)).
        It drifts upward because only generations that won their gating match extend the
        chain. Run <code>chesszero ladder</code> and re-export for real ratings.
      {/if}
    </p>
    {#if points.length < 2}
      <p class="muted">Not enough generations to draw a curve yet.</p>
    {:else}
      <figure>
        <svg viewBox="0 0 {W} {H}" role="img" aria-label="Elo by generation; the table below lists every value">
          {#each yTicks as t (t)}
            <line x1={M.l} x2={W - M.r} y1={sy(t)} y2={sy(t)} class="grid" />
            <text x={M.l - 6} y={sy(t)} class="tick" text-anchor="end" dominant-baseline="middle">{Math.round(t)}</text>
          {/each}
          {#each points as p (p.generation)}
            <text x={sx(p.generation)} y={H - 10} class="tick" text-anchor="middle">{p.generation}</text>
          {/each}
          {#each points as p (p.generation)}
            {#if p.ci95}
              <line x1={sx(p.generation)} x2={sx(p.generation)} y1={sy(p.elo - p.ci95)} y2={sy(p.elo + p.ci95)} class="err" />
            {/if}
          {/each}
          <path d={path} class="line" />
          {#each points as p (p.generation)}
            <circle
              cx={sx(p.generation)}
              cy={sy(p.elo)}
              r="4"
              class="dot"
              role="presentation"
              onmouseenter={() => (hover = p)}
              onmouseleave={() => (hover = null)}
            />
            <circle cx={sx(p.generation)} cy={sy(p.elo)} r="12" class="hit" role="presentation"
              onmouseenter={() => (hover = p)} onmouseleave={() => (hover = null)} />
          {/each}
        </svg>
        {#if hover}
          <div class="tip mono" style:left="{(sx(hover.generation) / W) * 100}%" style:top="{(sy(hover.elo) / H) * 100}%">
            gen {hover.generation}: {Math.round(hover.elo)} Elo{hover.ci95 ? ` ± ${Math.round(hover.ci95)}` : ""}
          </div>
        {/if}
        <figcaption class="muted">Generation →</figcaption>
      </figure>
    {/if}
  </section>

  <section class="panel">
    <h2>Generations</h2>
    <table>
      <thead>
        <tr><th>Gen</th><th>Network</th><th>Games before</th><th>Gating</th><th>Self-play Elo</th><th>Anchored Elo</th><th></th></tr>
      </thead>
      <tbody>
        {#each store.checkpoints as c (c.generation)}
          {@const p = points.find((q) => q.generation === c.generation)}
          {@const a = anchored.find((q) => q.generation === c.generation)}
          <tr>
            <td>{c.generation}</td>
            <td>{c.arch}{c.has_fp16 ? " (fp16)" : ""}</td>
            <td class="mono">{c.games_total?.toLocaleString() ?? "–"}</td>
            <td class="mono">
              {#if c.gating}
                {Math.round(c.gating.score * 100)}% vs gen {c.gating.opponent} · {c.gating.promoted ? "promoted" : "rejected"}
              {:else}–{/if}
            </td>
            <td class="mono">{p ? Math.round(p.elo) : "–"}{p?.ci95 ? ` ± ${Math.round(p.ci95)}` : ""}</td>
            <td class="mono">{a ? `${Math.round(a.elo)} ± ${Math.round(a.ci95)}` : "–"}</td>
            <td>
              {#if c.error}<span class="error">{c.error}</span>
              {:else if p?.pgn}<button onclick={() => analyse(p.pgn as string)}>Sample game</button>{/if}
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
  </section>
</div>

<style>
  .page {
    padding: var(--space-4);
    max-width: 960px;
  }
  figure {
    position: relative;
    margin: 0;
  }
  svg {
    width: 100%;
    height: auto;
  }
  .grid {
    stroke: var(--grid);
  }
  .tick {
    fill: var(--text-muted);
    font-size: 11px;
  }
  .line {
    fill: none;
    stroke: var(--series);
    stroke-width: 2;
  }
  .err {
    stroke: var(--series);
    stroke-width: 1;
    opacity: 0.5;
  }
  .dot {
    fill: var(--series);
    stroke: var(--surface);
    stroke-width: 2;
  }
  .hit {
    fill: transparent;
  }
  .tip {
    position: absolute;
    transform: translate(-50%, -140%);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0 var(--space-1);
    font-size: var(--text-sm);
    pointer-events: none;
    white-space: nowrap;
  }
  figcaption {
    text-align: center;
    font-size: var(--text-sm);
  }
</style>
