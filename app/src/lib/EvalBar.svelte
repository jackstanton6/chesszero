<script lang="ts">
  // Vertical bar: White's share = expected score W + D/2 (docs/ARCHITECTURE.md §14).
  import { expectedScore, formatCp, pct, type Wdl } from "./api";

  interface Props {
    wdl: Wdl | null;
    cp: number | null;
    orientation?: "w" | "b";
  }
  let { wdl, cp, orientation = "w" }: Props = $props();

  let white = $derived(wdl ? expectedScore(wdl) : 0.5);
  let text = $derived(cp === null ? "–" : formatCp(cp, wdl ?? undefined));
</script>

<div
  class="bar"
  class:flipped={orientation === "b"}
  role="meter"
  aria-label="Evaluation, White's expected score"
  aria-valuemin="0"
  aria-valuemax="100"
  aria-valuenow={Math.round(white * 100)}
  aria-valuetext="{text}, White {pct(white)}"
  title="{text} (White scores {pct(white)} on average)"
>
  <div class="white" style:height="{white * 100}%"></div>
  <span class="label mono">{text}</span>
</div>

<style>
  .bar {
    position: relative;
    width: 40px;
    height: var(--board-size);
    background: var(--eval-black);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    display: flex;
    flex-direction: column-reverse;
  }
  .bar.flipped {
    flex-direction: column;
  }
  .white {
    background: var(--eval-white);
    transition: height 0.3s;
  }
  .label {
    position: absolute;
    left: 0;
    right: 0;
    bottom: var(--space-1);
    text-align: center;
    font-size: 11px;
    color: var(--eval-black);
    /* turtleneck: a thin outline keeps the number readable over either fill */
    text-shadow: 0 0 2px var(--eval-white);
  }
  .flipped .label {
    bottom: auto;
    top: var(--space-1);
  }
</style>
