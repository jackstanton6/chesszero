<script lang="ts">
  // Eval per ply (White's view) on the winning-chances scale Q = W − L (the inverse of
  // the centipawn conversion in cz_engine::eval, as on Lichess): ±0.50 stays visible and
  // ±10.00 does not flatten everything else. White's advantage fills above the zero
  // line, Black's below; hover shows the value; click or arrow keys move the cursor.
  // The move list is the table view of the same numbers.
  import { formatCp } from "./api";

  interface Props {
    /** cp after each ply, index 0 = start position; null = not analysed yet. */
    values: (number | null)[];
    cursor: number;
    onselect?: (ply: number) => void;
  }
  let { values, cursor, onselect }: Props = $props();

  const W = 600;
  const H = 120;
  const K = 0.00368208; // the same logistic constant as cz_engine::eval
  let hover = $state<number | null>(null);

  let n = $derived(Math.max(values.length - 1, 1));
  const x = (i: number) => (i / n) * W;
  const q = (cp: number) => 2 / (1 + Math.exp(-K * cp)) - 1;
  const y = (cp: number) => H / 2 - q(cp) * (H / 2 - 4);

  let points = $derived(
    values.map((v, i) => (v === null ? null : ([x(i), y(v)] as [number, number]))),
  );
  let path = $derived(
    points.reduce((d, p, i) => {
      if (!p) return d;
      const prev = i > 0 ? points[i - 1] : null;
      return d + `${prev ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`;
    }, ""),
  );
  let area = $derived.by(() => {
    const known = points.filter((p): p is [number, number] => p !== null);
    if (known.length < 2) return "";
    return (
      `M${known[0][0]},${H / 2}` +
      known.map((p) => `L${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("") +
      `L${known[known.length - 1][0]},${H / 2}Z`
    );
  });
  let analysed = $derived(values.filter((v) => v !== null).length);

  function onkey(e: KeyboardEvent) {
    const next: Record<string, number> = {
      ArrowLeft: cursor - 1,
      ArrowDown: cursor - 1,
      ArrowRight: cursor + 1,
      ArrowUp: cursor + 1,
      Home: 0,
      End: values.length - 1,
    };
    if (e.key in next) {
      e.preventDefault();
      e.stopPropagation(); // the page's own arrow-key handler would step twice
      onselect?.(Math.max(0, Math.min(values.length - 1, next[e.key])));
    }
  }

  function plyAt(e: MouseEvent): number {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    return Math.round(((e.clientX - r.left) / r.width) * n);
  }
</script>

<figure class="graph">
  <figcaption class="muted">
    White's winning chances by move{analysed < values.length
      ? ` · ${analysed} of ${values.length} positions analysed`
      : ""}
  </figcaption>
  <svg
    viewBox="0 0 {W} {H}"
    preserveAspectRatio="none"
    role="slider"
    tabindex="0"
    aria-label="Evaluation graph: position shown"
    aria-valuemin="0"
    aria-valuemax={values.length - 1}
    aria-valuenow={cursor}
    aria-valuetext="ply {cursor}{values[cursor] != null ? `, ${formatCp(values[cursor] as number)}` : ''}"
    onkeydown={onkey}
    onmousemove={(e) => (hover = plyAt(e))}
    onmouseleave={() => (hover = null)}
    onclick={(e) => onselect?.(plyAt(e))}
  >
    <defs>
      <clipPath id="above"><rect x="0" y="0" width={W} height={H / 2} /></clipPath>
      <clipPath id="below"><rect x="0" y={H / 2} width={W} height={H / 2} /></clipPath>
    </defs>
    <rect x="0" y="0" width={W} height={H} class="bg" />
    <path d={area} class="white-area" clip-path="url(#above)" />
    <path d={area} class="black-area" clip-path="url(#below)" />
    <line x1="0" x2={W} y1={H / 2} y2={H / 2} class="zero" />
    <path d={path} class="line" vector-effect="non-scaling-stroke" />
    <line x1={x(cursor)} x2={x(cursor)} y1="0" y2={H} class="cursor" vector-effect="non-scaling-stroke" />
    {#if hover !== null}
      <line x1={x(hover)} x2={x(hover)} y1="0" y2={H} class="hover" vector-effect="non-scaling-stroke" />
    {/if}
  </svg>
  {#if hover !== null && hover < values.length}
    <div class="tip mono" style:left="{(hover / n) * 100}%">
      ply {hover}: {values[hover] === null ? "not analysed" : formatCp(values[hover] as number)}
    </div>
  {/if}
</figure>

<style>
  .graph {
    position: relative;
    margin: 0;
    width: var(--board-size);
  }
  figcaption {
    font-size: var(--text-sm);
    margin-bottom: var(--space-1);
  }
  svg {
    display: block;
    width: 100%;
    height: 120px;
    cursor: pointer;
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }
  .bg {
    fill: var(--surface);
  }
  .white-area {
    fill: var(--eval-white);
    stroke: var(--grid);
  }
  .black-area {
    fill: var(--eval-black);
  }
  .zero {
    stroke: var(--text-muted);
    stroke-width: 0.5;
  }
  .line {
    fill: none;
    stroke: var(--series);
    stroke-width: 2px;
  }
  .cursor {
    stroke: var(--accent);
    stroke-width: 2px;
  }
  .hover {
    stroke: var(--text-muted);
    stroke-width: 1px;
    stroke-dasharray: 3 3;
  }
  .tip {
    position: absolute;
    top: var(--space-6);
    transform: translateX(-50%);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0 var(--space-1);
    font-size: var(--text-sm);
    pointer-events: none;
    white-space: nowrap;
  }
</style>
