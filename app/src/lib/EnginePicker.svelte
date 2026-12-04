<script lang="ts">
  // Pick a generation and a search budget (nodes or milliseconds per move).
  import type { SearchLimit } from "./api";
  import { store } from "./store.svelte";

  interface Props {
    label: string;
    generation: number | null;
    limit?: SearchLimit;
    showLimit?: boolean;
    disabled?: boolean;
  }
  let {
    label,
    generation = $bindable(),
    limit = $bindable({ nodes: 800 }),
    showLimit = true,
    disabled = false,
  }: Props = $props();

  const id = `pick-${Math.random().toString(36).slice(2, 8)}`;
  let kind = $state<"nodes" | "time_ms">("nodes");
  let amount = $state(800);

  $effect(() => {
    limit = kind === "nodes" ? { nodes: amount } : { time_ms: amount };
  });
</script>

<fieldset class="row" {disabled}>
  <legend>{label}</legend>
  <label for="{id}-gen">Generation</label>
  <select id="{id}-gen" bind:value={generation}>
    {#each store.usable as c (c.generation)}
      <option value={c.generation}>
        gen {c.generation}{c.elo !== null ? ` · ${Math.round(c.elo)} Elo` : ""}
      </option>
    {/each}
  </select>
  {#if showLimit}
    <label for="{id}-amount">Budget</label>
    <input id="{id}-amount" type="number" min="1" step="1" bind:value={amount} style:width="6em" />
    <select aria-label="Budget unit" bind:value={kind}>
      <option value="nodes">nodes / move</option>
      <option value="time_ms">ms / move</option>
    </select>
  {/if}
</fieldset>

<style>
  fieldset {
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: var(--space-2) var(--space-3);
  }
</style>
