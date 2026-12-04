<script lang="ts">
  import { api, errorText, type DeviceChoice } from "$lib/api";
  import { store } from "$lib/store.svelte";

  let modelsDir = $state("");
  let device = $state<DeviceChoice>("auto");
  let message = $state("");
  let error = $state("");

  $effect(() => {
    if (store.settings && !modelsDir) {
      modelsDir = store.settings.models_dir;
      device = store.settings.device;
    }
  });

  async function save(e: SubmitEvent) {
    e.preventDefault();
    try {
      await api.setSettings({ models_dir: modelsDir.trim(), device });
      await store.refresh();
      error = store.checkpointsError ?? "";
      message = error ? "" : `Saved. ${store.usable.length} generations found.`;
    } catch (err) {
      error = errorText(err);
    }
  }
</script>

<div class="page stack">
  <form class="panel stack" onsubmit={save}>
    <h1>Settings</h1>
    <label for="models">Models folder (one run's export: it holds <code>gen_00000</code>, <code>gen_00001</code>, …)</label>
    <input id="models" class="mono" bind:value={modelsDir} spellcheck="false" />
    <p class="muted">
      Create it from a training run with
      <code>chesszero export --config configs/small.yaml --all --fp16</code>
      (writes <code>models/&lt;run&gt;/</code> in the repository).
    </p>
    <label for="device">Run the network on</label>
    <select id="device" bind:value={device}>
      <option value="auto">Automatic (GPU if available, else CPU)</option>
      <option value="gpu">GPU only (error if none)</option>
      <option value="cpu">CPU</option>
    </select>
    <p class="muted">A new device applies the next time a generation is loaded.</p>
    <div class="row"><button class="primary" type="submit">Save</button></div>
    <p aria-live="polite">
      {#if error}<span class="error">{error}</span>{:else}<span class="muted">{message}</span>{/if}
    </p>
  </form>

  <section class="panel">
    <h2>Engines</h2>
    <table>
      <thead><tr><th>Slot</th><th>Generation</th><th>Device</th><th>Batch</th></tr></thead>
      <tbody>
        {#each store.engines as e, i (i)}
          <tr>
            <td>{i === 0 ? "A (play, analyse)" : "B"}</td>
            <td>{e ? e.generation : "–"}</td>
            <td>{e ? e.device : "not loaded"}</td>
            <td class="mono">{e ? e.batch_size : "–"}</td>
          </tr>
        {/each}
      </tbody>
    </table>
  </section>
</div>

<style>
  .page {
    padding: var(--space-4);
    max-width: 760px;
  }
  input {
    width: 100%;
  }
</style>
