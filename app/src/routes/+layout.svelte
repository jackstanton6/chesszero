<script lang="ts">
  import "../app.css";
  import { onMount } from "svelte";
  import { page } from "$app/state";
  import { store } from "$lib/store.svelte";

  let { children } = $props();

  const links = [
    ["/", "Play"],
    ["/analyse", "Analyse"],
    ["/match", "Engine match"],
    ["/progress", "Progress"],
    ["/settings", "Settings"],
  ];

  onMount(() => {
    store.refresh();
  });

  let status = $derived(
    store.engines
      .map((e, i) => (e ? `${i === 0 ? "A" : "B"}: gen ${e.generation} on ${e.device}` : null))
      .filter(Boolean)
      .join(" · ") || "No engine loaded",
  );
</script>

<header>
  <nav aria-label="Main">
    {#each links as [href, label] (href)}
      <a {href} aria-current={page.url.pathname === href ? "page" : undefined}>{label}</a>
    {/each}
  </nav>
  <p class="muted status">{status}</p>
</header>

{#if store.checkpointsError}
  <p class="panel error banner">
    No models found: {store.checkpointsError}. Choose the models folder in
    <a href="/settings">Settings</a>.
  </p>
{/if}

<main>
  {@render children()}
</main>

<style>
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: var(--space-4);
    padding: var(--space-2) var(--space-4);
    border-bottom: 1px solid var(--border);
    background: var(--surface);
  }
  nav {
    display: flex;
    gap: var(--space-1);
  }
  nav a {
    display: inline-flex;
    align-items: center;
    min-height: var(--target);
    padding: 0 var(--space-3);
    border-radius: var(--radius);
    color: var(--text);
    text-decoration: none;
  }
  nav a[aria-current="page"] {
    background: var(--accent);
    color: var(--accent-text);
  }
  .status {
    margin: 0;
    font-size: var(--text-sm);
  }
  .banner {
    margin: var(--space-4);
  }
</style>
