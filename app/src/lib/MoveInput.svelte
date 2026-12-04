<script lang="ts">
  // Keyboard move entry: SAN ("Nf3", "O-O", "e8=N") or UCI ("g1f3", "e7e8n").
  interface Props {
    onmove: (text: string) => string | null;
    disabled?: boolean;
  }
  let { onmove, disabled = false }: Props = $props();
  let text = $state("");
  let error = $state("");

  function submit(e: SubmitEvent) {
    e.preventDefault();
    if (!text.trim()) return;
    const san = onmove(text);
    if (san) {
      text = "";
      error = "";
    } else {
      error = `“${text}” is not a legal move here.`;
    }
  }
</script>

<form class="row" onsubmit={submit}>
  <label for="move-input">Your move</label>
  <input
    id="move-input"
    class="mono"
    bind:value={text}
    {disabled}
    placeholder="e4, Nf3, e7e8n"
    autocomplete="off"
    spellcheck="false"
    aria-describedby="move-input-error"
  />
  <button type="submit" {disabled}>Play</button>
  <span id="move-input-error" class="error" aria-live="polite">{error}</span>
</form>
