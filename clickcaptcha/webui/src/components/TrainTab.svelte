<script>
  import { onDestroy, onMount } from "svelte";

  import { api } from "../lib/api.js";

  let steps = 800;
  let status = { running: false, log: "", returncode: null, seconds: 0 };
  let message = "";
  let timer = null;

  async function refresh() {
    try {
      status = await api("/api/train/status");
    } catch (error) {
      message = String(error.message || error);
    }
  }

  async function start() {
    message = "";
    try {
      await api("/api/train", { steps: Number(steps) || 800 });
      await refresh();
    } catch (error) {
      message = String(error.message || error);
    }
  }

  onMount(() => {
    void refresh();
    timer = setInterval(refresh, 1500);
  });
  onDestroy(() => clearInterval(timer));
</script>

<p class="hint">
  Trains a small glyph embedder on synthetic caption/scene triplets (CJK fonts,
  photo backgrounds, rotation/scale). With few labels this is a pipeline
  experiment: the output shows synthetic loss and three-way matching accuracy on
  your labeled images. Model: <code>clickcaptcha/models/embedder.pt</code>.
</p>
<div class="toolbar">
  <label class="hint">
    steps
    <input type="text" bind:value={steps} style="width:90px" />
  </label>
  <button class="primary" on:click={start} disabled={status.running}>Train embedder</button>
  {#if status.running}
    <span class="status">running ({status.seconds}s)…</span>
  {:else if status.returncode !== null}
    <span class="status">last run exited {status.returncode}</span>
  {/if}
</div>
<pre class="out">{status.log || "No training run yet."}</pre>
<p class="msg">{message}</p>
