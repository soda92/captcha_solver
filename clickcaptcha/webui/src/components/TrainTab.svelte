<script>
  import { onDestroy, onMount } from "svelte";

  import { api } from "../lib/api.js";

  function storedSteps() {
    try {
      const value = Number(localStorage.getItem("captcha.trainer.steps"));
      if (Number.isFinite(value) && value > 0) return value;
    } catch (_) {
      /* storage unavailable */
    }
    return 800;
  }

  let steps = storedSteps();
  let status = { running: false, log: "", returncode: null, seconds: 0 };
  let message = "";
  let timer = null;
  let mode = "synthetic";

  async function refresh() {
    try {
      status = await api("/api/train/status");
    } catch (error) {
      message = String(error.message || error);
    }
  }

  async function start(selectedMode) {
    mode = selectedMode;
    message = "";
    try {
      localStorage.setItem("captcha.trainer.steps", String(steps));
    } catch (_) {
      /* storage unavailable */
    }
    try {
      await api("/api/train", {
        mode: selectedMode,
        steps: Number(steps) || 800,
        batch: 32,
      });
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
  <strong>Pretrain</strong> learns glyph invariance from synthetic triplets
  (CJK fonts + photo crops). <strong>Fine-tune</strong> needs
  <code>clickcaptcha/models/embedder.pt</code> from a pretrain run and trains on
  your caption↔clicked-patch pairs (writes <code>embedder_ft.pt</code>).
  <strong>Train detector</strong> trains the synthetic heatmap localizer
  (<code>detector.pt</code>). <strong>Train VONE</strong> trains the text CRNN on
  the VONE sample store (<code>vone.pth</code>); its "steps" field is epochs.
  With under a few hundred labels this is an experiment console, not production
  training.
</p>
<div class="toolbar">
  <label class="hint">
    steps
    <input type="text" bind:value={steps} style="width:90px" />
  </label>
  <button class="primary" on:click={() => start("synthetic")} disabled={status.running}>
    Pretrain (synthetic)
  </button>
  <button class="secondary" on:click={() => start("finetune")} disabled={status.running}>
    Fine-tune on labels
  </button>
  <button class="secondary" on:click={() => start("detector")} disabled={status.running}>
    Train detector
  </button>
  <button class="secondary" on:click={() => start("vone")} disabled={status.running}>
    Train VONE (text)
  </button>
  {#if status.running}
    <span class="status">running ({status.seconds}s)…</span>
  {:else if status.returncode !== null}
    <span class="status">last run exited {status.returncode}</span>
  {/if}
</div>
<pre class="out">{status.log || "No training run yet."}</pre>
<p class="msg">{message}</p>
