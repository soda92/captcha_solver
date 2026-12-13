<script>
  import { onDestroy, onMount, tick } from "svelte";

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
  let logEl = null;
  let stick = true;
  let metrics = null;

  $: progress = (() => {
    const re = /epoch (\d+)\/(\d+)/g;
    let last = null;
    let match;
    while ((match = re.exec(status.log || ""))) last = match;
    if (!last) return null;
    const done = Number(last[1]);
    const total = Number(last[2]);
    return { done, total, pct: Math.round((done / total) * 100) };
  })();

  $: eta =
    progress && progress.done > 0 && status.running
      ? Math.max(0, Math.round((status.seconds / progress.done) * (progress.total - progress.done)))
      : null;

  function onLogScroll() {
    if (!logEl) return;
    stick = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 24;
  }

  async function refresh() {
    try {
      const next = await api("/api/train/status");
      const changed = next.log !== status.log;
      status = next;
      if (changed && stick) {
        await tick();
        if (logEl) logEl.scrollTop = logEl.scrollHeight;
      }
      if (!next.running && changed) await refreshMetrics();
    } catch (error) {
      message = String(error.message || error);
    }
  }

  async function refreshMetrics() {
    try {
      metrics = await api("/api/train/metrics");
    } catch (_) {
      /* no metrics yet */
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
      stick = true;
      await refresh();
    } catch (error) {
      message = String(error.message || error);
    }
  }

  onMount(() => {
    void refresh();
    void refreshMetrics();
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
    <input id="train-steps" name="steps" type="text" bind:value={steps} style="width:90px" />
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
    <span class="status">
      running ({status.seconds}s){#if progress}
        · epoch {progress.done}/{progress.total} ({progress.pct}%){#if eta}
        · ~{Math.ceil(eta / 60)}m left{/if}
      {/if}
    </span>
  {:else if status.returncode !== null}
    <span class="status">last run exited {status.returncode}</span>
  {/if}
</div>
{#if progress}
  <progress max="100" value={progress.pct}></progress>
{/if}
{#if metrics && metrics.images}
  <p class="hint">
    Last VONE run: greedy exact {metrics.exact}, char {metrics.char_accuracy};
    beam-4 exact {metrics.beam_exact ?? "—"}, char {metrics.beam_char_accuracy ?? "—"}
    on {metrics.images} images ({metrics.epochs} epochs, {metrics.generated_at}).
  </p>
{/if}
<pre class="out" bind:this={logEl} on:scroll={onLogScroll}>{status.log || "No training run yet."}</pre>
<p class="msg">{message}</p>
