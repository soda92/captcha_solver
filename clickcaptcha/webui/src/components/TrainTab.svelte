<script>
  import { onDestroy, onMount, tick } from "svelte";

  import { api } from "../lib/api.ts";

  function storedSteps() {
    try {
      const value = Number(localStorage.getItem("captcha.trainer.steps"));
      if (Number.isFinite(value) && value > 0) return value;
    } catch (_) {
      /* 存储不可用 */
    }
    return 800;
  }

  function loadPref(key, fallback) {
    try {
      const value = localStorage.getItem("captcha.trainer." + key);
      if (value !== null && value !== "") return value;
    } catch (_) {
      /* 存储不可用 */
    }
    return fallback;
  }

  let steps = storedSteps();
  let compareArches = loadPref("compare_arches", "crnn,bilstm");
  let compareSeeds = loadPref("compare_seeds", "0,1");
  let compareEpochs = Number(loadPref("compare_epochs", "150")) || 150;
  let compareLr = loadPref("compare_lr", "0.001");
  let compareWarmup = loadPref("compare_warmup", "0");
  let compareDropout = loadPref("compare_dropout", "0");
  let compareSchedule = loadPref("compare_schedule", "constant");
  let compareAugment = loadPref("compare_augment", "false") === "true";
  let compareSplitSeeds = loadPref("compare_split_seeds", "");
  let compareInitSeeds = loadPref("compare_init_seeds", "");
  let status = { running: false, log: "", returncode: null, seconds: 0, mode: "", config: {} };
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
      /* 暂无指标 */
    }
  }

  async function start(selectedMode) {
    mode = selectedMode;
    message = "";
    try {
      localStorage.setItem("captcha.trainer.steps", String(steps));
    } catch (_) {
      /* 存储不可用 */
    }
    const isCompare = selectedMode === "compare_vone";
    const payload = {
      mode: selectedMode,
      steps: isCompare ? Number(compareEpochs) || 150 : Number(steps) || 800,
      batch: selectedMode === "vone" || isCompare ? 16 : 32,
    };
    if (isCompare) {
      payload.arches = compareArches;
      payload.seeds = compareSeeds;
      payload.lr = Number(compareLr) || 0.001;
      payload.warmup_epochs = Number(compareWarmup) || 0;
      payload.dropout = Number(compareDropout) || 0;
      payload.lr_schedule = compareSchedule;
      payload.augment = Boolean(compareAugment);
      if (String(compareSplitSeeds).trim()) payload.split_seeds = compareSplitSeeds;
      if (String(compareInitSeeds).trim()) payload.init_seeds = compareInitSeeds;
      try {
        localStorage.setItem("captcha.trainer.compare_arches", compareArches);
        localStorage.setItem("captcha.trainer.compare_seeds", compareSeeds);
        localStorage.setItem("captcha.trainer.compare_epochs", String(compareEpochs));
        localStorage.setItem("captcha.trainer.compare_lr", compareLr);
        localStorage.setItem("captcha.trainer.compare_warmup", compareWarmup);
        localStorage.setItem("captcha.trainer.compare_dropout", compareDropout);
        localStorage.setItem("captcha.trainer.compare_schedule", compareSchedule);
        localStorage.setItem("captcha.trainer.compare_augment", String(compareAugment));
        localStorage.setItem(
          "captcha.trainer.compare_split_seeds",
          compareSplitSeeds,
        );
        localStorage.setItem("captcha.trainer.compare_init_seeds", compareInitSeeds);
      } catch (_) {
        /* 存储不可用 */
      }
    }
    try {
      await api("/api/train", payload);
      stick = true;
      await refresh();
    } catch (error) {
      message = String(error.message || error);
    }
  }

  async function stop() {
    try {
      await api("/api/train/stop", {});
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
  Training is global, not tied to the selected provider. The jobs train
  <strong>two different solvers</strong>; only <strong>Train VONE</strong> and
  <strong>Compare VONE</strong> affect VONE.
</p>

<div class="toolbar">
  <label class="hint">
    steps
    <input id="train-steps" name="steps" type="text" bind:value={steps} style="width:90px" />
  </label>
  <span class="hint">epochs for VONE / compare · steps for the click jobs</span>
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
  {#if status.running}
    <button class="secondary" on:click={stop}>Stop training</button>
  {/if}
</div>
{#if status.mode}
  <p class="hint">
    Job: <code>{status.mode}</code>
    {#if status.config?.arches}· arches <code>{status.config.arches}</code>{/if}
    {#if status.config?.lr}· lr {status.config.lr}{/if}
    {#if status.config?.warmup_epochs !== undefined}· warmup {status.config.warmup_epochs}{/if}
    {#if status.config?.dropout !== undefined}· dropout {status.config.dropout}{/if}
    {#if status.config?.augment}· augment{/if}
  </p>
{/if}

<div class="train-grid">
  <section class="train-card">
    <h3>VONE text solver <span class="tag">VONE</span></h3>
    <p class="hint">
      Trains the 4-character text CRNN on the VONE sample store. This is the
      model used by the VONE Label/Review tabs and the accuracy panel.
      “steps” = epochs. Writes <code>clickcaptcha/models/vone.pth</code> plus a
      metrics JSON; the previous model is kept as <code>vone.prev.pth</code>.
    </p>
    <div class="toolbar">
      <button class="primary" on:click={() => start("vone")} disabled={status.running}>
        Train VONE (text)
      </button>
      <button
        class="secondary"
        on:click={() => start("compare_vone")}
        disabled={status.running}
      >
        Compare VONE
      </button>
    </div>
    <div class="toolbar">
      <label class="hint">
        arches
        <select id="train-compare-arches" name="compare-arches" bind:value={compareArches}>
          <option value="crnn,bilstm">CRNN + BiLSTM</option>
          <option value="crnn_conv">CRNN Conv1d</option>
          <option value="crnn">CRNN linear</option>
          <option value="gru">GRU</option>
          <option value="crnn_conv,crnn">CRNN Conv1d + linear</option>
          <option value="crnn_conv,bilstm">CRNN Conv1d + BiLSTM</option>
          <option value="gru,crnn_conv">GRU + CRNN Conv1d</option>
          <option value="crnn_conv,crnn,bilstm,gru">All architectures</option>
        </select>
      </label>
      <label class="hint">
        seeds
        <input
          id="train-compare-seeds"
          name="compare-seeds"
          type="text"
          bind:value={compareSeeds}
          style="width:70px"
        />
      </label>
      <label class="hint">
        epochs
        <input
          id="train-compare-epochs"
          name="compare-epochs"
          type="text"
          bind:value={compareEpochs}
          style="width:70px"
        />
      </label>
    </div>
    <div class="toolbar">
      <label class="hint">
        lr
        <input
          id="train-compare-lr"
          name="compare-lr"
          type="text"
          bind:value={compareLr}
          style="width:75px"
        />
      </label>
      <label class="hint">
        warmup
        <input
          id="train-compare-warmup"
          name="compare-warmup"
          type="text"
          bind:value={compareWarmup}
          style="width:60px"
        />
      </label>
      <label class="hint">
        dropout
        <input
          id="train-compare-dropout"
          name="compare-dropout"
          type="text"
          bind:value={compareDropout}
          style="width:60px"
        />
      </label>
      <label class="hint">
        schedule
        <select
          id="train-compare-schedule"
          name="compare-schedule"
          bind:value={compareSchedule}
        >
          <option value="constant">constant</option>
          <option value="cosine">cosine</option>
        </select>
      </label>
      <label class="hint">
        <input
          id="train-compare-augment"
          name="compare-augment"
          type="checkbox"
          bind:checked={compareAugment}
        />
        augment
      </label>
    </div>
    <div class="toolbar">
      <label class="hint">
        split seeds (optional)
        <input
          id="train-compare-split-seeds"
          name="compare-split-seeds"
          type="text"
          placeholder="use seeds"
          bind:value={compareSplitSeeds}
          style="width:90px"
        />
      </label>
      <label class="hint">
        init seeds (optional)
        <input
          id="train-compare-init-seeds"
          name="compare-init-seeds"
          type="text"
          placeholder="use seeds"
          bind:value={compareInitSeeds}
          style="width:90px"
        />
      </label>
      <span class="hint">
        set both for a split × init grid; leaves one blank to reuse <code>seeds</code>
      </span>
    </div>
    <p class="hint">
      Comparison runs the selected architecture(s) and seeds on the verified
      VONE snapshot in <code>datasets/</code>. CRNN + BiLSTM writes
      <code>models/compare-pilot/</code>; other selections write
      <code>models/compare-&lt;arches&gt;/</code>. Production
      <code>vone.pth</code> is untouched.
    </p>
  </section>

  <section class="train-card">
    <h3>aTrust click solver <span class="tag">aTrust</span></h3>
    <p class="hint">
      Trains the click-glyph pipeline for the aTrust “click the characters”
      CAPTCHA. <strong>None of these affect VONE.</strong> Run pretrain before
      fine-tune; the detector is independent.
    </p>
    <div class="toolbar">
      <button class="secondary" on:click={() => start("synthetic")} disabled={status.running}>
        Pretrain (synthetic)
      </button>
      <button class="secondary" on:click={() => start("finetune")} disabled={status.running}>
        Fine-tune on labels
      </button>
      <button class="secondary" on:click={() => start("detector")} disabled={status.running}>
        Train detector
      </button>
    </div>
    <ul class="hint train-outputs">
      <li><strong>Pretrain</strong> — synthetic CJK fonts + photo crops → <code>embedder.pt</code></li>
      <li><strong>Fine-tune</strong> — <code>embedder.pt</code> + your caption↔click pairs → <code>embedder_ft.pt</code> (needs pretrain first)</li>
      <li><strong>Train detector</strong> — synthetic heatmap localizer → <code>detector.pt</code></li>
    </ul>
  </section>
</div>

<details class="train-help">
  <summary>Which button should I use?</summary>
  <table>
    <thead>
      <tr><th>Button</th><th>For</th><th>Data</th><th>Output</th></tr>
    </thead>
    <tbody>
      <tr>
        <td>Train VONE (text)</td><td>VONE</td>
        <td>VONE text sample store</td><td><code>vone.pth</code></td>
      </tr>
      <tr>
        <td>Compare VONE</td><td>VONE</td>
        <td>verified VONE snapshot</td>
        <td><code>compare-*/comparison.json</code></td>
      </tr>
      <tr>
        <td>Pretrain (synthetic)</td><td>aTrust click</td>
        <td>synthetic CJK fonts + photo crops</td><td><code>embedder.pt</code></td>
      </tr>
      <tr>
        <td>Fine-tune on labels</td><td>aTrust click</td>
        <td><code>embedder.pt</code> + your click pairs</td>
        <td><code>embedder_ft.pt</code></td>
      </tr>
      <tr>
        <td>Train detector</td><td>aTrust click</td>
        <td>synthetic heatmaps</td><td><code>detector.pt</code></td>
      </tr>
    </tbody>
  </table>
  <p class="hint">
    After adding VONE labels, run <strong>Train VONE</strong>. The three click
    jobs feed the aTrust Evaluate/Review tools, not the VONE model. Training is
    an experiment console until there are a few hundred labels.
  </p>
</details>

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
