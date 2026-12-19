<script>
  import { onDestroy, onMount, tick } from "svelte";

  import { api } from "../lib/api.ts";
  import { t as i18nT } from "../lib/i18n.ts";
  import { pushToast } from "../lib/toasts.ts";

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
  let comparisons = [];
  let dataset = null;
  let selectedComparison = 0;
  $: tr = $i18nT;
  $: currentComparison = comparisons[selectedComparison] || comparisons[0] || null;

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
      if (!next.running && changed) {
        await Promise.all([refreshMetrics(), refreshComparisons()]);
      }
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

  async function refreshComparisons() {
    try {
      const data = await api("/api/train/comparisons");
      comparisons = data.comparisons || [];
      dataset = data.dataset || null;
      if (selectedComparison >= comparisons.length) selectedComparison = 0;
    } catch (_) {
      /* 暂无对比结果 */
    }
  }

  function fmtPct(value) {
    return value === null || value === undefined
      ? "—"
      : `${(Number(value) * 100).toFixed(1)}%`;
  }

  async function copyLog() {
    if (!status.log) return;
    try {
      await navigator.clipboard.writeText(status.log);
      pushToast(tr("train.logCopied"), "ok");
    } catch (_) {
      pushToast(tr("train.logCopyFailed"), "error");
    }
  }

  function downloadLog() {
    if (!status.log) return;
    const blob = new Blob([status.log], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "training-log.txt";
    link.click();
    URL.revokeObjectURL(url);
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
      if (isCompare) await refreshComparisons();
      await refresh();
    } catch (error) {
      message = String(error.message || error);
      pushToast(tr("toast.trainError", { error: message }), "error", 5000);
    }
  }

  async function stop() {
    try {
      await api("/api/train/stop", {});
      pushToast(tr("train.stop"), "info");
      await refresh();
    } catch (error) {
      message = String(error.message || error);
      pushToast(tr("toast.actionFailed", { error: message }), "error", 5000);
    }
  }

  onMount(() => {
    void refresh();
    void refreshMetrics();
    void refreshComparisons();
    timer = setInterval(() => {
      if (document.visibilityState === "visible") void refresh();
    }, 1500);
  });
  onDestroy(() => clearInterval(timer));
</script>

<p class="hint">{tr("train.intro")}</p>

<div class="toolbar">
  <label class="hint">
    {tr("train.steps")}
    <input id="train-steps" name="steps" type="text" bind:value={steps} style="width:90px" />
  </label>
  <span class="hint">{tr("train.stepsHint")}</span>
  {#if status.running}
    <span class="status">
      {tr("train.running", { seconds: status.seconds })}{#if progress}
        · {tr("train.epochProgress", { done: progress.done, total: progress.total, pct: progress.pct })}{#if eta}
        · {tr("train.eta", { minutes: Math.ceil(eta / 60) })}{/if}
      {/if}
    </span>
  {:else if status.returncode !== null}
    <span class="status">{tr("train.exited", { code: status.returncode })}</span>
  {/if}
  {#if status.running}
    <button class="secondary" on:click={stop}>{tr("train.stop")}</button>
  {/if}
</div>
{#if status.mode}
  <p class="hint">
    {tr("train.job", { mode: status.mode })}
    {#if status.config?.arches}· {tr("train.arches")} <code>{status.config.arches}</code>{/if}
    {#if status.config?.lr}· {tr("train.lr")} {status.config.lr}{/if}
    {#if status.config?.warmup_epochs !== undefined}· {tr("train.warmup")} {status.config.warmup_epochs}{/if}
    {#if status.config?.dropout !== undefined}· {tr("train.dropout")} {status.config.dropout}{/if}
    {#if status.config?.augment}· {tr("train.augment")}{/if}
  </p>
{/if}
{#if dataset}
  <p class="hint">{tr("train.datasetContext", dataset)}</p>
{/if}

<div class="train-grid">
  <section class="train-card">
    <h3>{tr("train.voneTitle")} <span class="tag">VONE</span></h3>
    <p class="hint">
      {tr("train.voneDesc")}
    </p>
    <div class="toolbar">
      <button class="primary" on:click={() => start("vone")} disabled={status.running}>
        {tr("train.trainVone")}
      </button>
      <button
        class="secondary"
        on:click={() => start("compare_vone")}
        disabled={status.running}
      >
        {tr("train.compareVone")}
      </button>
    </div>
    <div class="toolbar">
      <label class="hint">
        {tr("train.arches")}
        <select id="train-compare-arches" name="compare-arches" bind:value={compareArches}>
          <option value="crnn,bilstm">{tr("train.arch.crnnBilstm")}</option>
          <option value="crnn_conv">{tr("train.arch.crnnConv")}</option>
          <option value="crnn">{tr("train.arch.crnnLinear")}</option>
          <option value="gru">{tr("train.arch.gru")}</option>
          <option value="crnn_conv,crnn">{tr("train.arch.crnnConvLinear")}</option>
          <option value="crnn_conv,bilstm">{tr("train.arch.crnnConvBilstm")}</option>
          <option value="gru,crnn_conv">{tr("train.arch.gruCrnnConv")}</option>
          <option value="crnn_conv,crnn,bilstm,gru">{tr("train.arch.all")}</option>
        </select>
      </label>
      <label class="hint">
        {tr("train.seeds")}
        <input
          id="train-compare-seeds"
          name="compare-seeds"
          type="text"
          bind:value={compareSeeds}
          style="width:70px"
        />
      </label>
      <label class="hint">
        {tr("train.epochs")}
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
        {tr("train.lr")}
        <input
          id="train-compare-lr"
          name="compare-lr"
          type="text"
          bind:value={compareLr}
          style="width:75px"
        />
      </label>
      <label class="hint">
        {tr("train.warmup")}
        <input
          id="train-compare-warmup"
          name="compare-warmup"
          type="text"
          bind:value={compareWarmup}
          style="width:60px"
        />
      </label>
      <label class="hint">
        {tr("train.dropout")}
        <input
          id="train-compare-dropout"
          name="compare-dropout"
          type="text"
          bind:value={compareDropout}
          style="width:60px"
        />
      </label>
      <label class="hint">
        {tr("train.schedule")}
        <select
          id="train-compare-schedule"
          name="compare-schedule"
          bind:value={compareSchedule}
        >
          <option value="constant">{tr("train.scheduleConstant")}</option>
          <option value="cosine">{tr("train.scheduleCosine")}</option>
        </select>
      </label>
      <label class="hint">
        <input
          id="train-compare-augment"
          name="compare-augment"
          type="checkbox"
          bind:checked={compareAugment}
        />
        {tr("train.augment")}
      </label>
    </div>
    <div class="toolbar">
      <label class="hint">
        {tr("train.splitSeeds")}
        <input
          id="train-compare-split-seeds"
          name="compare-split-seeds"
          type="text"
          placeholder={tr("train.useSeeds")}
          bind:value={compareSplitSeeds}
          style="width:90px"
        />
      </label>
      <label class="hint">
        {tr("train.initSeeds")}
        <input
          id="train-compare-init-seeds"
          name="compare-init-seeds"
          type="text"
          placeholder={tr("train.useSeeds")}
          bind:value={compareInitSeeds}
          style="width:90px"
        />
      </label>
      <span class="hint">
        {tr("train.gridHint")}
      </span>
    </div>
    <p class="hint">
      {tr("train.compareDesc")}
    </p>
  </section>

  <section class="train-card">
    <h3>{tr("train.trustTitle")} <span class="tag">aTrust</span></h3>
    <p class="hint">
      {tr("train.trustDesc")}
    </p>
    <div class="toolbar">
      <button class="secondary" on:click={() => start("synthetic")} disabled={status.running}>
        {tr("train.pretrain")}
      </button>
      <button class="secondary" on:click={() => start("finetune")} disabled={status.running}>
        {tr("train.finetune")}
      </button>
      <button class="secondary" on:click={() => start("detector")} disabled={status.running}>
        {tr("train.detector")}
      </button>
    </div>
    <ul class="hint train-outputs">
      <li>{tr("train.pretrainOut")}</li>
      <li>{tr("train.finetuneOut")}</li>
      <li>{tr("train.detectorOut")}</li>
    </ul>
  </section>
</div>

<details class="train-help">
  <summary>{tr("train.helpSummary")}</summary>
  <table>
    <thead>
      <tr><th>{tr("train.colButton")}</th><th>{tr("train.colFor")}</th><th>{tr("train.colData")}</th><th>{tr("train.colOutput")}</th></tr>
    </thead>
    <tbody>
      <tr>
        <td>{tr("train.trainVone")}</td><td>VONE</td>
        <td>{tr("train.rowVoneData")}</td><td><code>vone.pth</code></td>
      </tr>
      <tr>
        <td>{tr("train.compareVone")}</td><td>VONE</td>
        <td>{tr("train.rowCompareData")}</td>
        <td><code>compare-*/comparison.json</code></td>
      </tr>
      <tr>
        <td>{tr("train.pretrain")}</td><td>{tr("train.rowTrustClick")}</td>
        <td>{tr("train.rowPretrainData")}</td><td><code>embedder.pt</code></td>
      </tr>
      <tr>
        <td>{tr("train.finetune")}</td><td>{tr("train.rowTrustClick")}</td>
        <td>{tr("train.rowFinetuneData")}</td>
        <td><code>embedder_ft.pt</code></td>
      </tr>
      <tr>
        <td>{tr("train.detector")}</td><td>{tr("train.rowTrustClick")}</td>
        <td>{tr("train.rowDetectorData")}</td><td><code>detector.pt</code></td>
      </tr>
    </tbody>
  </table>
  <p class="hint">
    {tr("train.helpNote")}
  </p>
</details>

{#if progress}
  <progress max="100" value={progress.pct}></progress>
{/if}
{#if metrics && metrics.images}
  <p class="hint">
    {tr("train.lastRun", {
      exact: metrics.exact,
      char: metrics.char_accuracy,
      beamExact: metrics.beam_exact ?? "—",
      beamChar: metrics.beam_char_accuracy ?? "—",
      images: metrics.images,
      epochs: metrics.epochs,
      generated: metrics.generated_at,
    })}
  </p>
{/if}
{#if currentComparison}
  <section class="train-results">
    <div class="toolbar">
      <h3>{tr("train.comparisonTitle")}</h3>
      {#if comparisons.length > 1}
        <select bind:value={selectedComparison}>
          {#each comparisons as item, index}
            <option value={index}>{item.name}</option>
          {/each}
        </select>
      {/if}
      <span class="status">{currentComparison.generated_at}</span>
    </div>
    <p class="hint">
      {tr("train.comparisonMeta", {
        epochs: currentComparison.config?.epochs ?? "—",
        lr: currentComparison.config?.lr ?? "—",
        warmup: currentComparison.config?.warmup_epochs ?? 0,
        dropout: currentComparison.config?.dropout ?? 0,
      })}
      {#if currentComparison.config?.arches}
        · {currentComparison.config.arches}
      {/if}
    </p>
    <div class="table-wrap">
      <table class="result-table">
        <thead>
          <tr>
            <th>{tr("train.colArch")}</th>
            <th>{tr("train.colSplitInit")}</th>
            <th>{tr("train.colExact")}</th>
            <th>{tr("train.colChar")}</th>
            <th>{tr("train.colBeamExact")}</th>
            <th>{tr("train.colBeamChar")}</th>
            <th>{tr("train.colParams")}</th>
            <th>{tr("train.colCollapsed")}</th>
          </tr>
        </thead>
        <tbody>
          {#each currentComparison.rows || [] as row}
            <tr class:collapsed={row.collapsed}>
              <td>{row.arch}</td>
              <td>{row.split_seed ?? row.seed ?? "?"} / {row.init_seed ?? "?"}</td>
              <td>{fmtPct(row.exact)}</td>
              <td>{fmtPct(row.char_accuracy)}</td>
              <td>{fmtPct(row.beam_exact)}</td>
              <td>{fmtPct(row.beam_char_accuracy)}</td>
              <td>{row.params ?? "—"}</td>
              <td>{row.collapsed ? tr("train.collapsedTag") : "—"}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
    {#if currentComparison.summary}
      <p class="hint result-summary">
        {#each Object.entries(currentComparison.summary) as [arch, item]}
          {tr("train.comparisonSummary", {
            arch,
            exact: fmtPct(item.beam_exact_mean),
            char: fmtPct(item.beam_char_mean),
            collapsed: item.collapsed_runs ?? 0,
            runs: item.runs ?? 0,
          })}{#if arch !== Object.keys(currentComparison.summary).at(-1)} · {/if}
        {/each}
      </p>
    {/if}
  </section>
{/if}
<div class="toolbar log-toolbar">
  <button class="secondary" on:click={copyLog} disabled={!status.log}>{tr("train.copyLog")}</button>
  <button class="secondary" on:click={downloadLog} disabled={!status.log}>{tr("train.downloadLog")}</button>
</div>
<pre class="out" bind:this={logEl} on:scroll={onLogScroll}>{status.log || tr("train.noRun")}</pre>
<p class="msg">{message}</p>
