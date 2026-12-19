<script>
  import { onMount } from "svelte";

  import { api } from "../lib/api.ts";
  import { t as i18nT } from "../lib/i18n.ts";

  export let provider = "";

  let models = [];
  let dataset = null;
  let atrust = null;
  let loading = false;
  let evaluatingModel = "";
  let error = "";
  let archFilter = "all";
  $: tr = $i18nT;
  $: arches = [...new Set(models.map((model) => model.arch))].sort();
  $: shown = models.filter(
    (model) => archFilter === "all" || model.arch === archFilter,
  );
  $: production = models.find((model) => model.is_production) || null;
  $: best =
    models
      .filter((model) => model.beam_exact !== null && model.beam_exact !== undefined)
      .slice()
      .sort((a, b) => Number(b.beam_exact) - Number(a.beam_exact))[0] || null;

  function pct(value) {
    if (value === null || value === undefined) return "—";
    return `${(Number(value) * 100).toFixed(1)}%`;
  }

  function mb(value) {
    return value ? `${(Number(value) / 1048576).toFixed(2)} MB` : "—";
  }

  function shortTime(value) {
    if (!value) return "—";
    const text = String(value);
    const match = text.match(/^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/);
    return match ? `${match[1]} ${match[2]}` : text;
  }

  function archLabel(arch) {
    const map = {
      bilstm: "train.arch.crnnBilstm",
      crnn: "train.arch.crnnLinear",
      crnn_conv: "train.arch.crnnConv",
      gru: "train.arch.gru",
    };
    return tr(map[arch] || arch);
  }

  async function load() {
    loading = true;
    error = "";
    try {
      const [voneData, clickData] = await Promise.all([
        api("/api/vone/models"),
        api("/api/atrust/models"),
      ]);
      models = voneData.models || [];
      dataset = voneData.dataset || null;
      atrust = clickData;
    } catch (err) {
      error = tr("models.loadFailed", { error: String(err.message || err) });
    } finally {
      loading = false;
    }
  }

  async function evaluateAtrustModel(modelId) {
    if (evaluatingModel) return;
    evaluatingModel = modelId;
    error = "";
    try {
      const data = await api("/api/atrust/models/evaluate", { model: modelId });
      if (atrust && data.models) {
        atrust = { ...atrust, models: data.models };
      }
    } catch (err) {
      error = tr("models.evalFailed", { error: String(err.message || err) });
    } finally {
      evaluatingModel = "";
    }
  }

  onMount(() => {
    void load();
  });
</script>

<p class="hint">{provider === "atrust" ? tr("models.atrustHint") : tr("models.hint")}</p>
{#if provider !== "atrust"}
{#if dataset?.labeled}
  <p class="hint">
    {tr("models.datasetContext", {
      labeled: dataset.labeled,
      verified: dataset.verified ?? 0,
    })}
  </p>
{/if}
{#if production || best}
  <div class="vone-stats">
    {#if production}
      <div class="vone-stat">
        <span>{tr("models.production")} · {archLabel(production.arch)}</span>
        <strong>{pct(production.beam_exact)}</strong>
        <span>{production.name} · {pct(production.beam_char_accuracy)}</span>
      </div>
    {/if}
    {#if best}
      <div class="vone-stat">
        <span>{tr("models.best")}</span>
        <strong>{pct(best.beam_exact)}</strong>
        <span>{best.name}</span>
      </div>
    {/if}
    <div class="vone-stat">
      <span>{tr("models.count", { count: models.length })}</span>
      <strong>{shown.length}</strong>
      <span>{tr("models.warning")}</span>
    </div>
  </div>
{/if}
<div class="toolbar">
  <label class="hint">
    {tr("models.filters.arch")}
    <select id="models-arch-filter" name="models-arch-filter" bind:value={archFilter}>
      <option value="all">{tr("models.filters.all")}</option>
      {#each arches as arch}
        <option value={arch}>{archLabel(arch)}</option>
      {/each}
    </select>
  </label>
  <button class="secondary" on:click={load} disabled={loading}>
    {loading ? tr("common.loading") : tr("models.refresh")}
  </button>
  <span class="status">{shown.length} / {models.length}</span>
</div>
{#if error}
  <p class="msg">{error}</p>
{/if}
{#if loading && !models.length}
  <p class="hint">{tr("models.loading")}</p>
{:else if !loading && !models.length}
  <p class="empty">{tr("models.empty")}</p>
{:else}
  <p class="hint warn">{tr("models.warning")}</p>
  <div class="gallery-grid size-medium">
    {#each shown as model (model.id)}
      <article class="gallery-card model-card" class:production={model.is_production}>
        <div class="model-head">
          <div>
            <strong>{model.name}</strong>
            <span class="tag">{archLabel(model.arch)}</span>
            {#if model.is_production}
              <span class="tag ok-tag">{tr("models.production")}</span>
            {/if}
          </div>
          <span class="tag">{model.group}</span>
        </div>
        <div class="model-metrics">
          <div>
            <span>{tr("models.beamExact")}</span>
            <strong>{pct(model.beam_exact)}</strong>
          </div>
          <div>
            <span>{tr("models.beamChar")}</span>
            <strong>{pct(model.beam_char_accuracy)}</strong>
          </div>
          <div>
            <span>{tr("models.exact")}</span>
            <strong>{pct(model.exact)}</strong>
          </div>
          <div>
            <span>{tr("models.char")}</span>
            <strong>{pct(model.char_accuracy)}</strong>
          </div>
        </div>
        <div class="gallery-badges">
          <span class="tag">{tr("models.valImages")}: {model.val_images ?? "—"}</span>
          <span class="tag">{tr("models.splitGroup")}: {model.split_group ?? "—"}</span>
          {#if model.collapsed}
            <span class="tag warn-tag">{tr("models.collapsedTag")}</span>
          {/if}
        </div>
        <p class="hint model-config">
          {tr("train.epochs")} {model.epochs ?? "—"} ·
          {tr("models.bestEpoch")} {model.best_epoch ?? "—"} ·
          {tr("train.lr")} {model.lr ?? "—"} ·
          {tr("train.warmup")} {model.warmup_epochs ?? 0} ·
          {tr("train.dropout")} {model.dropout ?? 0} ·
          {tr("models.checkpoint")} {mb(model.checkpoint_bytes)} ·
          {tr("models.onnx")} {mb(model.onnx_bytes)}
        </p>
        <p class="hint model-meta">
          {tr("models.generated")}: {model.generated_at || "—"}
          {#if model.split_seed !== null && model.split_seed !== undefined}
            · split {model.split_seed} / init {model.init_seed ?? model.split_seed}
          {/if}
        </p>
      </article>
    {/each}
  </div>
{/if}
{/if}

{#if provider !== "vone"}
<section class="atrust-models">
  <h2>{tr("models.atrustTitle")}</h2>
  <p class="hint">{tr("models.atrustHint")}</p>
  {#if atrust?.dataset?.labeled}
    <p class="hint">
      {tr("models.atrustDataset", {
        labeled: atrust.dataset.labeled,
        reviewed: atrust.dataset.reviewed ?? 0,
        usable: atrust.dataset.usable ?? 0,
      })}
    </p>
  {/if}
  {#if atrust}
    <div class="vone-stats">
      <div class="vone-stat">
        <span>{tr("models.atrustDetectors")}</span>
        <strong>{atrust.models?.length ?? 0}</strong>
        <span>{tr("models.atrustDefault", {
          name: atrust.models?.find((item) => item.is_default)?.name || "—",
        })}</span>
      </div>
      <div class="vone-stat">
        <span>{tr("models.background")}</span>
        <strong>{atrust.background?.templates ?? 0}</strong>
        <span>
          {atrust.background?.present
            ? tr("models.backgroundDetail", {
                counts: (atrust.background.counts || []).join(" / ") || "—",
                size: mb(atrust.background.checkpoint_bytes),
              })
            : tr("models.notFound")}
        </span>
      </div>
      <div class="vone-stat">
        <span>{tr("models.embedder")}</span>
        <strong>{atrust.embedder?.name || "—"}</strong>
        <span>
          {atrust.embedder?.present
            ? tr("models.embedderDetail", {
                point: pct(atrust.embedder.metrics?.model_point_accuracy),
                exact: pct(atrust.embedder.metrics?.model_exact),
                size: mb(atrust.embedder.checkpoint_bytes),
              })
            : tr("models.notFound")}
        </span>
      </div>
    </div>
    {#if atrust.models?.length}
      <div class="gallery-grid size-medium">
        {#each atrust.models as model (model.id)}
          <article class="gallery-card model-card" class:production={model.is_default}>
            <div class="model-head">
              <div>
                <strong>{model.name}</strong>
                {#if model.is_default}
                  <span class="tag ok-tag">{tr("models.defaultModel")}</span>
                {:else}
                  <span class="tag">{tr("models.experimentalModel")}</span>
                {/if}
              </div>
              <span class="tag">YOLO</span>
            </div>
            {#if model.evaluation}
              <div class="model-metrics">
                <div>
                  <span>{tr("models.detectorRecall")}</span>
                  <strong>{pct(model.evaluation.detector_recall)}</strong>
                </div>
                <div>
                  <span>{tr("models.exactSix")}</span>
                  <strong>{pct(model.evaluation.exact_six_rate)}</strong>
                </div>
                <div>
                  <span>{tr("models.pointAccuracy")}</span>
                  <strong>{pct(model.evaluation.point_accuracy)}</strong>
                </div>
                <div>
                  <span>{tr("models.exactClick")}</span>
                  <strong>{pct(model.evaluation.exact_rate)}</strong>
                </div>
              </div>
              <p class="hint model-meta">
                {tr("models.evalSummary", {
                  images: model.evaluation.val_images,
                  error: model.evaluation.median_error_px ?? "—",
                  at: shortTime(model.evaluation.evaluated_at),
                })}
              </p>
            {:else}
              <div class="model-metrics">
                <div>
                  <span>{tr("models.checkpoint")}</span>
                  <strong>{mb(model.checkpoint_bytes)}</strong>
                </div>
                <div>
                  <span>{tr("models.generated")}</span>
                  <strong>{shortTime(model.generated_at)}</strong>
                </div>
              </div>
              <p class="hint model-meta">{tr("models.notEvaluated")}</p>
            {/if}
            <div class="toolbar">
              <button
                class="secondary"
                on:click={() => evaluateAtrustModel(model.id)}
                disabled={Boolean(evaluatingModel)}
              >
                {evaluatingModel === model.id
                  ? tr("models.evaluating")
                  : tr("models.runEval")}
              </button>
              <span class="hint">{tr("models.selectInLabel")}</span>
            </div>
          </article>
        {/each}
      </div>
    {:else}
      <p class="empty">{tr("models.atrustEmpty")}</p>
    {/if}
  {/if}
</section>
{/if}
