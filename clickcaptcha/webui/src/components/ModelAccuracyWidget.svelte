<script>
  import { t as i18nT } from "../lib/i18n.ts";

  export let modelAccuracy = null;
  $: tr = $i18nT;

  function pct(value) {
    if (value === null || value === undefined) return "—";
    return `${(Number(value) * 100).toFixed(1)}%`;
  }
</script>

{#if modelAccuracy}
  <div
    class="model-accuracy-widget"
    title={tr("gallery.modelAcceptedDetail", {
      accepted: modelAccuracy.accepted,
      total: modelAccuracy.assisted,
    })}
  >
    <div class="model-accuracy-head">
      <span>{tr("label.modelAccuracy")}</span>
      <strong>
        {modelAccuracy.rate != null
          ? `${(Number(modelAccuracy.rate) * 100).toFixed(1)}%`
          : "—"}
      </strong>
    </div>
    <div class="model-accuracy-bar" aria-hidden="true">
      <span
        style={`width:${modelAccuracy.assisted
          ? Math.round(Number(modelAccuracy.rate) * 100)
          : 0}%`}
      ></span>
    </div>
    <div class="model-accuracy-counts">
      <span class="ok">{tr("gallery.outcomeAccepted")} {modelAccuracy.accepted}</span>
      <span class="warn">{tr("gallery.outcomeEdited")} {modelAccuracy.edited}</span>
      <span class="muted">{tr("gallery.modelManual")} {modelAccuracy.manual}</span>
    </div>
    {#if modelAccuracy.points?.length}
      <div class="point-accuracy-list">
        {#each modelAccuracy.points as point}
          <div
            class="point-accuracy-row"
            title={tr("gallery.modelPointDetail", {
              order: point.order,
              accepted: point.accepted,
              total: point.total,
            })}
          >
            <span class="point-accuracy-label">#{point.order}</span>
            <span class="point-accuracy-bar" aria-hidden="true">
              <span
                style={`width:${point.total
                  ? Math.round(Number(point.rate) * 100)
                  : 0}%`}
              ></span>
            </span>
            <strong>{pct(point.rate)}</strong>
            <span class="point-accuracy-frac">{point.accepted}/{point.total}</span>
          </div>
        {/each}
      </div>
    {/if}
  </div>
{/if}
