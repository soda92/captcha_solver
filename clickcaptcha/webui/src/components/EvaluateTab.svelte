<script>
  import { t as i18nT } from "../lib/i18n.ts";

  export let output = "";
  export let message = "";
  export let busy = false;
  export let onEvaluate = () => {};
  export let onCalibrate = () => {};
  export let onPipeline = () => {};
  $: tr = $i18nT;
</script>

<p class="hint">
  {tr("eval.description")}
</p>
<div class="toolbar">
  <button class="primary" on:click={onEvaluate} disabled={busy}>{tr("eval.runDataset")}</button>
  <button class="secondary" on:click={onCalibrate} disabled={busy}>{tr("eval.calibrate")}</button>
  <button class="secondary" on:click={onPipeline} disabled={busy}>{tr("eval.runPipeline")}</button>
</div>
<pre class="out">{output || tr("msg.noRunYet")}</pre>
<p class="msg">{message}</p>
