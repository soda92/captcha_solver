<script>
  export let output = "No run yet.";
  export let message = "";
  export let busy = false;
  export let onEvaluate = () => {};
  export let onCalibrate = () => {};
  export let onPipeline = () => {};
</script>

<p class="hint">
  Evaluation runs the click solver on every confirmed click sample (point error ≤15 px,
  order included). Calibration sweeps confidence thresholds and stores the best one in
  <code>clickcaptcha/calibration.json</code>; the solver uses it when
  <code>--min-confidence</code> is not given. The YOLO pipeline evaluation runs the
  detector + template matcher end-to-end on the deterministic validation split.
</p>
<div class="toolbar">
  <button class="primary" on:click={onEvaluate} disabled={busy}>Evaluate dataset</button>
  <button class="secondary" on:click={onCalibrate} disabled={busy}>Calibrate threshold</button>
  <button class="secondary" on:click={onPipeline} disabled={busy}>Evaluate YOLO pipeline (val)</button>
</div>
<pre class="out">{output}</pre>
<p class="msg">{message}</p>
