<script>
  export let output = "No run yet.";
  export let message = "";
  export let busy = false;
  export let onEvaluate = () => {};
  export let onCalibrate = () => {};
</script>

<p class="hint">
  Evaluation runs the click solver on every confirmed click sample (point error ≤15 px,
  order included). Calibration sweeps confidence thresholds and stores the best one in
  <code>clickcaptcha/calibration.json</code>; the solver uses it when
  <code>--min-confidence</code> is not given.
</p>
<div class="toolbar">
  <button class="primary" on:click={onEvaluate} disabled={busy}>Evaluate dataset</button>
  <button class="secondary" on:click={onCalibrate} disabled={busy}>Calibrate threshold</button>
</div>
<pre class="out">{output}</pre>
<p class="msg">{message}</p>
