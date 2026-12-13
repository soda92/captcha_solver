<script>
  import { createEventDispatcher } from "svelte";

  export let stats = {};
  export let tab = "label";
  export let theme = "dark";
  const dispatch = createEventDispatcher();

  $: fetchText = stats.fetch && stats.fetch.max
    ? `fetched ${stats.fetch.count || 0}/${stats.fetch.max} today`
    : `fetched ${(stats.fetch && stats.fetch.count) || 0} today`;
  $: calibrationText = stats.calibration
    ? ` · threshold ${stats.calibration.threshold}`
    : "";
</script>

<header>
  <h1>CAPTCHA labeler</h1>
  <span class="stats">
    queue {stats.queue} · labeled {stats.labeled_click} click/{stats.labeled_text} text ·
    {fetchText} · {stats.interval}s · prefetch {stats.prefetch}{calibrationText}
  </span>
  <nav>
    <button class:active={tab === "label"} on:click={() => dispatch("select", "label")}>Label</button>
    <button class:active={tab === "review"} on:click={() => dispatch("select", "review")}>Review</button>
    <button class:active={tab === "eval"} on:click={() => dispatch("select", "eval")}>Evaluate</button>
    <button class:active={tab === "train"} on:click={() => dispatch("select", "train")}>Train</button>
    <button
      class="theme"
      title="Switch theme"
      on:click={() => dispatch("theme", theme === "dark" ? "light" : "dark")}
    >
      {theme === "dark" ? "Light" : "Dark"}
    </button>
  </nav>
</header>
