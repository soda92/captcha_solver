<script>
  import { createEventDispatcher } from "svelte";

  export let stats = {};
  export let tab = "label";
  export let theme = "dark";
  export let providers = [];
  export let provider = "";
  export let paused = false;
  export let cooldown = 0;
  export let session = { count: 0, perMinute: 0 };
  const dispatch = createEventDispatcher();

  $: fetchText = stats.fetch && stats.fetch.max
    ? `fetched ${stats.fetch.count || 0}/${stats.fetch.max} today`
    : `fetched ${(stats.fetch && stats.fetch.count) || 0} today`;
  $: pacing = paused
    ? "fetch paused"
    : cooldown > 0
      ? `next fetch ${cooldown}s`
      : "";
  $: calibrationText = stats.calibration
    ? ` · threshold ${stats.calibration.threshold}`
    : "";
</script>

<header>
  <h1>CAPTCHA labeler</h1>
  {#if providers.length > 1}
    <select
      id="provider"
      name="provider"
      class="theme"
      value={provider}
      title="Provider"
      on:change={(event) => dispatch("provider", event.target.value)}
    >
      {#each providers as item}
        <option value={item.provider}>{item.provider} · {item.mode}</option>
      {/each}
    </select>
  {/if}
  <span class="stats">
    queue {stats.queue} · labeled {stats.labeled_click} click/{stats.labeled_text} text ·
    {fetchText} · {stats.interval}s · prefetch {stats.prefetch}{calibrationText}
    {#if pacing} · {pacing}{/if}
    {#if session.count} · session {session.count} ({session.perMinute}/min){/if}
  </span>
  <nav>
    <button class:active={tab === "label"} on:click={() => dispatch("select", "label")}>Label</button>
    <button class:active={tab === "review"} on:click={() => dispatch("select", "review")}>Review</button>
    <button class:active={tab === "gallery"} on:click={() => dispatch("select", "gallery")}>Gallery</button>
    <button class:active={tab === "eval"} on:click={() => dispatch("select", "eval")}>Evaluate</button>
    <button class:active={tab === "train"} on:click={() => dispatch("select", "train")}>Train</button>
    <button
      class="theme"
      title={paused ? "Resume automatic fetching" : "Pause automatic fetching"}
      on:click={() => dispatch("toggleFetch")}
    >
      {paused ? "Resume fetching" : "Stop fetching"}
    </button>
    <button class="theme" title="Keyboard help (?)" on:click={() => dispatch("help")}>?</button>
    <select
      id="theme"
      name="theme"
      class="theme"
      title="Theme"
      value={theme}
      on:change={(event) => dispatch("theme", event.target.value)}
    >
      <option value="auto">Auto</option>
      <option value="dark">Dark</option>
      <option value="light">Light</option>
    </select>
  </nav>
</header>
