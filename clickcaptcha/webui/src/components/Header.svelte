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

  function tabHref(nextTab) {
    const params = new URLSearchParams();
    if (provider) params.set("provider", provider);
    params.set("tab", nextTab);
    return `?${params.toString()}`;
  }

  function handleTabClick(event, nextTab) {
    if (event.defaultPrevented) return;
    if (
      event.button !== 0 ||
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey
    ) {
      return; // let browser open a new tab/window for modified clicks
    }
    event.preventDefault();
    dispatch("select", nextTab);
  }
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
    <a
      href={tabHref("label")}
      class:active={tab === "label"}
      aria-current={tab === "label" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "label")}
    >Label</a>
    <a
      href={tabHref("review")}
      class:active={tab === "review"}
      aria-current={tab === "review" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "review")}
    >Review</a>
    <a
      href={tabHref("gallery")}
      class:active={tab === "gallery"}
      aria-current={tab === "gallery" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "gallery")}
    >Gallery</a>
    <a
      href={tabHref("eval")}
      class:active={tab === "eval"}
      aria-current={tab === "eval" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "eval")}
    >Evaluate</a>
    <a
      href={tabHref("train")}
      class:active={tab === "train"}
      aria-current={tab === "train" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "train")}
    >Train</a>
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
