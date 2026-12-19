<script>
  import { createEventDispatcher } from "svelte";

  import { locale, setLocale, t as i18nT } from "../lib/i18n.ts";

  export let stats = {};
  export let tab = "label";
  export let theme = "dark";
  export let providers = [];
  export let provider = "";
  export let paused = false;
  export let cooldown = 0;
  export let session = { count: 0, perMinute: 0 };
  const dispatch = createEventDispatcher();
  $: tr = $i18nT;

  $: fetchText = stats.fetch && stats.fetch.max
    ? tr("header.fetched", {
        count: stats.fetch.count || 0,
        max: stats.fetch.max,
      })
    : tr("header.fetchedUncapped", { count: (stats.fetch && stats.fetch.count) || 0 });
  $: pacing = paused
    ? tr("header.fetchPaused")
    : cooldown > 0
      ? tr("header.nextFetch", { seconds: cooldown })
      : "";
  $: calibrationText = stats.calibration
    ? ` · ${tr("header.threshold", { threshold: stats.calibration.threshold })}`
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

  function changeLocale(event) {
    setLocale(event.target.value);
  }
</script>

<header>
  <h1>{tr("app.title")}</h1>
  {#if providers.length > 1}
    <select
      id="provider"
      name="provider"
      class="theme"
      value={provider}
      title={tr("header.providerTitle")}
      on:change={(event) => dispatch("provider", event.target.value)}
    >
      {#each providers as item}
        <option value={item.provider}>{item.provider} · {item.mode}</option>
      {/each}
    </select>
  {/if}
  <span class="stats">
    {tr("header.queue", { count: stats.queue })} ·
    {tr("header.labeled", {
      click: stats.labeled_click,
      text: stats.labeled_text,
    })} · {fetchText} · {tr("header.interval", { seconds: stats.interval })} ·
    {tr("header.prefetch", { count: stats.prefetch })}{calibrationText}
    {#if pacing} · {pacing}{/if}
    {#if session.count}
      · {tr("header.session", {
        count: session.count,
        rate: session.perMinute,
      })}
    {/if}
  </span>
  <nav>
    <a
      href={tabHref("label")}
      class:active={tab === "label"}
      aria-current={tab === "label" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "label")}
    >{tr("nav.label")}</a>
    <a
      href={tabHref("review")}
      class:active={tab === "review"}
      aria-current={tab === "review" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "review")}
    >{tr("nav.review")}</a>
    <a
      href={tabHref("gallery")}
      class:active={tab === "gallery"}
      aria-current={tab === "gallery" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "gallery")}
    >{tr("nav.gallery")}</a>
    <a
      href={tabHref("models")}
      class:active={tab === "models"}
      aria-current={tab === "models" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "models")}
    >{tr("nav.models")}</a>
    <a
      href={tabHref("eval")}
      class:active={tab === "eval"}
      aria-current={tab === "eval" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "eval")}
    >{tr("nav.evaluate")}</a>
    <a
      href={tabHref("train")}
      class:active={tab === "train"}
      aria-current={tab === "train" ? "page" : undefined}
      on:click={(event) => handleTabClick(event, "train")}
    >{tr("nav.train")}</a>
    <button
      class="theme"
      title={paused
        ? tr("header.resumeFetchingTitle")
        : tr("header.stopFetchingTitle")}
      on:click={() => dispatch("toggleFetch")}
    >
      {paused ? tr("header.resumeFetching") : tr("header.stopFetching")}
    </button>
    <button
      class="theme"
      title={tr("header.helpTitle")}
      on:click={() => dispatch("help")}
    >?</button>
    <select
      id="locale"
      name="locale"
      class="theme"
      title={tr("header.languageTitle")}
      value={$locale}
      on:change={changeLocale}
    >
      <option value="en">EN</option>
      <option value="zh-CN">中文</option>
    </select>
    <select
      id="theme"
      name="theme"
      class="theme"
      title={tr("header.themeTitle")}
      value={theme}
      on:change={(event) => dispatch("theme", event.target.value)}
    >
      <option value="auto">{tr("header.themeAuto")}</option>
      <option value="dark">{tr("header.themeDark")}</option>
      <option value="light">{tr("header.themeLight")}</option>
    </select>
  </nav>
</header>
