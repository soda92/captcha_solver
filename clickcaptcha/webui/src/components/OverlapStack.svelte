<script>
  import { boxLabel } from "../lib/boxInteraction.ts";
  import { t as i18nT } from "../lib/i18n.ts";

  export let items = [];
  export let selectedBox = null;
  export let onSelect = () => {};

  $: tr = $i18nT;
</script>

{#if items.length > 1}
  <div class="overlap-stack">
    <span class="hint">{tr("box.overlapStack", { count: items.length })}</span>
    <div class="overlap-stack-list">
      {#each items as item (item.id)}
        <button
          type="button"
          class="secondary"
          class:active={selectedBox === item.id}
          title={tr("box.overlapPick", { label: boxLabel(item) })}
          on:click={() => onSelect(item.id)}
        >
          {boxLabel(item)} · {item.source || "—"}{item.reviewed ? " ✓" : ""}
        </button>
      {/each}
    </div>
  </div>
{/if}
