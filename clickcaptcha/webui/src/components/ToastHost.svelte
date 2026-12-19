<script>
  import { t as i18nT } from "../lib/i18n.ts";
  import { dismissToast, toasts } from "../lib/toasts.ts";

  $: tr = $i18nT;
</script>

<div class="toast-host" aria-live="polite" aria-atomic="false">
  {#each $toasts as item (item.id)}
    <div
      class={`toast ${item.kind}`}
      role={item.kind === "error" ? "alert" : "status"}
    >
      <span>{item.message}</span>
      <button
        class="toast-close"
        type="button"
        aria-label={tr("common.close")}
        on:click={() => dismissToast(item.id)}
      >×</button>
    </div>
  {/each}
</div>
