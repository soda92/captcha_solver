<script>
  import { t as i18nT } from "../lib/i18n.ts";

  export let boxes = [];
  export let image = "";
  export let natural = { w: 0, h: 0 };
  export let chars = "";

  $: tr = $i18nT;
  $: pairs = buildPairs(boxes, chars);

  function buildPairs(items, charText) {
    const charList = Array.isArray(charText)
      ? charText
      : Array.from(String(charText || "").replace(/\s+/g, ""));
    const prompts = new Map();
    const targets = new Map();
    for (const item of items || []) {
      if (item.role === "prompt" && item.order != null) {
        prompts.set(Number(item.order), item);
      } else if (item.target_order != null) {
        targets.set(Number(item.target_order), item);
      }
    }
    const orders = [...new Set([...prompts.keys(), ...targets.keys()])].sort(
      (a, b) => a - b,
    );
    return orders.map((order) => ({
      order,
      char: charList[order - 1] || prompts.get(order)?.char || "",
      prompt: prompts.get(order) || null,
      target: targets.get(order) || null,
    }));
  }

  function cropStyle(box) {
    if (!image || !natural.w || !natural.h || !box) return "";
    const width = Math.max(1, box[2] - box[0] + 1);
    const height = Math.max(1, box[3] - box[1] + 1);
    const scale = Math.min(44 / height, 120 / width);
    const bgW = natural.w * scale;
    const bgH = natural.h * scale;
    return [
      `width:${Math.max(8, Math.round(width * scale))}px`,
      `height:${Math.max(8, Math.round(height * scale))}px`,
      `background-image:url('${image}')`,
      `background-size:${bgW}px ${bgH}px`,
      `background-position:${-box[0] * scale}px ${-box[1] * scale}px`,
    ].join(";");
  }
</script>

{#if pairs.length}
  <div class="pair-previews compact" aria-label={tr("pair.aria")}>
    {#each pairs as pair (pair.order)}
      <div class="pair-card">
        <span class="pair-title">
          #{pair.order}{pair.char ? ` ${pair.char}` : ""}
        </span>
        {#if pair.prompt}
          <div
            class="crop"
            style={cropStyle(pair.prompt.box)}
            title={tr("pair.sourcePrompt", { order: pair.order }) + (pair.prompt.reviewed ? " ✓" : "")}
          ></div>
        {:else}
          <div class="crop missing" title={tr("pair.missingPrompt")}></div>
        {/if}
        <span class="pair-arrow">→</span>
        {#if pair.target}
          <div
            class="crop"
            style={cropStyle(pair.target.box)}
            title={tr("pair.target", { order: pair.order }) + (pair.target.reviewed ? " ✓" : "")}
          ></div>
        {:else}
          <div class="crop missing" title={tr("pair.missingTarget")}></div>
        {/if}
      </div>
    {/each}
  </div>
{/if}
