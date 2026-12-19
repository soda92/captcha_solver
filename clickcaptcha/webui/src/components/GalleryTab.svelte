<script>
  import ClickGallery from "./ClickGallery.svelte";
  import VoneGallery from "./VoneGallery.svelte";

  export let mode = "click";
  export let provider = "";
  export let onOpen = () => {};
  export let onEdit = () => {};
  export let onOpenLabel = () => {};
  export let onChanged = () => {};
</script>

{#if mode === "text" || provider === "vone"}
  <VoneGallery {provider} {onOpen} {onOpenLabel} {onChanged} />
{:else}
  <ClickGallery {provider} {onOpen} {onEdit} {onChanged} />
{/if}
