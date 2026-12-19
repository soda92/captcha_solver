let activeProvider = "";

export function setProvider(name: string): void {
  activeProvider = name || "";
}

export async function api<T = unknown>(
  path: string,
  body?: unknown,
): Promise<T> {
  const url = new URL(path, window.location.origin);
  if (activeProvider) url.searchParams.set("provider", activeProvider);
  const response = await fetch(
    url.toString(),
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const data = (await response.json()) as { error?: string };
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data as T;
}
