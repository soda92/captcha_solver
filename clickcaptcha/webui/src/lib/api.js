let activeProvider = "";

export function setProvider(name) {
  activeProvider = name || "";
}

export async function api(path, body) {
  const url = new URL(path, window.location.origin);
  if (activeProvider) url.searchParams.set("provider", activeProvider);
  const response = await fetch(url.toString(), body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}
