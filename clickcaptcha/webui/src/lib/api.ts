import { localizeError } from "./i18n.ts";

let activeProvider = "";

export class ApiError extends Error {
  status: number;
  code: string | null;

  constructor(message: string, status: number, code: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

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
  let data: any = {};
  try {
    data = await response.json();
  } catch (_) {
    data = {};
  }
  if (!response.ok) {
    const code = typeof data?.code === "string" ? data.code : null;
    const fallback = data?.error || response.statusText;
    throw new ApiError(localizeError(code, fallback), response.status, code);
  }
  return data as T;
}
