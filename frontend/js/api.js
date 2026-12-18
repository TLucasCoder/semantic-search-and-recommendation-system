import { config } from "./config.js";

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export class ApiClient {
  constructor(baseUrl = config.apiBaseUrl, timeoutMs = config.requestTimeoutMs) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.timeoutMs = timeoutMs;
  }

  async get(path, params = {}, signal) {
    const url = new URL(`${this.baseUrl}/${path.replace(/^\/+/, "")}`);
    url.search = new URLSearchParams(params).toString();
    const controller = new AbortController();
    const cancel = () => controller.abort();
    if (signal?.aborted) controller.abort();
    signal?.addEventListener("abort", cancel, { once: true });
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, this.timeoutMs);

    try {
      const response = await fetch(url, { signal: controller.signal, credentials: "omit", headers: { Accept: "application/json" } });
      if (!response.ok) {
        let detail;
        try { detail = (await response.json()).detail; } catch { /* Use status fallback. */ }
        const fallback = response.status === 503 ? "The required model is unavailable. Check the backend model setup and try again."
          : response.status === 404 ? "This user or product could not be found."
            : `The API returned an error (${response.status}). Please try again.`;
        throw new ApiError(typeof detail === "string" ? `${detail} (${response.status}). ${fallback}` : fallback, response.status);
      }
      return await response.json();
    } catch (error) {
      if (signal?.aborted) throw new DOMException("Request cancelled", "AbortError");
      if (timedOut) throw new ApiError("The request timed out. The backend may still be starting; please try again.");
      if (error instanceof ApiError) throw error;
      throw new ApiError("Could not reach the API. Check the backend URL, connection and allowed frontend origin (CORS).");
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", cancel);
    }
  }

  async list(path, params, signal) {
    const result = await this.get(path, params, signal);
    if (!Array.isArray(result)) throw new ApiError("The API returned an unexpected response. Please check the backend URL.");
    return result;
  }

  health(signal) { return this.get("health", {}, signal); }
  search(query, signal) { return this.list("search", { q: query, k: config.searchLimit }, signal); }
  users(offset, signal) { return this.list("users", { limit: config.userPageSize, offset }, signal); }
  recommendations(userId, signal) {
    return this.list(`users/${encodeURIComponent(userId)}/recommendations`, { k: config.recommendationLimit }, signal);
  }
  history(userId, offset, signal) {
    return this.list(`users/${encodeURIComponent(userId)}/history`, { limit: config.historyPageSize, offset }, signal);
  }
}
