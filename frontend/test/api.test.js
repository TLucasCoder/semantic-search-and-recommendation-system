import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { ApiClient, ApiError } from "../js/api.js";
import { config } from "../js/config.js";

const originalFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = originalFetch; });

test("search preserves the API prefix and encodes query text", async () => {
  globalThis.fetch = async (url, options) => {
    assert.equal(url.href, `https://example.com/api/search?q=USB-C+%26+HDMI&k=${config.searchLimit}`);
    assert.equal(options.credentials, "omit");
    return Response.json([{ parent_asin: "p1", score: 0.2 }]);
  };
  assert.equal((await new ApiClient("https://example.com/api/").search("USB-C & HDMI"))[0].parent_asin, "p1");
});

test("user IDs are encoded and history uses the requested offset", async () => {
  globalThis.fetch = async (url) => {
    assert.equal(url.pathname, "/users/user%2F%3F%23/history");
    assert.equal(url.searchParams.get("offset"), "20");
    assert.equal(url.searchParams.get("limit"), String(config.historyPageSize));
    return Response.json([]);
  };
  assert.deepEqual(await new ApiClient("https://example.com").history("user/?#", 20), []);
});

test("unavailable models and validation errors have usable messages", async () => {
  const client = new ApiClient("https://example.com");
  globalThis.fetch = async () => Response.json({ detail: "v3 model unavailable" }, { status: 503 });
  await assert.rejects(client.recommendations("u1"), (error) => error instanceof ApiError && error.status === 503 && /model unavailable/.test(error.message));
  globalThis.fetch = async () => Response.json({ detail: [{ msg: "Invalid" }] }, { status: 422 });
  await assert.rejects(client.search("USB"), /422/);
});

test("empty arrays are valid; a misconfigured list response is rejected", async () => {
  globalThis.fetch = async () => Response.json([]);
  assert.deepEqual(await new ApiClient("https://example.com").users(0), []);
  globalThis.fetch = async () => Response.json({ message: "wrong backend" });
  await assert.rejects(new ApiClient("https://example.com").users(0), /unexpected response/);
});

test("aborting a superseded request remains distinct from a network error", async () => {
  globalThis.fetch = async (_, { signal }) => new Promise((resolve, reject) => {
    signal.addEventListener("abort", () => reject(new DOMException("Cancelled", "AbortError")), { once: true });
  });
  const controller = new AbortController();
  const request = new ApiClient("https://example.com").recommendations("u1", controller.signal);
  controller.abort();
  await assert.rejects(request, { name: "AbortError" });
});

test("timeouts and network failures give actionable errors", async () => {
  globalThis.fetch = async (_, { signal }) => new Promise((resolve, reject) => {
    signal.addEventListener("abort", () => reject(new DOMException("Cancelled", "AbortError")), { once: true });
  });
  await assert.rejects(new ApiClient("https://example.com", 5).search("USB"), /timed out/);
  globalThis.fetch = async () => { throw new TypeError("Failed to fetch"); };
  await assert.rejects(new ApiClient("https://example.com").users(0), /CORS/);
});
