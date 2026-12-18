// Public configuration. Keep secrets out of this file.
// Use an HTTPS backend URL for GitHub Pages; an API path prefix is supported.
export const config = Object.freeze({
  apiBaseUrl: "http://127.0.0.1:8000",
  requestTimeoutMs: 30000,
  searchLimit: 12,
  recommendationLimit: 12,
  userPageSize: 25,
  historyPageSize: 10,
});
