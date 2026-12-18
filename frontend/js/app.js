import { ApiClient } from "./api.js";
import { config } from "./config.js";
import { renderProducts, setStatus } from "./ui.js";

const api = new ApiClient();
const byId = (id) => document.getElementById(id);
const elements = Object.fromEntries([
  "search-form", "search-query", "search-results-section", "search-status", "search-results", "search-count", "search-context",
  "user-select", "profile-summary", "users-previous", "users-next", "users-status",
  "recommendations", "recommendations-status", "recommendations-count", "history", "history-status", "history-count", "history-more", "history-summary",
  "api-url", "health-label", "health-indicator", "health-detail", "health-retry",
].map((id) => [id, byId(id)]));

let searchController;
let profileController;
let recommendationController;
let historyController;
let searchVersion = 0;
let profileVersion = 0;
let userVersion = 0;
let users = [];
let usersOffset = 0;
let hasNextUsers = false;
let selectedUser = null;
let historyOffset = 0;

function showError(target, error, retry) {
  if (error.name !== "AbortError") setStatus(target, error.message, { error: true, retry });
}

async function search(query) {
  searchController?.abort();
  searchController = new AbortController();
  const version = ++searchVersion;
  elements["search-results-section"].hidden = false;
  elements["search-results"].replaceChildren();
  elements["search-count"].textContent = "";
  elements["search-context"].textContent = `For “${query}”`;
  setStatus(elements["search-status"], "Searching the catalogue…", { loading: true });
  try {
    const products = await api.search(query, searchController.signal);
    if (version !== searchVersion) return;
    renderProducts(elements["search-results"], products, "search");
    elements["search-count"].textContent = products.length;
    setStatus(elements["search-status"], products.length ? "" : "No matching products. Try a different keyword or a broader query.");
  } catch (error) {
    if (version === searchVersion) showError(elements["search-status"], error, () => search(query));
  }
}

elements["search-form"].addEventListener("submit", (event) => {
  event.preventDefault();
  const query = elements["search-query"].value.trim();
  if (!query) {
    elements["search-query"].setCustomValidity("Enter a keyword to search.");
    elements["search-query"].reportValidity();
    return;
  }
  search(query);
});
elements["search-query"].addEventListener("input", () => elements["search-query"].setCustomValidity(""));

function updateProfileButtons(loading = false) {
  elements["users-previous"].disabled = loading || usersOffset === 0;
  elements["users-next"].disabled = loading || !hasNextUsers;
  elements["user-select"].disabled = loading || !users.length;
}

async function loadProfiles(offset = 0) {
  profileController?.abort();
  profileController = new AbortController();
  const version = ++profileVersion;
  updateProfileButtons(true);
  setStatus(elements["users-status"], "Loading user profiles…", { loading: true });
  try {
    const profiles = await api.users(offset, profileController.signal);
    if (version !== profileVersion) return;
    // An exact multiple of page size requires one final empty-page probe.
    if (!profiles.length && offset > 0) {
      hasNextUsers = false;
      setStatus(elements["users-status"], "You've reached the last page of users.");
      return;
    }
    users = profiles;
    usersOffset = offset;
    hasNextUsers = profiles.length === config.userPageSize;
    elements["user-select"].replaceChildren();
    profiles.forEach((profile) => {
      const option = document.createElement("option");
      option.value = profile.user_id;
      option.textContent = profile.user_id;
      elements["user-select"].append(option);
    });
    if (!profiles.length) {
      elements["user-select"].append(new Option("No user profiles available", ""));
      elements["profile-summary"].textContent = "No dataset profiles were returned.";
      setStatus(elements["users-status"], "No users available. Check the backend dataset configuration.");
      return;
    }
    setStatus(elements["users-status"]);
    selectUser(profiles[0].user_id);
  } catch (error) {
    if (version !== profileVersion) return;
    if (!users.length) {
      elements["user-select"].replaceChildren(new Option("Profiles unavailable", ""));
      elements["profile-summary"].textContent = "Retry loading profiles to explore this user's workspace.";
    }
    showError(elements["users-status"], error, () => loadProfiles(offset));
  } finally {
    if (version === profileVersion) updateProfileButtons();
  }
}

function selectUser(userId) {
  recommendationController?.abort();
  historyController?.abort();
  selectedUser = users.find((user) => user.user_id === userId);
  ++userVersion;
  historyOffset = 0;
  elements["recommendations"].replaceChildren();
  elements["history"].replaceChildren();
  elements["recommendations-count"].textContent = "";
  elements["history-count"].textContent = "";
  elements["history-summary"].textContent = "";
  elements["history-more"].hidden = true;
  if (!selectedUser) return;
  const count = selectedUser.history_count;
  elements["profile-summary"].textContent = `${count} historical review ${count === 1 ? "event" : "events"} · Profiles ${usersOffset + 1}–${usersOffset + users.length}`;
  loadRecommendations();
  loadHistory();
}

async function loadRecommendations() {
  if (!selectedUser) return;
  recommendationController?.abort();
  recommendationController = new AbortController();
  const version = userVersion;
  const userId = selectedUser.user_id;
  setStatus(elements["recommendations-status"], "Finding recommendations for this user…", { loading: true });
  try {
    const products = await api.recommendations(userId, recommendationController.signal);
    if (version !== userVersion) return;
    renderProducts(elements["recommendations"], products, "recommendation");
    elements["recommendations-count"].textContent = products.length;
    setStatus(elements["recommendations-status"], products.length ? "" : "No recommendations available for this profile. Try another user.");
  } catch (error) {
    if (version === userVersion) showError(elements["recommendations-status"], error, loadRecommendations);
  }
}

async function loadHistory() {
  if (!selectedUser) return;
  historyController?.abort();
  historyController = new AbortController();
  const version = userVersion;
  const userId = selectedUser.user_id;
  const offset = historyOffset;
  elements["history-more"].disabled = true;
  setStatus(elements["history-status"], "Loading review interactions…", { loading: true });
  try {
    const products = await api.history(userId, offset, historyController.signal);
    if (version !== userVersion) return;
    renderProducts(elements["history"], products, "history", { append: offset > 0 });
    historyOffset += products.length;
    elements["history-count"].textContent = selectedUser.history_count;
    elements["history-summary"].textContent = `Showing ${historyOffset} of ${selectedUser.history_count} review events. Dates in UTC.`;
    elements["history-more"].hidden = products.length < config.historyPageSize || historyOffset >= selectedUser.history_count;
    setStatus(elements["history-status"], historyOffset ? "" : "No historical review interactions for this user.");
  } catch (error) {
    if (version === userVersion) showError(elements["history-status"], error, loadHistory);
  } finally {
    if (version === userVersion) elements["history-more"].disabled = false;
  }
}

elements["user-select"].addEventListener("change", (event) => selectUser(event.target.value));
elements["users-previous"].addEventListener("click", () => loadProfiles(Math.max(0, usersOffset - config.userPageSize)));
elements["users-next"].addEventListener("click", () => loadProfiles(usersOffset + config.userPageSize));
elements["history-more"].addEventListener("click", loadHistory);

async function checkHealth() {
  elements["health-retry"].disabled = true;
  elements["health-label"].textContent = "Checking API connection…";
  elements["health-indicator"].dataset.state = "loading";
  try {
    const health = await api.health();
    const searchReady = health.models?.tfidf === true;
    const recommendationsReady = health.models?.v3 === true;
    const ready = searchReady && recommendationsReady;
    elements["health-label"].textContent = ready ? "All systems ready" : "Some services unavailable";
    elements["health-indicator"].dataset.state = ready ? "ready" : "error";
    elements["health-detail"].textContent = `Search: ${searchReady ? "ready" : "unavailable"}. Recommendations and history: ${recommendationsReady ? "ready" : "unavailable"}.`;
  } catch (error) {
    elements["health-label"].textContent = "API connection unavailable";
    elements["health-indicator"].dataset.state = "error";
    elements["health-detail"].textContent = error.message;
  } finally {
    elements["health-retry"].disabled = false;
  }
}

elements["api-url"].textContent = config.apiBaseUrl;
elements["health-retry"].addEventListener("click", checkHealth);
setStatus(elements["recommendations-status"], "Select a user profile to see recommendations.");
setStatus(elements["history-status"], "Select a user profile to see their past review interactions.");
checkHealth();
loadProfiles();
