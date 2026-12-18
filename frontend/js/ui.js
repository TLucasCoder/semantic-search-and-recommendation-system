// Catalogue values are inserted as text, never interpreted as HTML.
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export function setStatus(target, message = "", { loading = false, error = false, retry } = {}) {
  target.replaceChildren();
  target.className = `status${error ? " is-error" : ""}${loading ? " is-loading" : ""}`;
  target.hidden = !message;
  target.parentElement.setAttribute("aria-busy", String(loading));
  if (!message) return;
  target.append(element("p", "status-message", message));
  if (retry) {
    const button = element("button", "button button-small", "Try again");
    button.type = "button";
    button.addEventListener("click", retry);
    target.append(button);
  }
}

const dateFormat = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
function reviewDate(timestamp) {
  const date = new Date(timestamp);
  const valid = Number.isFinite(timestamp) && !Number.isNaN(date.getTime());
  const time = element("time", "review-date", valid ? `Reviewed ${dateFormat.format(date)}` : "Review date unavailable");
  if (valid) time.dateTime = date.toISOString();
  return time;
}

function safeImageUrl(value) {
  if (typeof value !== "string") return null;
  try {
    const url = new URL(value);
    // Avoid insecure images on GitHub Pages and reject executable/data URLs.
    return url.protocol === "https:" || (url.protocol === "http:" && location.protocol === "http:") ? url.href : null;
  } catch { return null; }
}

export function productCard(product, { kind = "search", rank = 1 } = {}) {
  const card = element("article", `product-card${kind === "history" ? " product-card-history" : ""}`);
  const media = element("div", "product-media");
  const fallback = element("span", "image-fallback", "Image unavailable");
  media.append(fallback);
  const imageUrl = safeImageUrl(product.image_url);
  if (imageUrl) {
    const image = element("img", "product-image");
    image.alt = ""; // Adjacent title supplies the accessible product name.
    image.loading = "lazy";
    image.decoding = "async";
    image.referrerPolicy = "no-referrer";
    image.addEventListener("load", () => { fallback.hidden = true; });
    image.addEventListener("error", () => { image.remove(); fallback.hidden = false; }, { once: true });
    image.src = imageUrl;
    media.append(image);
  }
  if (kind !== "history") media.append(element("span", "rank", String(rank).padStart(2, "0")));

  const body = element("div", "product-body");
  body.append(element("p", "product-category", product.main_category || product.categories?.[0] || "Electronics"));
  body.append(element("h4", "product-title", product.title || product.parent_asin));
  body.append(element("p", "product-id", `ID: ${product.parent_asin}`));
  if (kind === "history") {
    body.append(reviewDate(product.timestamp));
  } else {
    const feature = product.features?.find(Boolean) || product.description?.find(Boolean);
    if (feature) body.append(element("p", "product-feature", feature));
  }
  const price = product.price;
  const priceText = price === undefined || price === null || price === "" ? "Price unavailable"
    : typeof price === "number" ? `$${price.toFixed(2)}` : String(price);
  body.append(element("p", "product-price", priceText));

  if (kind !== "history" && Number.isFinite(product.score)) {
    const details = element("details", "score-details");
    details.append(element("summary", "", "Ranking details"));
    const label = kind === "search" ? "TF-IDF score" : "V3 reranker score";
    details.append(element("p", "", `${label}: ${product.score.toFixed(4)}`));
    if (Number.isFinite(product.retrieval_score)) details.append(element("p", "", `Retrieval score: ${product.retrieval_score.toFixed(4)}`));
    details.append(element("p", "", "Ranking values, not ratings or purchase probabilities."));
    body.append(details);
  }
  card.append(media, body);
  return card;
}

export function renderProducts(target, products, kind, { append = false } = {}) {
  const fragment = document.createDocumentFragment();
  products.forEach((product, index) => fragment.append(productCard(product, { kind, rank: index + 1 })));
  if (!append) target.replaceChildren();
  target.append(fragment);
}
