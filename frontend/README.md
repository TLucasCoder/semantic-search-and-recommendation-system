# Electronics discovery demo

A static, responsive single page using plain HTML, JavaScript modules and SCSS. Search, recommendations and historical interactions come directly from FastAPI. There are no runtime packages, client-side models, accounts or build-time model dependencies.

## Run locally

1. Start the backend from the repository root using the Python environment containing the existing model dependencies and matching prepared artifacts (see the [API guide](../api/README.md)):

   ```powershell
   python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```

2. In another terminal, serve the frontend from the repository root:

   ```powershell
   python -m http.server 8080 --bind 127.0.0.1 --directory frontend
   ```

3. Open <http://127.0.0.1:8080/>. The checked-in `assets/styles.css` is already compiled, so Node is unnecessary to view the demo. Serve over HTTP rather than opening `index.html` as a `file://` URL, because the app uses JavaScript modules.

The first page of user IDs loads automatically, with the first user selected. Changing the selection refreshes recommendations and history independently; previous requests are cancelled and stale user responses ignored. Previous/Next loads another page of 25 profiles. History loads ten events at a time, with a Load more button. Search runs on form submission and is independent of the selected user.

## Configuration

Edit [js/config.js](js/config.js). `apiBaseUrl` defaults to `http://127.0.0.1:8000`; a path prefix such as `https://api.example.com/catalogue` is supported. The configuration also sets the timeout (30 seconds), search/recommendation result limits and user/history page sizes. Keep limits within the API's 1–100 range and recommendation limits within the deployed checkpoint's candidate count. Configuration is public: do not put credentials here.

The footer's connection disclosure shows the configured URL and the availability of each model. A failed V3 model does not prevent TF-IDF search. Each data section provides loading, empty and error states, and errors offer a retry. Network errors can also indicate an incorrect backend URL, mixed HTTP/HTTPS content or CORS configuration.

## Styles and checks

Use Node.js 22 or later. Sass is the only build dependency; its exact version and transitive dependencies are locked.

```powershell
cd frontend
npm ci
npm run build
npm test
```

`npm run build` compiles `scss/styles.scss` to `assets/styles.css` without source maps. Commit both files when changing styles. `npm run watch` recompiles during development. No bundler, frontend framework, CDN scripts or external fonts are used. The build uses the [Dart Sass CLI](https://sass-lang.com/documentation/cli/dart-sass/).

Run the backend route and CORS tests from the repository root:

```powershell
python -m unittest test.api.test_main test.api.test_cors -v
```

Before publishing, check the page at desktop and mobile widths, keyboard access, changing users while requests are pending, history pagination and keyword search. Stop the API to check network errors/retry; restore it and retry loading profiles. Empty rankings should show a message rather than an empty card grid. Missing/failed product images show a fallback. The frontend renders catalogue text as text nodes, not HTML.

## API contracts used

| Endpoint | Fields used |
| --- | --- |
| `GET /health` | `models.tfidf`, `models.v3` |
| `GET /search?q=...&k=12` | Product fields and `score` |
| `GET /users?limit=25&offset=...` | `user_id`, `history_count` |
| `GET /users/{encoded_user_id}/recommendations?k=12` | Product fields, `score`, optional `retrieval_score` |
| `GET /users/{encoded_user_id}/history?limit=10&offset=...` | Product fields and `timestamp` (milliseconds) |

All list endpoints return arrays, not envelopes. Shared cards use `parent_asin`, `title`, `main_category`/`categories`, `features`/`description`, `price` and `image_url`, with fallbacks for missing optional fields. Ranking details are collapsed by default and labelled as raw scores, not ratings or purchase probabilities. Scores from different endpoints are not compared. Numeric historical prices are shown in dollars; string prices preserve the backend's value.

History shows **training-window review events**, newest first, with UTC dates. The API does not expose review text or star ratings, so these are not invented. Validation/test events are not included. Recommendations exclude prior training interactions on the server. Profiles are frozen dataset users, not authenticated customer accounts.

## GitHub Pages deployment

GitHub Pages serves the frontend only. Host FastAPI separately on a publicly reachable HTTPS service with the matching TF-IDF/V3 artifacts. Verify `/health` reports both models ready. GitHub Pages cannot run Python or load the model checkpoints. An HTTPS frontend needs an HTTPS API; `localhost` would refer to each visitor's machine.

1. In the repository's **Settings → Pages**, set the source to **GitHub Actions**.
2. In **Settings → Secrets and variables → Actions → Variables**, add a repository variable named `API_BASE_URL` containing the public HTTPS API URL. This URL is public, not a secret. An optional API path prefix is supported.
3. Configure the backend's allowed origin and restart it. For this repository's normal project Pages URL (`https://tlucascoder.github.io/semantic-search-and-recommendation/`), the origin is `https://tlucascoder.github.io` — it excludes the repository path. The API allows that origin and the two local port-8080 origins by default. To override the list:

   ```powershell
   $env:CORS_ORIGINS = 'https://tlucascoder.github.io,http://127.0.0.1:8080,http://localhost:8080'
   python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```

   Use the hosting service's HTTPS ingress/proxy in production. For a fork or custom domain, substitute its exact origin, such as `https://demo.example.com`. `CORS_ORIGINS` is comma-separated; setting it replaces the defaults. An empty value disables cross-origin access. No wildcard or credentialed requests are needed. This follows FastAPI's [explicit-origin CORS configuration](https://fastapi.tiangolo.com/tutorial/cors/).

4. In **Actions → Deploy frontend demo**, run the workflow on the desired branch. It installs locked dependencies, runs frontend tests, compiles SCSS, injects `API_BASE_URL` into a staged config, and deploys `frontend/dist`. It fails if the URL is missing or not HTTPS. The source config stays set to localhost for development. The workflow is manual so ordinary code pushes do not publish the demo.
5. Open the deployment URL from the workflow. Check search, select at least two users, compare their history/recommendations, and confirm the footer reports both services ready.

The workflow uses GitHub's [Pages artifact and deployment actions](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages). Only `index.html`, `.nojekyll`, `assets/` and `js/` are staged; dependencies, tests and SCSS source are not uploaded. All asset URLs and module imports are relative, so project subpaths and custom domains work without a router or rewrite rules.

To prepare the same artifact locally after building:

```powershell
$env:API_BASE_URL = 'https://your-backend.example.com'
npm run package:pages
```

Publish the **contents** of `dist/` with your static host. If publishing the source `frontend/` directly instead, set `js/config.js` to the deployed API URL first. No deployment or backend hosting is performed by running the local demo.

## File layout

```text
frontend/
  index.html                 Semantic page structure
  js/config.js               Public API URL and limits
  js/api.js                  HTTP client, timeout, cancellation and errors
  js/ui.js                   Shared product cards and status rendering
  js/app.js                  Search/profile/history state and event handlers
  scss/styles.scss           Responsive source styles
  assets/styles.css          Compiled, checked-in static CSS
  scripts/prepare-pages.js   Public deployment artifact/config staging
  test/                      Built-in Node test runner checks
```
