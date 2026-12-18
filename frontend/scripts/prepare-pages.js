// Stage only public static files and inject a deployment-specific API endpoint.
import { cpSync, mkdirSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { config } from "../js/config.js";

const apiBaseUrl = process.env.API_BASE_URL?.trim();
let endpoint;
try { endpoint = new URL(apiBaseUrl); } catch { /* Report the configuration error below. */ }
if (!endpoint || endpoint.protocol !== "https:" || endpoint.username || endpoint.password || endpoint.search || endpoint.hash) {
  throw new Error("Set API_BASE_URL to the public HTTPS backend URL (with optional path prefix, without credentials, query or fragment).");
}

const frontend = new URL("../", import.meta.url);
const output = new URL("dist/", frontend);
mkdirSync(output, { recursive: true });
for (const path of ["index.html", ".nojekyll", "assets", "js"]) {
  cpSync(new URL(path, frontend), new URL(path, output), { recursive: true });
}
writeFileSync(new URL("js/config.js", output), `// Public deployment configuration.\nexport const config = Object.freeze(${JSON.stringify({ ...config, apiBaseUrl: endpoint.href.replace(/\/+$/, "") }, null, 2)});\n`);
console.log(`Static site prepared at ${fileURLToPath(output)}`);
