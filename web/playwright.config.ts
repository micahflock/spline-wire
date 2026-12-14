import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { defineConfig } from "@playwright/test";

// The end-to-end tests (e2e/): build the site, serve it with `vite preview`
// and drive the core worker, the desktop page and the phone page in Chromium
// (and, beside the built site, the relay's demo pages and the phone-capabilities
// spike page, each served by its spec). `npm run assets` must have filled public/ first.
// E2E_PREBUILT=1 serves the dist/ already there instead of building it again: CI
// sets it, its Build step (npm run build:site) having built this commit's site just before.
const PORT = 4173;
const PREBUILT = !!process.env.E2E_PREBUILT;
if (PREBUILT && !existsSync(fileURLToPath(new URL("dist/index.html", import.meta.url)))) {
  throw new Error("E2E_PREBUILT is set but there is no dist/index.html: run npm run build first");
}
const preview = `npx vite preview --host 127.0.0.1 --port ${PORT} --strictPort`;

export default defineConfig({
  testDir: "e2e",
  timeout: 10 * 60_000,           // native Python renders and measures the 12-megapixel photos first
  workers: 1,
  forbidOnly: !!process.env.CI,   // a test.only left in fails the run in CI
  reporter: "list",
  use: { baseURL: `http://127.0.0.1:${PORT}/`, browserName: "chromium", trace: "off" },
  webServer: {
    command: PREBUILT ? preview : `npx vite build --logLevel warn && ${preview}`,
    url: `http://127.0.0.1:${PORT}/`,
    timeout: 120_000,
    reuseExistingServer: false,
  },
});
