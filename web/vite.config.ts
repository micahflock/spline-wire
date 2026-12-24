import { defineConfig, type Plugin } from "vitest/config";
import pkg from "./package.json";
import { pageFooter, pageHeader, type SmallPage } from "./src/pages/shell";

// The version and CI run the pages show (src/env.d.ts); CI sets BUILD_ID.
const env = process.env;
const VERSION = (pkg as { version?: string }).version ?? "dev", BUILD = env.BUILD_ID || "dev";

// The site's icons (public/, rendered from the master logo in ../brand/ by `npm run icons`), linked from
// the <head> of every page, the debug and spike pages too: a URL relative to the page, as base "./" keeps
// every other URL (a page in phone/ links ../favicon.svg).
function icons(): Plugin {
  return {
    name: "splinelink-icons",
    transformIndexHtml(_html, ctx) {
      const dir = ctx.path.slice(0, ctx.path.lastIndexOf("/") + 1);
      const up = "../".repeat(dir.split("/").filter(Boolean).length) || "./";
      return [
        { tag: "link", attrs: { rel: "icon", href: `${up}favicon.ico`, sizes: "32x32" }, injectTo: "head" },
        { tag: "link", attrs: { rel: "icon", href: `${up}favicon.svg`, type: "image/svg+xml" }, injectTo: "head" },
        { tag: "link", attrs: { rel: "apple-touch-icon", href: `${up}apple-touch-icon.png` }, injectTo: "head" },
      ];
    },
  };
}

// The small pages' header and footer (src/pages/shell.ts), where a page says <!--header--> and <!--footer-->.
function pageShell(): Plugin {
  return {
    name: "splinelink-page-shell",
    transformIndexHtml: {
      order: "pre",
      handler(html, ctx) {
        const page = ctx.path.replace(/^\/|\/(index\.html)?$/g, "") as SmallPage;
        return html.replace("<!--header-->", () => pageHeader(page))
          .replace("<!--footer-->", () => pageFooter(page, `splinelink ${VERSION} · build ${BUILD}`));
      },
    },
  };
}

/** The site's security headers, written to dist/_headers, which Cloudflare's static assets serve with the
 * files (wrangler.toml; the pre-release audit's H4). The pages load nothing from elsewhere: their scripts,
 * workers, fonts and libheif's WebAssembly are the site's own, and they talk only to the relay the build was
 * made for (VITE_RELAY_URL) — so a `?relay=` override (relay/config.ts) cannot reach another server on the
 * live site whatever the address says. The web app manifests (public/manifest.webmanifest and
 * public/phone/manifest.webmanifest) and their icons come under default-src (e2e/manifest.spec.ts fetches
 * them under this policy). Style attributes are allowed (the drawings set them). No
 * frame-ancestors: the Fusion add-in shows the page in its palette, not checked with it yet. The spikes
 * (test pages) keep inline scripts and styles. `vite preview` does not read this file; the end-to-end
 * check e2e/csp.spec.ts applies it. */
export function securityHeaders(relayUrl: string | undefined): string {
  let relay = "";
  try {
    const u = new URL(relayUrl ?? "");
    if (u.protocol === "wss:" || u.protocol === "ws:") relay = ` ${u.protocol}//${u.host}`;
  } catch {
    /* none: the pages then say they have no relay */
  }
  const csp = (script: string, style: string) => [
    "default-src 'self'", `script-src ${script}`, `style-src ${style}`, "img-src 'self' blob: data:", "font-src 'self'",
    `connect-src 'self' blob:${relay}`, "media-src 'self' blob:", "worker-src 'self' blob:", "object-src 'none'",
    "base-uri 'self'", "form-action 'self'",
  ].join("; ");
  return [
    "/*",
    `  Content-Security-Policy: ${csp("'self' 'wasm-unsafe-eval'", "'self' 'unsafe-inline'")}`,
    "  X-Content-Type-Options: nosniff",
    "  Referrer-Policy: no-referrer",
    "  Permissions-Policy: camera=(self), microphone=(), geolocation=(), payment=(), usb=()",
    "/spikes/*",
    "  ! Content-Security-Policy",
    `  Content-Security-Policy: ${csp("'self' 'unsafe-inline' 'wasm-unsafe-eval'", "'self' 'unsafe-inline'")}`,
    "",
  ].join("\n");
}

function headers(): Plugin {
  return {
    name: "splinelink-headers",
    apply: "build",
    generateBundle() {
      this.emitFile({ type: "asset", fileName: "_headers", source: securityHeaders(env.VITE_RELAY_URL) });
    },
  };
}

// Two pages, no framework: the desktop page at / and the phone page at /phone/; beside them the small
// pages /print/ (print your own and calibrate it; /phone/calibrate/ on a phone, D37), /buy/ (a calibrated
// chain), /privacy/ and /support/ (D44), and two old addresses that lead on, /calibrate/ and /start/ (D39).
// base "./" keeps every URL relative, so the site works under any path.
export default defineConfig({
  base: "./",
  plugins: [icons(), pageShell(), headers()],
  build: {
    target: "es2022",
    rollupOptions: {
      input: {
        desktop: "index.html", phone: "phone/index.html",
        print: "print/index.html", calibrate: "calibrate/index.html", phoneCalibrate: "phone/calibrate/index.html", buy: "buy/index.html", start: "start/index.html", privacy: "privacy/index.html", support: "support/index.html",
        // The S2/S3 test page, for the owner to open on a phone at spikes/phone-capabilities/.
        capabilities: "spikes/phone-capabilities/index.html",
        // The decoding check (spikes/decode-check/README.md): the TypeScript engine on a phone.
        decode: "spikes/decode-check/index.html",
        // The accuracy test page (spikes/accuracy/README.md, docs/real-world-tests.md).
        accuracy: "spikes/accuracy/index.html",
        // The Fusion palette spike (spikes/fusion-palette/README.md), opened by fusion/SplineWirePaletteSpike/.
        fusion: "spikes/fusion-palette/index.html",
      },
    },
  },
  define: {
    "import.meta.env.APP_VERSION": JSON.stringify(VERSION),
    "import.meta.env.BUILD_ID": JSON.stringify(BUILD),
  },
  worker: { format: "es" },      // module workers: the engine loads libheif with import()
  test: { include: ["src/**/*.test.ts", "relay/**/*.test.ts", "stock/*.test.ts"], environment: "node" },
});
