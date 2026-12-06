import { defineConfig, type Plugin } from "vitest/config";
import pkg from "./package.json";

// The version and CI run the pages show (src/env.d.ts); CI sets BUILD_ID. Read through
// globalThis because this file is checked without Node's types.
const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};

// The site's icons (public/, rendered from the master logo in ../brand/ by `npm run icons`), linked from
// the <head> of every page, the debug and spike pages too: a URL relative to the page, as base "./" keeps
// every other URL (a page in phone/ links ../favicon.svg).
function icons(): Plugin {
  return {
    name: "splinewire-icons",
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

// Two pages, no framework: the desktop page at / and the phone page at /phone/; beside them the small
// pages /print/ (print your own, the calibration calculator), /buy/ (a calibrated chain), /start/
// (getting started) and /privacy/.
// base "./" keeps every URL relative, so the site works under any path.
export default defineConfig({
  base: "./",
  plugins: [icons()],
  build: {
    target: "es2022",
    rollupOptions: {
      input: {
        desktop: "index.html", phone: "phone/index.html", sw: "src/phone/sw.ts",
        print: "print/index.html", buy: "buy/index.html", start: "start/index.html", privacy: "privacy/index.html",
        // The S2/S3 test page, for the owner to open on a phone at spikes/phone-capabilities/.
        capabilities: "spikes/phone-capabilities/index.html",
        // The decoding check (spikes/decode-check/README.md): the TypeScript engine on a phone.
        decode: "spikes/decode-check/index.html",
        // The accuracy test page (spikes/accuracy/README.md, docs/real-world-tests.md).
        accuracy: "spikes/accuracy/index.html",
        // The Fusion palette spike (spikes/fusion-palette/README.md), opened by fusion/SplineWirePaletteSpike/.
        fusion: "spikes/fusion-palette/index.html",
      },
      // The service worker keeps a fixed name at the site's root: its scope is
      // its own folder, and the pages register it by name.
      output: { entryFileNames: (chunk) => (chunk.name === "sw" ? "sw.js" : "assets/[name]-[hash].js") },
    },
  },
  define: {
    "import.meta.env.APP_VERSION": JSON.stringify((pkg as { version?: string }).version ?? "dev"),
    "import.meta.env.BUILD_ID": JSON.stringify(env.BUILD_ID || "dev"),
  },
  worker: { format: "es" },      // module workers: the engine loads libheif with import()
  test: { include: ["src/**/*.test.ts", "relay/**/*.test.ts"], environment: "node" },
});
