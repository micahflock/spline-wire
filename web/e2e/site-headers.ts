// The site's headers (dist/_headers, made by vite.config.ts securityHeaders; the pre-release audit's H4) put on
// the built pages as Cloudflare would serve them: `vite preview` does not read _headers, so each response gets
// the headers the file gives its path. For e2e/csp.spec.ts and e2e/manifest.spec.ts.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Page } from "@playwright/test";

export const DIST = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../dist");

/** dist/_headers as path pattern → headers ("! Name" removes a header an earlier rule set). */
function rules(): { pattern: RegExp; set: Record<string, string>; unset: string[] }[] {
  const out: { pattern: RegExp; set: Record<string, string>; unset: string[] }[] = [];
  for (const line of fs.readFileSync(path.join(DIST, "_headers"), "utf-8").split("\n")) {
    if (!line.trim()) continue;
    if (!line.startsWith(" ")) {
      out.push({ pattern: new RegExp(`^${line.trim().replace(/[.+?^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*")}$`), set: {}, unset: [] });
      continue;
    }
    const rule = out.at(-1)!;
    const text = line.trim();
    if (text.startsWith("! ")) rule.unset.push(text.slice(2).toLowerCase());
    else {
      const at = text.indexOf(":");
      rule.set[text.slice(0, at).trim().toLowerCase()] = text.slice(at + 1).trim();
    }
  }
  return out;
}

/** Serves `page` with the site's headers; returns the policy violations and page errors seen, as they come. */
export async function withHeaders(page: Page): Promise<string[]> {
  const all = rules();
  await page.route("**/*", async (route) => {
    const response = await route.fetch();
    const headers = { ...response.headers() };
    const pathname = new URL(route.request().url()).pathname;
    for (const r of all) {
      if (!r.pattern.test(pathname)) continue;
      for (const name of r.unset) delete headers[name];
      Object.assign(headers, r.set);
    }
    await route.fulfill({ response, headers });
  });
  const violations: string[] = [];
  page.on("console", (m) => { if (/Content Security Policy|Refused to/i.test(m.text())) violations.push(m.text()); });
  page.on("pageerror", (e) => violations.push(`page error: ${e.message}`));
  return violations;
}
