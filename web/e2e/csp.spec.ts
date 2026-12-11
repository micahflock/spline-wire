// The site's security headers (dist/_headers, made by vite.config.ts securityHeaders; the pre-release audit's
// H4) on the built pages. `vite preview` does not serve _headers, so each response here gets the headers
// the file gives its path, as Cloudflare would; the pages must then run without a policy violation.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";

const DIST = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../dist");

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

async function withHeaders(page: Page): Promise<string[]> {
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

test("the built pages run under the site's content security policy", async ({ page }) => {
  expect(fs.readFileSync(path.join(DIST, "_headers"), "utf-8")).toContain("Content-Security-Policy:");
  const violations = await withHeaders(page);
  for (const at of ["./", "./?fusion", "phone/", "print/", "buy/", "start/", "privacy/"]) {
    const res = await page.goto(at);
    expect(res!.headers()["content-security-policy"], at).toContain("default-src 'self'");
    expect(res!.headers()["x-content-type-options"]).toBe("nosniff");
    await page.waitForLoadState("networkidle");
  }
  // The engine (a module worker) and WebAssembly, as libheif needs it.
  await page.goto("./");
  await page.evaluate(async () => {
    await (window as unknown as { desktop: { engine(): Promise<unknown> } }).desktop.engine();
    await WebAssembly.compile(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]));
  });
  expect(violations).toEqual([]);
  // An inline script is refused: the policy is on.
  const blocked = await page.evaluate(() => new Promise<boolean>((resolve) => {
    document.addEventListener("securitypolicyviolation", () => resolve(true), { once: true });
    const s = document.createElement("script");
    s.textContent = "1";
    document.head.append(s);
    setTimeout(() => resolve(false), 1000);
  }));
  expect(blocked).toBe(true);
});
