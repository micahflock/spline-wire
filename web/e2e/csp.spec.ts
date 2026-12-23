// The site's security headers (dist/_headers, made by vite.config.ts securityHeaders; the pre-release audit's
// H4) on the built pages. `vite preview` does not serve _headers, so each response here gets the headers
// the file gives its path, as Cloudflare would (e2e/site-headers.ts); the pages must then run without a
// policy violation. The web app manifests are fetched under the policy in e2e/manifest.spec.ts.
import fs from "node:fs";
import path from "node:path";
import { expect, test } from "@playwright/test";
import { DIST, withHeaders } from "./site-headers";

test("the built pages run under the site's content security policy", async ({ page }) => {
  expect(fs.readFileSync(path.join(DIST, "_headers"), "utf-8")).toContain("Content-Security-Policy:");
  const violations = await withHeaders(page);
  for (const at of ["./", "./?fusion", "phone/", "print/", "calibrate/", "phone/calibrate/", "buy/", "start/", "privacy/"]) {
    const res = await page.goto(at);
    expect(res!.headers()["content-security-policy"], at).toContain("default-src 'self'");
    expect(res!.headers()["x-content-type-options"]).toBe("nosniff");
    await page.waitForLoadState("networkidle");
  }
  // The demo in 3D: its shapes, and pictures it draws for itself.
  await page.goto("./?demo=live");
  await expect(page.locator(".demo")).toHaveAttribute("data-look", "live", { timeout: 60_000 });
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
