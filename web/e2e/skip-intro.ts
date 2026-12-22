// The phone page opens with what splinelink is for on a phone that has nothing yet (src/phone/intro.ts). Tests that
// want the tool say here that the person has continued to setup, as its button remembers it for the visit.
import type { BrowserContext } from "@playwright/test";

export async function skipIntro<C extends BrowserContext>(ctx: C): Promise<C> {
  await ctx.addInitScript(() => {
    try {
      sessionStorage.setItem("splinelink-phone:intro", "past");
    } catch { /* about:blank has none */ }
  });
  return ctx;
}
