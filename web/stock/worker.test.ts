// The stock Worker (worker.ts) with Stripe and Cloudflare's cache played by fakes. Under Cloudflare's own runtime:
// README.md, "Trying it here".
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import worker, { chainsLeft } from "./worker";

/** A payment link as Stripe's API gives it, the parts read here. */
const link = (limit: number, count: number, active = true) => ({ id: "plink_123", object: "payment_link", active, restrictions: { completed_sessions: { count, limit } } });
const ENV = { STRIPE_KEY: "rk_test_secret", PAYMENT_LINK_ID: "plink_123" };
const AT = "https://splinelink.com/api/stock";

let kept: Map<string, Response>, logged: string[];
beforeEach(() => {
  kept = new Map();
  logged = [];
  vi.stubGlobal("caches", { default: {
    match: async (key: string) => kept.get(key)?.clone(),
    put: async (key: string, r: Response) => { kept.set(key, r); },
  } });
  vi.spyOn(console, "error").mockImplementation((m: string) => { logged.push(m); });
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const stripe = (make: () => Response | Promise<Response>) => {
  const asked = vi.fn(async (_url: string, _init: RequestInit) => make());
  vi.stubGlobal("fetch", asked);
  return asked;
};
async function get(at = AT, env: Parameters<typeof worker.fetch>[1] = ENV, init: RequestInit = {}) {
  const work: Promise<unknown>[] = [];
  const res = await worker.fetch(new Request(at, init), env, { waitUntil: (p) => { work.push(p); } });
  await Promise.all(work);
  return res;
}

describe("chainsLeft", () => {
  it("is the limit less the completed payments, never under 0", () => {
    expect(chainsLeft(link(20, 8))).toBe(12);
    expect(chainsLeft(link(20, 20))).toBe(0);
    expect(chainsLeft(link(20, 20, false))).toBe(0);              // Stripe turns off a link that reaches its limit
    expect(chainsLeft(link(20, 21))).toBe(0);
  });
  it("is null for a link with no limit, one turned off with some left, or anything else", () => {
    for (const none of [null, {}, { active: true, restrictions: null }, { active: true, restrictions: { completed_sessions: null } },
      { active: true, restrictions: { completed_sessions: { count: 3 } } }, link(20, 8, false)]) expect(chainsLeft(none)).toBeNull();
  });
});

describe("the stock Worker", () => {
  it("answers with the number alone, asking Stripe with the key in a header", async () => {
    const asked = stripe(() => Response.json(link(20, 8)));
    const res = await get();
    expect(await res.text()).toBe("12");
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toMatch(/^application\/json/);
    expect(res.headers.get("cache-control")).toBe("public, max-age=60");
    expect(res.headers.get("set-cookie")).toBeNull();
    const [url, init] = asked.mock.calls[0]!;
    expect(url).toBe("https://api.stripe.com/v1/payment_links/plink_123");
    const sent = init.headers as Record<string, string>;
    expect(atob(sent.authorization!.replace("Basic ", ""))).toBe("rk_test_secret:");
    expect(Object.keys(sent).sort()).toEqual(["authorization", "stripe-version"]);       // nothing of the visitor's
  });

  it("asks Stripe once while the answer is kept, whatever the query", async () => {
    const asked = stripe(() => Response.json(link(20, 8)));
    for (const at of [AT, AT, `${AT}?x=1`, `${AT}?x=2`]) expect(await (await get(at)).text()).toBe("12");
    expect(asked).toHaveBeenCalledTimes(1);
  });

  it("answers null when Stripe can't be asked, says why in its log without the key, and keeps that too", async () => {
    for (const make of [
      () => Response.json({ error: { message: "Expired API Key provided: rk_test_secret" } }, { status: 401 }),
      () => new Response("not json"), () => Promise.reject(new TypeError("no network")),
    ]) {
      kept.clear();
      const asked = stripe(make);
      expect(await (await get()).text()).toBe("null");
      expect(await (await get()).text()).toBe("null");
      expect(asked).toHaveBeenCalledTimes(1);
    }
    expect(logged).toHaveLength(3);
    expect(logged[0]).toBe("No stock count: Stripe answered 401");
    expect(logged.join()).not.toContain("secret");
  });

  it("answers null, Stripe not asked, until the key and the payment link are set, and with a full key", async () => {
    const asked = stripe(() => Response.json(link(20, 8)));
    const cases: [Parameters<typeof worker.fetch>[1], RegExp][] = [
      [{}, /STRIPE_KEY is not set/], [{ PAYMENT_LINK_ID: "plink_123" }, /STRIPE_KEY is not set/],
      [{ ...ENV, PAYMENT_LINK_ID: "" }, /PAYMENT_LINK_ID is not set/], [{ ...ENV, STRIPE_KEY: "sk_test_secret" }, /not a restricted key/],
      [{ ...ENV, PAYMENT_LINK_ID: "../balance" }, /not a payment link's id/],
    ];
    for (const [env, why] of cases) {
      kept.clear();
      expect(await (await get(AT, env)).text()).toBe("null");
      expect(logged.at(-1)).toMatch(why);
    }
    expect(asked).not.toHaveBeenCalled();
    expect(logged.join()).not.toContain("secret");
  });

  it("has nothing at any other address, and answers GET alone", async () => {
    const asked = stripe(() => Response.json(link(20, 8)));
    expect((await get("https://splinelink.com/api/stockpile")).status).toBe(404);
    expect((await get(AT, ENV, { method: "POST" })).status).toBe(405);
    expect(asked).not.toHaveBeenCalled();
  });
});
