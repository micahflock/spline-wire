// The stock count beside /buy/'s button (D42 in docs/web-build.md): a Worker of its own at splinelink.com/api/stock that
// asks Stripe how many chains the payment link can still sell and answers with that number alone, as JSON: `12`, or
// `null` when it can't be told. The page (../src/buy/stock.ts) then shows no count and keeps its button on.
//
// It holds the Stripe key, a restricted, read-only one, as the Cloudflare secret STRIPE_KEY: never in the repository, in
// an answer or in a log. Nothing about the visitor goes to Stripe. Setting it up: README.md in this folder.

interface Env {
  /** A Cloudflare secret (README.md): `rk_live_…`, or `rk_test_…` to try it out. Unset, the answer is null. */
  STRIPE_KEY?: string;
  /** wrangler.toml: the payment link's id, `plink_…`. Not a secret. Unset, the answer is null. */
  PAYMENT_LINK_ID?: string;
}

/** The part of Cloudflare's ExecutionContext used here. */
interface Context {
  waitUntil(work: Promise<unknown>): void;
}

const PATH = "/api/stock";
/** How long an answer is kept, s: in Cloudflare's cache, so that Stripe is asked about once a minute however many
 * people look, and in the visitor's browser. */
const KEEP_S = 60;
const STRIPE_TIMEOUT_MS = 5000;
/** The version of Stripe's API the answer is read by: pinned, so that the account's default can change. */
const STRIPE_VERSION = "2026-12-16.endive";

/** How many the payment link can still sell, by Stripe's own record of it: its limit on completed payments less those
 * completed. Null for one with no limit, or one turned off with some left (Stripe turns a sold-out one off itself):
 * the checkout says why it is closed, and "Sold out" would not be true. */
export function chainsLeft(link: unknown): number | null {
  const { active, restrictions } = (link ?? {}) as {
    active?: unknown; restrictions?: { completed_sessions?: { limit?: unknown; count?: unknown } | null } | null;
  };
  const { limit, count } = restrictions?.completed_sessions ?? {};
  if (!Number.isInteger(limit) || !Number.isInteger(count)) return null;
  const left = Math.max(0, (limit as number) - (count as number));
  return left > 0 && active !== true ? null : left;
}

/** The count from Stripe. An error says what is wrong for the Worker's log, without the key. */
async function askStripe(env: Env): Promise<number | null> {
  const key = env.STRIPE_KEY?.trim() ?? "", id = env.PAYMENT_LINK_ID?.trim() ?? "";
  if (!key || !id) throw new Error(`${key ? "PAYMENT_LINK_ID" : "STRIPE_KEY"} is not set`);
  // A full key could charge and refund: only a restricted one belongs here.
  if (!key.startsWith("rk_")) throw new Error("STRIPE_KEY is not a restricted key (rk_…)");
  if (!/^plink_\w+$/.test(id)) throw new Error("PAYMENT_LINK_ID is not a payment link's id (plink_…)");
  const res = await fetch(`https://api.stripe.com/v1/payment_links/${id}`, {
    headers: { authorization: `Basic ${btoa(`${key}:`)}`, "stripe-version": STRIPE_VERSION },
    signal: AbortSignal.timeout(STRIPE_TIMEOUT_MS),
  });
  if (!res.ok) throw new Error(`Stripe answered ${res.status}`);
  return chainsLeft(await res.json());
}

export default {
  async fetch(request: Request, env: Env, ctx: Context): Promise<Response> {
    const url = new URL(request.url);
    // The route's pattern ends in * so that it takes an address with a query, and so takes /api/stock-anything too.
    if (url.pathname !== PATH) return new Response("Not found", { status: 404 });
    if (request.method !== "GET") return new Response("Method not allowed", { status: 405, headers: { allow: "GET" } });

    // One entry whatever the query: a query can't make the Worker ask Stripe again.
    const cache = (caches as unknown as { default: Cache }).default, entry = url.origin + PATH;
    const kept = await cache.match(entry);
    if (kept) return kept;

    let left: number | null = null;
    try {
      left = await askStripe(env);
    } catch (e) {
      console.error(`No stock count: ${e instanceof Error ? e.message : e}`);
    }
    // A failure is kept too: Stripe down, or the key missing, is not asked about at every visit.
    const answer = Response.json(left, { headers: { "cache-control": `public, max-age=${KEEP_S}`, "x-content-type-options": "nosniff" } });
    ctx.waitUntil(cache.put(entry, answer.clone()));
    return answer;
  },
};
