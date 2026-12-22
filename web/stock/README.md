# The stock count

How many chains are left, beside the Buy button on `/buy/` (D42 in `docs/web-build.md`): "12 chains left", or "Sold
out" with the button off. The page asks `https://splinelink.com/api/stock`, which is this Worker (`worker.ts`). It asks
Stripe for the payment link, takes the number of completed payments from the link's limit, and answers with the
number alone (`12`). Stripe is asked about once a minute, however many people look, and is told nothing about them.

**The button works without it.** With no Worker deployed, no key, or Stripe not answering, the count is `null` (or
there is none), the page shows nothing beside the button and the button stays on. The payment link itself stops
selling at its limit, so the count is only what people see before they click.

- `worker.ts`: all of it. `worker.test.ts` runs with the site's unit tests (`npm test` in `web/`).
- `../src/buy/stock.ts` and `../src/buy/buy.ts`: the page's side.
- No packages of its own: the site's TypeScript, Biome, knip and vitest check it, and Wrangler comes from `npx`.

## Setting it up

`PLACEHOLDER` marks what is missing in the code. **The Stripe key never goes in the repository**, in `wrangler.toml`, a
GitHub variable or a commit: it is a secret kept by Cloudflare.

1. **The payment link**, in Stripe: a limit on the number of payments equal to the stock, one chain an order (Stripe
   counts orders, so an order of two would leave the count one too high: no adjustable quantity), and a message for
   when it is sold out. Restocking: raise the limit, or make a new link and change it in steps 2 and 4.
2. **Its id**, `plink_…`, in `wrangler.toml` (`PAYMENT_LINK_ID`), committed. It isn't secret, and isn't the end of the
   link's `buy.stripe.com` address: the Stripe dashboard has it in the address of the payment link's own page.
3. **A restricted key**, in Stripe (API keys, Create restricted key): *Payment Links: Read* and nothing else. It starts
   with `rk_live_`. The Worker refuses a full key (`sk_…`).
4. **`BUY_URL`**, the GitHub repository variable: the payment link's address (`../README.md`, Deploying). Then run
   Deploy: it puts up this Worker too once `BUY_URL` is set, and the Buy button is on.
5. **The key as a secret**, in the Cloudflare dashboard: Workers & Pages, `splinelink-stock`, Settings, Variables and
   Secrets, Add, type *Secret*, name `STRIPE_KEY`. Or, in this folder:

   ```bash
   npx wrangler@4.163.0 secret put STRIPE_KEY
   ```

   A later deploy keeps it.
6. **Check:** the address answers with the number, within a minute of the key being set.

   ```bash
   curl -s https://splinelink.com/api/stock
   ```

   `null`: the Worker's log says why (the dashboard's Logs, or `npx wrangler@4.163.0 tail`): the key or the id not set,
   a key that isn't restricted, or Stripe's status (401 a wrong key, 403 one without *Payment Links: Read*, 404 an id
   from the other of test and live). A link with no limit, or one turned off by hand with some left, is `null` too. The
   site's 404 page: the Worker isn't deployed, or its route isn't there.

The Worker is on a route, `splinelink.com/api/stock*`, which goes before the site's own Worker on the same address. A
route needs its host's DNS record to be proxied (the orange cloud); the site's custom domain makes that record, so look
there if the address keeps giving the site's 404 page. If the deploy is refused the route, the API token lacks *Workers
Routes: Edit* on the zone `splinelink.com`.

## Trying it here

With a test key and a test payment link, in a file git ignores (`.dev.vars`):

```
STRIPE_KEY=rk_test_…
PAYMENT_LINK_ID=plink_…
```

```bash
npx wrangler@4.163.0 dev
```

Then open `/api/stock` at the address it prints. Tried on 2026-12-22 under Cloudflare's runtime with a stand-in for
Stripe: one question to Stripe for three visits, nothing of the visitor's in it. Not yet tried against Stripe itself.
