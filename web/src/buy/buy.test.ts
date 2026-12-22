// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { checkoutHref, mountBuy } from "./buy";
import { stockLeft, stockText } from "./stock";

const CHECKOUT = "https://buy.stripe.com/test_abc", STOCK = "https://splinelink.com/api/stock";

afterEach(() => vi.unstubAllGlobals());
/** The stock Worker's answer, or its failing; the calls made. */
const answer = (make: () => Response | Promise<Response>) => {
  const asked = vi.fn(async (_url: string) => make());
  vi.stubGlobal("fetch", asked);
  return asked;
};

describe("checkoutHref", () => {
  it("is the build's https checkout address", () => {
    expect(checkoutHref(` ${CHECKOUT} `)).toBe(CHECKOUT);
  });
  it("is null with no address, a blank one, or one that isn't https", () => {
    for (const none of [undefined, "", "http://example.com/pay", "javascript:alert(1)", "not a url"]) expect(checkoutHref(none)).toBeNull();
  });
});

describe("the stock count", () => {
  it("is said as a number of chains, or sold out", () => {
    expect([12, 2, 1, 0].map(stockText)).toEqual(["12 chains left", "2 chains left", "1 chain left", "Sold out"]);
  });
  it("is null when the lookup fails or says anything but a count", async () => {
    for (const make of [
      () => Response.json(null), () => Response.json(-1), () => Response.json(1.5), () => Response.json("12"), () => Response.json({ left: 12 }),
      () => Response.json(12, { status: 503 }), () => new Response("<!doctype html>"), () => Promise.reject(new TypeError("no network")),
    ]) {
      answer(make);
      expect(await stockLeft(STOCK)).toBeNull();
    }
  });
});

describe("the Buy button", () => {
  let button: HTMLAnchorElement, stock: HTMLElement;
  beforeEach(() => {
    document.body.innerHTML = '<a id="b" role="link" aria-disabled="true">Buy a chain</a><p id="s" role="status"></p>';
    button = document.querySelector("#b")!;
    stock = document.querySelector("#s")!;
  });
  const on = () => [button.getAttribute("href"), button.getAttribute("aria-disabled")];

  it("is on with the count beside it", async () => {
    const asked = answer(() => Response.json(12));
    await mountBuy(button, stock, CHECKOUT, STOCK);
    expect(asked.mock.calls).toEqual([[STOCK]]);
    expect(on()).toEqual([CHECKOUT, "false"]);
    expect(stock.textContent).toBe("12 chains left");
  });

  it("is off when sold out", async () => {
    answer(() => Response.json(0));
    await mountBuy(button, stock, CHECKOUT, STOCK);
    expect(on()).toEqual([null, "true"]);
    expect(stock.textContent).toBe("Sold out");
  });

  it("is on before the count comes, and stays on with no count when none does", async () => {
    let fail!: (e: Error) => void;
    answer(() => new Promise((_, reject) => { fail = reject; }));
    const done = mountBuy(button, stock, CHECKOUT, STOCK);
    expect(on()).toEqual([CHECKOUT, "false"]);
    fail(new TypeError("no network"));
    await done;
    expect(on()).toEqual([CHECKOUT, "false"]);
    expect(stock.textContent).toBe("");
  });

  it("is off, and the count not asked for, in a build with no checkout", async () => {
    const asked = answer(() => Response.json(12));
    await mountBuy(button, stock, undefined, STOCK);
    expect(on()).toEqual([null, "true"]);
    expect(stock.textContent).toBe("");
    expect(asked).not.toHaveBeenCalled();
  });
});
