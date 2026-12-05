import { describe, expect, it } from "vitest";
import { buyState } from "./buy";

describe("buyState", () => {
  it("is open with an https checkout address", () => {
    expect(buyState(" https://buy.stripe.com/test_abc ")).toEqual({ open: true, href: "https://buy.stripe.com/test_abc" });
  });
  it("is closed with no address, a blank one, or one that isn't https", () => {
    expect(buyState(undefined)).toEqual({ open: false });
    expect(buyState("")).toEqual({ open: false });
    expect(buyState("http://example.com/pay")).toEqual({ open: false });
    expect(buyState("javascript:alert(1)")).toEqual({ open: false });
    expect(buyState("not a url")).toEqual({ open: false });
  });
});
