import { describe, expect, it } from "vitest";
import { checkoutHref } from "./buy";

describe("checkoutHref", () => {
  it("is the build's https checkout address", () => {
    expect(checkoutHref(" https://buy.stripe.com/test_abc ")).toBe("https://buy.stripe.com/test_abc");
  });
  it("is null with no address, a blank one, or one that isn't https", () => {
    for (const none of [undefined, "", "http://example.com/pay", "javascript:alert(1)", "not a url"]) expect(checkoutHref(none)).toBeNull();
  });
});
