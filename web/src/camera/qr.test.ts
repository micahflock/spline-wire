import { describe, expect, it } from "vitest";
import { pairingUrl } from "../relay/pairing";
import { codeMeaning } from "./qr";

const HERE = "https://example.github.io/splinelink/phone/";
const SECRET = "UkypDe-UM7GtIrxg48MQHw";

describe("codeMeaning", () => {
  it("takes the secret from this page's pairing code", () => {
    expect(codeMeaning(pairingUrl(HERE, SECRET), HERE)).toEqual({ kind: "pair", secret: SECRET, chain: null });
    // The page open with a relay setting or a pairing already in its address.
    expect(codeMeaning(pairingUrl(HERE, SECRET), `${HERE}?relay=wss%3A%2F%2Fr.example#x`)).toEqual({ kind: "pair", secret: SECRET, chain: null });
  });

  it("takes the paired phone's chain the computer put in its code", () => {
    const chain = "1;base=snap;p=12.987;h=4.39;k=k";
    expect(pairingUrl(HERE, SECRET, chain)).toBe(`${HERE}#pair=${SECRET}&chain=${chain}`);
    expect(codeMeaning(pairingUrl(HERE, SECRET, chain), HERE)).toEqual({ kind: "pair", secret: SECRET, chain });
  });

  it("does not use a code made by another copy of the site", () => {
    expect(codeMeaning(pairingUrl("https://evil.example/splinelink/phone/", SECRET), HERE))
      .toEqual({ kind: "elsewhere", where: "evil.example/splinelink/phone/" });
    expect(codeMeaning(pairingUrl("https://example.github.io/other/phone/", SECRET), HERE).kind).toBe("elsewhere");
  });

  it("knows a chain card's code, wherever the card was made for (it carries only numbers)", () => {
    const card = "https://splinelink.com/phone/#cal=1;base=snap;p=12.987;h=4.39;k=k";
    expect(codeMeaning(card, HERE)).toEqual({ kind: "card", hash: "#cal=1;base=snap;p=12.987;h=4.39;k=k" });
    // A card printed before the rename (D35) carries splinewire.com: read the same.
    expect(codeMeaning(card.replace("splinelink.com", "splinewire.com"), "https://splinelink.com/phone/"))
      .toEqual({ kind: "card", hash: "#cal=1;base=snap;p=12.987;h=4.39;k=k" });
    expect(codeMeaning(`${HERE}#cal=1;base=snap;p=13;k=0`, HERE).kind).toBe("card");      // read, and refused, by the page
  });

  it("ignores codes that are not pairing codes", () => {
    for (const text of ["hello", "", HERE, `${HERE}#pair=short`, "https://example.com/#pair=", "WIFI:S:x;;"]) {
      expect(codeMeaning(text, HERE), text).toEqual({ kind: "other" });
    }
  });
});
