import { describe, expect, it } from "vitest";
import { pairingUrl } from "../relay/pairing";
import { codeMeaning, debugMeaning, unusedCodeText } from "./qr";

const HERE = "https://example.github.io/splinelink/phone/";
const SECRET = "UkypDe-UM7GtIrxg48MQHw";

describe("codeMeaning", () => {
  it("takes the secret from this page's pairing code", () => {
    expect(codeMeaning(pairingUrl(HERE, SECRET), HERE)).toEqual({ kind: "pair", secret: SECRET, chain: null, use: null });
    // The page open with a relay setting or a pairing already in its address.
    expect(codeMeaning(pairingUrl(HERE, SECRET), `${HERE}?relay=wss%3A%2F%2Fr.example#x`)).toEqual({ kind: "pair", secret: SECRET, chain: null, use: null });
  });

  it("takes the paired phone's chain the computer put in its code", () => {
    const chain = "1;base=snap;p=12.987;h=4.39;k=k";
    expect(pairingUrl(HERE, SECRET, chain)).toBe(`${HERE}#pair=${SECRET}&chain=${chain}`);
    expect(codeMeaning(pairingUrl(HERE, SECRET, chain), HERE)).toEqual({ kind: "pair", secret: SECRET, chain, use: null });
    // The calibration wizard's chain (D37): use=, in place of chain=.
    expect(codeMeaning(pairingUrl(HERE, SECRET, chain, "1;base=snap;p=12.94"), HERE)).toEqual({ kind: "pair", secret: SECRET, chain: null, use: "1;base=snap;p=12.94" });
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

describe("debugMeaning", () => {
  const SITE = "https://splinelink.com/phone/";

  it("turns debug mode on for this page's address with ?debug, and off with ?debug=0, as loading it would", () => {
    expect(debugMeaning(`${SITE}?debug`, SITE)).toBe(true);
    expect(debugMeaning(`${SITE}?debug=1`, SITE)).toBe(true);
    expect(debugMeaning(`${SITE}?debug=`, SITE)).toBe(true);
    expect(debugMeaning(`${SITE}?relay=wss%3A%2F%2Fr.example&debug`, SITE)).toBe(true);
    expect(debugMeaning(`${SITE}?debug=0`, SITE)).toBe(false);
    expect(debugMeaning(`${SITE}?debug=off`, SITE)).toBe(false);
    // The page open with something in its own address (a Home Screen app opens at /phone/ with nothing).
    expect(debugMeaning(`${SITE}?debug`, `${SITE}?debug=0#pair=x`)).toBe(true);
    expect(debugMeaning(`${HERE}?debug`, HERE)).toBe(true);                 // wherever the site is served
  });

  it("reads a debug link that pairs or carries a card as well; codeMeaning reads that part", () => {
    const pair = `${SITE}?debug#pair=${SECRET}`, card = `${SITE}?debug#cal=1;base=snap;p=12.94;h=4.44;k=l`;
    expect(debugMeaning(pair, SITE)).toBe(true);
    expect(codeMeaning(pair, SITE)).toEqual({ kind: "pair", secret: SECRET, chain: null, use: null });
    expect(debugMeaning(card, SITE)).toBe(true);
    expect(codeMeaning(card, SITE)).toEqual({ kind: "card", hash: "#cal=1;base=snap;p=12.94;h=4.44;k=l" });
    expect(codeMeaning(`${SITE}?debug`, SITE)).toEqual({ kind: "other" });     // debug alone: nothing else to do
  });

  it("refuses another site, another path and the site's other pages", () => {
    for (const text of [
      "https://evil.example/phone/?debug",
      "https://splinewire.com/phone/?debug",             // the old address only redirects: no page runs there
      "http://splinelink.com/phone/?debug",              // another origin: the scheme
      "https://splinelink.com:8443/phone/?debug",
      "https://splinelink.com/?debug",                   // the desktop page's own debug mode
      "https://splinelink.com/print/?debug",
      "https://splinelink.com/phone/x/?debug",
      "https://splinelink.com/phone?debug",
      "https://splinelink.com/other/phone/?debug",
    ]) expect(debugMeaning(text, SITE), text).toBeNull();
  });

  it("ignores codes that do not say", () => {
    for (const text of ["hello", "", SITE, `${SITE}?relay=x`, `${SITE}#pair=${SECRET}`, `${SITE}#debug`, "WIFI:S:x;;"]) {
      expect(debugMeaning(text, SITE), text).toBeNull();
    }
  });
});

describe("unusedCodeText", () => {
  it("says a link to this site has nothing in it for the phone", () => {
    expect(unusedCodeText("https://example.github.io/splinelink/print/", HERE))
      .toBe("That code is a link to this website (example.github.io/splinelink/print/) without a pairing, a chain or a debug setting, so nothing was done.");
  });

  it("quotes any other code, cut short, on one line", () => {
    expect(unusedCodeText("WIFI:S:home;T:WPA;P:secret;;", HERE)).toBe("That isn't a splinelink code, so nothing was done. The code reads “WIFI:S:home;T:WPA;P:secret;;”.");
    const long = `https://shop.example/item?id=${"9".repeat(80)}`;
    const said = unusedCodeText(long, HERE);
    expect(said).toMatch(/^That isn't a splinelink code, so nothing was done\. The code reads “https:\/\/shop\.example\/item\?id=9+…”\.$/);
    expect(said.length).toBeLessThan(130);
    expect(unusedCodeText("line one\n  line two", HERE)).toContain("“line one line two”");
  });
});
