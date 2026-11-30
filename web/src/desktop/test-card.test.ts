import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { parseLink, type PresetNumbers } from "../pipeline/chainlink";
import { TEST_CARD, testCardCode, testCardHtml, testCardLink } from "./test-card";

const VECTORS = new URL("../pipeline/chainlink-vectors.json", import.meta.url);
const P = (JSON.parse(new TextDecoder().decode(readFileSync(VECTORS))) as { presets: PresetNumbers }).presets;

describe("the test chain card (debug mode)", () => {
  it("starts at the owner's chain, the link splinewire chain-link makes", () => {
    const r = testCardLink(TEST_CARD.base, TEST_CARD.pitch, TEST_CARD.halfWidth, P);
    expect(r).toEqual({ url: "https://micahflock.github.io/spline-wire/phone/#cal=1;base=snap;p=12.94;h=4.44;k=l" });
    const html = testCardHtml(TEST_CARD.pitch, TEST_CARD.halfWidth, P);
    expect(html).toContain('<svg class="qr"');
    expect(html).toContain("k=l");
  });

  it("reads back as the numbers typed, a comma allowed, the half width optional", () => {
    const r = testCardLink("snap", "12,98", "", P);
    expect("url" in r && parseLink(r.url, P)).toMatchObject({ base: "snap", pitch_mm: 12.98 });
    expect("url" in r && r.url).not.toContain(";h=");
  });

  it("says why there is no card for numbers a card would refuse", () => {
    expect(testCardLink("snap", "", "", P)).toHaveProperty("error");
    expect(testCardLink("snap", "14", "", P)).toHaveProperty("error");      // outside the pitch band
    expect(testCardLink("snap", "12.94", "44.4", P)).toHaveProperty("error"); // a moved decimal point
    expect(testCardCode("abc", "", P)).toContain('role="alert"');
  });
});
