// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";
import { parseLink, type PresetNumbers } from "../pipeline/chainlink";
import vectors from "../pipeline/chainlink-vectors.json";
import { render, type TemplateResult } from "../ui/html";
import { TEST_CARD, phoneDebugUrl, testCardCode, testCardLink, testCardView } from "./test-card";

const P = (vectors as unknown as { presets: PresetNumbers }).presets;

/** A view drawn into an element of its own. */
function drawn(view: TemplateResult): HTMLElement {
  const box = document.createElement("div");
  render(view, box);
  return box;
}
const card = (pitch: string, halfWidth: string, debugUrl: string, typed = () => {}) => drawn(testCardView(pitch, halfWidth, P, debugUrl, typed));

describe("the test chain card (debug mode)", () => {
  it("starts at the owner's chain, the link splinelink chain-link makes", () => {
    const r = testCardLink(TEST_CARD.base, TEST_CARD.pitch, TEST_CARD.halfWidth, P);
    expect(r).toEqual({ url: "https://splinelink.com/phone/#cal=1;base=snap;p=12.94;h=4.44;k=l" });
    const box = card(TEST_CARD.pitch, TEST_CARD.halfWidth, phoneDebugUrl("https://splinelink.com/"));
    expect(box.querySelector("[data-card-code] svg.qr")).not.toBeNull();
    expect(box.querySelector("[data-card-link]")!.textContent).toContain("k=l");
  });

  it("shows the phone page's debug link as a second code, for the Scan key", () => {
    expect(phoneDebugUrl("https://splinelink.com/")).toBe("https://splinelink.com/phone/?debug");
    expect(phoneDebugUrl("http://127.0.0.1:4173/")).toBe("http://127.0.0.1:4173/phone/?debug");
    expect(phoneDebugUrl("https://example.github.io/splinelink/")).toBe("https://example.github.io/splinelink/phone/?debug");
    const box = card(TEST_CARD.pitch, TEST_CARD.halfWidth, "https://splinelink.com/phone/?debug");
    expect(box.querySelectorAll("svg.qr")).toHaveLength(2);
    expect(box.querySelector("[data-debug-code] h3")!.textContent).toBe("Phone debug mode");
    expect(box.querySelector("[data-debug-code] svg.qr")!.getAttribute("aria-label")).toBe("QR code: phone debug mode");
    expect(box.querySelector("[data-debug-link]")!.textContent).toBe("https://splinelink.com/phone/?debug");
    // The debug code stays when the card's numbers are refused.
    const refused = card("abc", "", "https://splinelink.com/phone/?debug");
    expect(refused.querySelector("[data-card-code] svg.qr")).toBeNull();
    expect(refused.querySelector("[data-debug-code] svg.qr")).not.toBeNull();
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
    expect(drawn(testCardCode("abc", "", P)).querySelector('[role="alert"]')!.textContent).toMatch(/\w/);
  });

  it("hands on both numbers as either is typed, and draws again in place, keeping the fields", () => {
    const got: string[][] = [];
    const box = document.createElement("div");
    const draw = (p: string, h: string) => render(testCardView(p, h, P, "https://splinelink.com/phone/?debug", (a, b) => {
      got.push([a, b]);
      draw(a, b);
    }), box);
    draw(TEST_CARD.pitch, TEST_CARD.halfWidth);
    const pitch = box.querySelector<HTMLInputElement>("#card-pitch")!;
    pitch.value = "12.98";
    pitch.dispatchEvent(new Event("input", { bubbles: true }));
    expect(got).toEqual([["12.98", "4.44"]]);
    expect(box.querySelector("#card-pitch")).toBe(pitch);
    expect(box.querySelector("[data-card-link]")!.textContent).toContain(";p=12.98;h=4.44;");
  });
});
