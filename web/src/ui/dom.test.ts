// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";
import { $, el, esc } from "./dom";

describe("the DOM helpers", () => {
  it("escape text for HTML and SVG markup", () => {
    expect(esc(`<a href="x">'&'</a>`)).toBe("&lt;a href=&quot;x&quot;&gt;&#39;&amp;&#39;&lt;/a&gt;");
    expect(esc(null)).toBe("");
    expect(esc(undefined)).toBe("");
    expect(esc(0)).toBe("0");
  });

  it("make an element with properties and children, and find one by id", () => {
    const b = el("button", { type: "button", id: "go", className: "key" }, "Go ", el("b", {}, "now"));
    document.body.replaceChildren(b);
    expect($<HTMLButtonElement>("go")).toBe(b);
    expect(b.type).toBe("button");
    expect(b.className).toBe("key");
    expect(b.innerHTML).toBe("Go <b>now</b>");
  });
});
