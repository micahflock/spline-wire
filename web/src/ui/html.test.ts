// @vitest-environment happy-dom
// What the pages rely on lit-html for, checked in the DOM the unit tests use: values escaped, drawing again
// keeps the elements (so focus and what is typed stay), synchronously, and the drawings' SVG strings put in as SVG.
import { describe, expect, it } from "vitest";
import { html, nothing, render, repeat, unsafeSVG } from "./html";

describe("lit-html, as the pages use it", () => {
  it("escapes values and draws again in place, at once", () => {
    const box = document.createElement("div");
    const view = (name: string, note?: string) =>
      html`<label>Name <input value=${name}></label>${note ? html`<p>${note}</p>` : nothing}`;
    render(view(`<img src=x onerror="alert(1)">`), box);
    expect(box.querySelector("img")).toBeNull();
    const input = box.querySelector("input")!;
    expect(input.value).toBe(`<img src=x onerror="alert(1)">`);
    expect(box.querySelector("p")).toBeNull();

    input.value = "typed";
    render(view(`<img src=x onerror="alert(1)">`, "a note"), box);
    expect(box.querySelector("input")).toBe(input);
    expect(input.value).toBe("typed");
    expect(box.querySelector("p")!.textContent).toBe("a note");
  });

  it("keys a list, so that an item's element moves with it", () => {
    const box = document.createElement("ul");
    const list = (ids: string[]) => html`${repeat(ids, (id) => id, (id) => html`<li data-id=${id}>${id}</li>`)}`;
    render(list(["a", "b", "c"]), box);
    const b = box.querySelector("[data-id=b]");
    render(list(["c", "b"]), box);
    expect([...box.querySelectorAll("li")].map((li) => li.textContent)).toEqual(["c", "b"]);
    expect(box.querySelector("[data-id=b]")).toBe(b);
  });

  it("puts an SVG string in as SVG", () => {
    const box = document.createElement("div");
    render(html`<svg viewBox="0 0 10 10">${unsafeSVG(`<circle cx="5" cy="5" r="2"/>`)}</svg>`, box);
    const circle = box.querySelector("circle")!;
    expect(circle.namespaceURI).toBe("http://www.w3.org/2000/svg");
  });
});
