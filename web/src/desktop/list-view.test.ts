// @vitest-environment happy-dom
// The list's view drawn in a DOM: what each tile says, and that drawing it again keeps each tile's element (its
// focus) and moves it with its curve. list-view.ts imports the page's state, which reads the page's elements and
// address: replaced here by the little the view itself needs.
import { describe, expect, it, vi } from "vitest";

vi.mock("./state", () => ({}));
vi.mock("./curve-edits", () => ({}));
vi.mock("./fusion-ui", () => ({}));

const { listView, moveTo } = await import("./list-view");
const { render } = await import("../ui/html");
type TileModel = import("./list-view").TileModel;

const tile = (id: string, more: Partial<TileModel> = {}): TileModel => ({
  id, current: false, flash: false, label: `${id}, 10:00, OK`, tip: `${id}.jpg · now`, drawing: `<svg class="d" viewBox="0 0 1 1"></svg>`,
  star: false, name: "", check: false, ...more,
});
const none = { pick: () => {}, showDraft: () => {}, key: () => {} };

describe("the list of curves", () => {
  it("draws a tile per curve: the drawing, the star and name over it, the Check dot; the draft on top", () => {
    const ul = document.createElement("ul");
    render(listView({
      draft: { name: "new.jpg", state: "measuring…", current: true },
      tiles: [tile("a", { star: true, name: `<b>Pipe</b>`, check: true }), tile("b", { current: true, flash: true })],
    }, none), ul);
    const tiles = [...ul.querySelectorAll<HTMLElement>(".tile")];
    expect(tiles.map((t) => t.dataset.id ?? "draft")).toEqual(["draft", "a", "b"]);
    expect(tiles[0]!.getAttribute("aria-label")).toBe("new.jpg, not added: measuring…");
    expect(tiles[1]!.querySelector(".tl span")!.textContent).toBe("<b>Pipe</b>");      // a name is text, never markup
    expect(tiles[1]!.querySelector(".tl b")).toBeNull();
    expect(tiles[1]!.querySelectorAll(".tl svg, .dot.chk")).toHaveLength(2);
    expect(tiles[1]!.querySelector("svg.d")!.namespaceURI).toBe("http://www.w3.org/2000/svg");
    expect(tiles[2]!.getAttribute("aria-current")).toBe("true");
    expect(tiles[2]!.className).toBe("tile flash");
    expect(tiles[2]!.querySelector(".tl")).toBeNull();
  });

  it("keeps each tile's element, and the focus, as the list is drawn again with a new curve on top", () => {
    const ul = document.createElement("ul");
    document.body.append(ul);
    render(listView({ draft: null, tiles: [tile("a"), tile("b")] }, none), ul);
    const b = ul.querySelector<HTMLElement>('[data-id="b"]')!;
    b.focus();
    render(listView({ draft: null, tiles: [tile("c"), tile("a"), tile("b", { current: true })] }, none), ul);
    expect(ul.querySelector('[data-id="b"]')).toBe(b);
    expect(document.activeElement).toBe(b);
    expect(b.getAttribute("aria-current")).toBe("true");
    ul.remove();
  });

  it("hands clicks and keys on with the tile's curve", () => {
    const ul = document.createElement("ul");
    const picked: string[] = [], keys: string[] = [];
    let draft = 0;
    render(listView({ draft: { name: "x", state: "", current: false }, tiles: [tile("a"), tile("b")] },
      { pick: (id) => picked.push(id), showDraft: () => draft++, key: (ev, id) => keys.push(`${id} ${ev.key}`) }), ul);
    ul.querySelector<HTMLElement>('[data-id="b"]')!.click();
    ul.querySelector<HTMLElement>("[data-draft]")!.click();
    ul.querySelector('[data-id="a"]')!.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
    expect([picked, draft, keys]).toEqual([["b"], 1, ["a ArrowDown"]]);
  });

  it("moves with the arrow keys a tile or a row at a time, Home and End to the ends, within the list", () => {
    expect(moveTo("ArrowRight", 2, 10, 3)).toBe(3);
    expect(moveTo("ArrowLeft", 0, 10, 3)).toBe(0);
    expect(moveTo("ArrowDown", 8, 10, 3)).toBe(9);
    expect(moveTo("ArrowUp", 4, 10, 3)).toBe(1);
    expect(moveTo("Home", 4, 10, 3)).toBe(0);
    expect(moveTo("End", 4, 10, 3)).toBe(9);
    expect(moveTo("Enter", 4, 10, 3)).toBeUndefined();
  });
});
