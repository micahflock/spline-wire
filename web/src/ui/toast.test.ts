// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { toaster } from "./toast";

describe("the toast", () => {
  let box: HTMLElement;
  beforeEach(() => {
    vi.useFakeTimers();
    document.body.innerHTML = `<div id="toast" role="status" aria-live="polite"></div>`;
    box = document.getElementById("toast")!;
  });
  afterEach(() => vi.useRealTimers());

  it("shows its text for the page's default time, then hides", () => {
    const toast = toaster(box, { ms: 3200, shown: "show" });
    toast("Undone.");
    expect(box.textContent).toBe("Undone.");
    expect(box.classList.contains("show")).toBe(true);
    expect(box.classList.contains("act")).toBe(false);
    vi.advanceTimersByTime(3199);
    expect(box.classList.contains("show")).toBe(true);
    vi.advanceTimersByTime(1);
    expect(box.classList.contains("show")).toBe(false);
    // Still read out as a status: the element keeps its role.
    expect(box.getAttribute("role")).toBe("status");
  });

  it("stays as long as the call says", () => {
    const toast = toaster(box, { ms: 3500, shown: "on" });
    toast("Pairing: no relay", 8000);
    vi.advanceTimersByTime(7999);
    expect(box.classList.contains("on")).toBe(true);
    vi.advanceTimersByTime(1);
    expect(box.classList.contains("on")).toBe(false);
  });

  it("is replaced by a new toast, which gets its own time", () => {
    const toast = toaster(box, { ms: 3500, shown: "on" });
    toast("first", 1000, { label: "Undo", run: () => {} });
    vi.advanceTimersByTime(900);
    toast("second");
    expect(box.textContent).toBe("second");
    expect(box.querySelector("button")).toBeNull();
    expect(box.classList.contains("act")).toBe(false);
    // The first toast's time ending doesn't hide the second.
    vi.advanceTimersByTime(3499);
    expect(box.classList.contains("on")).toBe(true);
    vi.advanceTimersByTime(1);
    expect(box.classList.contains("on")).toBe(false);
  });

  it("has a key that hides it and then runs its action, which may show the next toast", () => {
    const toast = toaster(box, { ms: 3500, shown: "on" });
    const run = vi.fn(() => toast("Undone: as before."));
    toast("Debug mode is on.", 10000, { label: "Undo", run });
    expect(box.classList.contains("act")).toBe(true);
    const key = box.querySelector("button")!;
    expect(key.type).toBe("button");
    expect(key.textContent).toBe("Undo");
    expect(box.textContent).toBe("Debug mode is on. Undo");

    box.classList.remove("on");
    key.click();
    expect(run).toHaveBeenCalledOnce();
    expect(box.textContent).toBe("Undone: as before.");
    expect(box.classList.contains("on")).toBe(true);
    vi.advanceTimersByTime(3500);
    expect(box.classList.contains("on")).toBe(false);
  });

  it("hides when its key is pressed", () => {
    const toast = toaster(box, { ms: 3500, shown: "on" });
    toast("Paired.", 10000, { label: "Unpair", run: () => {} });
    box.querySelector("button")!.click();
    expect(box.classList.contains("on")).toBe(false);
  });

  it("takes its text as text, not markup", () => {
    const toast = toaster(box, { ms: 3500, shown: "on" });
    toast(`Deleted <img src=x onerror="alert(1)">`, undefined, { label: "<b>Undo</b>", run: () => {} });
    expect(box.querySelector("img, b")).toBeNull();
    expect(box.textContent).toBe(`Deleted <img src=x onerror="alert(1)"> <b>Undo</b>`);
  });

  it("keeps its own time: two toasters don't share one", () => {
    const other = document.body.appendChild(document.createElement("div"));
    const a = toaster(box, { ms: 1000, shown: "on" });
    const b = toaster(other, { ms: 1000, shown: "on" });
    a("a");
    vi.advanceTimersByTime(500);
    b("b");
    vi.advanceTimersByTime(500);
    expect(box.classList.contains("on")).toBe(false);
    expect(other.classList.contains("on")).toBe(true);
  });
});
