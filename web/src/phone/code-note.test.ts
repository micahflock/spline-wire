// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { QrRead } from "../camera/qr-scan";
import { CodeNote, MARK_MS, NOTE_MS } from "./code-note";

describe("the camera's note on a QR code read", () => {
  let note: CodeNote, fallback: ReturnType<typeof vi.fn>;
  const $ = (id: string) => document.getElementById(id)!;
  const lines = () => [...$("lines").children].map((li) => li.textContent);
  const read = (text: string, fresh: boolean, corners: number[] | null = [10, 20, 110, 20, 110, 120, 10, 120]): QrRead =>
    ({ text, corners, width: 3024, height: 4032, fresh });

  beforeEach(() => {
    vi.useFakeTimers();
    document.body.innerHTML = `<svg id="mark"><polygon id="shape"></polygon></svg>
      <div id="note" hidden><b id="title"></b><ul id="lines"></ul></div>`;
    fallback = vi.fn();
    note = new CodeNote({ mark: $("mark") as unknown as SVGSVGElement, shape: $("shape") as unknown as SVGPolygonElement,
      note: $("note"), title: $("title"), lines: $("lines") }, fallback);
  });
  afterEach(() => vi.useRealTimers());

  it("outlines the code where it was read, in the video's pixels, and fades it a moment after the last read", () => {
    const say = note.read(read("A", true));
    expect(say).not.toBeNull();
    expect($("mark").getAttribute("viewBox")).toBe("0 0 3024 4032");
    expect($("shape").getAttribute("points")).toBe("10.0,20.0 110.0,20.0 110.0,120.0 10.0,120.0");
    expect($("mark").classList.contains("on")).toBe(true);
    expect($("mark").classList.contains("pop")).toBe(true);
    vi.advanceTimersByTime(MARK_MS - 100);
    expect(note.read(read("A", false, [12, 22, 112, 22, 112, 122, 12, 122]))).toBeNull();   // held in view: no new note
    expect($("shape").getAttribute("points")).toMatch(/^12\.0,22\.0/);                       // the outline follows it
    vi.advanceTimersByTime(MARK_MS - 1);
    expect($("mark").classList.contains("on")).toBe(true);
    vi.advanceTimersByTime(1);
    expect($("mark").classList.contains("on")).toBe(false);
  });

  it("says what reading the code did, with its Undo key, and goes some time after the last read or line", () => {
    const say = note.read(read("A", true))!;
    expect($("note").hidden).toBe(false);
    expect($("title").textContent).toBe("QR code read");
    const undo = vi.fn(() => say("Unpaired from that computer."));
    say("Paired with the computer. It receives the curves measured here.", 10000, { label: "Undo", run: undo });
    say("The computer is Mac, Chrome.");
    expect(lines()).toEqual(["Paired with the computer. It receives the curves measured here. Undo", "The computer is Mac, Chrome."]);
    ($("lines").querySelector("button") as HTMLButtonElement).click();
    expect(undo).toHaveBeenCalledOnce();
    expect(lines()).toEqual(["Paired with the computer. It receives the curves measured here. ", "The computer is Mac, Chrome.",
      "Unpaired from that computer."]);
    expect($("lines").querySelector("button")).toBeNull();                       // pressed once
    // Up for the 10 s the Undo line asked for (longer than NOTE_MS), as its toast would have been.
    expect(NOTE_MS).toBeLessThan(10000);
    vi.advanceTimersByTime(10000 - 1);
    expect($("note").hidden).toBe(false);
    vi.advanceTimersByTime(1);
    expect($("note").hidden).toBe(true);
    say("Late.");                                                                // the note gone: a toast
    expect(fallback).toHaveBeenCalledWith("Late.", undefined, undefined);
    expect(lines()).not.toContain("Late.");
  });

  it("stays up while the code is in view, and starts again for a code read again or another code", () => {
    const first = note.read(read("A", true))!;
    first("Debug mode is on (Settings, Debug).");
    for (let k = 0; k < 10; k++) {
      vi.advanceTimersByTime(NOTE_MS / 2);
      expect(note.read(read("A", false))).toBeNull();
    }
    expect($("note").hidden).toBe(false);
    // Read again after a gap (fresh): acted on again, and said so.
    const again = note.read(read("A", true))!;
    expect($("title").textContent).toBe("QR code read again");
    expect(lines()).toEqual([]);
    again("Debug mode is already on (Settings, Debug).");
    first("From the first read.");                                               // its note has moved on: a toast
    expect(fallback).toHaveBeenCalledWith("From the first read.", undefined, undefined);
    // Another code, even one read moments ago: its own note.
    const other = note.read(read("B", false, null))!;
    expect(other).not.toBeNull();
    expect($("title").textContent).toBe("QR code read");
    other("Not a splinelink code, so nothing was done. It reads “B”.");
    expect(lines()).toEqual(["Not a splinelink code, so nothing was done. It reads “B”."]);
  });

  it("shows nothing once the view closes, and a line still to come goes to the toast", () => {
    const say = note.read(read("A", true))!;
    note.reset();
    expect($("note").hidden).toBe(true);
    expect($("mark").classList.contains("on")).toBe(false);
    say("Paired with the computer.", 10000);
    expect(fallback).toHaveBeenCalledWith("Paired with the computer.", 10000, undefined);
    // Opened again: the first read of a code is "read", not "read again".
    note.read(read("A", true));
    expect($("title").textContent).toBe("QR code read");
  });
});
