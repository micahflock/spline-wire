import { describe, expect, it } from "vitest";
import { CurveEdits, type EditedCurves } from "./undo";

/** A curve's corners and side, as the inbox keeps them. */
function curves(): EditedCurves {
  const corners = new Map<string, [number, number][]>(), swaps = new Set<string>();
  return {
    cornersOf: (id) => corners.get(id) ?? [],
    setCorners: (id, m) => void corners.set(id, [...m]),
    isSwapped: (id) => swaps.has(id),
    setSwapped: (id, on) => void (on ? swaps.add(id) : swaps.delete(id)),
  };
}

describe("Undo and Reset of the corners and side changed here", () => {
  it("undoes each change in turn, per curve", () => {
    const c = curves(), edits = new CurveEdits(() => c);
    expect(edits.canUndo("a")).toBe(false);
    edits.setCorners("a", [[3, 0]]);
    edits.swap("a");
    edits.setCorners("b", [[5, 1]]);
    expect([c.cornersOf("a"), c.isSwapped("a")]).toEqual([[[3, 0]], true]);
    expect(edits.undo("a")).toBe(true);
    expect([c.cornersOf("a"), c.isSwapped("a")]).toEqual([[[3, 0]], false]);
    expect(edits.undo("a")).toBe(true);
    expect(c.cornersOf("a")).toEqual([]);
    expect(edits.undo("a")).toBe(false);
    expect(c.cornersOf("b")).toEqual([[5, 1]]);           // another curve's changes are its own
  });

  it("takes no step for corners that did not change", () => {
    const c = curves(), edits = new CurveEdits(() => c);
    edits.setCorners("a", []);
    expect(edits.canUndo("a")).toBe(false);
  });

  it("resets to smooth and the measured side, and Undo brings the changes back", () => {
    const c = curves(), edits = new CurveEdits(() => c);
    expect(edits.reset("a")).toBe(false);                   // nothing to reset
    edits.setCorners("a", [[3, 0], [7, 1]]);
    edits.swap("a");
    expect(edits.canReset("a")).toBe(true);
    expect(edits.reset("a")).toBe(true);
    expect([c.cornersOf("a"), c.isSwapped("a"), edits.canReset("a")]).toEqual([[], false, false]);
    edits.undo("a");
    expect([c.cornersOf("a"), c.isSwapped("a")]).toEqual([[[3, 0], [7, 1]], true]);
  });

  it("forgets a curve's steps when it changes on the phone, and keeps at most 100", () => {
    const c = curves(), edits = new CurveEdits(() => c);
    for (let i = 0; i < 120; i++) edits.setCorners("a", [[i, 0]]);
    let n = 0;
    while (edits.undo("a")) n++;
    expect(n).toBe(100);
    edits.swap("a");
    edits.forget("a");
    expect(edits.canUndo("a")).toBe(false);
  });

  it("reads the inbox anew each time (another tab's change makes a new one)", () => {
    let c = curves();
    const edits = new CurveEdits(() => c);
    edits.swap("a");
    c = curves();
    expect(edits.canReset("a")).toBe(false);
    edits.undo("a");
    expect(c.isSwapped("a")).toBe(false);
  });
});
