import { describe, expect, it } from "vitest";
import { STATUS_WORDS, tagOf, timeOf, titleOf } from "./labels";
import type { PhotoRecord } from "./photos";

const record = (more: Partial<PhotoRecord>): PhotoRecord => ({ id: "p1", name: "a.jpg", added: 0, status: "done", doc: null, failure: null, ...more }) as PhotoRecord;
const doc = (warnings: string[]) => ({ result: { warnings } }) as unknown as PhotoRecord["doc"];

describe("what the page calls a photo", () => {
  it("dates it by the time today, else by the day", () => {
    const now = new Date(2026, 11, 14, 18, 42);
    expect(timeOf({ added: new Date(2026, 11, 14, 9, 5).getTime() }, now)).toBe("09:05");
    expect(timeOf({ added: new Date(2026, 11, 13, 9, 5).getTime() }, now)).not.toContain(":");
  });

  it("is called after its time until it is named", () => {
    const now = new Date(2026, 11, 14, 18, 42);
    const r = record({ added: new Date(2026, 11, 14, 18, 40).getTime() });
    expect(titleOf(r, now)).toBe("Curve 18:40");
    r.title = { text: "Pipe, left", at: 1 };
    expect(titleOf(r, now)).toBe("Pipe, left");
  });

  it("tags it OK, Check with warnings, Failed, Bug for a bug, and waits while measuring", () => {
    expect(tagOf(record({ doc: doc([]) }))).toEqual(["ok", "OK"]);
    expect(tagOf(record({ doc: doc(["blur"]) }))).toEqual(["chk", "Check"]);
    expect(tagOf(record({ status: "error" }))).toEqual(["bad", "Failed"]);
    expect(tagOf(record({ status: "error", failure: { kind: "bug", type: "TypeError", message: "x" } as PhotoRecord["failure"] }))).toEqual(["bad", "Bug"]);
    expect(tagOf(record({ status: "measuring" }))).toEqual(["", "…"]);
    expect(tagOf(record({ status: "queued" }))).toEqual(["", "Waiting"]);
    expect(STATUS_WORDS.done).toBe("");
  });
});
