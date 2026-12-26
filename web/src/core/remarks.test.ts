// remarks.ts against splinelink/remarks.py, through remarks-vectors.json (tests/test_remarks.py holds Python to the
// same file): the same codes, parameters and sentences on both sides, and words for each on the pages.
import { describe, expect, it } from "vitest";
import { readRemark as onDesktop } from "../desktop/wording";
import { errorAdvice, errorTitle, readRemark as onPhone } from "../phone/wording";
import vectors from "./remarks-vectors.json";
import { parseRemarks, PROBLEMS, REMARKS, sentence, type Problem, type Remark } from "./remarks";

const remarks = vectors.remarks as [Remark, string][];
const problems = vectors.problems as Problem[];
const LIMITS = { remarks: 50, textChars: 500 };
const codes = (list: { code: string }[]) => [...new Set(list.map((r) => r.code))].sort();

describe("remarks and problems", () => {
  it("have Python's codes", () => {
    expect(codes(remarks.map(([r]) => r))).toEqual(Object.keys(REMARKS).sort());
    expect(codes(problems)).toEqual(Object.keys(PROBLEMS).sort());
    for (const p of problems) expect(Object.keys(p).slice(1), p.code).toEqual(Object.keys(PROBLEMS[p.code]));
  });

  it("are written in the JSON file with Python's sentences", () => {
    for (const [r, text] of remarks) expect(sentence(r)).toBe(text);
  });

  it("have words of their own on both pages, by touch and by mouse, never Python's sentence", () => {
    for (const [r, text] of remarks) {
      for (const said of [onPhone(r), onPhone(r, "mouse"), onDesktop(r), onDesktop(r, true)]) {
        expect(said.title, r.code).toMatch(/^[A-Z\d]/);
        expect(said.text, r.code).toMatch(/^[A-Za-z].*\.$/);
        expect(said.text + said.title, r.code).not.toMatch(/undefined|NaN/);
        expect(said.text, r.code).not.toContain(text);
      }
    }
    for (const p of problems) {
      expect(errorTitle(p), p.code).not.toBe(errorTitle(null));
      expect(errorAdvice(p, true), p.code).not.toBe(errorAdvice(null, true));
    }
  });

  it("are checked off the network: known codes with their parameters, nothing else kept", () => {
    const all = remarks.map(([r]) => r);
    expect(parseRemarks(JSON.parse(JSON.stringify(all)), LIMITS)).toEqual(all);
    expect(parseRemarks([{ code: "pins_missing", count: 1, extra: "x" }], LIMITS)).toEqual([{ code: "pins_missing", count: 1 }]);
    for (const bad of [null, "x", ["2 pin(s) not detected"], [null], [{}], [{ code: "new_one" }], [{ code: "toString" }], [{ code: "pins_missing" }],
      [{ code: "pins_missing", count: "2" }], [{ code: "link_lengths", off_mm: Infinity }], [{ code: "truth_pins", name: 3, expected: 1, found: 2 }],
      [{ code: "truth_pins", name: "x".repeat(501), expected: 1, found: 2 }], Array(51).fill({ code: "focal_estimated" })]) {
      expect(parseRemarks(bad, LIMITS), JSON.stringify(bad)).toBeNull();
    }
  });
});
