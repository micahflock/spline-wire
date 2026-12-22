import { describe, expect, it } from "vitest";
import { blankStats, breaksText, focalText, infoLines, push } from "./info";

describe("the live view's info", () => {
  it("has the same lines before any frame, a dash for each value still to come", () => {
    const st = blankStats();
    st.browser = "Chrome 140 · Android 15 · Pixel 8 · build 12";
    st.size = "0×0";
    st.focal = "focal estimated";
    expect(infoLines(st, { fast: false, sharpness: null, grab: null })).toEqual([
      "Chrome 140 · Android 15 · Pixel 8 · build 12", "camera", "open –", "0×0, video gray", "focal estimated",
      "frame –", "region –", "analysis –", "sharpness –", "holds broken –", "light –, torch –", "qr –", "grab –"]);
  });

  it("writes the figures out once there are some", () => {
    const st = blankStats();
    Object.assign(st, { camera: "camera2 0, facing back", opening: "0 start, 420 meta 3024×4032", size: "1440×1920 (fast)",
      stream: "fast: the focal length is known", shows: "chain", focal: "26.0 mm (Settings)", grabMs: [10, 30, 20], blobMs: [4, 6, 5],
      region: "track 722×605", workSize: "work standard", analyseMs: [100, 300, 200, 400], breaks: "moving 3", light: "ok", torch: "off",
      qr: "3 × page 0.1 ms", loop: "animation frames (no video frame for 1000 ms)" });
    const lines = infoLines(st, { fast: true, sharpness: 0.734, grab: "worker gpu" });
    expect(lines.slice(1)).toEqual(["camera2 0, facing back", "open 0 start, 420 meta 3024×4032",
      "1440×1920 (fast), video hidden",                                   // the stream's reason only when it is not fast
      "26.0 mm (Settings)", "frame 20+5 ms, animation frames (no video frame for 1000 ms)", "region track 722×605, work standard",
      "analysis 300 ms", "sharpness 0.73", "holds broken moving 3", "light ok, torch off", "qr 3 × page 0.1 ms", "worker gpu"]);
    st.shows = "color";
    st.loop = "video frames";
    expect(infoLines(st, { fast: false, sharpness: null, grab: null })[3]).toBe("1440×1920 (fast), fast: the focal length is known");
    expect(infoLines(st, { fast: false, sharpness: null, grab: null })[5]).toBe("frame 20+5 ms");
  });

  it("times frames by the last 30", () => {
    const st = blankStats();
    for (let i = 0; i < 60; i++) {
      push(st.grabMs, i < 30 ? 100 : 10);
      push(st.blobMs, 1);
    }
    expect(infoLines(st, { fast: false, sharpness: null, grab: null })[5]).toBe("frame 10+1 ms");
  });

  it("says where the focal length came from", () => {
    const f = { px: 3000, focal35: 26, lens: null };
    expect(focalText(null)).toBe("focal estimated");
    expect(focalText({ ...f, from: "lens" })).toBe("26.0 mm (this camera's last photo)");
    expect(focalText({ ...f, from: "override" })).toBe("26.0 mm (override)");
    expect(focalText({ ...f, from: "saved" })).toBe("26.0 mm (Settings)");
  });

  it("lists the holds broken, most first", () => {
    expect(breaksText({})).toBe("");
    expect(breaksText({ tilted: 1, moving: 3, "pins-missing": 2 })).toBe("moving 3, pins-missing 2, tilted 1");
  });

  it("keeps the latest 300 timings, to 0.01 ms", () => {
    const list: number[] = [];
    for (let i = 0; i < 310; i++) push(list, i + 0.123456);
    expect(list).toHaveLength(300);
    expect(list[0]).toBe(10.12);
    expect(list.at(-1)).toBe(309.12);
  });
});
