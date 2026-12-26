import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_SETTINGS, type Settings } from "../phone/settings";
import { blankStats } from "./info";
import { StreamControl, type ViewState } from "./stream-control";

const MAIN = { deviceId: "main", label: "camera2 0, facing back" }, WIDE = { deviceId: "wide", label: "camera2 2, facing back" };

class Track {
  readyState: "live" | "ended" = "live";
  private onended: (() => void)[] = [];
  constructor(readonly deviceId: string, readonly label: string) {}
  addEventListener(_: string, f: () => void) {
    this.onended.push(f);
  }
  stop() {
    this.readyState = "ended";                                     // no "ended" event for a stop from the page
  }
  /** The phone ends it (iOS, as another camera opens). */
  end() {
    this.readyState = "ended";
    for (const f of this.onended) f();
  }
  getSettings = () => ({ deviceId: this.deviceId, width: 4032, height: 3024 });
  getCapabilities = () => ({ width: { max: 4032 }, height: { max: 3024 } });
  applyConstraints = async () => {};
  getConstraints = () => ({});
}

/** A phone with the two cameras. `deny(id, others live, nth time asked)`: the error's name, or null to open it. */
function phone(deny: (id: string, live: Track[], nth: number) => string | null) {
  const tracks: Track[] = [], calls: string[] = [], asked = new Map<string, number>();
  const getUserMedia = async (c: { video: { deviceId?: { exact: string } } }) => {
    const id = c.video.deviceId?.exact ?? WIDE.deviceId, nth = (asked.get(id) ?? 0) + 1;
    asked.set(id, nth);
    const no = deny(id, tracks.filter((t) => t.readyState === "live" && t.deviceId !== id), nth);
    calls.push(`${id} ${no ?? "ok"}`);
    if (no) throw new DOMException("no", no);
    const t = new Track(id, id === "main" ? MAIN.label : WIDE.label);
    tracks.push(t);
    return { getTracks: () => [t], getVideoTracks: () => [t] };
  };
  vi.stubGlobal("navigator", { mediaDevices: { getUserMedia } });
  return { tracks, calls };
}

function control(ended = () => {}, settings: Partial<Settings> = {}) {
  const view: ViewState = { gen: 1, shooting: false };
  const el = () => ({ dataset: {}, setAttribute: () => {} }) as unknown as HTMLElement;
  const video = { play: async () => {}, videoWidth: 3024, videoHeight: 4032 } as unknown as HTMLVideoElement;
  return { view, c: new StreamControl(video, blankStats(), view, () => ({ ...DEFAULT_SETTINGS, ...settings }), { torch: el(), dim: el(), live: el() }, ended) };
}

describe("switching from the camera the phone gave to the main one", () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });
  const opened = async (deny: Parameters<typeof phone>[0], ended?: () => void) => {
    const p = phone(deny), k = control(ended);
    await k.c.attach(await k.c.request(null), 1);
    expect(k.c.current()).toEqual(WIDE);
    return { ...p, ...k };
  };
  const switched = async (k: Awaited<ReturnType<typeof opened>>) => {
    const done = k.c.switchTo(MAIN, 1).then(() => "ok", (e: Error) => e.name);
    await vi.advanceTimersByTimeAsync(5000);
    return done;
  };

  it("opens it beside the other where the phone can, and stops the other then", async () => {
    const k = await opened(() => null);
    expect(await switched(k)).toBe("ok");
    expect(k.calls).toEqual(["wide ok", "main ok"]);
    expect(k.c.current()).toEqual(MAIN);
    expect(k.tracks.map((t) => t.readyState)).toEqual(["ended", "live"]);
  });

  it("stops the other first where the phone runs one at a time, and asks again while it is being freed", async () => {
    for (const busy of ["NotReadableError", "AbortError"]) {
      const ended = vi.fn();
      // Freed only by the third time it is asked for.
      const k = await opened((id, live, nth) => (live.length || (id === "main" && nth < 3) ? busy : null), ended);
      expect(await switched(k)).toBe("ok");
      expect(k.calls).toEqual(["wide ok", `main ${busy}`, `main ${busy}`, "main ok"]);
      expect(k.c.current()).toEqual(MAIN);
      expect(k.c.liveTracks()).toBe(1);
      expect(ended).not.toHaveBeenCalled();
    }
  });

  it("goes back to the other if the main one will not open at all", async () => {
    const k = await opened((id) => (id === "main" ? "NotReadableError" : null));
    expect(await switched(k)).toBe("ok");
    expect(k.c.current()).toEqual(WIDE);
    expect(k.c.liveTracks()).toBe(1);
    expect(k.c.fast).toBe(false);
    // Nor the other again: the error, for the view to say.
    const none = await opened((id, _, nth) => (id === "main" || nth > 1 ? "NotReadableError" : null));
    expect(await switched(none)).toBe("NotReadableError");
    expect(none.c.switching).toBe(false);
  });

  it("keeps the other, never stopped, when the browser refuses a second request (Firefox on a Pixel)", async () => {
    for (const no of ["NotAllowedError", "OverconstrainedError"]) {
      const k = await opened((id) => (id === "main" ? no : null));
      expect(await switched(k)).toBe("ok");
      expect(k.calls).toEqual(["wide ok", `main ${no}`]);
      expect(k.tracks.map((t) => t.readyState)).toEqual(["live"]);
    }
  });

  it("opens the other again when the phone ended it and the main one failed (iOS)", async () => {
    const ended = vi.fn();
    const k = await opened((id, live) => {
      if (id !== "main") return null;
      for (const t of live) t.end();
      return "OverconstrainedError";
    }, ended);
    expect(await switched(k)).toBe("ok");
    expect(k.calls).toEqual(["wide ok", "main OverconstrainedError", "wide ok"]);
    expect(k.c.current()).toEqual(WIDE);
    expect(ended).not.toHaveBeenCalled();                          // switching: the view stays open
  });

  it("asks for nothing more once the view has closed, and leaves no camera on", async () => {
    const k = await opened((id, live) => (live.length || id === "main" ? "NotReadableError" : null));
    const done = k.c.switchTo(MAIN, 1);
    await vi.advanceTimersByTimeAsync(100);
    k.view.gen++;
    k.c.release();
    const asked = k.calls.length;
    await vi.advanceTimersByTimeAsync(5000);
    await done;
    expect(k.calls.length).toBe(asked);
    expect(k.tracks.every((t) => t.readyState === "ended")).toBe(true);
  });
});
