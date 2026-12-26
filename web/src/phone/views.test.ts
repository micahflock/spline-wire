// @vitest-environment happy-dom
// The phone page's views drawn with lit-html, in the DOM the unit tests use: the history's tiles, the outbox's rows,
// the pairing's state and the setup card's rows (the page around them is checked end to end, e2e/phone.spec.ts).
import { describe, expect, it } from "vitest";
import type { MeasurementDocument } from "../core/types";
import type { LinkStatus } from "../relay/link";
import type { OutboxItem } from "../relay/outbox";
import type { Curve } from "../relay/messages";
import { render } from "../ui/html";
import { tile } from "./history-view";
import { outboxRows, pairingState } from "./pairing-view";
import type { PhotoRecord } from "./photos";
import { setupRow } from "./setup-view";
import { state, type Pairing } from "./state";

const curve = { points: [[0, 0], [10, 0], [20, 5]], pins: [[0, 0], [10, 0], [20, 5]], spline: [[0, 0], [10, 0], [20, 5]] };
const record = (more: Partial<PhotoRecord> = {}): PhotoRecord => ({
  id: "p1", name: "a.jpg", added: Date.now(), status: "done", failure: null, chain: "snap", pins: 3,
  doc: { ok: true, curve, result: { warnings: [] } } as unknown as MeasurementDocument, ...more,
}) as PhotoRecord;

function pairing(status: LinkStatus, items: OutboxItem[] = [], delivered: string[] = []): Pairing {
  return { secret: "s", room: "room", status, lastSent: null, deliveredSeen: 0, outbox: { items, delivered } } as unknown as Pairing;
}

describe("a tile of the history", () => {
  it("shows the curve, the star and name, a dot for Check and the unsent mark, and says so", () => {
    const box = document.createElement("div");
    const r = record({ star: { on: true, at: 1 }, title: { text: "Pipe <b>", at: 1 } });
    render(tile(r, true, true, () => {}), box);
    const b = box.querySelector("button")!;
    expect(b.className).toBe("tile on unsent");
    expect(b.dataset.id).toBe("p1");
    expect(b.dataset.status).toBe("done");
    expect(b.hasAttribute("data-photo")).toBe(false);
    expect(b.querySelector(":scope > svg")).not.toBeNull();
    expect(b.querySelector(".tl span")!.textContent).toBe("Pipe <b>");          // escaped, not markup
    expect(b.querySelector(".unsent-chip svg")).not.toBeNull();
    expect(b.getAttribute("aria-label")).toBe("Open Pipe <b>, OK, not sent to the computer");
    expect(b.querySelector(".dot")).toBeNull();
  });

  it("is drawn again in place, keeping its element", () => {
    const box = document.createElement("div");
    const r = record();
    render(tile(r, false, false, () => {}), box);
    const b = box.querySelector("button")!;
    r.status = "error";
    r.doc = null;
    r.photoDeleted = 1;
    render(tile(r, true, false, () => {}), box);
    expect(box.querySelector("button")).toBe(b);
    expect(b.className).toBe("tile on");
    expect(b.dataset.photo).toBe("deleted");
    expect(b.querySelector(".wait")!.textContent).toBe("—");
    expect(b.querySelector(".dot.bad")).not.toBeNull();
    expect(b.querySelector(".tl")).toBeNull();
  });
});

describe("the computer pill", () => {
  it("says how each pairing is", () => {
    expect(pairingState(undefined, false)[1]).toBe("No relay");
    expect(pairingState(undefined)[1]).toBe("Connecting…");
    expect(pairingState(pairing({ state: "open", peers: 1, other: true }))[0]).toBe("ok");
    expect(pairingState(pairing({ state: "open", peers: 1 }))[1]).toBe("Off");      // a second tab of the phone page, no computer
    expect(pairingState(pairing({ state: "open", peers: 0 }, [{ curve: { id: "c1" } as Curve, state: "queued" }]))[1]).toBe("Off · 1 curve queued");
    expect(pairingState(pairing({ state: "waiting", peers: 0, problem: "timeout" } as LinkStatus))[2]).toContain("(timeout)");
  });

  it("lists the outbox: queued curves with Don't send, then those delivered", () => {
    state.records.clear();
    const box = document.createElement("ul");
    const p = pairing({ state: "open", peers: 0 }, [{ curve: { id: "c1", photo: "a.jpg", rev: 1 } as Curve, state: "queued" }], ["c0", "c1"]);
    render(outboxRows(p), box);
    const rows = [...box.querySelectorAll("li")];
    expect(rows.map((li) => [li.dataset.curve, li.dataset.state])).toEqual([["c1", "queued-no-computer"], ["c0", "delivered"]]);
    expect(rows[0]!.querySelector(".what")!.textContent).toBe("a.jpg");
    expect(rows[0]!.querySelector("button")!.textContent).toBe("Don't send");
    expect(rows[1]!.querySelector(".state.ok")!.textContent).toBe("Delivered");
    expect(rows[1]!.querySelector("button")).toBeNull();
    render(outboxRows(undefined), box);
    expect(box.querySelectorAll("li")).toHaveLength(0);
  });
});

describe("the setup card", () => {
  it("draws a row, done, or next with its key and links", () => {
    const box = document.createElement("ul");
    render([
      setupRow({ key: "chain", label: "Chain", done: false, next: true, title: "Scan your chain's card", text: "With Scan below.",
        asks: [["If you printed your own chain, ", { id: "calibrate", label: "calibrate it", href: "calibrate/" }, " before you use it."]] }),
      setupRow({ key: "computer", label: "Computer", done: true, next: false, text: "Linked" }),
      setupRow({ key: "focal", label: "Lens", done: false, next: false, text: "Choose a photo.", action: { id: "teach", label: "Choose photo" } }),
    ], box);
    const [chain, computer, focal] = [...box.querySelectorAll("li")];
    expect(computer!.className).toBe("done");
    expect(computer!.querySelector(".mk")!.textContent).toBe("✓");
    expect(chain!.className).toBe("todo next");
    expect(chain!.querySelector(".tx b")!.textContent).toBe("Scan your chain's card");
    const calibrate = chain!.querySelector<HTMLAnchorElement>("a[data-link=calibrate]")!;
    expect(calibrate.textContent).toBe("calibrate it");
    expect(calibrate.parentElement!.textContent).toBe("If you printed your own chain, calibrate it before you use it.");
    expect(calibrate.getAttribute("href")).toBe("calibrate/");
    expect(focal!.className).toBe("todo");
    expect(focal!.dataset.row).toBe("focal");
    expect(focal!.querySelector("button[data-act=teach]")!.textContent).toBe("Choose photo");
  });
});
