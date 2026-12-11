import { describe, expect, it } from "vitest";
import { newSecret } from "../relay/crypto";
import { MemoryStore } from "../relay/store";
import { addPairing, forget, kindOf, learnComputer, loadPairings, savePairings, type PairingEntry } from "./pairings";

const [S1, S2, S3, S4] = [newSecret(), newSecret(), newSecret(), newSecret()];

describe("pairings", () => {
  it("reads a phone's one pairing from before, with its computer's name and kind", () => {
    const store = new MemoryStore();
    expect(loadPairings(store)).toEqual([]);
    store.set("pairing", S1);
    store.set("computer", "Fusion");
    expect(loadPairings(store)).toEqual([{ secret: S1, outbox: "outbox", name: "Fusion", kind: "fusion" }]);
  });

  it("keeps the first pairing in the one-pairing keys, for older tabs", () => {
    const store = new MemoryStore();
    const list: PairingEntry[] = [{ secret: S1, outbox: "outbox", name: "Chrome on Mac", kind: "site" }, { secret: S2, outbox: "outbox-1" }];
    savePairings(store, list);
    expect(loadPairings(store)).toEqual(list);
    expect(store.get("pairing")).toBe(S1);
    expect(store.get("computer")).toBe("Chrome on Mac");
    savePairings(store, []);
    expect(store.get("pairing")).toBeNull();
    expect(store.get("computer")).toBeNull();
    expect(loadPairings(store)).toEqual([]);
  });

  it("outside debug mode, a new code replaces the pairing and takes over its outbox", () => {
    const one: PairingEntry[] = [{ secret: S1, outbox: "outbox", name: "Chrome on Mac", kind: "site" }];
    expect(addPairing(one, S2, false)).toEqual({ list: [{ secret: S2, outbox: "outbox" }], dropped: one });
    expect(addPairing(one, S1, false)).toEqual({ list: one, dropped: [] });            // the same code again
  });

  it("in debug mode, a second code joins with its own outbox; a third drops the oldest", () => {
    const one: PairingEntry[] = [{ secret: S1, outbox: "outbox" }];
    const two = addPairing(one, S2, true);
    expect(two).toEqual({ list: [{ secret: S1, outbox: "outbox" }, { secret: S2, outbox: "outbox-1" }], dropped: [] });
    const three = addPairing(two.list, S3, true);
    expect(three.list.map((p) => p.secret)).toEqual([S2, S3]);
    expect(three.list[1]!.outbox).toBe("outbox-2");     // not the dropped one's: its queued curves were for another computer
    expect(three.dropped.map((p) => p.secret)).toEqual([S1]);
  });

  it("learns the computer's kind from its hello, one pairing of each kind", () => {
    const site: PairingEntry = { secret: S1, outbox: "outbox", name: "Chrome on Mac", kind: "site" };
    const palette: PairingEntry = { secret: S2, outbox: "outbox-1" };
    expect(learnComputer([site, palette], S2, "Fusion")).toEqual({
      list: [site, { ...palette, name: "Fusion", kind: "fusion" }], dropped: [] });
    // The website paired again (a new code after Unpair): the new one replaces the old website's.
    const again: PairingEntry = { secret: S4, outbox: "outbox-1" };
    const r = learnComputer([site, again], S4, "Safari on Mac");
    expect(r.list).toEqual([{ ...again, name: "Safari on Mac", kind: "site" }]);
    expect(r.dropped).toEqual([site]);
    expect(kindOf("")).toBe("site");
  });

  it("forgets one computer", () => {
    const a: PairingEntry = { secret: S1, outbox: "outbox" }, b: PairingEntry = { secret: S2, outbox: "outbox-1" };
    expect(forget([a, b], S1)).toEqual({ list: [b], dropped: [a] });
  });
});
