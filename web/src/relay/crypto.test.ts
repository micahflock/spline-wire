import { describe, expect, it } from "vitest";
import { deriveKeys, isSecret, newSecret, open, seal, sealedLength, unb64url } from "./crypto";
import { ROOM_RE } from "../../relay/rules";

describe("pairing crypto", () => {
  it("derives the same room and key from the same secret, and a routable room id", async () => {
    const secret = newSecret();
    expect(isSecret(secret)).toBe(true);
    const a = await deriveKeys(secret);
    const b = await deriveKeys(secret);
    expect(a.room).toBe(b.room);
    expect(a.room).toMatch(ROOM_RE);
    expect(a.room).not.toBe(secret);
    expect(await open(b, await seal(a, "phone", { hello: [1, 2.5, "é"] }))).toEqual({
      sender: "phone",
      body: { hello: [1, 2.5, "é"] },
    });
  });

  it("is stable: a known secret gives a known room (a change here breaks existing pairings)", async () => {
    expect((await deriveKeys("AAAAAAAAAAAAAAAAAAAAAA")).room).toBe("sqwKiXBRZAWPHjtU2lraHA");
  });

  it("refuses frames from another pairing, tampered frames and a forged sender", async () => {
    const mine = await deriveKeys(newSecret());
    const other = await deriveKeys(newSecret());
    const frame = await seal(mine, "phone", { n: 1 });
    expect(await open(other, frame)).toBeNull();
    const f = JSON.parse(frame);
    expect(await open(mine, JSON.stringify({ ...f, s: "desktop" }))).toBeNull();
    // One character surely changed: replacing the end with "AA" changed nothing when it already was "AA" (CI, 2026-11-22).
    const tampered = (f.c[0] === "A" ? "B" : "A") + f.c.slice(1);
    expect(await open(mine, JSON.stringify({ ...f, c: tampered }))).toBeNull();
    expect(await open(mine, JSON.stringify({ ...f, v: 2 }))).toBeNull();
    for (const junk of ["", "{", "null", "[]", '{"v":1}', '{"v":1,"s":"phone","n":"!!","c":"!!"}']) {
      expect(await open(mine, junk)).toBeNull();
    }
  });

  it("refuses a frame whose nonce is not 12 bytes", async () => {
    const mine = await deriveKeys(newSecret());
    const f = JSON.parse(await seal(mine, "desktop", { n: 1 }));
    expect(await open(mine, JSON.stringify({ ...f, n: f.n.slice(0, 15) }))).toBeNull();
    expect(await open(mine, JSON.stringify({ ...f, n: f.n + "AAAA" }))).toBeNull();
  });

  it("knows a frame's length before sealing it", async () => {
    const keys = await deriveKeys(newSecret());
    for (const body of [{}, { a: "é".repeat(7) }, { list: Array.from({ length: 101 }, (_, i) => i) }, "x", "xx", "xxx"]) {
      for (const role of ["phone", "desktop"] as const) {
        expect(sealedLength(role, body)).toBe((await seal(keys, role, body)).length);
      }
    }
  });

  it("reads only base64url of a possible length", () => {
    expect(() => unb64url("A")).toThrow("not base64url");
    expect(() => unb64url("AAAAA")).toThrow("not base64url");
    expect(unb64url("AA")).toEqual(new Uint8Array([0]));
  });

  it("refuses a malformed secret", async () => {
    await expect(deriveKeys("short")).rejects.toThrow("not a pairing secret");
  });
});
