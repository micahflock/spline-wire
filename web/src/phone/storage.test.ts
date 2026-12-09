import { describe, expect, it } from "vitest";
import { askPersist, bytesText, isStandalone, lookPrivate, persistText, privateRefusal, readStorage, storageText, type StorageApi } from "./storage";

/** A StorageManager that answers as told, and counts persist() calls. */
function fake(o: { persisted?: boolean; grant?: boolean; usage?: number; quota?: number; fail?: boolean } = {}) {
  let persisted = o.persisted ?? false;
  const calls = { persist: 0 };
  const api: StorageApi = {
    persisted: async () => {
      if (o.fail) throw new Error("no");
      return persisted;
    },
    persist: async () => {
      calls.persist++;
      if (o.fail) throw new DOMException("refused", "InvalidStateError");
      if (o.grant) persisted = true;
      return !!o.grant;
    },
    estimate: async () => {
      if (o.fail) throw new Error("no");
      return { usage: o.usage, quota: o.quota };
    },
  };
  return { api, calls };
}

describe("storage state (debug mode)", () => {
  it("reads persisted() and estimate()", async () => {
    const s = await readStorage(fake({ persisted: false, usage: 3_200_000, quota: 60e9 }).api, false);
    expect(s).toEqual({ persisted: false, usage: 3_200_000, quota: 60e9, standalone: false });
    expect(storageText(s)).toBe("best effort · 3.2 MB of 60 GB · browser tab");
  });

  it("says what it cannot tell, without throwing: no Storage API, or one that fails", async () => {
    const none = await readStorage(undefined, true);
    expect(storageText(none)).toBe("persisted: can't tell · size: can't tell · Home Screen app");
    const failing = await readStorage(fake({ fail: true }).api, false);
    expect(failing).toEqual({ persisted: null, usage: null, quota: null, standalone: false });
    const usageOnly = await readStorage(fake({ usage: 512 }).api, false);
    expect(storageText(usageOnly)).toBe("best effort · 512 B used · browser tab");
  });

  it("asks persist() once and reports the answer", async () => {
    const yes = fake({ grant: true });
    const a = await askPersist(yes.api);
    expect(a).toEqual({ granted: true });
    expect(yes.calls.persist).toBe(1);
    const after = await readStorage(yes.api, true);
    expect(after.persisted).toBe(true);
    expect(persistText(a, after)).toBe("The browser said yes: this site's data is persistent.");
    expect(storageText(after)).toMatch(/^persistent · /);

    const no = fake({ grant: false });
    const b = await askPersist(no.api);
    expect(persistText(b, await readStorage(no.api, false)))
      .toBe("The browser said no: this site's data stays best effort and may be cleared.");
  });

  it("a yes that persisted() does not confirm is said so", () => {
    expect(persistText({ granted: true }, { persisted: false, usage: null, quota: null, standalone: false }))
      .toBe("The browser said yes: this site's data is persistent (but persisted() still says no).");
  });

  it("no persist(), or one that throws, is no answer", async () => {
    expect(persistText(await askPersist(undefined), await readStorage(undefined, false)))
      .toBe("No answer: this browser has no navigator.storage.persist().");
    const thrown = await askPersist(fake({ fail: true }).api);
    expect(thrown).toEqual({ granted: null, why: "InvalidStateError: refused" });
  });

  it("tells a Home Screen app from a tab: iOS's navigator.standalone or the display mode", () => {
    const mm = (matches: boolean) => () => ({ matches });
    expect(isStandalone({ navigator: { standalone: true } })).toBe(true);
    expect(isStandalone({ navigator: { standalone: false }, matchMedia: mm(false) })).toBe(false);
    expect(isStandalone({ navigator: {}, matchMedia: mm(true) })).toBe(true);
    expect(isStandalone({ navigator: {} })).toBe(false);
    expect(isStandalone({ navigator: {}, matchMedia: () => { throw new Error("old"); } })).toBe(false);
  });

  it("writes sizes in decimal units", () => {
    expect(bytesText(0)).toBe("0 B");
    expect(bytesText(999)).toBe("999 B");
    expect(bytesText(1500)).toBe("1.5 KB");
    expect(bytesText(45_600)).toBe("46 KB");
    expect(bytesText(3_210_000)).toBe("3.2 MB");
    expect(bytesText(299_000_000_000)).toBe("299 GB");
  });
});

describe("a private tab", () => {
  const dir = (answer: () => Promise<FileSystemDirectoryHandle>): StorageApi => ({ getDirectory: answer });

  it("is told by how the origin private file system is refused", async () => {
    // Safari 17 and later, and Firefox, in a private tab.
    expect(await lookPrivate(dir(() => Promise.reject(new DOMException("unknown transient reason", "UnknownError"))))).toBe(true);
    expect(await lookPrivate(dir(() => Promise.reject(new DOMException("Security error when calling GetDirectory", "SecurityError"))))).toBe(true);
    // An ordinary tab, another refusal, or a browser without it.
    expect(await lookPrivate(dir(() => Promise.resolve({} as FileSystemDirectoryHandle)))).toBe(false);
    expect(await lookPrivate(dir(() => Promise.reject(new DOMException("The operation is not supported.", "NotSupportedError"))))).toBe(false);
    expect(await lookPrivate({})).toBeNull();
    expect(await lookPrivate(undefined)).toBeNull();
  });

  it("cannot be told when the browser does not answer", async () => {
    expect(await lookPrivate(dir(() => new Promise(() => {})), 20)).toBeNull();
  });

  it("reads the refusal's message, whatever it is wrapped in", () => {
    expect(privateRefusal(new Error("UnknownError: unknown transient reason"))).toBe(true);
    expect(privateRefusal("Security error")).toBe(true);
    expect(privateRefusal(new Error("quota exceeded"))).toBe(false);
  });
});
