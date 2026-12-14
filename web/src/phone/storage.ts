// Whether this phone keeps the page's data (docs/storage.md): debug mode's Storage line, and whether this is a private tab.
//
// Everything the phone page keeps (the pairing, its chains and settings, the
// outbox in localStorage; the photos and curves in IndexedDB) is the browser's
// to clear. Safari clears a site's script-written storage after a run of days
// of Safari use without a tap on it, unless the site is a Home Screen web app
// (docs/storage.md has the rule, its sources and what is lost). In debug mode
// Settings, Debug shows the state (persisted, used and quota, tab or Home
// Screen app) and Keep this phone's data asks navigator.storage.persist(),
// which neither Safari nor Chrome prompts for: each answers by its own rules.
//
// A private tab keeps nothing past the tab, and in Safari's (on the owner's
// iPhone, 2026-12-09) photo writes stalled after the first. The ordinary page
// asks whether this looks like a private tab (lookPrivate), and if so keeps
// photos in memory for the visit and says so (library.ts; settings-view.ts, "Kept").
//
// The StorageManager is passed in, so the tests run in Node with a fake.

/** The parts of navigator.storage read here; any may be missing in an older browser. */
export type StorageApi = Partial<Pick<StorageManager, "persisted" | "persist" | "estimate" | "getDirectory">>;

/** How a private tab refuses the origin private file system: Safari 17+ ("UnknownError: unknown
 * transient reason") and Firefox ("SecurityError: Security error when calling GetDirectory"). The
 * signs detectIncognito (MIT, github.com/Joe12387/detectIncognito, read 2026-12-09) relies on for
 * current Safari and Firefox. Chrome's incognito is not told apart: its storage works for the visit. */
export function privateRefusal(e: unknown): boolean {
  const message = e instanceof Error || e instanceof DOMException ? e.message : String(e);
  return /unknown transient reason/i.test(message) || /security error/i.test(message);
}

/** Whether this looks like a private tab: true, false, or null when it cannot tell (no OPFS, or no answer within `ms`). */
export async function lookPrivate(api: StorageApi | undefined, ms = 2000): Promise<boolean | null> {
  if (!api?.getDirectory) return null;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<null>((resolve) => { timer = setTimeout(() => resolve(null), ms); });
  try {
    return await Promise.race([api.getDirectory().then(() => false, (e: unknown) => privateRefusal(e)), late]);
  } finally {
    clearTimeout(timer);
  }
}

export interface StorageState {
  /** null: the browser cannot say (no Storage API, or it failed). */
  persisted: boolean | null;
  /** Bytes, from estimate(); null when it cannot say. */
  usage: number | null;
  quota: number | null;
  /** Opened from the Home Screen (or installed), not in a browser tab. */
  standalone: boolean;
}

/** What the browser says now. Never throws: a part it cannot say is null. */
export async function readStorage(api: StorageApi | undefined, standalone: boolean): Promise<StorageState> {
  let persisted: boolean | null = null;
  let usage: number | null = null, quota: number | null = null;
  try {
    if (api?.persisted) persisted = await api.persisted();
  } catch {
    persisted = null;
  }
  try {
    if (api?.estimate) {
      const e = await api.estimate();
      usage = typeof e.usage === "number" ? e.usage : null;
      quota = typeof e.quota === "number" ? e.quota : null;
    }
  } catch {
    usage = quota = null;
  }
  return { persisted, usage, quota, standalone };
}

/** persist()'s answer: true or false, or why there is none. */
export type PersistAnswer = { granted: boolean } | { granted: null; why: string };

export async function askPersist(api: StorageApi | undefined): Promise<PersistAnswer> {
  if (!api?.persist) return { granted: null, why: "this browser has no navigator.storage.persist()" };
  try {
    return { granted: await api.persist() };
  } catch (e) {
    return { granted: null, why: `${(e as Error).name}: ${(e as Error).message}` };
  }
}

/** Whether the page runs as a Home Screen web app (or an installed one), from the page's window. */
export function isStandalone(w: { matchMedia?: (q: string) => { matches: boolean }; navigator: object }): boolean {
  if ((w.navigator as { standalone?: boolean }).standalone === true) return true;      // iOS's own flag
  try {
    return !!w.matchMedia?.("(display-mode: standalone)").matches;
  } catch {
    return false;
  }
}

/** 1.2 MB, 345 KB, 60 GB: bytes in decimal units, as Settings' "On this phone". */
export function bytesText(n: number): string {
  const units: [number, string][] = [[1e9, "GB"], [1e6, "MB"], [1e3, "KB"]];
  for (const [size, unit] of units) {
    if (n >= size) {
      const v = n / size;
      return `${v >= 10 ? Math.round(v) : v.toFixed(1)} ${unit}`;
    }
  }
  return `${Math.round(n)} B`;
}

/** Settings, Debug, Storage: "best effort · 3.2 MB of 60 GB · Safari tab". */
export function storageText(s: StorageState): string {
  const kept = s.persisted === null ? "persisted: can't tell" : s.persisted ? "persistent" : "best effort";
  const used = s.usage !== null && s.quota !== null ? `${bytesText(s.usage)} of ${bytesText(s.quota)}`
    : s.usage !== null ? `${bytesText(s.usage)} used` : "size: can't tell";
  return [kept, used, s.standalone ? "Home Screen app" : "browser tab"].join(" · ");
}

/** What Keep this phone's data says after asking. */
export function persistText(a: PersistAnswer, after: StorageState): string {
  if (a.granted === null) return `No answer: ${a.why}.`;
  if (a.granted) return `The browser said yes: this site's data is persistent${after.persisted ? "" : " (but persisted() still says no)"}.`;
  return "The browser said no: this site's data stays best effort and may be cleared.";
}
