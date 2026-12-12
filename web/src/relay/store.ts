// Where the pairing, the phone's outbox and the desktop's received curves are
// kept between visits. A small synchronous key-value interface, so the logic
// can be tested with a Map and backed by localStorage in the pages (a curve is
// 1-3 KB, more with its files; localStorage holds about 5 MB a site).

export interface KeyValueStore {
  get(key: string): string | null;
  /** False when the value was not kept (storage full or forbidden): the caller decides what that costs. */
  set(key: string, value: string): boolean;
  remove(key: string): void;
}

export class MemoryStore implements KeyValueStore {
  private readonly map = new Map<string, string>();
  get(key: string): string | null {
    return this.map.get(key) ?? null;
  }
  set(key: string, value: string): boolean {
    this.map.set(key, value);
    return true;
  }
  remove(key: string): void {
    this.map.delete(key);
  }
}

/** localStorage, tolerating private modes where it throws: then nothing is
 * remembered, and the page still works for the visit. */
export class LocalStore implements KeyValueStore {
  constructor(private readonly prefix = "splinelink:") {}
  get(key: string): string | null {
    try {
      return localStorage.getItem(this.prefix + key);
    } catch {
      return null;
    }
  }
  set(key: string, value: string): boolean {
    try {
      localStorage.setItem(this.prefix + key, value);
      return true;
    } catch {
      return false;       // full (QuotaExceededError) or forbidden
    }
  }
  remove(key: string): void {
    try {
      localStorage.removeItem(this.prefix + key);
    } catch {
      /* forbidden */
    }
  }
}

/** A stored JSON value, or `fallback` when there is none or it is not of the fallback's shape: an array for an
 * array, a plain object for an object, the same type for a string, number or boolean. A null fallback takes any
 * object or array (the caller checks it further). Storage is written by older builds and other tabs, and can be
 * edited by hand: a `null` or a number where a list is expected must not stop the page. */
export function readJson<T>(store: KeyValueStore, key: string, fallback: T): T {
  const text = store.get(key);
  if (text === null) return fallback;
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return fallback;
  }
  return sameShape(value, fallback) ? (value as T) : fallback;
}

function sameShape(value: unknown, fallback: unknown): boolean {
  if (fallback === null || fallback === undefined) return value === null || typeof value === "object";
  if (Array.isArray(fallback)) return Array.isArray(value);
  if (typeof fallback === "object") return typeof value === "object" && value !== null && !Array.isArray(value);
  return typeof value === typeof fallback;
}

/** Keys an object used as a map must never take: they are Object.prototype's, and a plain object would give the
 * prototype's member for them (`map["constructor"]`) or change its prototype (`map["__proto__"] = …`). Ids from a
 * peer are checked against this (messages.ts). */
export function isPrototypeKey(key: string): boolean {
  return key === "__proto__" || key in Object.prototype;
}

/** A stored map (id → value) as an object without a prototype, so no id reads as one of Object.prototype's
 * members, and entries under such keys are dropped. */
export function readMap<V>(store: KeyValueStore, key: string): Record<string, V> {
  return toMap(readJson<Record<string, V>>(store, key, {}));
}

/** `entries` as a prototype-free map, prototype keys left out. */
export function toMap<V>(entries: Record<string, V>): Record<string, V> {
  const out = Object.create(null) as Record<string, V>;
  for (const [k, v] of Object.entries(entries)) if (!isPrototypeKey(k)) out[k] = v;
  return out;
}
