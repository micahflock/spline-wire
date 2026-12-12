// The few EXIF tags the page needs to remember a focal length per lens (D17),
// read in the page from the photo's bytes, before and apart from the core
// (which reads the focal length again for itself).
//
//   Make, Model            IFD0
//   FocalLength            Exif IFD, mm of the real lens (Android's takePhoto keeps it)
//   FocalLengthIn35mmFilm  Exif IFD, else IFD0, as splinelink/camera.py looks it up;
//                          0 counts as missing (the Pixel's takePhoto writes 0)
//   LensModel              Exif IFD ("iPhone 16 Pro back triple camera 6.765mm f/1.78")
//   Orientation            IFD0: how the stored pixels turn upright (1-8), for the
//                          stored size the photo info reports (pipeline/engine.ts)
//
// Where each format keeps it: JPEG in an APP1 segment ("Exif\0\0", then the
// TIFF block); HEIF (iPhone library photos) in an item of type "Exif" that the
// meta box's iinf names and its iloc places; TIFF is the block itself; PNG in
// an eXIf chunk; WebP in an EXIF chunk. Pillow (splinelink/camera.py, which
// this must agree with) reads all five.

export interface Exif {
  make: string | null;
  model: string | null;
  lens: string | null;
  /** FocalLength, mm. */
  focalMm: number | null;
  /** FocalLengthIn35mmFilm; null when missing or 0. */
  focal35: number | null;
  /** Orientation, 1-8; null when missing. */
  orientation?: number | null;
}

export const NO_EXIF: Exif = { make: null, model: null, lens: null, focalMm: null, focal35: null, orientation: null };

const TAG = { make: 0x010f, model: 0x0110, orientation: 0x0112, exifIfd: 0x8769, focal: 0x920a, focal35: 0xa405, lens: 0xa434 };

/** The tags, or NO_EXIF if the bytes carry none (a frame, a screenshot, the
 * file input's camera on iPhone and Pixel). Never throws. */
export function readExif(bytes: ArrayBuffer | Uint8Array): Exif {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  try {
    const start = tiffStart(u8);
    return start === null ? NO_EXIF : parseAt(u8, start);
  } catch {
    return NO_EXIF;
  }
}

/** A photo file's tags, reading as little of it as it can: the first 256 KB,
 * where JPEG, TIFF and HEIF keep (or, for HEIF, point to) their EXIF; for HEIF
 * then the Exif item alone, wherever the file holds it. Only a PNG or WebP
 * whose EXIF lies past the head is read whole. */
export async function exifOfFile(file: Blob): Promise<Exif> {
  try {
    const HEAD = 256 * 1024;
    let head = new Uint8Array(await file.slice(0, HEAD).arrayBuffer());
    if (isHeifFile(head)) {
      let at = heifExifItem(head);
      if (at === "more") {        // a meta box longer than the head (rare): read it, up to 4 MB
        const meta = topBoxes(head).find((b) => b.type === "meta");
        const end = Math.min(meta ? meta.end : HEAD, file.size, 4 * 1024 * 1024);
        head = new Uint8Array(await file.slice(0, end).arrayBuffer());
        at = heifExifItem(head);
      }
      if (at === null || at === "more") return readExif(head);         // the head searched, never the whole file
      const item = at.offset + at.length <= head.length ? head.subarray(at.offset, at.offset + at.length)
        : new Uint8Array(await file.slice(at.offset, at.offset + at.length).arrayBuffer());
      const t = exifItemTiff(item);
      return t === null ? NO_EXIF : parseAt(item, t);
    }
    const e = readExif(head);
    if (e !== NO_EXIF || file.size <= head.length || jpegOrTiff(head)) return e;
    return readExif(await file.arrayBuffer());
  } catch {
    return NO_EXIF;
  }
}

function parseAt(u: Uint8Array, start: number): Exif {
  return parseTiff(new DataView(u.buffer, u.byteOffset + start, u.length - start));
}

/** Where the TIFF block starts, or null. */
function tiffStart(u: Uint8Array): number | null {
  if (u[0] === 0xff && u[1] === 0xd8) {
    for (const seg of jpegSegments(u)) {
      if (seg.marker === 0xe1 && isExifHeader(u, seg.body)) return seg.body + 6;
    }
    return null;
  }
  if (isTiff(u, 0)) return 0;
  if (u.length >= 8 && u[0] === 0x89 && text(u, 1, 4) === "PNG") return pngExif(u);
  if (text(u, 0, 4) === "RIFF" && text(u, 8, 12) === "WEBP") return webpExif(u);
  if (isHeifFile(u)) {
    const at = heifExifItem(u);
    if (at !== null && at !== "more" && at.offset + at.length <= u.length) {
      const t = exifItemTiff(u.subarray(at.offset, at.offset + at.length));
      if (t !== null) return at.offset + t;
    }
  }
  return scanForExif(u);
}

/** "Exif\0\0" and a TIFF header anywhere in the bytes: for a HEIF file whose
 * boxes say nothing, or anything else, with all its bytes already in memory. */
function scanForExif(u: Uint8Array): number | null {
  for (let i = 0; i + 10 <= u.length; i++) {
    if (u[i] === 0x45 && isExifHeader(u, i) && isTiff(u, i + 6)) return i + 6;
  }
  return null;
}

export interface JpegSegment { marker: number; at: number; body: number; end: number }

/** A JPEG's marker segments up to the image data: legal fill bytes (0xFF
 * repeated before a marker) and the standalone markers (SOI, TEM, RST0-7)
 * stepped over, as Pillow does. */
export function* jpegSegments(u: Uint8Array): Generator<JpegSegment> {
  let off = 2;
  for (;;) {
    if (off + 1 >= u.length || u[off] !== 0xff) return;
    while (off + 1 < u.length && u[off + 1] === 0xff) off++;        // fill bytes
    const m = u[off + 1]!;
    if (m === 0xd8 || m === 0x01 || (m >= 0xd0 && m <= 0xd7)) {     // no length
      off += 2;
      continue;
    }
    if (m === 0xda || m === 0xd9) return;                       // image data: no metadata after it
    if (off + 4 > u.length) return;
    const len = (u[off + 2]! << 8) | u[off + 3]!;
    if (len < 2) return;
    yield { marker: m, at: off, body: off + 4, end: off + 2 + len };
    off += 2 + len;
  }
}

function text(u: Uint8Array, a: number, b: number): string {
  return String.fromCharCode(...u.subarray(a, Math.min(b, u.length)));
}

function jpegOrTiff(u: Uint8Array): boolean {
  return (u[0] === 0xff && u[1] === 0xd8) || isTiff(u, 0);
}

/** A PNG's eXIf chunk (the TIFF block, sometimes after "Exif\0\0"). */
function pngExif(u: Uint8Array): number | null {
  let off = 8;
  while (off + 8 <= u.length) {
    const len = ((u[off]! << 24) >>> 0) + (u[off + 1]! << 16) + (u[off + 2]! << 8) + u[off + 3]!;
    const type = text(u, off + 4, off + 8);
    if (type === "eXIf") return blockAt(u, off + 8);
    if (type === "IEND") return null;
    off += 12 + len;
  }
  return null;
}

/** A WebP's EXIF chunk (RIFF, little-endian sizes, padded to even). */
function webpExif(u: Uint8Array): number | null {
  let off = 12;
  while (off + 8 <= u.length) {
    const len = u[off + 4]! + (u[off + 5]! << 8) + (u[off + 6]! << 16) + ((u[off + 7]! << 24) >>> 0);
    if (text(u, off, off + 4) === "EXIF") return blockAt(u, off + 8);
    off += 8 + len + (len & 1);
  }
  return null;
}

/** The TIFF block at `at`, or after an "Exif\0\0" there. */
function blockAt(u: Uint8Array, at: number): number | null {
  if (isTiff(u, at)) return at;
  if (isExifHeader(u, at) && isTiff(u, at + 6)) return at + 6;
  return null;
}

function isHeifFile(u: Uint8Array): boolean {
  return u.length >= 12 && text(u, 4, 8) === "ftyp";
}

interface Box { type: string; start: number; body: number; end: number }

/** The boxes (ISO base media file format) laid end to end from `from` to `to`. */
function boxesIn(u: Uint8Array, from: number, to: number): Box[] {
  const out: Box[] = [];
  const v = new DataView(u.buffer, u.byteOffset, u.length);
  let off = from;
  while (off + 8 <= to) {
    let size = v.getUint32(off);
    let header = 8;
    if (size === 1) {
      if (off + 16 > to) break;
      size = v.getUint32(off + 8) * 2 ** 32 + v.getUint32(off + 12);
      header = 16;
    } else if (size === 0) size = to - off;
    if (size < header) break;
    out.push({ type: text(u, off + 4, off + 8), start: off, body: off + header, end: off + size });
    off += size;
  }
  return out;
}

function topBoxes(u: Uint8Array): Box[] {
  return boxesIn(u, 0, u.length);
}

/** Where a HEIF file keeps its Exif item (file offset and length): the meta
 * box's iinf gives the item's id, its iloc the place. "more" when the meta box
 * runs past the bytes given; null when there is none. */
function heifExifItem(u: Uint8Array): { offset: number; length: number } | "more" | null {
  const meta = topBoxes(u).find((b) => b.type === "meta");
  if (!meta) return null;
  if (meta.end > u.length) return "more";
  const v = new DataView(u.buffer, u.byteOffset, u.length);
  const inner = boxesIn(u, meta.body + 4, meta.end);              // meta is a full box: version and flags first
  const iinf = inner.find((b) => b.type === "iinf"), iloc = inner.find((b) => b.type === "iloc");
  if (!iinf || !iloc) return null;
  const iinfVersion = u[iinf.body]!;
  let id: number | null = null;
  for (const infe of boxesIn(u, iinf.body + 4 + (iinfVersion === 0 ? 2 : 4), iinf.end)) {
    if (infe.type !== "infe") continue;
    const version = u[infe.body]!;
    if (version < 2) continue;
    let p = infe.body + 4;
    const itemId = version === 2 ? v.getUint16(p) : v.getUint32(p);
    p += (version === 2 ? 2 : 4) + 2;                                // item_ID, item_protection_index
    if (text(u, p, p + 4) === "Exif") {
      id = itemId;
      break;
    }
  }
  if (id === null) return null;
  const version = u[iloc.body]!;
  let p = iloc.body + 4;
  const offSize = u[p]! >> 4, lenSize = u[p]! & 15, baseSize = u[p + 1]! >> 4, indexSize = version === 1 || version === 2 ? u[p + 1]! & 15 : 0;
  p += 2;
  const read = (n: number): number => {
    let x = 0;
    for (let i = 0; i < n; i++) x = x * 256 + u[p + i]!;
    p += n;
    return x;
  };
  const count = version < 2 ? read(2) : read(4);
  for (let i = 0; i < count; i++) {
    const itemId = version < 2 ? read(2) : read(4);
    const method = version === 1 || version === 2 ? read(2) & 15 : 0;
    read(2);                                                     // data_reference_index
    const base = read(baseSize);
    const extents = read(2);
    const parts: [number, number][] = [];
    for (let k = 0; k < extents; k++) {
      read(indexSize);
      parts.push([read(offSize), read(lenSize)]);
    }
    if (p > iloc.end) return null;
    if (itemId !== id) continue;
    // In the file (method 0), in one piece: what cameras write.
    if (method !== 0 || parts.length !== 1) return null;
    return { offset: base + parts[0]![0], length: parts[0]![1] };
  }
  return null;
}

/** In an Exif item's bytes: a 4-byte offset to the TIFF header after it (an
 * "Exif\0\0" before the header, usually). */
function exifItemTiff(item: Uint8Array): number | null {
  if (item.length < 12) return null;
  const skip = ((item[0]! << 24) >>> 0) + (item[1]! << 16) + (item[2]! << 8) + item[3]!;
  const at = 4 + skip;
  if (at < item.length && isTiff(item, at)) return at;
  return blockAt(item, 4);
}

function isExifHeader(u: Uint8Array, i: number): boolean {
  return u[i] === 0x45 && u[i + 1] === 0x78 && u[i + 2] === 0x69 && u[i + 3] === 0x66 && u[i + 4] === 0 && u[i + 5] === 0;
}

function isTiff(u: Uint8Array, i: number): boolean {
  return (u[i] === 0x49 && u[i + 1] === 0x49 && u[i + 2] === 42 && u[i + 3] === 0)
    || (u[i] === 0x4d && u[i + 1] === 0x4d && u[i + 2] === 0 && u[i + 3] === 42);
}

type Value = number | string | null;

function parseTiff(v: DataView): Exif {
  const le = v.getUint8(0) === 0x49;
  const u16 = (o: number) => v.getUint16(o, le), u32 = (o: number) => v.getUint32(o, le);
  if (u16(2) !== 42) return NO_EXIF;
  const ifd = (o: number): Map<number, Value> => {
    const tags = new Map<number, Value>();
    const n = u16(o);
    for (let i = 0; i < n; i++) {
      const e = o + 2 + i * 12;
      tags.set(u16(e), value(v, le, u16(e + 2), u32(e + 4), e + 8));
    }
    return tags;
  };
  const ifd0 = ifd(u32(4));
  const ptr = ifd0.get(TAG.exifIfd);
  const sub = typeof ptr === "number" ? ifd(ptr) : new Map<number, Value>();
  const text = (x: Value | undefined) => (typeof x === "string" && x.trim() ? x.trim() : null);
  const num = (x: Value | undefined) => (typeof x === "number" && Number.isFinite(x) && x > 0 ? x : null);
  return {
    make: text(ifd0.get(TAG.make)),
    model: text(ifd0.get(TAG.model)),
    lens: text(sub.get(TAG.lens)),
    // camera.py's `sub.get(tag) or exif.get(tag)`: a 0 in the Exif IFD falls through to IFD0's.
    focalMm: num(sub.get(TAG.focal)) ?? num(ifd0.get(TAG.focal)),
    focal35: num(sub.get(TAG.focal35)) ?? num(ifd0.get(TAG.focal35)),
    orientation: num(ifd0.get(TAG.orientation)),
  };
}

/** One entry's value: ASCII, SHORT, LONG or RATIONAL; anything else null. */
function value(v: DataView, le: boolean, type: number, count: number, at: number): Value {
  const size = ({ 2: 1, 3: 2, 4: 4, 5: 8 } as Record<number, number>)[type];
  if (!size || count < 1) return null;
  const off = size * count <= 4 ? at : v.getUint32(at, le);
  if (off + size * count > v.byteLength) return null;
  if (type === 2) {
    let s = "";
    for (let i = 0; i < count; i++) {
      const c = v.getUint8(off + i);
      if (c === 0) break;
      s += String.fromCharCode(c);
    }
    return s;
  }
  if (type === 3) return v.getUint16(off, le);
  if (type === 4) return v.getUint32(off, le);
  const den = v.getUint32(off + 4, le);
  return den ? v.getUint32(off, le) / den : null;
}
