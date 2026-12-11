import { describe, expect, it } from "vitest";
import { NO_EXIF, exifOfFile, readExif } from "./exif";

type Entry = [tag: number, type: 2 | 3 | 5, value: string | number];

/** A TIFF block (little- or big-endian) with IFD0 and an Exif IFD, as cameras write them. */
export function tiff(ifd0: Entry[], exif: Entry[], le = true): Uint8Array {
  const out: number[] = [];
  const u16 = (v: number) => (le ? [v & 255, v >> 8] : [v >> 8, v & 255]);
  const u32 = (v: number) => (le ? [v & 255, (v >> 8) & 255, (v >> 16) & 255, v >>> 24] : [v >>> 24, (v >> 16) & 255, (v >> 8) & 255, v & 255]);
  const ifdSize = (n: number) => 2 + 12 * n + 4;
  const all0 = exif.length ? [...ifd0, [0x8769, 4 as never, 0] as Entry] : ifd0;
  const at0 = 8, atExif = at0 + ifdSize(all0.length);
  let data = atExif + (exif.length ? ifdSize(exif.length) : 0);
  const extra: number[] = [];
  const write = (entries: Entry[], at: number) => {
    const bytes: number[] = [...u16(entries.length)];
    for (const [tag, type, value] of entries) {
      if ((type as number) === 4) { bytes.push(...u16(tag), ...u16(4), ...u32(1), ...u32(atExif)); continue; }
      let payload: number[];
      let count: number;
      if (type === 2) { payload = [...String(value)].map((c) => c.charCodeAt(0)).concat(0); count = payload.length; }
      else if (type === 3) { payload = [...u16(Number(value)), 0, 0]; count = 1; }
      else { payload = [...u32(Math.round(Number(value) * 100)), ...u32(100)]; count = 1; }
      bytes.push(...u16(tag), ...u16(type), ...u32(count));
      if (type === 3 || payload.length <= 4) bytes.push(...payload.slice(0, 4), ...Array(Math.max(0, 4 - payload.length)).fill(0));
      else { bytes.push(...u32(data)); extra.push(...payload); data += payload.length; }
    }
    bytes.push(...u32(0));
    out.splice(at, bytes.length, ...bytes);
  };
  out.push(...(le ? [0x49, 0x49] : [0x4d, 0x4d]), ...u16(42), ...u32(at0));
  write(all0, at0);
  if (exif.length) write(exif, atExif);
  return Uint8Array.from([...out, ...extra]);
}

/** A JPEG that is only its markers: SOI, a JFIF APP0, the EXIF APP1, EOI. */
export function jpegWith(t: Uint8Array): Uint8Array {
  const app1 = [..."Exif"].map((c) => c.charCodeAt(0)).concat(0, 0, ...t);
  const len = app1.length + 2;
  return Uint8Array.from([0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0, 0xff, 0xe1, len >> 8, len & 255, ...app1, 0xff, 0xd9]);
}

export const PIXEL_TAKEPHOTO = tiff([[0x010f, 2, "Google"], [0x0110, 2, "Pixel 7 Pro"]], [[0x920a, 5, 6.81], [0xa405, 3, 0]]);
export const PIXEL_LIBRARY = tiff([[0x010f, 2, "Google"], [0x0110, 2, "Pixel 7 Pro"]],
  [[0x920a, 5, 6.81], [0xa405, 3, 24], [0xa434, 2, "Pixel 7 Pro back camera 6.81mm f/1.85"]]);

describe("EXIF in the page", () => {
  it("reads make, model, lens and both focal lengths, either byte order", () => {
    for (const le of [true, false]) {
      const t = tiff([[0x010f, 2, "Apple"], [0x0110, 2, "iPhone 16 Pro"], [0x0112, 3, 6]],
        [[0x920a, 5, 6.765], [0xa405, 3, 24], [0xa434, 2, "iPhone 16 Pro back triple camera 6.765mm f/1.78"]], le);
      expect(readExif(jpegWith(t))).toEqual({
        make: "Apple", model: "iPhone 16 Pro", lens: "iPhone 16 Pro back triple camera 6.765mm f/1.78", focalMm: 6.77, focal35: 24,
        orientation: 6,
      });
    }
  });

  it("takes a 35 mm focal length of 0 as missing (the Pixel's takePhoto)", () => {
    expect(readExif(jpegWith(PIXEL_TAKEPHOTO))).toEqual({ make: "Google", model: "Pixel 7 Pro", lens: null, focalMm: 6.81, focal35: null, orientation: null });
  });

  it("takes a 0 in the Exif IFD as missing and reads IFD0's, as camera.py's `or` does (the audit's H19)", () => {
    const t = tiff([[0x010f, 2, "Google"], [0xa405, 3, 26], [0x920a, 5, 5.5]], [[0x920a, 5, 0], [0xa405, 3, 0]]);
    expect(readExif(jpegWith(t))).toMatchObject({ focal35: 26, focalMm: 5.5 });
  });

  it("steps over fill bytes and standalone markers before the EXIF segment", () => {
    const j = jpegWith(PIXEL_LIBRARY);
    // SOI, then fill bytes, a TEM and an RST marker, then the rest from APP0 on.
    const odd = Uint8Array.from([0xff, 0xd8, 0xff, 0xff, 0xff, 0x01, 0xff, 0xd3, 0xff, 0xff, ...j.subarray(2)]);
    expect(readExif(odd).focal35).toBe(24);
  });

  it("reads raw TIFF, PNG eXIf and WebP EXIF", () => {
    expect(readExif(PIXEL_LIBRARY).focal35).toBe(24);
    const chunk = (type: string, data: Uint8Array) => {
      const n = data.length;
      return [n >>> 24, (n >> 16) & 255, (n >> 8) & 255, n & 255, ...[...type].map((c) => c.charCodeAt(0)), ...data, 0, 0, 0, 0];
    };
    const png = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, ...chunk("IHDR", new Uint8Array(13)),
      ...chunk("eXIf", PIXEL_LIBRARY), ...chunk("IEND", new Uint8Array(0))]);
    expect(readExif(png).focal35).toBe(24);
    const riff = (type: string, data: number[]) => {
      const n = data.length;
      return [...[...type].map((c) => c.charCodeAt(0)), n & 255, (n >> 8) & 255, (n >> 16) & 255, n >>> 24, ...data, ...(n & 1 ? [0] : [])];
    };
    const body = [...[..."WEBP"].map((c) => c.charCodeAt(0)), ...riff("VP8 ", Array(11).fill(1)),
      ...riff("EXIF", [...[..."Exif"].map((c) => c.charCodeAt(0)), 0, 0, ...PIXEL_LIBRARY])];
    const webp = Uint8Array.from(riff("RIFF", body).slice(0, 8 + body.length));
    expect(readExif(webp).focal35).toBe(24);
  });

  it("reads a HEIF file's Exif item through its boxes, without reading the image data before it", async () => {
    const file = heifWith(PIXEL_LIBRARY, 3_000_000);
    expect(readExif(file).lens).toBe("Pixel 7 Pro back camera 6.81mm f/1.85");
    let read = 0;
    const blob = new Blob([file as Uint8Array<ArrayBuffer>]);
    const counting = {
      size: blob.size,
      slice: (a?: number, b?: number) => {
        const part = blob.slice(a, b);
        return { arrayBuffer: async () => { read += part.size; return part.arrayBuffer(); } };
      },
      arrayBuffer: async () => { read += blob.size; return blob.arrayBuffer(); },
    } as unknown as Blob;
    expect(await exifOfFile(counting)).toMatchObject({ focal35: 24, lens: "Pixel 7 Pro back camera 6.81mm f/1.85" });
    expect(read).toBeLessThan(300 * 1024);
  });

  it("finds EXIF inside a HEIF file, and says nothing for a file without", async () => {
    const heif = Uint8Array.from([0, 0, 0, 24, ...[..."ftypheic"].map((c) => c.charCodeAt(0)), ...Array(40).fill(7),
      0, 0, 0, 6, ...[..."Exif"].map((c) => c.charCodeAt(0)), 0, 0, ...PIXEL_LIBRARY]);
    expect(readExif(heif).lens).toBe("Pixel 7 Pro back camera 6.81mm f/1.85");
    expect(readExif(Uint8Array.from([0xff, 0xd8, 0xff, 0xda, 0, 2, 1, 2, 3]))).toBe(NO_EXIF);
    expect(readExif(new Uint8Array(0))).toBe(NO_EXIF);
    expect(readExif(Uint8Array.from([0xff, 0xd8, 0xff, 0xe1, 0, 40, 0x45, 0x78, 0x69, 0x66, 0, 0, 0x49, 0x49]))).toBe(NO_EXIF);   // cut short
    expect(await exifOfFile(new Blob([jpegWith(PIXEL_LIBRARY) as Uint8Array<ArrayBuffer>]))).toMatchObject({ focal35: 24, focalMm: 6.81 });
  });
});

/** A HEIF file as cameras lay it out: ftyp, a meta box whose iinf names an
 * "Exif" item (id 2) beside the image (id 1) and whose iloc places it, then
 * an mdat of `imageBytes` of image data with the Exif item after it. */
function heifWith(t: Uint8Array, imageBytes: number): Uint8Array {
  const s4 = (x: string) => [...x].map((c) => c.charCodeAt(0));
  const u16 = (v: number) => [v >> 8, v & 255], u32 = (v: number) => [v >>> 24, (v >> 16) & 255, (v >> 8) & 255, v & 255];
  const box = (type: string, body: number[]) => [...u32(8 + body.length), ...s4(type), ...body];
  const full = (type: string, version: number, body: number[]) => box(type, [version, 0, 0, 0, ...body]);
  const ftyp = box("ftyp", [...s4("heic"), 0, 0, 0, 0, ...s4("mif1"), ...s4("heic")]);
  const infe = (id: number, type: string) => full("infe", 2, [...u16(id), 0, 0, ...s4(type), 0]);
  const iinf = full("iinf", 0, [...u16(2), ...infe(1, "hvc1"), ...infe(2, "Exif")]);
  const item = [...u32(6), ...s4("Exif"), 0, 0, ...t];
  // iloc version 0: offset 4 bytes, length 4 bytes, no base offset; offsets filled in below.
  const ilocOf = (imageAt: number, exifAt: number) => full("iloc", 0, [0x44, 0x00, ...u16(2),
    ...u16(1), ...u16(0), ...u16(1), ...u32(imageAt), ...u32(imageBytes),
    ...u16(2), ...u16(0), ...u16(1), ...u32(exifAt), ...u32(item.length)]);
  const hdlr = full("hdlr", 0, [0, 0, 0, 0, ...s4("pict"), ...Array(12).fill(0), 0]);
  const metaOf = (imageAt: number, exifAt: number) => full("meta", 0, [...hdlr, ...iinf, ...ilocOf(imageAt, exifAt)]);
  const metaLen = metaOf(0, 0).length;
  const mdatAt = ftyp.length + metaLen, imageAt = mdatAt + 8, exifAt = imageAt + imageBytes;
  const head = [...ftyp, ...metaOf(imageAt, exifAt), ...u32(8 + imageBytes + item.length), ...s4("mdat")];
  const out = new Uint8Array(head.length + imageBytes + item.length);
  out.set(head);
  out.fill(0x45, head.length, head.length + imageBytes);      // "E", over and over: nothing to find by searching
  out.set(item, head.length + imageBytes);
  return out;
}

