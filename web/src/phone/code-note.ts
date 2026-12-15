// The camera view's answer to a QR code it reads (camera/qr-scan.ts; the owner's request, 2026-12-14): the code
// outlined in the view the moment it is read, from the corners jsQR found, and a note in the view saying what reading
// it did (link.ts cameraCode writes into it: paired with which computer, which chain set up, debug mode on or off, or
// why nothing was done), with the Undo key a toast would have carried. Until then a read said so only in a toast once
// its action was done, and some said nothing: a code that is not one of the site's, or one seen again.
//
// The outline is drawn at every read (about every 1-1.5 s while the code is in view) and fades MARK_MS after the
// last. A fresh read (QrRead.fresh: a code not read for a while) or another code than the note's starts a note, and
// the page acts on the code again ("Already paired with …"); a code held in view keeps its note up without acting.
// A line said once the note has moved on to another code, or the view has closed, goes to the page's toast instead.

import type { QrRead } from "../camera/qr-scan";
import type { Toast } from "../ui/toast";

/** How long the outline stays after the code's last read, ms: a little longer than reads come while it is in view. */
export const MARK_MS = 1800;
/** How long the note stays after the code's last read or its last line, ms (at least as long as the line asked for). */
export const NOTE_MS = 8000;
/** The most lines a note keeps (a code read again and again while undone and done: the latest). */
const MAX_LINES = 4;

export interface CodeNoteElements {
  /** The outline: an SVG over the video, its viewBox the video's pixels (preserveAspectRatio as the video's contain). */
  mark: SVGSVGElement;
  shape: SVGPolygonElement;
  note: HTMLElement;
  title: HTMLElement;
  lines: HTMLElement;
}

export class CodeNote {
  /** The code the note is about, or null with none shown. */
  private code: string | null = null;
  /** Codes read since the view opened: a code read again says so in its title. */
  private readonly seen = new Set<string>();
  /** Moves on with each note and each reset: a line for an older one goes to the toast. */
  private gen = 0;
  private markTimer: ReturnType<typeof setTimeout> | undefined;
  private noteTimer: ReturnType<typeof setTimeout> | undefined;
  private noteUntil = 0;

  constructor(private readonly el: CodeNoteElements, private readonly fallback: Toast) {}

  /** A code read: outlined; and if the page should act on it (fresh, or another code than the note's), a new note,
   * and the say that writes into it, returned; else null, and the note is kept up. */
  read(r: QrRead): Toast | null {
    this.mark(r);
    if (!r.fresh && r.text === this.code) {
      this.keep(0);
      return null;
    }
    const gen = ++this.gen;
    this.code = r.text;
    this.el.title.textContent = this.seen.has(r.text) ? "QR code read again" : "QR code read";
    this.seen.add(r.text);
    this.el.lines.replaceChildren();
    this.el.note.hidden = false;
    this.noteUntil = 0;
    this.keep(0);
    return (text, ms, action) => {
      if (gen !== this.gen) {
        this.fallback(text, ms, action);
        return;
      }
      const line = document.createElement("li");
      line.textContent = text;
      if (action) {
        const key = Object.assign(document.createElement("button"), { type: "button", textContent: action.label });
        key.onclick = () => {
          key.remove();
          action.run();
        };
        line.append(" ", key);
      }
      this.el.lines.append(line);
      while (this.el.lines.childElementCount > MAX_LINES) this.el.lines.firstElementChild!.remove();
      this.keep(ms ?? 0);
    };
  }

  /** Nothing shown, and lines still to come go to the toast: the view opened or closed. */
  reset(): void {
    this.gen++;
    this.code = null;
    this.seen.clear();
    clearTimeout(this.markTimer);
    clearTimeout(this.noteTimer);
    this.el.mark.classList.remove("on", "pop");
    this.el.note.hidden = true;
    this.el.lines.replaceChildren();
  }

  /** The code outlined where it was read; it pops in when fresh (phone.css .cam-mark). */
  private mark(r: QrRead): void {
    const { mark, shape } = this.el;
    if (!r.corners || !r.width || !r.height) return;
    mark.setAttribute("viewBox", `0 0 ${r.width} ${r.height}`);
    const pts: string[] = [];
    for (let i = 0; i + 1 < r.corners.length; i += 2) pts.push(`${r.corners[i]!.toFixed(1)},${r.corners[i + 1]!.toFixed(1)}`);
    shape.setAttribute("points", pts.join(" "));
    if (r.fresh || r.text !== this.code) {
      mark.classList.remove("pop");
      void mark.getBoundingClientRect();           // the pop animation starts again
      mark.classList.add("pop");
    }
    mark.classList.add("on");
    clearTimeout(this.markTimer);
    this.markTimer = setTimeout(() => mark.classList.remove("on"), MARK_MS);
  }

  /** The note kept up for NOTE_MS from now, or `ms` if longer (a line's own time, as a toast's). */
  private keep(ms: number): void {
    const now = Date.now(), until = Math.max(this.noteUntil, now + Math.max(NOTE_MS, ms));
    this.noteUntil = until;
    clearTimeout(this.noteTimer);
    const gen = this.gen;
    this.noteTimer = setTimeout(() => {
      if (gen !== this.gen) return;
      this.gen++;                                  // gone: a line still to come is a toast
      this.el.note.hidden = true;
      this.code = null;
    }, until - now);
  }
}
