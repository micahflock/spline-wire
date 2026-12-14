// The live view's overlay (phone/camera-view.ts): the chain traced over the video in the canvas laid on it,
// each pin's ring in the coach's colour, the lock-on rings closing in as a hold fills and the arrow that
// says which way to move the phone, both eased (overlay/animate.ts). Given the canvas, it reads only its
// size on the page and the page's colours (both injectable, so it is tested in Node with a recording context).

import type { LiveView } from "../phone/settings";
import { ArrowAnimator, HoldAnimator, lockAlpha, lockRadius } from "./animate";
import { COACH } from "./coach";
import type { OverlayView } from "./session";
import { followChain } from "./trace";
import type { Point } from "./types";
import { median } from "./work-size";

/** The colours the overlay draws in. */
export interface Ink {
  /** The curve's blue: steady. */
  steady: string;
  /** The Scan key's orange: something to fix. */
  fix: string;
  /** White for the rest: the links, the chain-only view's dots, the rings while looking. */
  mark: string;
}

/** The page's colours (phone.css and HELL MODE's hell.css), read when a view opens: the theme may change between. */
function pageInk(): Ink {
  const css = getComputedStyle(document.documentElement);
  return { steady: css.getPropertyValue("--curve").trim() || "#2456f0", fix: css.getPropertyValue("--cap").trim() || "#ff5a14",
    mark: css.getPropertyValue("--cam-mark").trim() || "#ffffff" };
}

/** What the overlay draws on: the page's canvas (its size on the page from getBoundingClientRect). */
export type OverlayCanvas = Pick<HTMLCanvasElement, "width" | "height" | "getBoundingClientRect"> & { getContext(id: "2d"): CanvasRenderingContext2D | null };
/** A canvas of its own for a fading arrow. */
type Layer = Pick<HTMLCanvasElement, "width" | "height"> & { getContext(id: "2d"): CanvasRenderingContext2D | null };

/** Where the arrow should be, in canvas pixels (overlay/animate.ts, ArrowPose without its opacity). */
interface ArrowTarget { centre: Point; dir: Point; along: number; length: number }

export class ChainOverlay {
  private readonly arrowShown = new ArrowAnimator();
  private readonly holdShown = new HoldAnimator();
  private g: CanvasRenderingContext2D | null = null;
  /** Where a fading arrow is drawn before it is laid over the video (drawArrowEased). */
  private layer: Layer | null = null;
  private ink: Ink | null = null;
  private shows: LiveView = "grey";

  constructor(private readonly canvas: OverlayCanvas, private readonly readInk: () => Ink = pageInk,
    private readonly newLayer: () => Layer = () => document.createElement("canvas")) {}

  /** A new opening: the animations from the start, the page's colours read again at the first frame. */
  begin(shows: LiveView): void {
    this.shows = shows;
    this.ink = null;
    this.arrowShown.reset();
    this.holdShown.reset();
  }

  /** The buffers given back (a phone counts canvas memory): drawn again at the next opening's size. */
  release(): void {
    this.canvas.width = this.canvas.height = 0;
    if (this.layer) this.layer.width = this.layer.height = 0;
    this.layer = null;
  }

  /** Draw `view` over a video `vw`×`vh` shown whole in the canvas, at `now` (ms). The arrow's direction
   * (frame axes), or null with none drawn. */
  draw(view: OverlayView, vw: number, vh: number, now: number): Point | null {
    const c = this.canvas;
    const box = c.getBoundingClientRect();
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    const cw = Math.round(box.width * dpr), ch = Math.round(box.height * dpr);
    if (c.width !== cw || c.height !== ch) {
      c.width = cw;
      c.height = ch;
    }
    const g = (this.g ??= c.getContext("2d")!);
    g.clearRect(0, 0, cw, ch);
    if (!vw || !vh) return null;
    // The video is shown whole (object-fit: contain): what the still will hold.
    const k = Math.min(cw / vw, ch / vh), ox = (cw - vw * k) / 2, oy = (ch - vh * k) / 2;
    const X = (x: number) => ox + (x + 0.5) * k, Y = (y: number) => oy + (y + 0.5) * k;
    const ink = (this.ink ??= this.readInk());
    if (this.shows === "chain") {
      // No video: the picture's edge (what the still will hold), and every dot or rim
      // found, faint, so that the view is seen to be looking before it finds the chain.
      g.strokeStyle = faded(ink.mark, 0.3);
      g.lineWidth = 1 * dpr;
      g.strokeRect(ox + 0.5 * dpr, oy + 0.5 * dpr, vw * k - dpr, vh * k - dpr);
      g.fillStyle = faded(ink.mark, 0.35);
      for (const b of view.blobs) {
        g.beginPath();
        g.arc(X(b.x), Y(b.y), Math.max(1.5 * dpr, (b.d / 2) * k), 0, 2 * Math.PI);
        g.fill();
      }
    }
    const phase = view.state.phase;
    // The pins' rings say how it goes: the curve's blue once steady, the Scan key's orange while something
    // needs fixing, white while looking (the page's colours, phone.css --curve and --cap).
    const color = phase === "steady" || phase === "capture" ? ink.steady : phase === "adjusting" ? ink.fix : faded(ink.mark, 0.85);
    const pic = { ox, oy, w: vw * k, h: vh * k };
    // Only the chain is drawn. Blobs off it (glints, holes, clutter, each
    // found in one frame and lost in the next) were drawn as faint rings
    // until 2026-11-19 and only flickered: the pin count and the coach's
    // message already say when pins are missing.
    const chain = followChain(view.chain, view.blobs);
    if (!chain.length) {
      this.holdShown.update(0, now);
      this.drawArrowEased(g, null, now, color, dpr, pic);
      return null;
    }
    const r = Math.max(5 * dpr, (median(view.blobs.map((b) => b.d)) / 2) * k + 2 * dpr);
    // The links: a broad white line, faint, under the rings.
    g.save();
    g.globalAlpha = 0.35;
    g.lineWidth = Math.max(4 * dpr, 1.1 * r);
    g.strokeStyle = ink.mark;
    g.lineJoin = g.lineCap = "round";
    g.beginPath();
    for (let i = 0; i < chain.length; i++) {
      const [x, y] = chain[i]!;
      if (i) g.lineTo(X(x), Y(y));
      else g.moveTo(X(x), Y(y));
    }
    g.stroke();
    g.restore();
    // Lock-on: a ring round each pin closing in on it as the hold fills,
    // meeting the pin's own ring as the still is taken (overlay/animate.ts).
    const hold = this.holdShown.update(phase === "steady" ? view.state.hold : phase === "capture" || phase === "captured" ? 1 : 0, now);
    if (hold > 0) {
      const R = lockRadius(r, hold), tick = Math.min(R - r, 0.35 * r);
      g.save();
      g.globalAlpha = lockAlpha(hold);
      g.strokeStyle = ink.steady;
      g.lineWidth = (1.5 + hold) * dpr;                // thin while wide, firmer as it closes
      g.lineCap = "round";
      for (const [x, y] of chain) {
        const px = X(x), py = Y(y);
        g.beginPath();
        g.arc(px, py, R, 0, 2 * Math.PI);
        // Four ticks pointing in, a sight's: shown while the ring is still wide.
        if (tick > 1) {
          for (let q = 0; q < 4; q++) {
            const a = Math.PI / 4 + (q * Math.PI) / 2, ca = Math.cos(a), sa = Math.sin(a);
            g.moveTo(px + ca * R, py + sa * R);
            g.lineTo(px + ca * (R - tick), py + sa * (R - tick));
          }
        }
        g.stroke();
      }
      g.restore();
    }
    g.lineWidth = 2.5 * dpr;
    g.strokeStyle = color;
    let cx = 0, cy = 0;
    for (const [x, y] of chain) {
      g.beginPath();
      g.arc(X(x), Y(y), r, 0, 2 * Math.PI);
      g.stroke();
      cx += X(x) / chain.length;
      cy += Y(y) / chain.length;
    }
    const arrow = view.state.arrow;
    let target: ArrowTarget | null = null;
    if (arrow && phase !== "capture" && phase !== "captured") {
      // The way to move the phone, just past the chain on that side (clear
      // of its pins); longer the more it is tilted.
      const [ux, uy] = arrow.dir;
      let reach = 0;
      for (const [x, y] of chain) reach = Math.max(reach, (X(x) - cx) * ux + (Y(y) - cy) * uy);
      const short = Math.min(vw, vh) * k;
      const grow = Math.min(1, Math.max(0, (arrow.tiltDeg - COACH.arrowDeg.enter) / 18));
      const length = short * (0.12 + 0.08 * grow);
      target = { centre: [cx, cy], dir: arrow.dir, along: reach + r + 10 * dpr + length / 2, length };
    }
    this.drawArrowEased(g, target, now, color, dpr, pic);
    return target ? arrow!.dir : null;
  }

  /** The arrow eased toward `target` (overlay/animate.ts), round the chain's
   * centre (eased too) and kept inside the picture; fading out where it was when there is none. */
  private drawArrowEased(g: CanvasRenderingContext2D, target: ArrowTarget | null, now: number, color: string, dpr: number,
    pic: { ox: number; oy: number; w: number; h: number }): void {
    const pose = this.arrowShown.update(target, now);
    if (!pose) return;
    const [ux, uy] = pose.dir, [cx, cy] = pose.centre;
    const pad = 14 * dpr + pose.length / 2;
    const ax = Math.min(Math.max(cx + ux * pose.along, pic.ox + pad), pic.ox + pic.w - pad);
    const ay = Math.min(Math.max(cy + uy * pose.along, pic.oy + pad), pic.oy + pic.h - pad);
    if (pose.alpha >= 1) {
      drawArrow(g, ax, ay, pose.dir, pose.length, color, dpr);
      return;
    }
    // Fading: drawn whole on a layer of its own, then laid down at the pose's opacity, so it fades as one
    // shape (drawn straight at that opacity, its edge, stroke and fill each showed through the others).
    const half = Math.ceil(pose.length / 2 + 10 * dpr), size = 2 * half;
    const layer = (this.layer ??= this.newLayer());
    if (layer.width < size || layer.height < size) layer.width = layer.height = size;
    const lg = layer.getContext("2d")!;
    lg.clearRect(0, 0, size, size);
    drawArrow(lg, half, half, pose.dir, pose.length, color, dpr);
    g.save();
    g.globalAlpha = pose.alpha;
    g.drawImage(layer as CanvasImageSource, 0, 0, size, size, ax - half, ay - half, size, size);
    g.restore();
  }
}

/** An arrow `length` long centred on (cx, cy), pointing along the unit vector `dir`: the page's own
 * arrow (the Upload key's icon), a straight shaft under an open right-angled head, square ends and
 * mitred corners, its line a tenth of its length, in `color` outlined all round, its ends included,
 * by a dark edge that keeps it visible on a light table. */
export function drawArrow(g: CanvasRenderingContext2D, cx: number, cy: number, dir: Point, length: number, color: string, dpr: number): void {
  const [ux, uy] = dir, px = -uy, py = ux;
  const w = Math.max(4 * dpr, 0.1 * length), edge = 1.5 * dpr;
  const head = 0.336 * length;                                             // the head's bars, along the shaft and across it
  // The mitre stands w/√2 past the corner: the corner is set back by that, so the drawn point is at the end.
  const tx = cx + ux * (length / 2 - w / Math.SQRT2), ty = cy + uy * (length / 2 - w / Math.SQRT2);
  const sx = cx - ux * (length / 2 - w / 2), sy = cy - uy * (length / 2 - w / 2);   // the shaft's end, its butt flush with the length
  // `out` lengthens the three open ends (the shaft's and the bars'): by the edge's width for the edge, so
  // that it is round the ends too, which the square ends of a line as wide as the edge would leave open.
  const path = (out: number) => {
    const o = out / Math.SQRT2;
    g.beginPath();
    g.moveTo(sx - ux * out, sy - uy * out);
    g.lineTo(tx, ty);
    g.moveTo(tx - ux * head + px * head - (ux - px) * o, ty - uy * head + py * head - (uy - py) * o);
    g.lineTo(tx, ty);
    g.lineTo(tx - ux * head - px * head - (ux + px) * o, ty - uy * head - py * head - (uy + py) * o);
  };
  g.save();
  g.lineJoin = "miter";
  g.miterLimit = 4;
  g.lineCap = "butt";
  path(edge);
  g.strokeStyle = "rgba(0,0,0,.55)";
  g.lineWidth = w + 2 * edge;
  g.stroke();
  path(0);
  g.strokeStyle = color;
  g.lineWidth = w;
  g.stroke();
  g.restore();
}

/** A #rrggbb colour at alpha a (any other colour as it is). */
export function faded(color: string, a: number): string {
  const m = /^#([0-9a-f]{6})$/i.exec(color);
  if (!m) return color;
  const n = parseInt(m[1]!, 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}
