// What the page calls a photo and how it went: its title ("Curve 18:42" or the person's name), when it was
// taken, its tag (OK, Check, Failed, Bug, Waiting) and the card's status line. Pure, for the card, the expanded
// view, the history's tiles and the outbox.

import type { PhotoRecord } from "./photos";
import { nameOf } from "./send";

/** When the photo was taken: the time today, else the day. */
export function timeOf(r: Pick<PhotoRecord, "added">, now = new Date()): string {
  const d = new Date(r.added);
  return d.toDateString() === now.toDateString()
    ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hourCycle: "h23" })
    : d.toLocaleDateString([], { month: "short", day: "numeric" });
}

/** What the page calls a curve: the person's name for it, else "Curve 18:42". */
export const titleOf = (r: PhotoRecord, now = new Date()): string => nameOf(r).text || `Curve ${timeOf(r, now)}`;

/** The tag's class ("ok", "chk", "bad" or none) and its word. */
export type Tag = ["ok" | "chk" | "bad" | "", string];

export function tagOf(r: Pick<PhotoRecord, "status" | "doc" | "failure">): Tag {
  if (r.status === "done") {
    const warned = (r.doc?.result?.warnings.length ?? 0) > 0;
    return warned ? ["chk", "Check"] : ["ok", "OK"];
  }
  if (r.status === "error") return ["bad", r.failure?.kind === "bug" ? "Bug" : "Failed"];
  if (r.status === "measuring") return ["", "…"];
  return ["", "Waiting"];
}

/** The card's line while a photo waits or is measured. */
export const STATUS_WORDS: Record<PhotoRecord["status"], string> = {
  loading: "Waiting for the measuring engine…",
  queued: "Waiting for the photo before it…",
  measuring: "Measuring…",
  done: "",
  error: "",
};
