// What the person does to the curve on show: Undo and Reset (undo.ts), Swap side (swap.ts), a sharp corner
// clicked on the drawing (corners.ts), and Delete. Each changes the state and draws the page again.

import { $ } from "../ui/dom";
import { confirmBox } from "./confirm";
import { toggleMark } from "./corners";
import {
  FUSION, current, edits, ids, marks, otherSide, page, refresh, selection, shapedOf, title, toast,
} from "./state";

export function undo(): void {
  const c = current();
  if (!c || !edits.undo(c.id)) return;
  refresh();
  toast("Undone.");
}

/** Reset: the curve as it arrived, smooth and on its measured side. Undo brings the changes back. */
export function reset(): void {
  const c = current();
  if (!c || !edits.reset(c.id)) return;
  refresh();
  toast("Reset to the curve as measured, with no sharp corners.");
}

/** Swap side: the object on the other side of the chain. */
export function swapSide(): void {
  const c = current();
  if (!c) return;
  const raw = page.inbox.curves.find((x) => x.id === c.id)!;
  if (!otherSide(raw)) {
    toast("The other side of this curve can't be worked out on this computer. Swap the side on the phone instead.");
    return;
  }
  edits.swap(c.id);
  const mark = FUSION ? marks.get(c.id) : undefined;
  if (mark?.state === "inserted") {
    // The sketch keeps what was inserted, the other side.
    marks.forget(c.id);
    toast(`${mark.sketch} still has the other side. Click Insert to add this one.`, 6000);
  }
  refresh();
}

/** A click on a point of the drawing: a sharp corner there, or a smooth curve again. */
export function toggleCorner(i: number): void {
  const c = current();
  if (!c || !Number.isInteger(i)) return;
  const before = shapedOf(c);
  edits.setCorners(c.id, toggleMark(c.points_mm, before, page.inbox.cornersOf(c.id), i));
  refresh();
  const after = shapedOf(c).corners.length;
  if (after !== before.corners.length) {
    toast(after > before.corners.length ? "Sharp corner added. Click the point again to make the curve smooth there." : "The curve is smooth there again.");
  }
}

/** Delete, once the person says so: the next curve is shown, and focused in the list. */
export async function remove(): Promise<void> {
  const c = current();
  if (!c) return;
  const sure = await confirmBox(`Delete ${title(c)}?`, page.inbox.isLocal(c.id)
    ? "This deletes the curve's points and files from this computer. If you need the files, save them first."
    : "This deletes the curve's points and files from this computer. The photo is also deleted from the phone the next time you open splinelink there. If you need the files, save them first.",
    "Delete");
  if (!sure) return;
  const at = ids().indexOf(c.id);
  const was = title(c);                        // before remove: it takes the person's name for the curve with it
  page.inbox.remove(c.id);
  marks.keepOnly(ids());
  selection.keepIn(ids(), at);
  refresh();
  const next = selection.id && $("list").querySelector<HTMLElement>(`[data-id="${CSS.escape(selection.id)}"]`);
  (next || $("main")).focus();
  toast(`Deleted ${was}`);
}
