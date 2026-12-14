// Undo and Reset of what the desktop page changes on a curve: its sharp corners (corners.ts) and whether its side is
// swapped here (swap.ts). Per curve, the states before each change, the latest last; not kept across visits.

/** What Undo and Reset change on a curve. */
interface Edit { marks: [number, number][]; swapped: boolean }

/** The part of the inbox (relay/inbox.ts) that keeps a curve's corners and side. */
export interface EditedCurves {
  cornersOf(id: string): [number, number][];
  setCorners(id: string, marks: readonly [number, number][]): void;
  isSwapped(id: string): boolean;
  setSwapped(id: string, on: boolean): void;
}

/** At most this many steps back per curve. */
const DEPTH = 100;

export class CurveEdits {
  private readonly undos = new Map<string, Edit[]>();

  /** `curves`: the inbox now (the page reads it anew when another tab changes it). */
  constructor(private readonly curves: () => EditedCurves) {}

  canUndo(id: string): boolean {
    return !!this.undos.get(id)?.length;
  }

  /** Whether Reset would change anything: a sharp corner, or the side swapped here. */
  canReset(id: string): boolean {
    return this.curves().cornersOf(id).length > 0 || this.curves().isSwapped(id);
  }

  /** The curve as it was before the last change. False when there is nothing to undo. */
  undo(id: string): boolean {
    const was = this.undos.get(id)?.pop();
    if (!was) return false;
    this.apply(id, was);
    return true;
  }

  /** The curve as it arrived: smooth and on its measured side. Undo brings the changes back. */
  reset(id: string): boolean {
    if (!this.canReset(id)) return false;
    this.remember(id);
    this.apply(id, { marks: [], swapped: false });
    return true;
  }

  /** The curve on the other side of the chain, or back. */
  swap(id: string): void {
    this.remember(id);
    this.curves().setSwapped(id, !this.curves().isSwapped(id));
  }

  /** New corner marks (corners.ts toggleMark); a step to undo only when they differ. */
  setCorners(id: string, marks: readonly [number, number][]): void {
    if (JSON.stringify(marks) !== JSON.stringify(this.curves().cornersOf(id))) this.remember(id);
    this.curves().setCorners(id, marks);
  }

  /** A new revision of the curve from the phone, or its corners changed there: what was undone here no longer applies. */
  forget(id: string): void {
    this.undos.delete(id);
  }

  private remember(id: string): void {
    const c = this.curves();
    const list = this.undos.get(id) ?? [];
    list.push({ marks: c.cornersOf(id), swapped: c.isSwapped(id) });
    if (list.length > DEPTH) list.shift();
    this.undos.set(id, list);
  }

  private apply(id: string, e: Edit): void {
    this.curves().setCorners(id, e.marks);
    this.curves().setSwapped(id, e.swapped);
  }
}
