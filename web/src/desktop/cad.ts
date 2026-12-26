// The CAD programs a person can pick in the CAD column (setup-view.ts): the ones the
// install and import help names (help.ts, docs/cad-targets.md, docs/cad-import.md). The pick is kept in the
// desktop's store (CAD_KEY) as the programs' keys, comma separated, in this list's order.
//
// Pure: no DOM.

export type ProgramKey =
  | "fusion" | "onshape" | "freecad" | "blender" | "solidworks" | "autocad" | "nx" | "creo" | "inkscape" | "openscad";

export interface Program {
  key: ProgramKey;
  name: string;
  /** It has an add-on or add-in of ours: picking it opens its install steps at once. */
  addon: boolean;
}

export const PROGRAMS: readonly Program[] = [
  { key: "fusion", name: "Fusion", addon: true },
  { key: "onshape", name: "Onshape", addon: true },
  { key: "freecad", name: "FreeCAD", addon: true },
  { key: "blender", name: "Blender", addon: true },
  { key: "solidworks", name: "SOLIDWORKS", addon: false },
  { key: "autocad", name: "AutoCAD", addon: false },
  { key: "nx", name: "NX", addon: false },
  { key: "creo", name: "Creo", addon: false },
  { key: "inkscape", name: "Inkscape", addon: false },
  { key: "openscad", name: "OpenSCAD", addon: false },
];

const KEYS = new Set<string>(PROGRAMS.map((p) => p.key));

/** The pick as stored: unknown keys (a later build's) dropped, each once, in PROGRAMS' order. */
export function readPick(stored: string | null | undefined): ProgramKey[] {
  const got = new Set((stored ?? "").split(",").map((s) => s.trim()).filter((s) => KEYS.has(s)));
  return PROGRAMS.filter((p) => got.has(p.key)).map((p) => p.key);
}

export function writePick(pick: readonly ProgramKey[]): string {
  return readPick(pick.join(",")).join(",");
}

/** The pick with `key` added, or taken out if it was in. */
export function togglePick(pick: readonly ProgramKey[], key: ProgramKey): ProgramKey[] {
  return readPick((pick.includes(key) ? pick.filter((k) => k !== key) : [...pick, key]).join(","));
}

export function programName(key: ProgramKey): string {
  return PROGRAMS.find((p) => p.key === key)!.name;
}

export function hasAddon(key: ProgramKey): boolean {
  return PROGRAMS.find((p) => p.key === key)!.addon;
}

// ---- what the tool page shows for the pick (phase 2 of D37) ------------------------------------------------------

/** An export beside a curve: Copy points, a Copy as, or a download (names.ts DOWNLOADS' kinds). */
export type ExportKey = "copy-points" | "copy-svg" | "copy-scad" | "dxf" | "svg" | "csv" | "json" | "fusion_csv" | "tsv";

/** Always beside the curve, whatever is picked: Copy points (the point table), the DXF and the SVG. */
export const ALWAYS_SHOWN: readonly ExportKey[] = ["copy-points", "dxf", "svg"];

/** The export each program's hint starts from (help.ts programHint has its words). */
export const HINT_USES: Record<ProgramKey, ExportKey> = {
  fusion: "copy-points", onshape: "copy-points", freecad: "copy-points", blender: "copy-points",
  solidworks: "dxf", autocad: "dxf", nx: "dxf", creo: "dxf",
  inkscape: "copy-svg", openscad: "copy-scad",
};

/** Where Copy points' table goes, for the toast: the step in the one picked program that reads it (help.ts HINTS has
 * the full words), or "" when none or several are picked. */
export function pasteStep(pick: readonly ProgramKey[]): string {
  const paste = pick.filter((k) => HINT_USES[k] === "copy-points");
  return paste.length === 1 ? PASTE_STEP[paste[0]!] ?? "" : "";
}

const PASTE_STEP: Partial<Record<ProgramKey, string>> = {
  fusion: "In Fusion, choose Insert → Paste from splinelink.",
  freecad: "In FreeCAD, choose Edit → Paste from splinelink.",
  blender: "In Blender, choose Add → Curve → splinelink curve.",
  onshape: "In Onshape, choose Custom features → splinelink curve, and paste the points into Points.",
};

/** The exports shown beside the curve for this pick: the ones always shown, then each other one a picked program
 * uses (Copy as SVG with Inkscape, Copy as OpenSCAD with OpenSCAD). The rest are only in the More exports fold,
 * which has every export. */
export function shownExports(pick: readonly ProgramKey[]): ExportKey[] {
  const extra = pick.map((k) => HINT_USES[k]).filter((e) => !ALWAYS_SHOWN.includes(e));
  return [...ALWAYS_SHOWN, ...(["copy-svg", "copy-scad"] as const).filter((e) => extra.includes(e))];
}
