"""The print page's STEP files, made from the one the link is designed in (npm run assets, assets.py).

models/3DP_Link_Ver_MF_deskew.step holds one start link, one link and one end pin, all three in the
same place, pin axis on the origin. A person printing needs them apart: each part in a file of its own,
to print as many as they like, and the default chain's 13 laid out side by side.

A STEP file is text: numbered entities that name each other. A part's file is the source's with the
other solids' entities left out. The plate is each part's entities once per copy, renumbered, with
every point moved to the copy's place (directions and radii stay). No geometry is worked out again,
so each part is the design's own. Standard library only: CI builds the site without a
CAD kernel; the files were checked in one (docs/web-build.md, Log, 2026-12-22).
"""
from __future__ import annotations

import re
from pathlib import Path

# The source's solids, by the names they have in it.
START, LINK, END = "Start Link", "Main Link Deskew", "End Pin"
PRODUCT = "'3DP Link Ver MF'"     # what a slicer calls the object

# The plate: copies this far apart, pin to pin. A link is 21.8 x 8.8 mm from above, so 6 mm between parts.
COLUMNS = 3
STEP_X_MM, STEP_Y_MM = 28.0, 15.0

_ENTITY = re.compile(r"#(\d+)\s*=\s*(.*?);\s*(?=#\d+\s*=|\Z)", re.S)
_REF = re.compile(r"#(\d+)")
_POINT = re.compile(r"(CARTESIAN_POINT\('[^']*',\()([^)]*)(\)\))")

Copy = tuple[str, float, float]   # a solid's name, and how far to move it in x and y (mm)


class StepParts:
    """A STEP file of several solids, to write some of them, each as often as wanted."""

    def __init__(self, text: str):
        start = text.index("DATA;") + len("DATA;")
        end = text.rindex("ENDSEC;")
        self.head, self.tail = text[:start], text[end:]
        self.entities = {int(n): body for n, body in _ENTITY.findall(text[start:end].strip())}
        self.solids = {re.match(r"MANIFOLD_SOLID_BREP\('([^']*)'", body)[1]: n
                       for n, body in self.entities.items() if body.startswith("MANIFOLD_SOLID_BREP(")}
        self.parts = {name: self._reach(n) for name, n in self.solids.items()}
        # Each solid's colour entity, and the two lists that name every solid.
        self.styles = {name: self._one(rf"STYLED_ITEM\(.*#{n}\)\Z") for name, n in self.solids.items()}
        self.lists = [self._one(r"ADVANCED_BREP_SHAPE_REPRESENTATION\("),
                      self._one(r"MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION\(")]

    def _one(self, pattern: str) -> int:
        found = [n for n, body in self.entities.items() if re.match(pattern, body, re.S)]
        if len(found) != 1:
            raise ValueError(f"expected one entity like {pattern} in the STEP file, found {len(found)}")
        return found[0]

    def _reach(self, root: int) -> set[int]:
        """The entity and every entity it names, directly or not."""
        seen: set[int] = set()
        todo = [root]
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo += map(int, _REF.findall(self.entities[n]))
        return seen

    def write(self, copies: list[Copy], name: str) -> str:
        """The file with these copies of the solids and nothing else of them; `name`: the object's."""
        own = set().union(*self.parts.values(), self.styles.values(), self.lists)
        out = {n: body for n, body in self.entities.items() if n not in own}    # units, colour, product
        free = max(self.entities) + 1
        solids, styles = [], []
        for part, dx, dy in copies:
            ids = sorted(self.parts[part])
            new = {n: free + i for i, n in enumerate(ids)}
            style = free + len(ids)
            free = style + 1

            def renumber(body: str, new: dict[int, int] = new) -> str:
                return _REF.sub(lambda m: f"#{new.get(int(m[1]), int(m[1]))}", body)

            for n in ids:
                out[new[n]] = _move(renumber(self.entities[n]), dx, dy)
            out[style] = renumber(self.entities[self.styles[part]])
            solids.append(new[self.solids[part]])
            styles.append(style)
        for n, items in zip(self.lists, (solids, styles)):
            listed = ",".join(f"#{i}" for i in items)
            out[n] = re.sub(r"\('([^']*)',\(.*?\)", lambda m, listed=listed: f"('{m[1]}',({listed})", self.entities[n], count=1, flags=re.S)
        data = "\n".join(f"#{n}={out[n]};" for n in sorted(out))
        return f"{self.head}\n{data}\n{self.tail}".replace(PRODUCT, f"'{name}'")


def _move(body: str, dx: float, dy: float) -> str:
    def moved(m: re.Match) -> str:
        x, y, z = (v.strip() for v in m[2].split(","))
        return f"{m[1]}{_add(x, dx)},{_add(y, dy)},{z}{m[3]}"
    return _POINT.sub(moved, body)


def _add(real: str, by: float) -> str:
    """A STEP real moved by `by`: as it stands if by nothing, else with the point STEP asks for ("28.", "1.E-7")."""
    if not by:
        return real
    digits, e, exponent = repr(float(real) + by).upper().partition("E")
    return f"{digits if '.' in digits else digits + '.'}{e}{exponent}"


def plate(pins: int) -> list[Copy]:
    """A chain of `pins` laid out to print: the start link, the links, the end pin, in rows."""
    names = [START, *[LINK] * (pins - 2), END]
    return [(name, i % COLUMNS * STEP_X_MM, -(i // COLUMNS) * STEP_Y_MM) for i, name in enumerate(names)]


def write_parts(source: Path, dest: Path, pins: int) -> list[tuple[str, str]]:
    """The plate of `pins` and each part alone, written in dest: (file, what it is)."""
    step = StepParts(source.read_text(encoding="ascii"))
    stem = source.stem
    files = [
        (f"{stem}_{pins}_pins.step", f"{pins}-pin chain", plate(pins),
         f"The default chain laid out to print: the start link, {pins - 2} links and the end pin"),
        (f"{stem}_start_link.step", "Start link", [(START, 0, 0)], "The start link alone: one to a chain"),
        (f"{stem}_link.step", "Link", [(LINK, 0, 0)], "The link alone: as many as the chain needs"),
        (f"{stem}_end_pin.step", "End pin", [(END, 0, 0)], "The end pin alone: one to a chain"),
    ]
    for file, name, copies, _ in files:
        (dest / file).write_text(step.write(copies, name), encoding="ascii", newline="\n")
    return [(file, what) for file, _, _, what in files]
