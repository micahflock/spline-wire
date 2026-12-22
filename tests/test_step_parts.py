"""The print page's STEP files (web/scripts/step_parts.py): each holds the parts it says and nothing
else, apart from each other on the plate. That a CAD kernel reads them as sound solids was checked by
hand (docs/web-build.md, Log, 2026-12-22)."""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SOURCE = ROOT / "models" / "3DP_Link_Ver_MF_deskew.step"
LINK_MM = (21.8, 8.8)      # a link from above (docs/snap-chain.md)


@pytest.fixture(scope="module")
def step_parts():
    spec = importlib.util.spec_from_file_location("step_parts", ROOT / "web" / "scripts" / "step_parts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def made(step_parts, tmp_path_factory):
    """What each file holds, read back: {file name without the source's stem: StepParts or its text}."""
    out = tmp_path_factory.mktemp("models")
    files = step_parts.write_parts(SOURCE, out, 13)
    return {name.removeprefix(f"{SOURCE.stem}_").removesuffix(".step"): (out / name).read_text(encoding="ascii") for name, _ in files}


def _entities(text: str) -> dict[int, str]:
    lines = re.findall(r"^#(\d+)=(.*?);$", text, re.S | re.M)
    assert len(lines) == len({n for n, _ in lines}), "an entity's number is used twice"
    return {int(n): body for n, body in lines}


def _solids(entities: dict[int, str]) -> list[tuple[str, list[tuple[float, ...]]]]:
    """Each solid in the file's list: its name and its corners."""
    listed = next(b for b in entities.values() if b.startswith("ADVANCED_BREP_SHAPE_REPRESENTATION"))
    solids = []
    for n in re.findall(r"#(\d+)", listed)[:-1]:            # the last is the units
        seen, todo, corners = set(), [int(n)], []
        while todo:
            k = todo.pop()
            if k in seen:
                continue
            seen.add(k)
            refs = [int(r) for r in re.findall(r"#(\d+)", entities[k])]
            todo += refs
            if entities[k].startswith("VERTEX_POINT"):
                corners.append(tuple(map(float, re.search(r",\(([^)]*)\)\)", entities[refs[0]])[1].split(","))))
        solids.append((re.search(r"'([^']*)'", entities[int(n)])[1], corners))
    return solids


def test_each_file_holds_its_parts_and_nothing_else(made):
    held = {name: [solid for solid, _ in _solids(_entities(text))] for name, text in made.items()}
    assert held == {
        "13_pins": ["Start Link", *["Main Link Deskew"] * 11, "End Pin"],
        "start_link": ["Start Link"],
        "link": ["Main Link Deskew"],
        "end_pin": ["End Pin"],
    }
    for name, text in made.items():
        assert text.count("MANIFOLD_SOLID_BREP") == text.count("STYLED_ITEM") == len(held[name]), name


def test_every_entity_named_is_there(made):
    for name, text in made.items():
        entities = _entities(text)
        named = {int(r) for body in entities.values() for r in re.findall(r"#(\d+)", body)}
        assert named <= set(entities), name


def test_a_part_alone_is_the_sources_own(step_parts, made):
    source = step_parts.StepParts(SOURCE.read_text(encoding="ascii"))
    unnumbered = lambda bodies: sorted(re.sub(r"#\d+|\s+", lambda m: m[0][0].strip(), b) for b in bodies)
    shape = unnumbered(source.entities[n] for n in source.parts["Main Link Deskew"])
    part = step_parts.StepParts(made["link"])
    assert unnumbered(part.entities[n] for n in part.parts["Main Link Deskew"]) == shape


def test_the_plates_parts_are_apart_and_stand_alike(step_parts, made):
    solids = _solids(_entities(made["13_pins"]))
    alone = {name: _solids(_entities(made[name]))[0] for name in ("start_link", "link", "end_pin")}
    corners = {solid: pts for solid, pts in alone.values()}
    places = []
    for (name, pts), (part, dx, dy) in zip(solids, step_parts.plate(13), strict=True):
        assert name == part
        for moved, own in zip(sorted(pts), sorted(corners[name]), strict=True):
            assert moved == pytest.approx((own[0] + dx, own[1] + dy, own[2]), abs=1e-9)
        places.append((dx, dy))
    for i, a in enumerate(places):
        for b in places[:i]:
            gap = max(abs(a[0] - b[0]) - LINK_MM[0], abs(a[1] - b[1]) - LINK_MM[1])
            assert gap >= 6
    across = [max(p[k] for p in places) - min(p[k] for p in places) + LINK_MM[k] for k in (0, 1)]
    assert max(across) < 120                                # any printer's bed


def test_a_moved_number_is_written_as_step_asks(step_parts):
    """A STEP real has a point, and a capital E: Python's own 1e-07 is neither."""
    real = re.compile(r"-?\d+\.\d*(E[+-]?\d+)?")
    assert step_parts._add("-8.00245486543005E-8", 0) == "-8.00245486543005E-8"
    assert step_parts._add("0.", 28.0) == "28.0"
    assert step_parts._add("0.", 1e-7) == "1.E-07"
    for text in ("-15.", "0.", "3.45445199427375"):
        for by in (15.00000001, -28.0, 1e-7, 1e22):
            assert real.fullmatch(step_parts._add(text, by))
