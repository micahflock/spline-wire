"""The renders on /print/ and /buy/ (experiments/site_renders.py): the pages leave each the room it takes, the ones that
are read to scale are to scale, the chain in them could be the real one, and the links are shown the way they snap together. OpenCascade isn't needed here: the pictures
are read as committed."""
import gzip
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
import trimesh
from PIL import Image

ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "web" / "print" / "index.html", ROOT / "web" / "buy" / "index.html"]
LINK_MM = (21.79, 13.05)        # a link from the side (docs/snap-chain.md)
FIX = "run experiments/site_renders.py (web/README.md, Pictures)"


@pytest.fixture(scope="module")
def renders():
    spec = importlib.util.spec_from_file_location("site_renders", ROOT / "experiments" / "site_renders.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module         # its dataclasses look themselves up
    spec.loader.exec_module(module)
    return module


def test_the_pages_show_every_render_and_leave_it_its_room(renders):
    shown = set()
    for page in PAGES:
        for tag in re.findall(r"<(?:img|image) [^>]*\.webp[^>]*>", page.read_text(encoding="utf-8")):
            path = (page.parent / re.search(r'(?:src|href)="([^"]+)"', tag)[1]).resolve()
            shown.add(path)
            if tag.startswith("<img"):
                size = tuple(int(re.search(rf'{k}="(\d+)"', tag)[1]) for k in ("width", "height"))
                assert size == Image.open(path).size, f"{page.parent.name}: the size given for {path.name} isn't the file's"
    assert shown == {(p.folder / f"{name}.webp").resolve() for name, p in renders.PICTURES.items()}


def test_the_side_view_is_the_link_and_nothing_round_it(renders):
    """/print/ draws the print bed and the height of the color change on it, to scale."""
    im = np.array(Image.open(renders.PRINT_IMG / "side.webp").convert("RGBA")).astype(int)
    h, w = im.shape[:2]
    assert (w / LINK_MM[0], h / LINK_MM[1]) == pytest.approx((renders.PICTURES["side"].scale,) * 2, rel=0.003), FIX
    head = im[:, w - round(4.4 / LINK_MM[0] * w)]                  # down through the head, by its pin
    white = np.flatnonzero((head[:, 3] > 200) & (head[:, :3].min(1) > 150))
    assert white.max() + 1 == pytest.approx((LINK_MM[1] - renders.RIM_FOOT) / LINK_MM[1] * h, abs=2), FIX


def test_pictures_side_by_side_are_as_tall_so_that_they_show_at_one_scale(renders):
    for group in renders.SAME_HEIGHT:
        assert len({Image.open(renders.PRINT_IMG / f"{n}.webp").height for n in group}) == 1, f"{group}: {FIX}"
        assert len({renders.PICTURES[n].scale for n in group}) == 1


def test_the_chain_is_13_pins_a_pitch_apart_and_touches_the_molding_at_each(renders):
    pins = renders.s_pins()
    assert len(pins) == 13
    assert np.hypot(*np.diff(pins, axis=0).T) == pytest.approx(13.0)
    face = renders.molding_outline()
    assert face.is_valid
    gaps = [face.distance(shapely.Point(p)) for p in pins]
    assert gaps == pytest.approx([renders.HALF_WIDTH] * 13, abs=0.03)


def test_the_links_are_shown_the_way_they_snap_together(renders):
    """The pin goes into the hook's opening, its link straight behind it: at any other turn more of the hook is in its way."""
    geometry = renders.snap_link_geometry
    with gzip.open(ROOT / "models" / "snap-link.stl.gz") as f:
        link = trimesh.load(f, file_type="stl")
    assert geometry.overlap(link, renders.SNAP_IN, renders.SNAP_AWAY) == 0
    assert geometry.overlap(link, renders.SNAPPED, 0) < 0.05           # mm3: they touch, no more
    shown = geometry.in_the_way(link, renders.SNAP_IN)
    others = {turn: geometry.in_the_way(link, turn) for turn in (0, renders.SNAP_IN - 15, renders.SNAP_IN + 15)}
    assert shown < 0.7 * min(others.values()), others
    assert shown < 0.8 * min(geometry.in_the_way(link, renders.SNAP_IN, off) for off in (-10, 10))
    # The arrow lies along the link that is pushed, from its hook towards its pin.
    corners = renders.push()
    way = corners[3] - (corners[0] + corners[-1]) / 2
    assert np.degrees(np.arctan2(way[1], way[0])) % 360 == pytest.approx(renders.SNAP_HEADING)
