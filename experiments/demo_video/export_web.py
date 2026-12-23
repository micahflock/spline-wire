"""The things of the site's demo (web/src/opening/), from the same measured edges as the films: where the chain lies on
each, the curve, the whole edge and the part made from it. No Blender.

    uv run python experiments/demo_video/export_web.py [SUBJECT ...]

Writes web/src/opening/scenes/NAME.json. Refuses a subject the chain can't be put on or taken off without passing
through it."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LinearRing

sys.path.insert(0, str(Path(__file__).parent))
import motion as M  # noqa: E402
from subjects import SUBJECTS  # noqa: E402

SCENES = Path(__file__).resolve().parents[2] / "web/src/opening/scenes"
ON_THE_SITE = ("ukulele", "dashboard", "banister", "molding")


def possible(s, pins):
    """The chain goes on and comes off without passing through the subject: the real one has to."""
    on = min(M.clearance(M.wrap(pins, k, s["away"], pivot=s.get("pivot", 0)), s["edge"]) for k in np.linspace(0, 1, 80))
    off = M.comes_off(pins, s["edge"], s["slide"])
    assert on > -0.5, f"the chain passes {-on:.1f} mm into the {s['label']} as it is put on"
    assert off < 0.1, f"the chain passes {off:.1f} mm into the {s['label']} as it is lifted off"


def points(p):
    return [[round(float(x), 2), round(float(y), 2)] for x, y in p]


def scene(name):
    s = SUBJECTS[name]
    pins, touch = M.lay(s["edge"], s["start"])
    possible(s, pins)
    outline, holes = s["part"](touch)
    facts = dict(pins=points(pins), touch=points(touch), curve=points(M.smooth(touch, 8)), edge=points(M.smooth(s["edge"], 6)),
                 part=[points(np.array(LinearRing(q).simplify(0.04).coords)[:-1]) for q in (outline, *holes)], height=s["height"],
                 over=s.get("over", False), away=s["away"], pivot=s.get("pivot", 0), slide=s["slide"])
    if name == "ukulele":                                # drawn whole, from above
        facts["body"] = points(s["foot"]()[::6])
    return facts


def main():
    for name in sys.argv[1:] or ON_THE_SITE:
        text = json.dumps(scene(name), separators=(",", ":")) + "\n"
        (SCENES / f"{name}.json").write_text(text)
        print(f"{name}: {len(text) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
