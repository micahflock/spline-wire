"""The site's live demo (web/src/opening/): the chain and each subject as small meshes, and what the pages need to pose them.

    python export_web.py --meshes DIR [SUBJECT ...]      (a Python with the bpy wheel; DIR as for render.py, --coarse)

Writes web/src/opening/scenes/: NAME.json (the pins, the curve, the camera and a table of the meshes), NAME.mesh (those
meshes, gzipped: for each, positions (int16, times its `scale` in mm), normals (int8), padding, indices (uint16)), and the chain's three
parts the same way. Refuses a subject the chain can't be put on or taken off without passing through it."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from shapely.geometry import LinearRing

sys.path.insert(0, str(Path(__file__).parent))
import motion as M  # noqa: E402
from render import S, Shot  # noqa: E402

Q = 50
SCENES = Path(__file__).resolve().parents[2] / "web/src/opening/scenes"
ON_THE_SITE = ("ukulele", "dashboard", "banister", "molding")
CHAIN = (("start", 0), ("link", 1), ("end", M.PINS - 1))


def corners(mesh, world):
    """Every triangle corner of a mesh: position in mm, normal, material slot."""
    mesh.calc_loop_triangles()
    n = len(mesh.loop_triangles)
    vi, li, mi = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(n, np.int32)
    mesh.loop_triangles.foreach_get("vertices", vi)
    mesh.loop_triangles.foreach_get("loops", li)
    mesh.loop_triangles.foreach_get("material_index", mi)
    co, no = np.empty(len(mesh.vertices) * 3), np.empty(len(mesh.loops) * 3)
    mesh.vertices.foreach_get("co", co)
    mesh.corner_normals.foreach_get("vector", no)
    w = np.array(world)
    p = (co.reshape(-1, 3)[vi] @ w[:3, :3].T + w[:3, 3]) / S
    q = no.reshape(-1, 3)[li] @ np.linalg.inv(w[:3, :3])
    return p, q / np.maximum(np.linalg.norm(q, axis=1), 1e-9)[:, None], np.repeat(mi, 3)


def colour(kit, mat):
    b = mat.node_tree.nodes["Principled BSDF"].inputs
    out = dict(colour=[round(x, 4) for x in b["Base Color"].default_value[:3]], rough=round(b["Roughness"].default_value, 2), metal=round(b["Metallic"].default_value, 2))
    if grain := kit.grain.get(mat.name):
        out |= {k: [round(x, 4) for x in v] if k != "ring" else v for k, v in grain.items()}
    return out


def pack(kit, todo):
    """The objects' meshes, one for each kind and material: a table of them, and their bytes."""
    graph = bpy.context.evaluated_depsgraph_get()
    groups: dict[tuple[str, str], list] = {}
    for kind, ob, world in todo:
        ev = ob.evaluated_get(graph)
        p, q, mi = corners(ev.to_mesh(), world)
        for i, slot in enumerate(ob.data.materials):
            if (mi == i).any():
                groups.setdefault((kind, slot.name), []).append((p[mi == i], q[mi == i], slot))
        ev.to_mesh_clear()
    blob, table = bytearray(), []
    for (kind, name), bits in groups.items():
        p, q = np.vstack([b[0] for b in bits]), np.vstack([b[1] for b in bits])
        fine = min(Q, 32000 // np.abs(p).max())          # a rail 1.5 m long doesn't fit int16 at 1/50 mm
        v, idx = np.unique(np.c_[np.round(p * fine).astype(np.int16), np.round(q * 127).astype(np.int16)], axis=0, return_inverse=True)
        assert len(v) < 65536, (kind, name, len(v))
        m = dict(kind=kind, name=name, at=len(blob), verts=len(v), index=len(idx), scale=1 / fine, **colour(kit, bits[0][2]))
        blob += v[:, :3].astype("<i2").tobytes() + v[:, 3:].astype(np.int8).tobytes()
        blob += bytes(-len(blob) % 4)
        m["indices"] = len(blob)
        blob += idx.ravel().astype("<u2").tobytes()
        blob += bytes(-len(blob) % 4)
        table.append(m)
    return table, bytes(blob)


def save(name, facts, blob):
    (SCENES / f"{name}.json").write_text(json.dumps(facts, separators=(",", ":")) + "\n")
    (SCENES / f"{name}.mesh").write_bytes(gzip.compress(blob, 9, mtime=0))
    print(f"# {name}: {(SCENES / f'{name}.mesh').stat().st_size / 1024:.0f} KB, {sum(m['index'] for m in facts['meshes']) // 3} triangles")
    for m in facts["meshes"]:
        print("#  ", m["kind"], m["name"], m["verts"], m["index"] // 3)


def possible(shot):
    """The chain goes on and comes off without passing through the subject: the real one has to."""
    s = shot.s
    on = min(M.clearance(M.wrap(shot.pins, k, s["away"], pivot=s.get("pivot", 0)), s["edge"]) for k in np.linspace(0, 1, 80))
    off = M.comes_off(shot.pins, s["edge"], s["slide"])
    assert on > -0.5, f"the chain passes {-on:.1f} mm into the {s['label']} as it is put on"
    assert off < 0.1, f"the chain passes {off:.1f} mm into the {s['label']} as it is lifted off"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("subject", nargs="*", default=ON_THE_SITE)
    a.add_argument("--meshes", required=True)
    o = a.parse_args()
    SCENES.mkdir(parents=True, exist_ok=True)
    r = lambda p: [[round(float(x), 2), round(float(y), 2)] for x, y in p]
    for name in o.subject:
        shot = Shot(name, o.meshes, (320, 180), 1, light=True)
        possible(shot)
        shot.pose("fit", M.T_END)
        bpy.context.view_layer.update()
        s = shot.s
        table, blob = pack(shot.k, [("subject", x, x.matrix_world) for x in shot.cols["subject"].objects] + [("part", shot.part, shot.part.matrix_world)])
        facts = dict(label=s["label"], makes=s["makes"], pins=r(shot.pins), touch=r(shot.touch), curve=r(M.smooth(shot.touch, 8)),
                     over=shot.over, depth=s.get("depth", 0), ground=s.get("table"), hole=s.get("hole"), height=s["height"], width=s["width"], tilt=s["tilt"], yaw=s.get("yaw", 0),
                     look=s["look"], away=s["away"], pivot=s.get("pivot", 0), slide=s["slide"], foot=r(s["foot"]()[::6]) if "foot" in s else None)
        # For the drawings of them (things.ts): the whole edge, and the part's outline and holes.
        outline, holes = s["part"](shot.touch)
        facts |= dict(edge=r(M.smooth(s["edge"], 6)), part=[r(np.array(LinearRing(q).simplify(0.04).coords)[:-1]) for q in (outline, *holes)])
        save(name, {k: v for k, v in facts.items() if v is not None} | dict(meshes=table), blob)
    table, blob = pack(shot.k, [(n, shot.links[j], np.eye(4)) for n, j in CHAIN])
    save("chain", dict(meshes=table), blob)


if __name__ == "__main__":
    main()
