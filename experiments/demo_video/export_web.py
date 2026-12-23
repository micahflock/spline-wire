"""The scene for the versions drawn in the browser (web/): one binary of small meshes and a JSON beside it.

    python export_web.py SUBJECT OUT --meshes DIR      (a Python with the bpy wheel; DIR as for render.py)

The binary holds, for each mesh the JSON lists: positions (int16, x 1/50 mm), normals (int8), padding, indices (uint16)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import motion as M  # noqa: E402
from render import S, Shot  # noqa: E402

Q = 50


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


def colour(mat):
    b = mat.node_tree.nodes["Principled BSDF"].inputs
    linked = b["Base Color"].is_linked
    c = mat.node_tree.nodes["Color Ramp"].color_ramp.elements[1].color if linked else b["Base Color"].default_value
    return dict(colour=[round(x, 4) for x in c[:3]], rough=round(b["Roughness"].default_value, 2), metal=round(b["Metallic"].default_value, 2), wood=linked)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("subject")
    a.add_argument("out", type=Path)
    a.add_argument("--meshes", required=True)
    o = a.parse_args()
    shot = Shot(o.subject, o.meshes, (320, 180), 1, light=True)
    shot.pose("fit", M.T_END)
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    groups: dict[tuple[str, str], list] = {}
    todo = [("subject", x) for x in shot.cols["subject"].objects] + [("part", shot.part)]
    todo += [(n, shot.links[j]) for n, j in (("start", 0), ("link", 1), ("end", M.PINS - 1))]
    for kind, ob in todo:
        ev = ob.evaluated_get(graph)
        mesh = ev.to_mesh()
        p, q, mi = corners(mesh, np.eye(4) if kind in ("start", "link", "end") else ob.matrix_world)
        for i, slot in enumerate(ob.data.materials):
            if (mi == i).any():
                groups.setdefault((kind, slot.name), []).append((p[mi == i], q[mi == i], slot))
        ev.to_mesh_clear()
    blob, meshes = bytearray(), []
    for (kind, name), bits in groups.items():
        p, q = np.vstack([b[0] for b in bits]), np.vstack([b[1] for b in bits])
        key = np.c_[np.round(p * Q).astype(np.int16), np.round(q * 127).astype(np.int16)]
        v, idx = np.unique(key, axis=0, return_inverse=True)
        assert len(v) < 65536, (kind, name, len(v))
        meshes.append(dict(kind=kind, name=name, at=len(blob), verts=len(v), index=len(idx), **colour(bits[0][2])))
        blob += v[:, :3].astype("<i2").tobytes()
        blob += v[:, 3:].astype(np.int8).tobytes()
        blob += bytes(-len(blob) % 4)
        meshes[-1]["indices"] = len(blob)
        blob += idx.ravel().astype("<u2").tobytes()
        blob += bytes(-len(blob) % 4)
    s = shot.s
    o.out.mkdir(parents=True, exist_ok=True)
    (o.out / f"{o.subject}.bin").write_bytes(blob)
    outline, holes = s["part"](shot.touch)
    r = lambda p: [[round(float(x), 2), round(float(y), 2)] for x, y in p]
    (o.out / f"{o.subject}.json").write_text(json.dumps(dict(
        label=s["label"], makes=s["makes"], scale=1 / Q, pins=r(shot.pins), touch=r(shot.touch), curve=r(M.smooth(shot.touch, 8)),
        outline=r(s["foot"]()[::6]), part=r(outline[::4]), holes=[r(h[::2]) for h in holes],
        hole=s.get("hole"), height=s["height"], width=s["width"], tilt=s["tilt"], yaw=s.get("yaw", 0), look=s["look"], away=s["away"], pivot=s.get("pivot", 0), slide=s["slide"],
        times=dict(wrap=M.T_WRAP, hold=M.T_HOLD, slide=M.T_SLIDE, photo=M.T_PHOTO, sketch=M.T_SKETCH, extrude=M.T_EXTRUDE, fit=M.T_FIT, end=M.T_END),
        meshes=meshes), separators=(",", ":")))
    tri = sum(m["index"] for m in meshes if m["kind"] in ("subject", "part")) // 3
    print("#", o.subject, len(blob) // 1024, "KB,", tri, "triangles and", {m["kind"]: 0 for m in meshes})
    for m in meshes:
        print("#", m["kind"], m["name"], m["verts"], m["index"] // 3)


if __name__ == "__main__":
    main()
