"""The chain's three parts as STLs for render.py and export_web.py, from the print page's STEP files.

    uv run --no-project --python 3.12 --with cadquery-ocp python experiments/demo_video/meshes.py OUT [--coarse]

--coarse is for the browser (about 1,400 triangles a link). The STEP files come from `npm run assets`."""
import sys
from pathlib import Path

from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.STEPControl import STEPControl_Reader
from OCP.StlAPI import StlAPI_Writer

MODELS = Path(__file__).resolve().parents[2] / "web/public/models"
out, coarse = Path(sys.argv[1]), "--coarse" in sys.argv
out.mkdir(parents=True, exist_ok=True)
for name in ("link", "start_link", "end_pin"):
    step = MODELS / f"3DP_Link_Ver_MF_deskew_{name}.step"
    if not step.is_file():
        raise SystemExit(f"{step} is missing: run `npm run assets` in web/ first")
    r = STEPControl_Reader()
    r.ReadFile(str(step))
    r.TransferRoots()
    shape = r.OneShape()
    BRepMesh_IncrementalMesh(shape, 0.06 if coarse else 0.02, False, 0.42 if coarse else 0.2, True)
    w = StlAPI_Writer()
    w.ASCIIMode = False
    w.Write(shape, str(out / f"{name.split('_')[0]}.stl"))
