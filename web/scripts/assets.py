"""Put the files the pages fetch under web/public/, served from the site's own origin.

    npm run assets          # from web/: runs uv run python scripts/assets.py

- data/chain*.yaml as one JSON file -> public/chains.json
- fusion/splinelink as a zip -> public/splinelink-fusion-addin.zip
- the other programs' add-ons (docs/cad-targets.md): freecad/splinelink as a zip
  -> public/splinelink-freecad-addon.zip, blender/splinelink as an extension zip
  -> public/splinelink-blender-extension.zip, onshape/splinelink.fs
  -> public/splinelink-onshape.fs
- the chain's model files and their license (models/) -> public/models/, with
  public/models/files.json listing them for the /print/ page

First it checks that web/package.json's version (what the pages show) is
splinelink's __version__: one product, one number.

Until 2026-11-25 it also put Pyodide, its packages and the package's wheel
under public/ for the Python engine (D29 in docs/web-build.md removed it);
it deletes what an earlier run left of those.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent
PUBLIC = WEB / "public"
# What the Python engine used to need (D29), the add-in zip under its name before 2026-12-06, and
# the downloads under the product's name before 2026-12-12 (D35): removed from public/ if an
# earlier run left them.
RETIRED = ["pyodide", "wheels", "core-manifest.json", "SplineWire-fusion-addin.zip",
           "splinewire-fusion-addin.zip", "splinewire-freecad-addon.zip",
           "splinewire-blender-extension.zip", "splinewire-onshape.fs"]


# Files a computer leaves in folders that no zip should carry (macOS, Windows); hidden files go too.
JUNK = {".DS_Store", "Thumbs.db", "desktop.ini"}

ADDIN_ZIP = "splinelink-fusion-addin.zip"
FREECAD_ZIP = "splinelink-freecad-addon.zip"
BLENDER_ZIP = "splinelink-blender-extension.zip"
ONSHAPE_FS = "splinelink-onshape.fs"


def addin_zip(dest: Path, src: Path = ROOT / "fusion" / "splinelink", folder: str = "splinelink/") -> None:
    """An add-in's folder as a zip, its files under `folder` ("splinelink/": a splinelink folder
    inside, to drag into Fusion's AddIns or FreeCAD's Mod; "": at the top, as a Blender extension
    has its manifest), for the desktop page's downloads (decision O5). Fixed timestamps and order,
    so the same add-in gives the same bytes and a cached copy stays valid."""
    import zipfile

    files = sorted(p for p in src.rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
                   and p.name not in JUNK and not any(part.startswith(".") for part in p.relative_to(src).parts))
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            info = zipfile.ZipInfo(f"{folder}{p.relative_to(src).as_posix()}", date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())


# The models /print/ offers, in the order it lists them (models/README.md says which is which).
# The mesh models/snap-link.stl.gz is not one: it is the reference link, for fixed-chain.
MODEL_FILES = [
    ("3DP_Link_Ver_MF_deskew.step", "The file to print: the link, the start link and the end pin, the sleeve tilted 1° to correct the print"),
    ("3DP_Link_Ver_MF.step", "The reference link, untilted: for CAD and remixes"),
]


def models(dest: Path) -> list[dict]:
    """Copy the model files and their license into dest and list them (files.json):
    the site serves what the repo holds."""
    src = ROOT / "models"
    if dest.is_dir():
        shutil.rmtree(dest)
    dest.mkdir()
    listed = []
    for name, what in MODEL_FILES:
        shutil.copyfile(src / name, dest / name)
        listed.append({"file": name, "bytes": (src / name).stat().st_size, "what": what})
    shutil.copyfile(src / "LICENSE", dest / "LICENSE.txt")
    (dest / "files.json").write_text(json.dumps({"files": listed, "license": "LICENSE.txt"}, indent=2) + "\n", encoding="utf-8")
    return listed


def chains() -> dict:
    sys.path.insert(0, str(ROOT))
    from splinelink.chain import chain_presets, load_chain_spec
    return {name: asdict(load_chain_spec(path)) for name, path in chain_presets().items()}


def check_version() -> None:
    """The pages and the Python package must say the same version: bump both together."""
    site = json.loads((WEB / "package.json").read_text(encoding="utf-8"))["version"]
    init = (ROOT / "splinelink" / "__init__.py").read_text(encoding="utf-8")
    core = re.search(r'^__version__ = "([^"]+)"$', init, re.M)
    if not core or core.group(1) != site:
        raise SystemExit(f"web/package.json has version {site}, splinelink/__init__.py "
                         f"{core.group(1) if core else '(none found)'}: make them the same")
    print(f"version {site}, the same in web/package.json and splinelink")


def main() -> None:
    check_version()
    PUBLIC.mkdir(exist_ok=True)
    for name in RETIRED:
        path = PUBLIC / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    (PUBLIC / "chains.json").write_text(json.dumps(chains(), indent=2) + "\n", encoding="utf-8")
    addin_zip(PUBLIC / ADDIN_ZIP)
    addin_zip(PUBLIC / FREECAD_ZIP, ROOT / "freecad" / "splinelink")
    addin_zip(PUBLIC / BLENDER_ZIP, ROOT / "blender" / "splinelink", "")
    shutil.copyfile(ROOT / "onshape" / "splinelink.fs", PUBLIC / ONSHAPE_FS)
    models(PUBLIC / "models")
    total = sum(p.stat().st_size for p in PUBLIC.rglob("*") if p.is_file())
    print(f"public/: {total / 2**10:.0f} KiB (chains.json, {ADDIN_ZIP}, {FREECAD_ZIP}, {BLENDER_ZIP}, {ONSHAPE_FS}, models/)")


if __name__ == "__main__":
    main()
