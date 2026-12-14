"""The splinelink add-in as an Autodesk App Store bundle (docs/fusion-app-store.md).

    uv run python fusion/app_store.py            # -> out/app-store/splinelink.bundle/ and splinelink.bundle.zip
    uv run python fusion/app_store.py --out DIR

The store installs a Fusion add-in from a `.bundle` folder: PackageContents.xml, which says what
it is, and Contents/ with the add-in. Autodesk's own installers (Windows and Mac) copy it into
ApplicationPlugins, where Fusion finds it. This builds that folder from fusion/splinelink as it is,
nothing copied into the repo, and a zip of it to upload:

    splinelink.bundle/
      PackageContents.xml
      Contents/
        LICENSE.txt          the add-in's own (MIT): fusion/splinelink/LICENSE
        Resources/           app-store-icon-120.png, the store's icon (brand/generated/)
        splinelink/          fusion/splinelink, the same folder the desktop page's zip holds
          splinelink.manifest, splinelink.py, palette.py, palettedata.py, toolbar.py, sketch.py,
          curvedata.py, clipboard.py,
          resources/...

The version is the add-in manifest's; the desktop page's zip (web/scripts/assets.py) is unchanged.
Standard library only, so it runs anywhere with Python 3.9+.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

FUSION = Path(__file__).resolve().parent
ROOT = FUSION.parent
ADDIN = FUSION / "splinelink"
BUNDLE = "splinelink.bundle"

# The App Store recognises the add-in by its UpgradeCode, across every version: an install of a
# newer version replaces the older one only if this is the same. Generated once (2026-12-06).
# NEVER CHANGE IT: a new one makes a different product, installed beside the old one.
UPGRADE_CODE = "8578D15B-607C-443B-BFF4-EB397AEED377"

# Autodesk's plug-in format wants a new ProductCode with every AppVersion. It is derived from the
# UpgradeCode and the version, so it is fixed for a version and never has to be stored or typed.
# NEVER CHANGE HOW once a version is published: it must keep the ProductCode it shipped with.
# (The seed was "SplineWire {version}" until the rename to splinelink on 2026-12-12, when no bundle
# had been published, so no shipped code changed: docs/fusion-app-store.md, Codes.)
def product_code(version: str) -> str:
    return str(uuid.uuid5(uuid.UUID(UPGRADE_CODE), f"splinelink {version}")).upper()


NAME = "splinelink"
SITE = "https://splinelink.com/"
SUPPORT_EMAIL = "support@splinelink.com"
# Fusion's names in PackageContents.xml, as Autodesk's own Fusion bundles write them
# (docs/fusion-app-store.md has the sources): the product and platform are "Fusion360"
# (unchanged since the product dropped "360"), 64-bit Windows and macOS.
PRODUCT = "Fusion360"
OS = "Win64|MacOS"
MODULE = "./Contents/splinelink/splinelink.manifest"
# The store's icon (120 px, opaque, framed), rendered from the master logo (brand/README.md).
ICON_SOURCE = ROOT / "brand" / "generated" / "app-store-icon-120.png"
ICON = "./Contents/Resources/app-store-icon-120.png"


def manifest() -> dict:
    """fusion/splinelink/splinelink.manifest, checked against the version palette.py reports."""
    data = json.loads((ADDIN / "splinelink.manifest").read_text(encoding="utf-8"))
    reported = re.search(r'^VERSION = "([^"]+)"', (ADDIN / "palette.py").read_text(encoding="utf-8"), re.M)
    if not reported or reported.group(1) != data["version"]:
        raise SystemExit(f"splinelink.manifest has version {data['version']}, palette.py's VERSION "
                         f"{reported.group(1) if reported else '(none found)'}: make them the same")
    if not re.fullmatch(r"\d+\.\d+\.\d+", data["version"]):
        raise SystemExit(f"version {data['version']!r}: the store wants major.minor.patch")
    return data


# Files a computer leaves in folders that no zip should carry (macOS, Windows).
JUNK = {".DS_Store", "Thumbs.db", "desktop.ini"}


def addin_files() -> list[Path]:
    """The add-in's files, as the desktop page's zip takes them: no caches, no hidden or junk files."""
    return sorted(p for p in ADDIN.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
                  and p.name not in JUNK and not any(part.startswith(".") for part in p.relative_to(ADDIN).parts))


def package_contents(meta: dict) -> bytes:
    """PackageContents.xml for this version."""
    version, description = meta["version"], meta["description"][""]
    package = ET.Element("ApplicationPackage", {
        "SchemaVersion": "1.0",
        "AutodeskProduct": PRODUCT,
        "ProductType": "Application",
        "Name": NAME,
        "Description": description,
        "AppVersion": version,
        "FriendlyVersion": version,
        "Author": meta["author"],
        "AppNameSpace": "com.splinelink.fusion",
        "ProductCode": "{" + product_code(version) + "}",
        "UpgradeCode": "{" + UPGRADE_CODE + "}",
        "OnlineDocumentation": SITE,
        "SupportedLocales": "Enu",
        "Icon": ICON,
    })
    ET.SubElement(package, "CompanyDetails", {"Name": NAME, "Url": SITE, "Email": SUPPORT_EMAIL})
    requirements = {"OS": OS, "Platform": PRODUCT}
    ET.SubElement(package, "RuntimeRequirements", requirements)
    components = ET.SubElement(package, "Components", {"Description": NAME})
    ET.SubElement(components, "RuntimeRequirements", requirements)
    ET.SubElement(components, "ComponentEntry", {
        "AppName": "splinelink",
        "Version": version,
        "ModuleName": MODULE,
        "AppDescription": description,
    })
    ET.indent(package)
    return b'<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(package, encoding="utf-8") + b"\n"


def build(out: Path) -> tuple[Path, Path]:
    """out/splinelink.bundle/ (made afresh) and out/splinelink.bundle.zip. Returns both."""
    meta = manifest()
    bundle = out / BUNDLE
    if bundle.exists():
        shutil.rmtree(bundle)
    contents = bundle / "Contents"
    for src in addin_files():
        dest = contents / "splinelink" / src.relative_to(ADDIN)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    # The add-in's own license: the repo's root LICENSE names models/, which the bundle doesn't hold.
    shutil.copyfile(ADDIN / "LICENSE", contents / "LICENSE.txt")
    icon = bundle / ICON
    icon.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ICON_SOURCE, icon)
    (bundle / "PackageContents.xml").write_bytes(package_contents(meta))

    archive = out / f"{BUNDLE}.zip"
    files = sorted(p for p in bundle.rglob("*") if p.is_file())
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            # Fixed timestamps and order: the same add-in gives the same bytes.
            info = zipfile.ZipInfo(p.relative_to(out).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())
    return bundle, archive


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the Autodesk App Store bundle of the Fusion add-in.")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "app-store", help="output folder")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    bundle, archive = build(args.out)
    version = manifest()["version"]
    print(f"{bundle}\n{archive} ({archive.stat().st_size / 2**10:.0f} KiB)\n"
          f"version {version}, ProductCode {{{product_code(version)}}}, UpgradeCode {{{UPGRADE_CODE}}}")


if __name__ == "__main__":
    main(sys.argv[1:])
