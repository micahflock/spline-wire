"""The Autodesk App Store bundle of the Fusion add-in (fusion/app_store.py, docs/fusion-app-store.md)."""
import importlib.util
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

FUSION = Path(__file__).parent.parent / "fusion"
GUID = re.compile(r"^\{[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}\}$")


@pytest.fixture(scope="module")
def app_store():
    spec = importlib.util.spec_from_file_location("app_store", FUSION / "app_store.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(app_store, tmp_path_factory):
    out = tmp_path_factory.mktemp("app-store")
    bundle, archive = app_store.build(out)
    return out, bundle, archive


def _manifest():
    return json.loads((FUSION / "splinewire" / "splinewire.manifest").read_text(encoding="utf-8"))


def test_the_bundle_holds_package_contents_and_the_add_in_unchanged(built, app_store):
    _, bundle, _ = built
    assert bundle.name == "splinewire.bundle"
    assert (bundle / "PackageContents.xml").is_file() and (bundle / "Contents" / "LICENSE.txt").is_file()
    sources = app_store.addin_files()
    copied = sorted(p for p in (bundle / "Contents" / "splinewire").rglob("*") if p.is_file())
    assert [p.relative_to(bundle / "Contents" / "splinewire") for p in copied] == \
        [p.relative_to(FUSION / "splinewire") for p in sources]
    assert all(a.read_bytes() == b.read_bytes() for a, b in zip(copied, sources))
    assert not any("__pycache__" in p.parts or p.suffix == ".pyc" for p in copied)


def test_package_contents_lists_what_the_store_needs(built, app_store):
    _, bundle, _ = built
    root = ET.parse(bundle / "PackageContents.xml").getroot()
    version = _manifest()["version"]
    assert root.tag == "ApplicationPackage"
    a = root.attrib
    for name in ("SchemaVersion", "AutodeskProduct", "ProductType", "Name", "Description", "AppVersion",
                 "Author", "ProductCode", "UpgradeCode", "OnlineDocumentation"):
        assert a.get(name), name
    assert (a["SchemaVersion"], a["AutodeskProduct"], a["ProductType"]) == ("1.0", "Fusion360", "Application")
    assert a["AppVersion"] == a["FriendlyVersion"] == version
    assert a["Description"] == _manifest()["description"][""]
    assert GUID.match(a["ProductCode"]) and GUID.match(a["UpgradeCode"])
    assert a["UpgradeCode"] == "{8578D15B-607C-443B-BFF4-EB397AEED377}"       # never changes
    assert a["ProductCode"] != a["UpgradeCode"]
    assert a["OnlineDocumentation"].startswith("https://")
    company = root.find("CompanyDetails").attrib
    assert company["Name"] and company["Url"].startswith("https://") and "@" in company["Email"]
    for requirements in (root.find("RuntimeRequirements"), root.find("Components/RuntimeRequirements")):
        assert requirements.get("Platform") == "Fusion360"
        assert set(requirements.get("OS").lower().split("|")) == {"win64", "macos"}
    [entry] = root.findall("Components/ComponentEntry")
    assert entry.get("AppName") == "splinewire" and entry.get("Version") == version
    for path in (entry.get("ModuleName"), a["Icon"]):                         # each names a file in the bundle
        assert path.startswith("./Contents/") and (bundle / path).is_file()
    assert entry.get("ModuleName").endswith("/splinewire/splinewire.manifest")
    icon = (bundle / a["Icon"]).read_bytes()                                   # the store's icon: a 120 px PNG
    assert icon[:8] == b"\x89PNG\r\n\x1a\n" and icon[16:24] == (120).to_bytes(4, "big") * 2


def test_the_product_code_is_fixed_for_a_version_and_new_for_the_next(app_store):
    assert app_store.product_code("0.5.1") == app_store.product_code("0.5.1")
    assert app_store.product_code("0.5.1") != app_store.product_code("0.5.2")
    # Shipped versions keep their codes: this one is published in docs/fusion-app-store.md's table.
    assert app_store.product_code("0.5.1") == "3A648C90-4E78-525D-A7DA-C9078BF1B3D7"


def test_the_zip_is_the_bundle_and_the_same_bytes_every_time(built, app_store, tmp_path):
    out, bundle, archive = built
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert all(n.startswith("splinewire.bundle/") for n in names)
        assert sorted(names) == sorted(p.relative_to(out).as_posix() for p in bundle.rglob("*") if p.is_file())
        assert z.read("splinewire.bundle/PackageContents.xml") == (bundle / "PackageContents.xml").read_bytes()
    _, again = app_store.build(tmp_path)
    assert again.read_bytes() == archive.read_bytes()


def test_the_version_must_agree_with_palette_py(app_store, monkeypatch, tmp_path):
    addin = tmp_path / "splinewire"
    addin.mkdir()
    (addin / "splinewire.manifest").write_text(json.dumps({"version": "9.9.9", "author": "x",
                                                            "description": {"": "x"}}))
    (addin / "palette.py").write_text('VERSION = "0.5.1"\n')
    monkeypatch.setattr(app_store, "ADDIN", addin)
    with pytest.raises(SystemExit, match="make them the same"):
        app_store.manifest()


def test_the_bundle_carries_the_add_ins_own_license_and_no_junk(app_store, tmp_path, monkeypatch):
    """The audit (2026-12-11, item 17): the root LICENSE names models/, which the bundle doesn't hold,
    and a .DS_Store left in the folder went into the zip."""
    addin = tmp_path / "splinewire"
    import shutil
    shutil.copytree(FUSION / "splinewire", addin, ignore=shutil.ignore_patterns("__pycache__"))
    (addin / ".DS_Store").write_bytes(b"junk")
    (addin / "resources" / "Thumbs.db").write_bytes(b"junk")
    monkeypatch.setattr(app_store, "ADDIN", addin)
    bundle, archive = app_store.build(tmp_path / "out")
    license_text = (bundle / "Contents" / "LICENSE.txt").read_text(encoding="utf-8")
    assert license_text.startswith("MIT License") and "models/" not in license_text
    import zipfile
    names = zipfile.ZipFile(archive).namelist()
    assert not any(n.endswith((".DS_Store", "Thumbs.db")) for n in names)
