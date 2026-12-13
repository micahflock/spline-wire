"""The icons made from the master logo (brand/README.md) are up to date with it.

`npm run icons` (web/scripts/icons.ts) renders every icon from brand/logo.svg and brand/logo-dark.svg
and writes brand/generated/manifest.json: the masters' hashes and every file it made, with theirs.
A master replaced without running it, or a made file changed by hand, fails here.
"""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
BRAND = ROOT / "brand"
FIX = "run `npm run icons` from web/ (brand/README.md)"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def manifest():
    return json.loads((BRAND / "generated" / "manifest.json").read_text(encoding="utf-8"))


def test_the_icons_were_made_from_the_masters_as_they_are(manifest):
    assert set(manifest["masters"]) == {"brand/logo.svg", "brand/logo-dark.svg"}
    for rel, sha in manifest["masters"].items():
        assert _sha(ROOT / rel) == sha, f"{rel} changed since the icons were made: {FIX}"


def test_every_icon_is_as_the_generator_wrote_it(manifest):
    for rel, sha in manifest["files"].items():
        path = ROOT / rel
        assert path.is_file(), f"{rel} is missing: {FIX}"
        assert _sha(path) == sha, f"{rel} is not what the generator made from the masters: {FIX}"


def test_the_icons_cover_the_add_in_the_site_and_the_stores(manifest):
    files = set(manifest["files"])
    for rel in ("web/public/favicon.svg", "web/public/favicon.ico", "web/public/apple-touch-icon.png",
                "web/public/icon-192.png", "web/public/icon-512.png", "web/public/icon-maskable-512.png",
                "brand/generated/app-store-icon-120.png", "brand/generated/app-icon-1024.png"):
        assert rel in files, rel
    addin = [f for f in files if f.startswith("fusion/")]
    assert len(addin) == 13                           # 16, 32, 64 px, @2x, -dark, and icon.svg
    # The App Store bundle's icon is the generated one (fusion/app_store.py).
    store = (ROOT / "fusion" / "app_store.py").read_text(encoding="utf-8")
    assert "app-store-icon-120.png" in store
