# The Fusion add-in on the Autodesk App Store

[← Back to the README](../README.md) · [fusion-import.md](fusion-import.md) · [fusion-palette.md](fusion-palette.md)

Researched 2026-12-06, from Autodesk's public pages (sources at the end). Today the add-in is installed by hand: the desktop page offers `splinelink-fusion-addin.zip` and the steps to drag its folder into Fusion's AddIns folder (`npm run assets`, [fusion-import.md](fusion-import.md)). The plan is to also list it on the Autodesk App Store (apps.autodesk.com, now called the Design and Make Marketplace), whose own Windows and Mac installers put it in place. That route needs a `.bundle`, which `fusion/app_store.py` builds. The desktop page's zip is unchanged.

## What the store needs

**The bundle** (Fusion publishing guidelines; Autodesk's own Fusion bundles for the details):

- A folder named `<something>.bundle` holding `PackageContents.xml` and a `Contents/` folder with the add-in.
- Autodesk's installer copies it into the per-user ApplicationPlugins folder, where Fusion finds it: `%APPDATA%\Autodesk\ApplicationPlugins` on Windows, `~/Library/Application Support/Autodesk/ApplicationPlugins` on a Mac. (The guidelines' table spells it "Application Plugins", with a space, in one place and without in another; the installer decides, not us.)
- `PackageContents.xml`, an `ApplicationPackage` element (schema 1.0). What Autodesk's own Fusion add-ins (Parameter I/O, Intersect Mesh Body, Surface Text, Synthesis) put in it, and so what ours has:
  - `AutodeskProduct="Fusion360"`, `ProductType="Application"`, `Name`, `Description`, `Author`, `AppVersion` (and `FriendlyVersion`), `OnlineDocumentation`, `SupportedLocales="Enu"`, `Icon`.
  - `ProductCode` and `UpgradeCode`, GUIDs in braces. The UpgradeCode "must never be changed": the store upgrades an installed add-in by it. The ProductCode is new for each version ("should be updated when AppVersion changes", Autodesk's plug-in format reference).
  - `CompanyDetails` (name, URL, email).
  - `RuntimeRequirements` with `OS="Win64|MacOS"` and `Platform="Fusion360"`, once under the package and once under `Components`. `SeriesMin`/`SeriesMax` are left out, as Autodesk's newer Fusion bundles leave them empty: Fusion has one current version, not yearly releases.
  - One `ComponentEntry` whose `ModuleName` is the add-in's `.manifest`, a path inside `Contents/`.
- **Version:** each submission needs a higher version number than the last.
- **Load time:** Fusion starts every add-in at startup; the guidelines ask for under 0.005 s, and for `run()` to only connect command events.
- **Placement:** "Don't create a new toolbar panel — use existing panels, or add your commands to the Add-Ins panel." See *Open questions*: ours does make panels.
- **Signing:** none asked of the publisher. Autodesk builds and signs the installers itself; the publisher tests them before release.

**The listing** (the desktop app submission guide):

- A publisher account: sign in to apps.autodesk.com with an Autodesk account, Publish → Become a Marketplace partner, accept the Publisher Agreement, fill in the Publisher Information (name, email for notifications and reviewers, company URL, a support contact).
- Per app: the OS (one per submission; a second OS is added with "Add new OS/language version", cloned from the first, with the same zip), the language, the **App File** (a zip, up to 500 MB, with the app and a help file), the **App Icon** (120 × 120 px recommended, PNG/JPG/GIF, up to 2 MB; pictorial, legible, framed: "icons that are too small, not legible, or do not have a border/are framed will not be considered"), up to 10 **screenshots** with captions (up to 2000 × 2000 px, 2 MB each in the form) and optionally YouTube or Screencast videos, a **short description** and an **App Description** (up to 4000 characters), **General Usage Instructions** (they become the quick-start help page shipped with the download), **Installation/Uninstallation** ("standard text" when Autodesk makes the installer), **Support Information** (how to reach support, up to 1000 characters), Additional Information, Known Issues, a Learn More URL, the price type (Free, Trial, Paid, Subscription), the compatible products (Fusion) and up to four store categories. The summary page also shows a **Publisher Privacy Policy** field.
- Review: a reviewer gets in touch within 24–48 h of submitting (`appsubmissions@autodesk.com` otherwise). Autodesk then makes the installers and asks the publisher to test them before the app goes live.

## What the script makes

```bash
uv run python fusion/app_store.py      # -> out/app-store/splinelink.bundle/ and splinelink.bundle.zip
```

```
splinelink.bundle/
  PackageContents.xml
  Contents/
    LICENSE.txt                the add-in's own LICENSE (MIT; fusion/splinelink/LICENSE)
    Resources/app-store-icon-120.png   the store's icon (brand/generated/)
    splinelink/                fusion/splinelink as it is: the same folder the desktop page's zip holds
      splinelink.manifest, splinelink.py, palette.py, palettedata.py, toolbar.py, sketch.py, curvedata.py, clipboard.py
      resources/splinelink/, resources/paste-from-splinelink/   (the icons)
```

- Nothing is copied into the repo: the bundle is made from `fusion/splinelink` each time, into `out/` (ignored by git).
- The version is the manifest's (`fusion/splinelink/splinelink.manifest`), checked against `palette.py`'s `VERSION`, as the tests check them.
- The description is the manifest's (what Fusion's Add-Ins dialog shows), the icon the store's 120 × 120 px one (`brand/generated/app-store-icon-120.png`: the master logo on white, framed in gray, made by `npm run icons`, `brand/README.md`), the documentation link https://splinelink.com/, the support email support@splinelink.com.
- The zip has fixed timestamps and order: the same add-in gives the same bytes.
- `tests/test_fusion_app_store.py` builds it and checks that the add-in's files are copied unchanged, that `PackageContents.xml` has every field above, that `ModuleName` and `Icon` name files in the bundle, that the codes are well-formed and the UpgradeCode is the committed one, and that the zip is the bundle and reproducible.

### Codes

| | |
|---|---|
| UpgradeCode, every version | `{8578D15B-607C-443B-BFF4-EB397AEED377}`, generated once on 2026-12-06, in `fusion/app_store.py`. **Never change it**: a new one makes a different product, installed beside the old. |
| ProductCode | Derived from the UpgradeCode and the version (`uuid5` of `splinelink <version>`), so each version has its own, fixed, without storing it. Never change how it is derived once a version is published. |
| 0.6.0 | ProductCode `{1C1623C1-FCAF-510C-A79E-F3DC7585A32B}` |

**The seed changed once, with the rename (2026-12-12, D35 in web-build.md).** Until then the seed was `SplineWire <version>` (0.5.1 to 0.5.4 had codes from it, listed in this file's history). No bundle had been published, so no shipped ProductCode changed, and the new seed keeps the old name out of the code. The UpgradeCode did not change: it is the product's identity in the store, and stays `{8578D15B-…}` whatever the add-in is called.

## Open questions (not answered by Autodesk's pages)

- **Our own toolbar panels.** The guidelines say not to make new toolbar panels. The add-in makes a **splinelink** panel on the Solid and Sketch tabs (the owner's choice, 2026-12-02, [web-build-log.md](web-build-log.md)). A reviewer may refuse it. If so, the change is in `toolbar.py` alone: the logo on an existing panel (Solid → Create and Sketch → Create, as the fallback already does, or Utilities → Add-Ins), Paste from splinelink staying in Insert. The owner decides; nothing is changed yet.
- **Where the add-in sits in `Contents/`.** Autodesk's examples put the `.py` and `.manifest` straight into `Contents/` (`ModuleName="./Contents/X.manifest"`); ours keeps them in `Contents/splinelink/`, so the add-in's folder has the same name as in the tested AddIns install (its modules import each other relatively, as a package named after the folder). If Fusion or the reviewer wants them flat, it is `MODULE`, `ICON` and the copy's destination in `fusion/app_store.py`. Only a real install tells.
- **Load time.** `run()` makes the commands, the palette's events and the toolbar buttons (no palette until the logo is pressed) and imports nothing heavy; not measured. In Fusion: set `APPLOG_FOR_PERFORMANCE=yes`, start Fusion, and search the newest `AppLogFile*.log` (`%localappdata%\Autodesk\Autodesk Fusion 360\<ID>\logs\`) for "ran script".
- **Admin rights.** The guidelines say Fusion apps install per user "and require elevated (admin) user privileges", which sits oddly with a per-user folder. The installer is Autodesk's either way; note whether it asks when trying it.
- **Field values.** `AutodeskProduct`/`Platform` "Fusion360" and `OS` "Win64|MacOS" are what Autodesk's own Fusion bundles use (written in a few spellings: `win64|macOS`, `win64|mac`), although the product is now called Fusion. `AppNameSpace` (`com.splinelink.fusion`) is a free-form label in every example seen. Autodesk's reviewer may correct any of these; the script has them as constants.
- **Two copies.** Someone who installed the zip into AddIns and then the store's version has the add-in twice, and both would start: the second finds the first's commands already made and adds its handlers to them, so (from the code; not tried) one press of the logo would show and hide the palette at once, and a paste could go in twice. The store listing's install text should say to delete the AddIns copy first (Utilities → Add-Ins, or delete the folder), and so should the desktop page's steps once the store version is out.
- **A Mac `Info.plist`.** Autodesk's Parameter I/O bundle has one in `Contents/`; the others do not, and the guidelines do not mention it. Left out.
- **Privacy.** The palette loads https://splinelink.com and talks to the relay; the listing's privacy policy field gets https://splinelink.com/privacy/ (live since 2026-12-06; its *The add-ins* section covers the palette): what that sends, the curve, end-to-end encrypted (D5 and fusion-palette.md's Security).

## What only the owner can do

1. Make the publisher account at apps.autodesk.com (Publish → Become a Marketplace partner) and accept the Publisher Agreement; fill in the support contact.
2. Decide the toolbar question above (keep the panels and ask the reviewer, or move the logo).
3. Check the store icon (`brand/generated/app-store-icon-120.png`, 120 × 120 px, framed; upload it as the App Icon) and make the screenshots (the logo on the toolbar, the palette paired with the phone, a curve in a sketch, Paste from splinelink), with captions.
4. Write the listing's texts: short description, description, usage instructions, support information, known issues (the Mac palette not yet tried, open-items.md, *Fusion*). The privacy policy is https://splinelink.com/privacy/ and the support page https://splinelink.com/support/ (D44).
5. Build the zip (`uv run python fusion/app_store.py`) from the commit being released, and submit it twice: Win64, then "Add new OS/language version" for Mac OS with the same zip.
6. When Autodesk sends the installers: install on Windows and on a Mac, with any AddIns copy removed first. Check that the logo and Paste from splinelink appear after a restart, the palette pairs and a curve goes into a sketch with one Ctrl+Z (Cmd+Z) to undo, Paste from splinelink works, the add-in is listed in Utilities → Add-Ins, and uninstalling removes it. Note the folder the installer used.
7. For each later release: bump the version in the manifest and `palette.py` together (the store refuses a submission without a higher version), rebuild, resubmit.

## Checklist

- [ ] Publisher account and agreement (owner)
- [ ] Toolbar panel question settled (owner)
- [ ] Load time measured in Fusion (`APPLOG_FOR_PERFORMANCE`)
- [x] Store icon 120 × 120, framed (`brand/generated/app-store-icon-120.png`, from the stand-in logo, 2026-12-06)
- [ ] Screenshots with captions; optional video
- [ ] Short description, description, usage instructions, support information, known issues
- [x] Privacy policy page on splinelink.com (`/privacy/`, 2026-12-06)
- [ ] `uv run python fusion/app_store.py` from the release commit; `uv run pytest tests/test_fusion_app_store.py` passes
- [ ] Submitted for Win64; cloned for Mac OS
- [ ] Autodesk's Windows installer tried (owner)
- [ ] Autodesk's Mac installer tried (owner)
- [ ] Desktop page's install steps: say to remove the AddIns copy before installing from the store (once the store version is out)

## Sources (read 2026-12-06)

- Fusion publishing guidelines: https://aps.autodesk.com/marketplace/publisher-center/fusion-publisher-guidelines
- Marketplace Publisher Center (the submission guides, icon guidelines, product guidelines): https://aps.autodesk.com/marketplace/publisher-center
- Desktop app submission process overview (PDF; the form's fields, sizes and review): https://damassets.autodesk.net/content/dam/autodesk/www/adn/pdf/desktop-app-submission-process-overview.pdf
- PackageContents.xml format (Autodesk's plug-in format reference, written for AutoCAD; ProductCode and UpgradeCode semantics): https://help.autodesk.com/cloudhelp/2025/ENU/AutoCAD-Customization/files/GUID-EC442AA9-EA8C-4D69-A434-2F3DAFBB06AE.htm
- Autodesk's own Fusion bundles: https://github.com/AutodeskFusion360/ParameterIO_Python (`ParameterIO.bundles/`), https://github.com/ADN-DevTech/FusionIntersectMeshBody_Python (`MeshIntersect.bundle/`), https://github.com/AutodeskFusion360/SurfaceText_python, https://github.com/Autodesk/synthesis (`installer/exporter/synthesis.bundle/`)
- ApplicationPlugins paths on Windows and macOS (Adam Nagy, Autodesk, 2015): https://blog.autodesk.io/fusion-app-paths/
