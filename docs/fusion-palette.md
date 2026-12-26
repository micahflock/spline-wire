# Fusion add-in paired with the phone (design notes)

[← Back to the README](../README.md) · [future-work.md](future-work.md) · [web-build.md](web-build.md) · [fusion-import.md](fusion-import.md)

Research of 2026-11-18. The spike below ran in Fusion on Windows on 2026-11-19 (results at the end); macOS is deferred (D25 in web-build.md). **Built on 2026-11-19** (see "What was built" below): the `?fusion` page and the add-in's **Add from phone**, tested outside Fusion; the owner tries them in Fusion next. The goal: curves go phone → relay → Fusion with no desktop page and no clipboard (was O7). The owner's aim is the fewest steps from "measure with chain" to "points in CAD".

## Recommendation

The add-in opens an **HTML palette that loads the hosted desktop page in a trimmed `?fusion` mode** (`https://splinelink.com/?fusion`). The page reuses the relay client, the pairing, the crypto and the inbox unchanged; Python only validates and inserts. **First step: a spike** (below) that the owner runs once in Fusion on Windows and on a Mac, before anything else is built.

## Today's pairing and relay (what is reused)

- **Pairing secret.** The desktop page makes one 128-bit secret on first use (localStorage, `splinelink-desktop:`; `web/src/relay/pairing.ts`, `desktopSecret`). The QR is the phone page's URL with `#pair=<secret>` (`pairingUrl`). The phone stores it and strips it from the URL; it held one pairing at a time when this was written, and since 2026-12-11 holds two, one of each kind, the website and the palette (`web/src/phone/pairings.ts`). No expiry; Unpair makes a new secret (`desktop/main.ts`).
- **Crypto.** HKDF gives a room id (seen by the relay) and an AES-GCM key (not seen). Frames are `{"v":1,"s":role,"n","c"}` with room and role bound in (`relay/crypto.ts:10-14,59-104`).
- **Relay.** Both pages open `wss://…/room/<room>`; the relay forwards sealed frames, answers pings and announces peer counts (`web/relay/` `rules.ts:15-20`). Limits: 4 sockets a room, 64 KB a frame, 60 frames per 10 s (`rules.ts:25-32`). Only the origin `https://splinelink.com` is accepted, and no Origin header is refused (`worker.ts:45-47`, `rules.ts:117-119`).
- **Delivery.** Messages `hello`, `curve`, `ack` (`relay/messages.ts`, `Message`; since joined by `state`, `chain` and `activity`); a curve has points and pins in mm, object side, diagnostics and gzipped files, validated on arrival (≤ 2000 points, |coord| ≤ 1e5 mm; `LIMITS`, `parseMessage`). The phone resends until acked (`outbox.ts`); the desktop stores by id and always acks (`inbox.ts`). Reconnect with backoff 1–30 s and jitter, ping every 25 s (`link.ts`). (Line numbers here in the first draft went stale; names instead, 2026-12-11.)

## Options considered

| Option | Verdict |
|---|---|
| **(a) HTML palette loading the hosted page** | **Chosen.** Fusion palettes use the Qt web browser (the CEF flag is ignored) and can load an https URL ([Palettes.add](https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/core_Palettes_add.htm), [palettes](https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/Palettes_UM.htm)). JS → Python: `adsk.fusionSendData(action, data)` (a Promise in Qt) → `incomingFromHTML`, reply with `returnData`. Python → JS: `palette.sendInfoToHTML(action, data)` → `window.fusionJavaScriptHandler.handle` (must return a non-empty string). Palettes are deleted on a workspace switch and must be recreated. |
| (b) WebSocket client in the add-in's Python | No. Fusion's Python has no AES-GCM and no WebSocket client (vendored per-OS wheels or pure-Python AES), macOS builds may lack a CA bundle, the add-in would have to fake an Origin header, and the link/outbox/crypto would be written twice. Threading itself is workable (thread → queue → `app.fireCustomEvent`; [threading](https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/Threading_UM.htm)). |
| (c) Localhost bridge from the desktop page, or an add-in watching the clipboard | No. The first still needs the browser page and meets Chrome's local-network prompt and Safari's https→http block; the second still needs Copy. |

A palette page loaded from a **local file** sends Origin `null`, which the relay refuses: the palette must load the hosted page.

## Unknowns only real Fusion answers (the spike)

- The Qt browser's Chromium version (forums call it old). The build targets es2022 with top-level await (`desktop/main.ts:92`): Chromium ≥ 89.
- When `window.adsk` appears; `isSecureContext`, WebCrypto HKDF and AES-GCM; a WebSocket to the relay.
- Whether the palette's localStorage survives a Fusion restart (if not, the add-in keeps the secret in a file under its user data and hands it to the page).
- One undo step for an insert; palette recreation after a workspace switch.
- O5 (the add-in install path) is itself still unverified in Fusion. Since 2026-12-02 the desktop page has the add-in copied into Fusion's own AddIns folder (`%APPDATA%\Autodesk\Autodesk Fusion 360\API\AddIns`, `~/Library/Application Support/Autodesk/Autodesk Fusion 360/API/AddIns`, or "Autodesk Fusion" in newer installs), which Fusion lists and starts by itself (the manifest's `runOnStartup`), rather than added from anywhere with +.

## Web changes for `?fusion`

- `src/desktop/fusion.ts`: a bridge with an injectable `send`, detecting `window.adsk?.fusionSendData` (`?fusion` only sets the layout); versioned actions, e.g. `{v:1, type:"insert", id, photo, points_mm}`; status back from Python (the active sketch's name).
- A narrow layout (~320 px): hide downloads, the add-in help and drop-to-measure (D9). Links shown as text (they must not navigate the palette).
- Its own pairing and QR (the palette's storage is not the browser's). The phone held one pairing, so pairing Fusion replaced the desktop page's pairing. *Since 2026-12-11 it holds both at once, and each curve goes to both (`web/src/phone/pairings.ts`).*

## UX

- **Add from phone** in Sketch → Create (and Insert) toggles the palette (since 0.4.0, 2026-12-02: the splinelink logo, in a splinelink panel of its own on the Solid and Sketch tabs, `toolbar.py`): the QR until a phone pairs, then folded away as on the desktop page.
- A curve arrives **while a sketch is being edited**: auto-insert (on by default, a toggle), with a note "13 points into Sketch3 — Ctrl+Z to undo". **No sketch active**: the curve waits in the list with **Insert**, a command with a plane/planar-face selection (XY by default) that creates the sketch.
- Insertion runs as a command (`fireCustomEvent` → `cmdDef.execute()` → the refactored `paste_points`, `fusion/splinelink/splinelink.py:91-118`): one undo step, and no deadlock from API calls inside HTML event handlers.
- Curves stay in the list and can be inserted again. Units: mm on the wire, /10 for the API. Origin at the first pin; since add-in 0.5.4 the curve is turned and, for a sketch seen from behind, mirrored onto the sketch's axes so it looks on screen as in the photo (`sketch.view_axes`; the owner, 2026-12-12); an "align to a point and a line" option (`sketch.move`) can come later (future-work.md).

## Security

The pairing (128-bit secret, end-to-end AES-GCM, a relay that sees nothing) is enough: whoever holds the secret can push undoable sketch geometry, not run code. Fold the QR away once paired; keep Unpair. New trust point: the GitHub account and the Pages deploy now control JavaScript running inside Fusion, so Python is the boundary and must accept only a fixed set of actions, parse JSON (never evaluate), cap the data size, take 2–2000 finite points with |coord| ≤ 1e5 mm, cap name and text lengths, and reject an unknown `v` with a message rather than a traceback.

## Effort (about 4–5 days)

1. Spike (½ day, below).
2. `?fusion` mode and `fusion.ts` (1–1.5 days).
3. Add-in: palette, insert command, validation (pure Python, e.g. `curvedata.py`; since 2026-12-14 the palette's checks are in `palettedata.py`), workspace recreation (1–1.5 days).
4. Tests (1 day): Playwright with a stubbed `adsk.fusionSendData`, paired with the test phone through the dev relay (pairing, insert calls, acks, reload); pytest with `tests/test_fusion_addin.py`'s fake `adsk` extended to palettes, HTML events, custom events and `execute`.

Risks: the Qt Chromium's age; a site deploy breaking the add-in's contract (hence versioned actions); the 4-socket room cap; one pairing per phone (two since 2026-12-11).

## The spike

As S1–S5 in web-build.md: a page `web/spikes/fusion-palette/` (deployed with the site) and a ~60-line add-in `SplineWirePaletteSpike` that opens it in a palette. The page reports the user agent and Chromium version, when `adsk` appears, `isSecureContext`, HKDF and AES-GCM, a relay ping/pong and peer count, whether localStorage survives a restart, and a `fusionSendData` round trip; a button inserts a fixed 3-point spline through custom event → command (check: one Ctrl+Z). The owner runs it on Windows and macOS; the results are below.

**Built 2026-11-19:** the page `web/spikes/fusion-palette/` (its README has the owner's steps for Windows and macOS) and the add-in `fusion/SplineWirePaletteSpike/`, tested outside Fusion (`e2e/fusion-palette.spec.ts`, `tests/test_fusion_addin.py`). Results (S6 in [web-build-log.md](web-build-log.md), 2026-11-19):

| Question | Windows, Fusion 2705.1.30 | macOS |
|---|---|---|
| Browser | `Neutron/2705.1.30`, no Chrome token; the site's es2022 build with top-level await runs | not run (D25) |
| `window.adsk` | appears 142 ms after navigation, 41 ms after the first script: wait for it | |
| `isSecureContext`, HKDF, AES-GCM | yes, ok, ok | |
| Live relay from the palette | accepted (Origin is the site's); connect 402 ms, ping/pong 57 ms | |
| `fusionSendData` | returns a Promise; round trip 1 ms | |
| Insert as custom event → command | one Ctrl+Z: the spline only in an open sketch; the spline and its new sketch otherwise | |
| `sendInfoToHTML` push | arrives (66 ms click to push) | |
| localStorage across a Fusion restart | kept: the pairing can live in the palette | |
| Workspace switch | the palette stayed (recreation kept as a safeguard) | |
| Clipboard | Copy does not work; the `?fusion` page offers none | |

## What was built (2026-11-19)

As designed above, with these choices made while building:

- **Page:** `web/src/desktop/fusion.ts` is the bridge and the contract (version `FUSION_PROTOCOL` = 1, actions `status` and `insert`, the push `inserted`), written out at its top; `main.ts` uses it when the address has `?fusion`. The mode keeps its own pairing (`splinelink-fusion:` in the palette's localStorage, which S6 showed survives a restart), shows a bar with the sketch being edited (asked every 2 s while the palette is visible) and a **Put new curves into the open sketch** switch (on by default), and on each curve **Insert into Sketch3** or **Insert into a new sketch…** under the drawing. The list marks where each curve went ("Sketch3", "waiting", "not inserted"), kept across reloads. No Copy points, downloads, add-in help, Copy link or measuring a dropped photo; a dropped file does not navigate the palette.
- **Add-in:** `fusion/splinelink/palette.py` (version 0.2.0 then; 0.5.2 now, where the button is the splinelink logo on the Solid and Sketch tabs): an **Add from phone** button beside Paste points (Sketch → Create and Insert) shows or hides the palette, made on first use and docked right. Hidden, the page keeps running, so curves still go into the open sketch. `curvedata.parse_request` / `parse_insert` are the checks (fixed actions, JSON, 256 KB, 2–2000 finite pairs within 1e5 mm, an id of at most 64 safe characters, a name cleaned of control characters). An insert is queued with a custom event and run by one of two commands: into the sketch being edited (no inputs: it runs at once), or, when Insert is pressed with no sketch open, a dialog asking for a plane or planar face (XY if none) for a new sketch named "splinelink · <photo>". A failed insert sets `executeFailed`, so Fusion undoes it, and the page is told; a cancelled dialog is reported as such. Paste points and Add from phone share `sketch.py`, so both add the same sketch points and spline.
- **Not done:** the palette does not open by itself at Fusion's start (the phone keeps curves until it is opened); "align to a point and a line" is still future work. Executing the insert command ends any other command the person is in the middle of.
- **Tests:** `web/src/desktop/fusion.test.ts` (the bridge, the marks), `web/e2e/fusion.spec.ts` (the page at palette width with a stubbed add-in, paired through a dev relay with the site's relay client in Node as the phone: arrivals with and without a sketch, Insert both ways, the switch, a reload), and `tests/test_fusion_addin.py` (the add-in against a fake `adsk`: the buttons, the palette and its toggle, status, inserts as commands, the plane dialog and its cancel, a failed insert undone, every refusal, the pending cap, workspace recreation, and that the page and the add-in name the same actions and version).

### Trying it in Fusion (the owner)

After the site is deployed (it serves both the page and the add-in's zip):

**Installed before the rename (2026-12-12)?** A copy is replaced, not upgraded: stop `splinewire` in Utilities → Add-Ins, delete the `splinewire` folder from the AddIns folder, then install the `splinelink` folder (add-in 0.6.0) as below; two copies would both start.

1. Desktop page → **Fusion Add-in** → follow its steps (download, drag the splinelink folder into Fusion's AddIns folder, restart Fusion). A copy added earlier with + from another folder: remove it in Utilities → Add-Ins first. The splinelink logo appears on the Solid and Sketch toolbars; **Paste from splinelink** is in Insert.
2. Press the splinelink logo: the palette opens with a QR code. Scan it with the phone's Camera app. (This replaces the phone's pairing with the desktop page; pair it there again later if you want both.)
3. Open a sketch, measure the chain on the phone: the curve should appear in the sketch within seconds, and one Ctrl+Z (Cmd+Z) should remove it.
4. Close the sketch, measure again: the curve waits in the palette ("waiting"). Press **Insert into a new sketch…**, pick a face or press OK for XY: a new sketch "splinelink · …" with the curve.
5. Hide the palette (the logo again), open a sketch, measure: the curve should still go in.
6. Check a distance with Inspect → Measure against the curve's numbers in the palette.

## Paste points in the palette (add-in 0.5.0, 2026-12-03)

The owner's request from the Fusion run: a **Paste points** button under Insert in the palette. The page sends `"paste" {v}`; the add-in answers `{ok, queued: true}` and, after the HTML event (a custom event, as inserts), runs its Paste from splinelink command on the clipboard: one undo step, its errors in Fusion's own message box. The page shows the button only to an add-in of 0.5.0 or later (`PASTE_ADDIN` in `web/src/desktop/fusion.ts`); an older one would refuse the action.
