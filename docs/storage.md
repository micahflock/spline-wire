# What the browser keeps, and when Safari clears it

Written 2026-12-06. The question: Safari's tracking prevention (ITP) clears a site's script-written storage after a run of days of Safari use without a tap on the site. Does that apply to splinewire, what would a person lose, and what can be done about it?

**The short answer.** Yes, it applies, to the phone page in Safari on an iPhone and to the desktop page in Safari on a Mac. Apple's documentation still says **7 days** of Safari use without a tap. WebKit's own source code, in every Safari release branch since Safari 18.0 (September 2024), uses **30 days** of Safari use for a site like ours and 7 days only for a site reached from a tracker's link carrying unfiltered link decoration. Apple has not documented that change, so plan for 7 and expect 30. A tap anywhere on the page resets the clock, and the pages are tapped on every use, so only a pause in use loses anything: a person who leaves splinewire for a month (for some people a week) of Safari use. **A Home Screen web app (iPhone) or a Dock web app (Mac) is exempt** (documented). `navigator.storage.persist()` does **not** exempt a Safari tab: in WebKit's code it returns true only for sites that are already exempt.

Below: the rule as documented and as coded (sources at the end, each with its date), what each page keeps and what is lost, the mitigations ranked, and the debug-mode check built for the owner's iPhone.

## 1. The rule

### Documented

- **WebKit, 2020-03-24** ("Full Third-Party Cookie Blocking and More", Safari 13.1, iOS and iPadOS 13.4): after seven days of Safari use without user interaction on a site, ITP deletes all of its script-writable storage: IndexedDB, localStorage, media keys, sessionStorage, and service worker registrations and caches. Server-set cookies are not included. Web apps added to the Home Screen "are not part of Safari", have their own counter of days of use, which their own use resets, and WebKit does not expect their first-party data to be deleted (it would be "a serious bug").
- **WebKit, "Tracking Prevention in WebKit"** (webkit.org/tracking-prevention/, undated, read 2026-12-06): deleted after "7 days of no user interaction with the website"; user interaction is "a user click, tap, or keyboard entry on a website" (scrolling is not); "The first-party domain of home screen web applications is exempt from ITP's 7-day cap", and its data is kept apart from Safari's.
- **WebKit bug 209563, comment 14, 2023-11-04** (John Wilander, WebKit): "Web apps in the Dock on macOS have the same exemption from ITP website data deletion as Home Screen web apps on iOS."
- **MDN, "Storage quotas and eviction criteria"** (last modified 2026-01-05): "If an origin has no user interaction, such as click or tap, in the last seven days of browser use, its data created from script will be deleted. Cookies set by server are exempt." And: Safari and Chromium browsers "automatically approve or deny" `persist()` requests based on the user's history with the site and do not prompt.
- **WebKit, "Updates to Storage Policy", 2023-08-10** (Safari 17, iOS 17, macOS Sonoma): a browser's origin may use up to 60% of the disk, all origins together 80%; past that, origins are evicted least recently used first (last use is the last user interaction or storage operation); an origin with a page open, or whose storage is persistent, is skipped. `persist()` is granted "based on heuristics like whether the website is opened as a Home Screen Web App". Nothing there exempts a persisted site from ITP.
- **WebKit, "Private Browsing 2.0", 2024-07-16**: Private Browsing "doesn't persist any data". A private tab keeps nothing past the tab, whatever the rule above.
- **WebKit, "News from WWDC25", 2025**: in iOS 26 and iPadOS 26 "every website added to the Home Screen opens as a web app" by default; no manifest is needed (one adds its icon and name).

### In WebKit's source (read 2026-12-06; inferred from code, not documented by Apple)

From `Source/WebKit/NetworkProcess/Classifier/ResourceLoadStatisticsStore.cpp` and `NetworkProcess/storage/NetworkStorageManager.cpp`, on `main` and on Safari's release branches (`safari-7618…` is Safari 17; Safari 18.0 is build 20619.1.26, released 2024-09-16; Safari 26.0 is 20622.1.22, 2025-09-15; Safari 27.0 beta is 20625.1.24, 2026-07-20):

- **Days are days Safari was used.** ITP keeps a table of "operating dates", one row per day it ran; the windows are the last 7 (`operatingDatesWindowShort`) and the last 30 (`operatingDatesWindowLong`) such days. A site's data goes when its most recent user interaction is older than the window's first day.
- **The window for an ordinary site changed in Safari 18.0.** In `safari-7618.3.11` (Safari 17) every site's script-written storage was cleared on the 7-day window (`window = OperatingDatesWindow::Short`). From `safari-7619.1.26` (Safari 18.0) through `safari-7625.2.8` and `main`, the window is 7 days only if the site's `dataRemovalFrequency` is `Short`, which is set when the site was navigated to from a domain ITP classifies as a tracker with link decoration it did not strip (`logCrossSiteLoadWithLinkDecoration`); otherwise it is the **30-day** window. A visitor arriving from a social network's link with an unknown tracking parameter could put splinewire.com on the 7-day window in that visitor's Safari.
- **A site never tapped is cleared at the next sweep** (`hasHadUnexpiredRecentUserInteraction` is false without any interaction). Not a concern for us: both pages are used by tapping or clicking.
- **What is exempt** (`domainsExemptFromWebsiteDataDeletion`): app-bound domains, managed domains, the Home Screen web app's own domain (`m_standaloneApplicationDomain`), and from Safari 18.2 (`safari-7620`) "persisted domains" that Safari itself passes in (the private `_persistedSites` setting, iOS 18.2 and macOS 15.2; which sites Safari lists there is not public). Domains with Web Push the person used in the last 30 days are skipped too.
- **What `persist()` does in WebKit** (`NetworkStorageManager::persist`): no prompt and no user-gesture check; a frame from another origin gets false; otherwise it answers true only if the site's domain is in that same exempt set, and false (removing any earlier grant) if not. So in a Safari tab `persist()` says no unless Safari already exempts the site, and a yes means the site was exempt anyway. In a Home Screen web app it should say yes. A persisted origin is also skipped by quota eviction.
- **Making `persist()` exempt a site from ITP was proposed and refused**: WebKit PR 48369, "StorageManager.persist() to work with ITP storage deletion", opened 2025-07-22 and closed unmerged 2025-07-25 after Wilander's review: "ITP's policy should not be overridden by StorageManager.persist()". Bug 209563 ("Support longterm persistent storage", 2020) is still open.

### Other browsers

- **Chrome and Chromium** have no such rule. Storage is "best effort": evicted least recently used under storage pressure only. `persist()` is granted or refused silently, by site engagement, whether the site is installed or bookmarked, and notification permission (web.dev, "Persistent storage"); a persisted site is cleared only by the person. **Firefox** asks the person.
- **The Fusion palette** is Fusion's own Chromium-based (Qt) browser, not Safari: no ITP. The palette spike showed its localStorage survives a Fusion restart (web-build.md Log, 2026-11-19).

## 2. What the pages keep, and what a wipe costs

ITP clears a site's script-written storage all at once, so a phone loses everything below together. No page registers a service worker or uses the Cache API (the retired `sw.js` removes itself and its caches, D29); the site sets no cookies.

### Phone page (localStorage `splinewire-phone:`, IndexedDB `splinewire-phone`)

| What | Where | Lost if wiped | Back how |
|---|---|---|---|
| The pairing secret and the computer's name | localStorage `pairing`, `computer` | The pairing: the phone shows "Not paired · tap to pair a computer". The computer keeps its secret and its curves. | Scan the code on the computer's page again (Camera app or the page's Scan key). Recoverable. |
| The calibrated chains (cards scanned or typed, up to 10) and the one in use | `phone-settings` (`chains`, `cal`) | New photos are measured with the preset's nominal pitch (13 mm), quietly. On the 2026-11-30 cylinder the card's pitch read 0.21 mm closer than the preset's (real-world-tests.md, phase 3); an off-pitch chain is worse (the e2e test: 0.61 mm at a 13.2 mm pitch). | Scan the chain's card again or Type a pitch. Recoverable if the card or the number is at hand. The paired computer has the phone's chain (`phone-chain`) but does not send it back. |
| The focal length per lens learned from photos (D17), the saved and override values | `phone-settings` (`lenses`, `cameras`, `savedFocal35`, `focalOverride35`) | Photos without camera data use the estimate from the chain until the next photo with EXIF teaches the lens again. | Relearned by itself from the next photo with EXIF, or Teach from a photo. |
| Other settings: camera, colours, channel, pins, side, live view, photos kept, debug mode, HELL MODE | `phone-settings` | Back to defaults. A dark-rim chain is then not found until Colors is set again. | By hand. |
| Curves measured but not yet delivered (up to 50) | localStorage `outbox` | **Lost**, with their photos: they never reached the computer. | Not recoverable: photograph again. |
| Photos (original, preview, thumbnail), each curve's files, edits, names, stars | IndexedDB | The phone's history. Photos never leave the phone (D1, D5). | Curves already delivered stay on the computer. Photos are not recoverable. |
| Ids of deleted curves | localStorage `deleted` | Nothing that matters: deletions are sent by id, so a wiped phone deletes nothing on the computer. | - |

### Desktop page in Safari on a Mac (localStorage `splinewire-desktop:`)

| What | Where | Lost if wiped | Back how |
|---|---|---|---|
| The pairing secret | `pairing` | The page makes a new secret on its next visit: **every phone paired to it is cut off** and waits, showing "Off · 2 curves queued" ("The computer's page is not open"), with nothing telling it the computer forgot it. | Each phone scans the new code. |
| Curves received from the phone (up to 100), their stars, names, corner marks, swaps | `inbox`, `inbox-*` | The computer's list. | The phone keeps its curves (up to 200, while its own storage lasts); after re-pairing each offers Send to computer, one at a time. |
| Curves measured on this computer (Measure a photo…) | `inbox`, `inbox-here` | **Lost**: they were never on a phone. | Measure the photo again, if it is still on the computer. |
| The phone's chain, the last phone seen, Measure a photo's chains | `phone-chain`, `phone`, `phone-settings` | The phone sends its chain again whenever the two meet, once it is paired again. | By itself. |

The Fusion palette (`splinewire-fusion:`) keeps the same, plus which sketch each curve went to (`inserted`) and the auto-insert switch; it is not Safari, so ITP does not apply.

## 3. Mitigations, ranked by value for cost

1. **Tell the phone what probably happened (cheap, high value).** A phone paired to a computer that never appears is the visible symptom of a wiped desktop page. After the computer has not been seen for a few days of use (a timestamp of its last hello), the pill's "The computer's page is not open" could add: "If your computer's page shows a pairing code, it forgot this phone: scan it again." On the phone side a wipe is indistinguishable from a first visit (the storage that would remember is what was wiped), so the existing "Not paired" text, which says how to pair, is the right message already.
2. **Put the phone's chain back on pairing (cheap).** The desktop page keeps the phone's chain as a card link (`phone-chain`). It could add it to its pairing code as `&cal=…`: the phone already reads `#pair=…&cal=…` (`pairing.ts` strips only `pair`; `e2e/phone.spec.ts` "a chain card's link in the pairing link"). Re-pairing after a wipe would then restore the chain too. Cost: a denser code (the link is about 60 characters), and scanning the code would make that chain the phone's active one, which is right after a wipe and harmless otherwise (the same chain). Alternatively the desktop sends its `phone-chain` in reply to a phone hello that names no chain.
3. **Call `navigator.storage.persist()` once, silently, on the ordinary pages (cheap, modest).** In Safari tabs it will say no (section 1) and change nothing; in a Home Screen app it says yes and adds protection from quota eviction; on Android Chrome it is granted by engagement and protects the photos from eviction under storage pressure. No prompt in Safari or Chrome, no gesture needed; Firefox prompts, so call it after a person's action (a pairing, the first measured photo), not on load. Wait for the owner's iPhone answers first (section 4).
4. **Home Screen (iPhone) and Dock (Mac) web apps (the real fix; moderate cost, needs the owner's checks).** The documented exemption. On iOS 26 any site added to the Home Screen opens as a web app, no manifest needed; the site already links an `apple-touch-icon` for the icon. A manifest (name, `start_url: /phone/`, `display: standalone`) would add the name and choose the start page. What changes, to check on the iPhone before recommending it to anyone: (a) the app's storage is its own, not Safari's, so it starts unpaired and without chains: pair and scan the card inside it; (b) a QR code scanned with the Camera app opens in Safari, not in the app (expected, not checked), so inside the app pairing and cards go through the page's own Scan key, which reads both; (c) the live camera, the still and the photo picker in standalone mode; (d) the relay is the same origin and should be unaffected. On a Mac, File, Add to Dock (Safari 17 and later) does the same for the desktop page. Guidance would go on `/start/`.
5. **Show the storage state in debug mode (built, section 4).** For the owner, to see what Safari answers rather than infer it.
6. **Not worth it now:** a server-side copy of the pairing or the chains (the relay keeps nothing by design, `/privacy/`); a server-set cookie as a "this browser was here" mark (server cookies are outside the rule, but the site is static assets with no script to set one).

**Recommended for the owner to decide:** 1 and 2 on the ordinary pages (wording and a few lines; neither changes what a person does), 3 once the iPhone has answered, and 4 after the checks in (a)–(d).

## 4. The debug-mode check (built 2026-12-06)

The phone page with `?debug`, Settings, Debug, shows a **Storage** line, e.g. "best effort · 3.2 MB of 60 GB · browser tab": what `navigator.storage.persisted()` says (persistent, best effort, or can't tell), `navigator.storage.estimate()`'s usage and quota, and whether the page runs in a browser tab or as a Home Screen app (`navigator.standalone` or `display-mode: standalone`). **Keep this phone's data** calls `navigator.storage.persist()` and says the answer under it ("The browser said yes: …" or "… no: …"), then reads the line again. `web/src/phone/storage.ts`, tested in Node with a fake StorageManager (`storage.test.ts`) and in Chromium (`e2e/phone.spec.ts`, debug-mode test). In headless Chromium (Playwright's fresh profile) it reads "best effort · 2.5 MB of 11 GB · browser tab" and the browser says no. Not tried in Safari: Playwright's WebKit is not installed here, and it would not model ITP anyway. Nothing changes on the ordinary pages.

**For the owner, on the iPhone** (open-items.md item 4):

1. In Safari, open `https://splinewire.com/phone/?debug`, Settings, Debug. Note the **Storage** line and the iOS version (Settings, General, About).
2. Tap **Keep this phone's data**. Note what it says and the Storage line after. Expected from WebKit's code: "said no", "best effort", "browser tab".
3. Share, **Add to Home Screen** from that page (with `?debug` in its address), open it from the Home Screen, Settings, Debug: the Storage line should say "Home Screen app"; tap Keep this phone's data again. Expected: "said yes", "persistent". Then, in the app: does Scan open the live camera and take a still; does the page's Scan pair from the computer's code and read a chain card; does a photo measure. (Its storage is the app's own: it starts unpaired.)
4. Optionally the same on the Mac: the desktop page in Safari, File, Add to Dock (the desktop page has no storage line yet).

Report the four answers; they decide mitigations 3 and 4.

## Sources

- WebKit, John Wilander, "Full Third-Party Cookie Blocking and More", 2020-03-24: https://webkit.org/blog/10218/full-third-party-cookie-blocking-and-more/
- WebKit, "Tracking Prevention in WebKit" (undated; read 2026-12-06): https://webkit.org/tracking-prevention/
- WebKit, Sihui Liu, "Updates to Storage Policy", 2023-08-10: https://webkit.org/blog/14403/updates-to-storage-policy/
- WebKit, "Private Browsing 2.0", 2024-07-16: https://webkit.org/blog/15697/private-browsing-2-0/
- WebKit, "News from WWDC25: Web technology coming this fall in Safari 26 beta", 2025: https://webkit.org/blog/16993/news-from-wwdc25-web-technology-coming-this-fall-in-safari-26-beta/
- WebKit bug 209563, "Support longterm persistent storage" (2020-03-25, open; comment 14 of 2023-11-04 on Dock web apps): https://bugs.webkit.org/show_bug.cgi?id=209563
- WebKit PR 48369, "StorageManager.persist() to work with ITP storage deletion" (2025-07-22, closed unmerged 2025-07-25): https://github.com/WebKit/WebKit/pull/48369
- WebKit source, read 2026-12-06 on `main` (90f77e0) and the branches `safari-7618.3.11-branch`, `safari-7619.1.26-branch`, `safari-7620.2.4-branch` to `safari-7625.2.8-branch`: `Source/WebKit/NetworkProcess/Classifier/ResourceLoadStatisticsStore.cpp` (`shouldRemoveAllButCookiesFor`, `domainsExemptFromWebsiteDataDeletion`, `logCrossSiteLoadWithLinkDecoration`, `hasStatisticsExpired`), `Source/WebKit/NetworkProcess/storage/NetworkStorageManager.cpp` (`persist`, `persistOrigin`, `performQuotaBasedEviction`), `Source/WebCore/Modules/storage/StorageManager.cpp`, `Source/WebKit/UIProcess/API/Cocoa/WKWebsiteDataStorePrivate.h` (`_persistedSites`).
- Apple, Safari 18 release notes (18.0, build 20619.1.26, 2024-09-16): https://developer.apple.com/documentation/safari-release-notes/safari-18-release-notes ; Safari 26 (20622.1.22, 2025-09-15) and Safari 27 beta (20625.1.24, 2026-07-20) release notes on the same site. None mentions the 30-day window.
- MDN, "Storage quotas and eviction criteria" (last modified 2026-01-05): https://developer.mozilla.org/en-US/docs/Web/API/Storage_API/Storage_quotas_and_eviction_criteria
- web.dev, "Persistent storage" (undated): https://web.dev/articles/persistent-storage
