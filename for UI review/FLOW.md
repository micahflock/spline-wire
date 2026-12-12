# splinelink: the first-time flow, across the site

**Status: agreed with m (2026-12-11), not built.** Maps every way a person first arrives, from the first visit to a
curve in CAD, against what the pages do today and what the desktop landing draft (`desktop/BRIEF.md`) adds. High
level: no wording yet. The principles, the answers to the brief's questions and the decisions at the end are m's.

## Principles (agreed with m, 2026-12-07)

1. **Organise around the first curve.** The moment that matters is "my first curve appeared on my computer".
   Everything before it is one guided path: pair, tell the phone the chain, photograph, the curve appears.
   Everything after it (the add-in install, downloads, the tutorial) waits in the dock. Copy points and the
   DXF work without the add-in, so its install never comes before the first curve.
2. **The empty "Waiting for a curve" state is a coach.** Right after pairing, the drawing panel says what to
   do next on the phone. It takes the demo loop's place in the draft.
3. **The chain card is a front door.** Scanning it opens the phone page with the chain set
   (already true: `/phone/#cal=…`), which then says "open splinelink.com on your computer to pair".
4. **Phones at the root go to `/phone/`,** with a short preamble, not a phone-sized landing.

## What a first-time person has to end up with

Three facts, and only the third is visible to them as progress:

| Fact | Where it lives | How it's set today | Required? |
|---|---|---|---|
| **Paired** | both pages' `localStorage` | desktop QR scanned by the phone's Camera app, or by **Scan** (it reads the code in the camera) | No: the phone alone can Copy points, Share and download |
| **Chain known** | phone `localStorage` | card QR (`#cal=`), **Type a pitch**, or the preset's 13 mm by default | No: the default reads a slightly-off print slightly large or small |
| **First curve** | phone history; desktop inbox | a photo measured | Yes: this is the success |

**Setup can happen in any order** (`#pair=` and `#cal=` are independent today, and share the fragment). So each
page shows **what's missing**, not a fixed sequence of steps.

## The desktop page's three states

| State | When | Main area | Left column |
|---|---|---|---|
| **Landing** | no phone has ever connected and there are no curves (today's `welcomeHtml` condition) | the landing: hero, pairing card, sections | (none: full-width landing) |
| **Coach** | paired, no curve yet | the coach: the phone's next step, live from what the phone reports | dock |
| **Tool** | at least one curve | the curve (today's layout) | curves, dock |

- Landing to coach is the draft's flight (headings into the dock, the demo into the main panel, where it
  becomes the coach).
- Coach to tool is the first curve arriving: the coach hands over to the curve, and the readout carries a
  one-time **"Now into CAD"** nudge (Copy points with the add-in; DXF without it). That's the only place the
  add-in is pushed.
- **Measure a photo…** (orange, top right) stays, but is quieter on the landing: there it competes with **Get a
  chain**, and a chainless visitor has no photo.

### The coach ticks live (m, 2026-12-11)

A checklist that ticks itself from what the phone tells the desktop:

| Step | Ticked by | Exists? |
|---|---|---|
| Phone paired | the phone's `hello` | yes |
| Chain set | the phone's `chain` message: a card link (from a card or a typed pitch), or `null` (the design's 13 mm, so the coach says "scan your chain's card") | yes |
| Camera open | a new message, `{ type: "activity", camera: "open" \| "closed" }`, sent when Scan opens and closes | built 2026-12-11 |
| First curve | the first `curve` | yes |

Only "camera open" is new. `parseMessage` returns `null` for a type it doesn't know, so an older desktop ignores
the new message and a newer desktop simply never ticks that step against an older phone: no protocol version
change. Both sides change together in `src/relay/messages.ts` (the contract file).

After the first curve, the checklist's last row, **Into CAD**, is ticked by the first Copy points or download on
this computer, or by an insert in the palette (a local flag; nothing crosses the relay).

### The add-in is pushed at the first curve (m, 2026-12-11)

When the first curve lands, the readout opens a one-time **Into CAD** panel above Copy points: the add-in's
install (today's `addinHelp`, Windows or macOS by platform) as the main route, with "or save a DXF" as the
no-install route. Dismissed, or once the add-in has been used (the palette has paired, or Paste has been used:
the page can't see Paste, so dismissing is the usual end), it folds back into the dock's **Fusion add-in** row.
Before the first curve the add-in appears only on the landing and in the dock, never in the coach.

## The phone page's first run

Today a first visit shows the empty working curve card and a grey "Not paired · tap to pair" pill. Proposed: while
the history is empty, the working curve card is a **setup card** with two rows and the capture keys under it:

- **Chain:** "Set from your card · 12.94 mm ✓" / "Using the design's 13 mm. Scan your chain's card, or type a pitch".
- **Computer:** "Linked · Chrome on Mac ✓" / "Optional: open splinelink.com on a computer and point **Scan** at
  the code".

It goes away with the first curve. If the phone arrived at the root (principle 4), a one-line preamble sits above it:
what splinelink is, **Get a chain**, and a "full site" link.

## The paths

### P1. Curious, on a computer, no chain

Arrives from a post, a video or search, at `splinelink.com`.

1. **Landing.** Hero, the drawn demo, the spec strip.
2. Either **Get a chain**, which goes to `/buy/` or `/print/` (leaves; comes back later as P2), or **Try a sample
   photo**: measured on this computer, it goes straight to the **tool** state with a curve. That's a first success
   with no chain and no phone.
3. With the sample's curve on screen, the dock holds Get a chain and the add-in.

**Gaps.** The sample photo doesn't exist yet. With it, the sample's curve must not count as "paired": the dock's
**Pair a phone** stays prominent.

### P2. Has a chain, on a computer first

Bought (with a card) or printed (with or without a card from the calculator).

1. **Landing**: the pairing card ("Have a chain?") under the hero.
2. Scans the code with the phone's Camera app. The phone opens `/phone/#pair=…`, paired. The desktop flies to the
   **coach**.
3. **Phone: setup card.** Chain row unset, so it prompts for the card or a typed pitch. Computer row ticked.
4. Scans the card, then **Scan**. Wrap, lift, lay flat, and the camera takes the photo.
5. The curve appears on the desktop: **tool** state, with the "Now into CAD" nudge.
6. **Into CAD.** Copy points, then in Fusion **Insert → Paste from splinelink** (needs the add-in), or Save DXF.

**Gaps.** Step 3 doesn't exist (today the chain is set only if they happen to scan the card). Step 5's nudge
doesn't exist; today the add-in help sits under Copy points from the start.

### P3. Bought a chain: opens the box, phone first

The card says, roughly: scan this with your phone, then open splinelink.com on your computer.

1. Scans the card. The phone opens `/phone/#cal=…`, and a toast reports the chain set (exists).
2. **Setup card**: chain ticked; computer row optional.
3. Opens `splinelink.com` on the computer, which shows the **landing**. They want the pairing card, not the pitch,
   so it must be visible without scrolling (in the draft it's under the hero: it should stay above the fold at
   1366×768).
4. Points **Scan** at the code (pairs without leaving the camera), or uses the Camera app. Then on as P2, step 4.

**Variant:** never pairs. Measures on the phone; Copy points, Share and downloads work. The setup card's computer
row stays a quiet suggestion, not a warning.

### P4. On a phone first, no chain

Taps a link in a post, or types `splinelink.com`.

1. Root on a phone: redirect to `/phone/` (principle 4). Not for `?fusion`, and never for a pairing or card link
   (those already point at `/phone/`).
2. **Preamble + setup card.** Get a chain (`/buy/`, `/print/`). Nothing to measure yet.

**Gaps.** The redirect, and what counts as a phone (coarse pointer and a narrow screen; iPads stay on the landing).
A "full site" link sets a flag so the redirect doesn't fight them.

### P5. Fusion first (the add-in installed, palette open)

Installed from the desktop page's zip or, later, the Autodesk App Store.

1. The palette (`?fusion`) shows today's Fusion welcome: QR code and three steps. It never shows the landing.
2. Phone scans, and is paired with the palette. From here it's like P2, steps 3 to 5, with the curve going into the
   open sketch.

**Gaps.**
- No "No chain yet?" link in the palette (it should open splinelink.com in the system browser).
- **A phone pairs with one place at a time** today: pairing with the palette unpairs it from the website. Someone
  who went P2 then installed the add-in silently moves their phone. Decided: a phone pairs with both (below).

### P6. Returning

- **Paired, or has curves:** straight to the **tool** (or the **coach** if paired and no curves). Never the landing
  first. The wordmark and the dock rows open the landing on demand.
- **Unpaired with curves** (cleared on the phone, or unpaired here): **tool**, with the dock's **Pair a phone** open.
- **Safari wiped the phone's storage** (`docs/storage.md`): the phone forgets both the pairing and the chain. The
  setup card reappears with both rows unset, which is the right prompt. The desktop sees no phone; its own state
  is unchanged.

## The brief's open questions: recommendations

1. **Should a returning, already-paired visitor ever see the landing first?** No. Landing only when no phone has
   ever connected and there are no curves (P6). The wordmark and the dock reach it.
2. **What does a phone opening splinelink.com get?** `/phone/` with a preamble (P4).
3. **What do `/start/`, `/print/` and `/buy/` become?** Keep all three. `/print/` and `/buy/` are task pages the
   landing links into. `/start/` stays as the plain-text, linkable, printable version of the steps: the address
   printed on the card, and what search finds. The landing's tutorial and the coach replace it for people who are
   on the site. The landing doesn't repeat `/start/`'s prose: it links to it.
4. **The video, the sample photo and the price: cut, or keep placeholders?**
   - **Price:** cut. No price in code is a rule, and `/buy/` has the run's checkout.
   - **Video:** cut the Tutorial section until it's filmed (it waits on the frozen chain). The drawn demo carries
     the hero; **Watch the tutorial** becomes **How it works**, a scroll.
   - **Sample photo:** keep, and make it. It's the only first success for P1, and the desktop already measures a
     dropped photo. A real photo of the 60.4 mm cylinder, with its card's pitch built in.
5. **Is the tutorial progress worth storing?** No. Replace it with the **coach's checklist** (paired, chain set,
   first curve, into CAD), derived from real state, not from chapters watched. Only "into CAD" (copied or
   downloaded once) needs a new flag.

## Decisions (m, 2026-12-11)

- **The coach ticks live:** see "The coach ticks live" above. One new relay message.
- **The add-in is pushed at the first curve:** see "The add-in is pushed at the first curve" above.
- **A phone pairs with both the website and the Fusion palette**, if feasible: it is (next section).
- **Rollout, each behind `?debug` first and promoted separately** (superseded 2026-12-11 by D34 in `docs/web-build.md`: user-facing features ship on the ordinary pages; steps 1 and 2 and pairing with both were promoted the same day, and the landing goes straight to the ordinary pages): (1) the phone's setup card (**built
  2026-12-11**, `web/src/phone/setup.ts`; placeholder wording, no preamble yet), (2) the coach and Into CAD (**built
  2026-12-11**, `web/src/desktop/coach.ts`, the `activity` message; placeholder wording), (3) the landing. Pairing with both is its own change, before the landing, since the landing's P5 depends on
  it (**built 2026-12-11**, debug mode on the phone, `web/src/phone/pairings.ts`).

## Pairing with both: feasibility

**Feasible, and on the phone only.** The relay and both desktop pages work as they are, because each pairing is
already its own room. Today a desktop's secret makes one room; any number of phones can join it. The palette and
the website are two browsers with two secrets, so two rooms. The phone holds one secret, so scanning the palette's
code replaces the website's (`phoneSecret` in `src/relay/pairing.ts`).

What changes, all on the phone page:

1. **Storage:** `pairing` becomes a short list, one pairing per kind: **website** and **Fusion**. The kind is
   learned from the desktop's `hello` (the palette says `device: "Fusion"`). Scanning a code adds it. Scanning a
   new code of a kind already held replaces that one, so the list can't grow. The single key is read once as the
   first entry (migration).
2. **One link, one outbox and one sync state per pairing:** `RelayLink`, `Outbox` (its storage key per room) and
   the sync state in `send.ts`, two of each. Each curve goes to every pairing, settled separately, so a closed
   palette still gets the curve when Fusion next opens, whatever the website did.
3. **Stars, names and deletions** keep today's rules, with the phone in the middle: a change from either desktop
   reaches the phone and, through it, the other desktop. A deletion anywhere deletes everywhere (today's rule,
   extended).
4. **The computer pill** shows both ("Linked · Fusion, Chrome on Mac"), and its details list each pairing with its
   own outbox and **Forget**.
5. **Wording:** the palette's "A phone pairs with one place at a time…" line goes (`welcomeHtml` in
   `src/desktop/main.ts`), and so do `/start/`'s and the add-in help's equivalents if they say the same.

**As built (2026-12-11):** as above, with three differences. Outside the phone's debug mode a code still replaces
the pairing, so nothing changes until it is promoted. A code scanned before its computer has said hello joins the
list, and the list holds at most two: a third drops the oldest. The palette's wording (5) stays until promotion,
since the palette can't know the phone's debug mode; it goes then. `delivery.test.ts` and `sync.test.ts` are
unchanged: the second computer is tested in `send.test.ts`, `pairings.test.ts` and `e2e/phone.spec.ts`.

Costs: two sockets open on the phone while both are paired. Tests:
`delivery.test.ts` and `sync.test.ts` gain a second desktop; `e2e/phone.spec.ts` pairs with both.
