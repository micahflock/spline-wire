# splinelink

**Measure any curve with a 3D-printed chain and a phone photo, then put it into CAD.**

[![Web](https://github.com/micahflock/spline-wire/actions/workflows/web.yml/badge.svg)](https://github.com/micahflock/spline-wire/actions/workflows/web.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/models-CC%20BY--NC--SA%204.0-lightgrey.svg)](models/LICENSE)

> Hardware design, direction and testing by me; the software was written with Opus 5.5 in [Claude Code](https://claude.com/claude-code). [How it was built](#how-it-was-built).

**Use it:** [splinelink.com](https://splinelink.com) · **Get a chain:** [print your own](https://splinelink.com/print/) or [buy one](https://splinelink.com/buy/)

![A phone photo of the printed chain with the pins the software found, the curve splinelink measured from it in millimeters, and the same curve pasted into a Fusion sketch](docs/img/hero.jpg)
<sub>From photo to sketch, shown with an earlier chain (the O-ring chain, 10 mm pitch) on a mousepad, photographed with an iPhone at a 24.5° tilt: the 13 pins found in order (green), dots in the mousepad's pattern it ignored (red) and the edge that touched the object (pink); the curve in millimeters; the same curve in a Fusion sketch. The snap-fit chain in use now goes the same way.</sub>

## The problem

Pipe bends, moldings, door handles, the inside of a hollow: curves like these are easy to touch and hard to measure. Calipers give one distance at a time. A profile gauge only works on shallow shapes and still has to be traced. A 3D scan is overkill for one curve, and none of these hands you geometry you can use in a CAD sketch.

splinelink gets from object to sketch in well under a minute: wrap a chain around the object, take a photo, and the curve is in your sketch.

## How you use it

1. **Wrap.** Press the chain around the curve. Its joints hold the shape.
2. **Lift and lay flat.** Take it off and lay it on a table, white rims up.
3. **Photograph.** Open [splinelink.com](https://splinelink.com) on the computer and scan its pairing code with the phone, once. Then take the photo on the phone. The phone measures it in the browser and sends only the curve to the computer; the photo stays on the phone. There is nothing to install.
4. **Into CAD.** With the Autodesk Fusion add-in's palette open, the curve lands in the sketch you're editing as a fitted spline in millimeters, its fit points the measured points: under 5 seconds from photo to sketch. Without it, **Copy points** on the computer's page and **Insert → Paste from splinelink** in Fusion, or download DXF, SVG (1:1), CSV or JSON for any other CAD tool. FreeCAD, Blender and Onshape have add-ons too, and Copy as SVG and Copy as OpenSCAD cover Inkscape and OpenSCAD.

No ruler or reference card goes in the photo: the chain is its own scale. Where the object has a sharp corner (a step, a ledge) that the chain rounds off, click the point at the corner on the computer's page and the curve gets a real corner there.

[splinelink.com](https://splinelink.com) shows each step as you come to it.

## How well it measures

Sub-millimeter. On a 60.4 mm cylinder, wrapped, lifted and laid flat three times and photographed with an iPhone, the measured radius came out within 0.33 mm of the true one on every photo, and every contact point within about 0.6 mm of the true circle (0.50–0.61 mm worst; within 0.40 mm of the circle fitted to it) ([docs/real-world-tests.md](docs/real-world-tests.md#phase-3-wrap-lift-lay-flat-handling), phase 3). Most of the spread comes from handling the chain (about 0.3 mm in the radius), little from the camera (about 0.1 mm). That makes it a ruler for curves, not calipers.

For the best results: hold the phone at a slight angle, about 15 to 25 degrees from straight down, keep the chain near the middle of the frame, and keep bends under about 105°. Calibrate a home print once with calipers ([splinelink.com/print/](https://splinelink.com/print/)): a pitch 0.1 mm off reads every curve about 0.8% large or small.

## The chain

The chain is the measuring instrument. It rests on a few design rules:

- **The pitch is the only critical dimension.** Every link is 13 mm from pin to pin. From that alone the software works out the camera's angle and distance, and so the true scale ([below](#how-the-software-works)). A chain card (a QR code) or a pitch entered by hand gives the software one chain's measured pitch.
- **No labels.** Each pin carries the same white rim, printed on a black link. The software works out their order from geometry alone.
- **Friction, not springs.** Each joint is a printed clip that grips the next link's pin and holds its angle. Anything elastic would spring back when the chain comes off the object.
- **Round where it touches.** The sleeves and heads around each pin are what touch the object, so the contact point is the pin offset by a known radius.

The snap-fit chain is one printed part per link, no hardware: a start link, 11 links and an end pin. That makes 13 pins, about 16.5 cm long. The model files are in [`models/`](models/), free to print and remix ([license](#license)); [splinelink.com/print/](https://splinelink.com/print/) has them with a print guide and the calibration calculator. Design and numbers: [docs/snap-chain.md](docs/snap-chain.md).

Two earlier designs, an assembled chain with O-rings and a print-in-place chain, both with a 10 mm pitch, are recorded in [docs/printed-chain.md](docs/printed-chain.md).

## Where the idea came from

I needed to measure some molding, and there was a piece of copper wire on my desk. I bent the wire around the molding, laid it down and took a picture. Then I scaled the photo, dropped it into a sketch and traced it with a spline. It worked great.

It was also slow and manual. I had to put something of known size in the photo to scale it, and I traced the curve by hand. The wire itself was a weak point too: a wire springs back a little when you take it off the object.

So I set out to keep what worked and engineer out the friction:

- **The wire became a chain** that holds its shape by friction instead of springing back.
- **The chain is its own ruler.** Its links are all the same length, so nothing else has to go in the photo.
- **Software does the scaling and tracing**, and puts the curve into the sketch.

Writing that software (computer vision, perspective geometry, a website, a CAD add-in) was a bigger stack than my programming background covers. I wanted to see how far I could get by directing an AI coding agent to build it, while I kept the problem, the design decisions and the hardware.

## How the software works

Four steps, each tested on its own:

1. **Find the pins.** Classical computer vision finds each rim's center to about 0.1–0.2 pixels, through shadows, glare, wood grain, printed text and look-alike shapes on the table. No AI vision model: those locate points to several pixels at best.
2. **Put them in order.** Starting from each pin in turn, the software walks one pitch at a time, turning as little as possible. The longest walk is the chain.
3. **Remove the perspective.** All the pins lie on one plane, and neighbors are exactly one pitch apart. With the focal length from the photo's EXIF data, thirteen pins give twelve equations for three unknowns (the plane's tilt and distance), well over-determined.
4. **Offset to the contact.** The object touches the round sleeves and heads, not the pin line: each curve point is its pin offset by their radius, toward the object. A tap on the phone, or a click on the computer's page, swaps the side.

A cubic spline through the contact points is the measured curve.

splinelink is a website. The phone page measures the photo in the browser, with a TypeScript port of the Python pipeline, and sends the curve to the paired computer through a small relay, end-to-end encrypted. If a pin is missed, tap it on the photo: the tap snaps to the rim underneath. Privacy: [splinelink.com/privacy/](https://splinelink.com/privacy/).

More detail: [docs/architecture.md](docs/architecture.md).

## Results

- **Real objects** (snap-fit chain, iPhone): sub-millimeter on a 60.4 mm cylinder, [above](#how-well-it-measures). Photo to curve in a Fusion sketch: under 5 s through the add-in's palette, about 10 s through Copy points and Paste from splinelink ([docs/real-world-tests.md](docs/real-world-tests.md#phase-4-end-to-end)).
- **Camera and detection alone** (rigid printed plaques with known pin positions, no chain): worst pin 0.12–0.24 mm with the plaque centered in the frame, at tilts up to 37° ([docs/real-world-tests.md](docs/real-world-tests.md), phase 1).
- **Simulated photos.** Before anything was printed, I had a photo simulator built: FDM print defects, nine table surfaces, clutter, lamp glare, shadows, defocus, hand shake, lens distortion, sensor noise and JPEG compression. Every change to the detector is measured against it ([docs/cv-robustness.md](docs/cv-robustness.md), with a comparison of seven fiducial designs for a 0.4 mm nozzle).

![A grid of simulated phone photos under different tables, lighting and clutter](docs/img/environments.jpg)

What's open, in risk order (Android and Mac checks among them): [docs/open-items.md](docs/open-items.md).

## My role and process

<!-- DRAFT: written from the project history. Edit it into your own words. -->

I came up with the idea, set the requirements (sub-millimeter accuracy, any curve, minimal clicks from object to CAD sketch), made the hardware decisions, and do the printing and physical testing. The project went through three big turns:

- **Labels to no labels.** The first design (April 2026) gave each link a printed ring plus a 7-segment digit, so an AI vision model could read which link was which. Working through the accuracy showed the problem: AI vision models locate points to several pixels at best, which costs a millimeter or more on the curve. Classical computer vision is accurate to fractions of a pixel, so I restarted around unlabeled fiducials. The chain's own pitch then replaced the reference object.
- **Simulate before printing.** Rather than print and photograph dozens of parts, I had a photo simulator built first. Every change to the detector was measured against simulated photos with known answers.
- **Three chain designs.** A print-in-place chain came first, then an assembled one with O-rings and screws, and now a snap-fit chain I designed by hand in Fusion: one printed part per link, no hardware.

Every decision, with the numbers behind it, is recorded in [docs/](docs/). [docs/open-items.md](docs/open-items.md) lists what's still open, and [docs/future-work.md](docs/future-work.md) what might come later.

## How it was built

I directed the project. Opus 5.5 wrote the software and the simulator, working in cloud sessions on branches that I review and merge. My part was the problem, the requirements, the design calls and trade-offs, and all the physical work: design, printing, assembly, photos and measurement.

What made this work was a simulator with known answers. Every change could be checked by a number (pin error in millimeters, chains found) rather than by eye. Most tests run end to end on synthetic photos with known geometry. [CLAUDE.md](CLAUDE.md) is the project brief the agent works from.

## For developers

Python 3.12 and [uv](https://docs.astral.sh/uv/) for the reference pipeline; Node for the website.

```bash
uv sync
uv run splinelink measure photo.jpg       # one photo of the snap-fit chain -> JSON, CSV, DXF, SVG
uv run splinelink synth --shape pipe      # a synthetic photo with its truth -> out/synth/
uv run pytest                             # tests (~2 min)
cd web && npm install && npm test         # the website's unit tests
```

More commands (test plaques, gauges, scoring, the benchmark): [CLAUDE.md](CLAUDE.md). The website's code map, development server, end-to-end tests and deploy: [web/README.md](web/README.md).

| Path | What's there |
|---|---|
| [`splinelink/`](splinelink/) | The pipeline (`detect` → `order` → `rectify` → `contact`), the photo simulators and the test-part generators |
| [`web/`](web/) | The website: phone and desktop pages, the TypeScript port of the pipeline, the relay |
| [`fusion/splinelink/`](fusion/splinelink/) | The Fusion add-in: the palette paired with the phone, and Paste from splinelink |
| [`onshape/`](onshape/), [`freecad/`](freecad/), [`blender/`](blender/) | The other programs' add-ons: an Onshape custom feature, FreeCAD's Paste from splinelink, a Blender extension ([CAD targets](docs/cad-targets.md)) |
| [`data/`](data/) | Chain presets: [`chain-snap.yaml`](data/chain-snap.yaml) is the default; `chain.yaml` is the earlier O-ring chain, kept for the fiducial study and tests |
| [`models/`](models/) | The snap-fit link's model files |
| [`tests/`](tests/) | pytest suite, end to end on synthetic photos |
| [`experiments/`](experiments/) | Standalone studies: detection benchmark, fiducial designs, lens distortion, deskew accuracy |
| [`docs/`](docs/) | [Architecture](docs/architecture.md) · [Snap-fit chain](docs/snap-chain.md) · [Detection robustness](docs/cv-robustness.md) · [Earlier chains](docs/printed-chain.md) · [Fusion import](docs/fusion-import.md) · [Fusion App Store](docs/fusion-app-store.md) · [Other CAD](docs/cad-targets.md) · [Import notes](docs/cad-import.md) · [Website build](docs/web-build.md) · [Chain card links](docs/chain-link.md) · [Test plan](docs/real-world-tests.md) · [Open items](docs/open-items.md) · [Future work](docs/future-work.md) |

## License

The software is open source under the [MIT license](LICENSE). The chain link's model files in [`models/`](models/) are free to print and remix under [CC BY-NC-SA 4.0](models/LICENSE), with an additional permission to print and use them for your own work, including at a business; not to sell prints, kits or the files. The splinelink name and logo are covered by the [trademark policy](TRADEMARKS.md).

Built on [OpenCV](https://opencv.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) and [Pillow](https://python-pillow.org/); the tests read the DXF back with [ezdxf](https://ezdxf.mozman.at/).
