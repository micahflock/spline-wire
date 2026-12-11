# splinewire for Onshape

`splinewire.fs` is a custom feature, **splinewire curve**: a sketch plane and a Points box. Paste
what Copy points on splinewire.com copies into the box, and the feature draws the curve in a new
sketch on that plane: one fitted spline through the points (`skFitSpline`), broken into pieces at
sharp corners (a line where a piece is two points). The points live in the feature, so editing it
and pasting again replaces the curve. Design and open questions: [docs/cad-targets.md](../docs/cad-targets.md), Onshape.

**Not yet run in Onshape.** Its parsing rules were checked against the Fusion add-in's
(`fusion/splinewire/curvedata.py`) with a Python transliteration; the FeatureScript itself has not
been compiled. To check in a real Onshape: that it compiles, the Points box's length limit and what
it does with pasted line breaks, and that the pieces meet at corners.

## Trying it (once, by hand)

1. In Onshape, make a document (public, on the Free plan) and in it a Feature Studio
   (the + at the bottom left, Create Feature Studio).
2. Replace its text with `splinewire.fs` and commit (the green check). Onshape may offer to
   update the `FeatureScript 1890;` version line: accept.
3. In any Part Studio: the Custom features button on the toolbar (or Add custom features), pick
   this document, then **splinewire curve**. It stays on that toolbar.
4. On splinewire.com, select a curve and click Copy points. In Onshape: splinewire curve, pick a
   plane, click in Points, Ctrl+V (Cmd+V on a Mac), OK.

Sharing: once it works, the document is made public and its link goes on the site, so people add
the feature from it in step 3 without making their own.
