# The splinelink logo

- **Here:** the master logo, `logo.svg` (light) and `logo-dark.svg` (for dark themes): the source of truth for every icon (the Fusion add-in's buttons, the site's favicons, the App Store and iOS app icons). `generated/` holds the store icons and `manifest.json`; the rest go where they are used (`web/scripts/icons.ts` lists them). Today's logo is a stand-in, the add-in's three snap-fit pins round a bend.
- **To replace it:** overwrite the two SVGs with the new drawing (any SVG with a `viewBox`, square, transparent background; it need not be drawn in code), then regenerate. Don't edit the made files: `tests/test_brand.py` fails if they don't match the masters.
- **To regenerate everything:** `cd web && npm run icons`, then commit what changed.
