# The snap-fit chain link

The link of the snap-fit chain (3DP_Link_Ver_MF), in three files. `3DP_Link_Ver_MF.step` is the untilted link, the reference the software models (`experiments/snap_link_geometry.py` reads its numbers from it). `3DP_Link_Ver_MF_deskew.step` is the file to print: its sleeve is tilted 1° to correct the print, and it includes the start link and the end pin. `snap-link.stl.gz` is a mesh of the reference, for `splinewire fixed-chain`.

License: CC BY-NC-SA 4.0 with an additional permission; see [LICENSE](LICENSE). The SplineWire name and logo are not part of the license: how to use them is in the [trademark policy](../TRADEMARKS.md).

The website's `/print/` page offers the two STEP files and this license: `npm run assets` (in `web/`) copies them, so the site serves what this folder holds. A revised link gets new file names rather than replacing these.
