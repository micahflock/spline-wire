# The snap-fit chain link

The link of the snap-fit chain (3DP_Link_Ver_MF), in three files. `3DP_Link_Ver_MF.step` is the untilted link, the reference the software models (`experiments/snap_link_geometry.py` reads its numbers from it). `3DP_Link_Ver_MF_deskew.step` is the file to print: its sleeve is tilted 1° to correct the print, and it includes the start link and the end pin. `snap-link.stl.gz` is a mesh of the reference, for `splinelink fixed-chain`.

License: CC BY-NC-SA 4.0 with an additional permission; see [LICENSE](LICENSE). The splinelink name and logo are not part of the license: how to use them is in the [trademark policy](../TRADEMARKS.md).

The three parts lie in one place in the deskew file, one of each. The website's `/print/` page offers them apart: the default 13-pin chain laid out to print, and each part in a file of its own, for a chain of any length. `npm run assets` (in `web/`) makes those files from the deskew file (`web/scripts/step_parts.py`) and copies the reference link and this license, so the site serves what this folder holds. A revised link gets new file names rather than replacing these.
