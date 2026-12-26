"""What a measurement reports, by code: its remarks (warnings and notes) and
the problem behind an error for a person.

A code and its numbers are the contract with the web pages, which have their
own words for each (web/src/core/remarks.ts, web/src/phone/wording.ts and
web/src/desktop/wording.ts). The sentences here are what the CLI prints and
the JSON file holds. web/src/core/remarks-vectors.json has one of each, and
both sides are tested against it.
"""
from __future__ import annotations

_FOCAL_ESTIMATED = (
    "no focal length (none in the photo's EXIF, and none set); estimating it from the chain, "
    "which is unreliable for nearly straight chains")

# Each remark's code, with its sentence from its parameters.
SENTENCES = {
    "look_alikes": lambda count: f"ignored {count} look-alike detection(s) not on the chain",
    "pins_left_out": lambda count: (
        f"{count} pin(s) you added were left out: each must be about one pitch "
        "from the pins next to it, in line with the chain"),
    "pins_by_hand": lambda count: (
        f"{count} pin(s) you added have no fiducial to snap to: placed by your click, "
        "then fitted to the link lengths around them"),
    "pins_missing": lambda count: f"{count} pin(s) not detected; the curve bridges those gaps",
    "chain_goes_on": lambda more, expected: (
        f"the chain seems to go on past its end ({more} more pin(s) about one pitch on); "
        f"is the pin count ({expected}) right?"),
    "pin_count": lambda found, expected, missing: (
        f"found {found} pins on the chain, which is set to have {expected}"
        + (f" ({missing} more missed in between)" if missing else "")
        + "; is the whole chain in the photo, free of glare (a lamp's reflection on the links), "
        "and is the pin count right?"),
    "focal_estimated": lambda: _FOCAL_ESTIMATED,
    "link_lengths": lambda off_mm: (
        f"link lengths deviate from the pitch by up to {off_mm:.2f} mm; "
        "check the detections in the preview image"),
    "tilt_uncertain": lambda off_mm: (
        f"the camera's tilt is uncertain: the links and the shapes of the fiducials disagree, by about "
        f"{off_mm:.1f} mm on the curve; take the photo again with the camera about 15 degrees "
        "from straight down"),
    "busy_background": lambda spots: (
        f"the background has {spots} dot-like spots (fabric, terrazzo, print?) that can pass "
        "for pins: lay the chain on a plain surface"),
    "truth_pins": lambda name, expected, found: (
        f"not compared to {name}: it has {expected} pins and this chain {found}"),
    "truth_shape": lambda name, off_mm: (
        f"not compared to {name}: a different shape (pins up to {off_mm:.1f} mm apart), so not the test part"),
}

# Each problem's code, with the names of its parameters. An error the pages
# have no words of their own for has no problem: it is a plain ValueError.
PROBLEMS = {
    "few_rims": ("found",),
    "few_links": ("pins",),
    "unreadable_photo": (),
    "no_plane": (),
}


class Remark:
    """A warning or a note: str() is its sentence, to_json() its code and
    parameters. An unknown code or wrong parameters are an error here."""

    def __init__(self, code: str, **params: int | float | str) -> None:
        self.code = code
        self.params = params
        self.sentence: str = SENTENCES[code](**params)

    def to_json(self) -> dict:
        return {"code": self.code, **self.params}

    def __str__(self) -> str:
        return self.sentence

    def __repr__(self) -> str:
        return f"Remark({self.to_json()})"


class MeasureError(ValueError):
    """A photo that cannot be measured, with a message for a person, for a
    problem the pages have a heading and advice for."""

    def __init__(self, code: str, message: str, **params: int) -> None:
        if tuple(params) != PROBLEMS[code]:
            raise TypeError(f"{code} takes {PROBLEMS[code]}, got {tuple(params)}")
        super().__init__(message)
        self.problem = {"code": code, **params}
