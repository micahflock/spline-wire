"""Puts render.py's pictures together: holds, dissolves, the camera's frame, the pins found and the curve; then encodes.

    uv run python experiments/demo_video/film.py FRAMES OUT.mp4      (FRAMES: render.py's OUT folder)"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import motion as M  # noqa: E402

ORANGE, GREEN, BLUE = (20, 90, 255), (81, 161, 18), (240, 86, 36)     # BGR: the site's --cap, --link, --curve
UP = 3                                                                 # the overlay is drawn this much larger


class Frames:
    def __init__(self, folder):
        self.at = {}
        for p in sorted(Path(folder).glob("*-*.png")):
            scene, t = p.stem.split("-")
            self.at.setdefault(scene, []).append((float(t), p))
        self.seen = {}
        self.base = self.read(self.at["alone"][0][1])

    def read(self, p):
        if p not in self.seen:
            im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)
            if im.shape[2] == 4:                                       # a patch: laid over the still, its edge feathered
                a = im[..., 3]
                if a.min() < 255:
                    soft = np.minimum(cv2.distanceTransform((a > 0).astype(np.uint8), cv2.DIST_L2, 3) / 14, 1)[..., None]
                    im = im[..., :3] * soft + self.base * (1 - soft)
                else:
                    im = im[..., :3]
            self.seen[p] = im
        return self.seen[p]

    def get(self, scene, t):
        return self.read(min(self.at[scene], key=lambda x: abs(x[0] - t))[1])


def overlay(im, geo, t, fade):
    """The phone's part: its frame, the shutter, a ring on every pin and the curve beside them."""
    h, w = im.shape[:2]
    u = t - M.T_SLIDE
    layer, mask = np.zeros((h * UP, w * UP, 3), np.uint8), np.zeros((h * UP, w * UP), np.uint8)
    k, F = w * UP, 4
    px = lambda p: (int(round(p[0] * w * UP * 2**F)), int(round(p[1] * h * UP * 2**F)))

    def line(pts, colour, mm):
        for out, c in ((layer, colour), (mask, 255)):
            cv2.polylines(out, [np.array([px(p) for p in pts], np.int32)], False, c, max(1, int(round(mm * k))), cv2.LINE_AA, F)

    pins, rim = np.array(geo["pins"]), np.array(geo["rim"])
    lift = float(M.ease((t - M.T_PHOTO) / (M.T_SKETCH - M.T_PHOTO)))
    curve = np.array(geo["curve_top"]) * (1 - lift) + np.array(geo["curve_table"]) * lift
    if u > 0:
        s = 1 + 0.16 * (1 - float(M.ease(u / 0.3)))
        lo, hi = np.minimum(pins.min(0), curve.min(0)) - (0.05, 0.089), np.maximum(pins.max(0), curve.max(0)) + (0.05, 0.089)
        c, r = (lo + hi) / 2, (hi - lo) / 2 * s
        a = np.array([0.045, 0.08])
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            q = c + r * (sx, sy)
            line([q - (0, sy * a[1]), q, q - (sx * a[0], 0)], ORANGE, 0.006)
    for i, p in enumerate(pins):
        g = np.clip((u - 0.62 - i * 0.04) / 0.16, 0, 1)
        if g > 0:
            r = rim[i] * (1.75 - 0.4 * float(M.ease(g)))
            for out, col in ((layer, GREEN), (mask, 255)):
                cv2.circle(out, px(p), int(r * k * 2**F), col, max(1, int(0.0045 * k)), cv2.LINE_AA, F)
    g = float(M.ease((u - 1.1) / 0.55))
    if g > 0:
        n = max(2, int(len(curve) * g))
        line(curve[:n], BLUE, 0.0075)
    small = cv2.resize(layer, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    out = im * (1 - m * fade) + small * fade if small.any() else im    # the layer is on black, so already weighted
    flash = max(0.0, 1 - abs(u - 0.5) / 0.09) * 0.55
    return out * (1 - flash) + 255 * flash


def film(folder):
    f = Frames(folder)
    geo = json.loads((Path(folder) / "overlay.json").read_text())
    mix = lambda a, b, k: a * (1 - k) + b * k
    for i in range(round(M.T_END * M.FPS)):
        t = i / M.FPS
        if t < M.T_SLIDE:
            im = f.get("real", min(t, M.T_WRAP) if t < M.T_HOLD else t)
            if geo["dissolve"] and t > M.T_HOLD:                       # a subject with no table: the chain comes to one
                a = M.T_HOLD + 0.35
                im = mix(im, f.get("bare", t), float(M.ease((t - a) / 0.55)))
        elif t < M.T_SKETCH:
            im = f.get("bare", M.T_SLIDE)
            if not geo["dissolve"]:
                im = mix(f.get("real", M.T_SLIDE), im, min(1, (t - M.T_SLIDE) / 0.25))
            k = float(M.ease((t - M.T_PHOTO) / (M.T_SKETCH - M.T_PHOTO)))
            im = overlay(mix(im, f.get("sketch", M.T_SKETCH), k), geo, t, 1 - k)
        elif t < M.T_FIT:
            im = f.get("cad", t if t < M.T_EXTRUDE else M.T_EXTRUDE)
            if t > M.T_EXTRUDE:
                im = mix(im, f.get("fit", M.T_END), float(M.ease((t - M.T_EXTRUDE) / (M.T_FIT - M.T_EXTRUDE))))
        else:
            im = mix(f.get("fit", M.T_END), f.get("real", 0), float(M.ease((t - M.T_END + 0.45) / 0.45)))
        yield np.clip(im, 0, 255).astype(np.uint8)


ENCODE = {".mp4": ["-c:v", "libx264", "-preset", "veryslow", "-crf", "27", "-profile:v", "high", "-movflags", "+faststart"],
          ".webm": ["-c:v", "libvpx-vp9", "-crf", "36", "-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "1"]}


def main():
    folder, outs = sys.argv[1], [Path(p) for p in sys.argv[2:]]
    frames = list(film(folder))
    h, w = frames[0].shape[:2]
    for out in outs:
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(M.FPS), "-i", "-",
               "-an", *ENCODE[out.suffix], "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv", str(out)]
        subprocess.run(cmd, input=b"".join(x.tobytes() for x in frames), check=True)
        print(out.name, f"{out.stat().st_size / 1024:.0f} KB, {len(frames) / M.FPS:.1f} s, {w}x{h}")
    first = outs[0].with_suffix(".jpg")
    cv2.imwrite(str(first), frames[int(M.T_WRAP * M.FPS) + 3], [cv2.IMWRITE_JPEG_QUALITY, 82])


if __name__ == "__main__":
    main()
