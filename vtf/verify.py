"""Independent verifier: re-derives answers from the rendered pixels.

It is given only the layout (chart type, number of categories, series
colours in plotting order) - never the data values. It measures bar heights
or line-marker positions straight from the PNG, runs the same question
program on those measurements, and rejects the task if the pixel answer
disagrees with the ground truth, if the decisive visual difference is too
small to see reliably, or if an element is missing or occluded.
"""
import numpy as np
from PIL import Image

from .questions import run_program
from .render import MARKER_RADIUS_PX
from .spec import PALETTE

COLOR_TOL = 12
MIN_MARGIN_PX = {"bar": 4, "line": 6}


def _rgb(hex_color):
    h = hex_color.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)])


def _mask(img, color):
    return np.all(np.abs(img - _rgb(PALETTE[color])) <= COLOR_TOL, axis=-1)


def _runs(flags, max_gap=0):
    """Contiguous [start, end] index runs of True values, bridging gaps <= max_gap."""
    idx = np.flatnonzero(flags)
    if idx.size == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            runs.append((int(start), int(prev)))
            start = i
        prev = i
    runs.append((int(start), int(prev)))
    return runs


def _measure_bars(img, layout):
    issues, found = [], []
    for s in layout["series"]:
        m = _mask(img, s["color"])
        bars = []
        for a, b in _runs(m.any(axis=0)):
            if b - a + 1 < 3:
                continue
            rows = np.flatnonzero(m[:, a:b + 1].any(axis=1))
            bars.append({"x": (a + b) / 2, "top": int(rows.min()), "bottom": int(rows.max())})
        found.append(bars)
    bottoms = [b["bottom"] for bars in found for b in bars]
    if not bottoms:
        return None, ["no_bars_found"]
    baseline = int(np.bincount(bottoms).argmax())
    V = []
    for si, bars in enumerate(found):
        bars = sorted((b for b in bars if abs(b["bottom"] - baseline) <= 2), key=lambda b: b["x"])
        if len(bars) != layout["n_cats"]:
            issues.append(f"bar_count_mismatch:s{si}:{len(bars)}/{layout['n_cats']}")
            return None, issues
        V.append([baseline - b["top"] + 1 for b in bars])
    return V, issues


def _measure_lines(img, layout):
    issues, V = [], []
    n = layout["n_cats"]
    r = MARKER_RADIUS_PX
    masks = [_mask(img, s["color"]) for s in layout["series"]]
    # Calibrate x from the union of all lines: every series spans the same
    # categories, and the union stays contiguous even where one line hides
    # another. The widest cluster is the plot, not the legend swatches.
    runs = _runs(np.any([m.any(axis=0) for m in masks], axis=0), max_gap=3)
    if not runs:
        return None, ["no_lines_found"]
    a, b = max(runs, key=lambda ab: ab[1] - ab[0])
    xs = [a + r + i * (b - a - 2 * r) / (n - 1) for i in range(n)]
    for si, m in enumerate(masks):
        row = []
        for i, x in enumerate(xs):
            c = int(round(x))
            rows = np.flatnonzero(m[:, max(c - 1, 0):c + 2].any(axis=1))
            if rows.size < 3:
                issues.append(f"occluded:s{si}@{i}")
                return None, issues
            row.append(-float(np.median(rows)))  # higher on screen = larger value
        V.append(row)
    return V, issues


def verify(image_path, layout, q, gt_answer):
    img = np.asarray(Image.open(image_path).convert("RGB")).astype(int)
    measure = _measure_bars if layout["chart"] == "bar" else _measure_lines
    V, issues = measure(img, layout)
    out = {"status": "rejected", "pixel_answer": None, "margin_px": None, "reasons": list(issues)}
    if V is None:
        return out
    ans, margin = run_program(q, V)
    out["pixel_answer"], out["margin_px"] = ans, round(float(margin), 1)
    if ans != gt_answer:
        out["reasons"].append("pixel_disagrees_with_ground_truth")
    if margin < MIN_MARGIN_PX[layout["chart"]]:
        out["reasons"].append("visually_ambiguous")
    if not out["reasons"]:
        out["status"] = "verified"
    return out
