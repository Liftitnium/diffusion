#!/usr/bin/env python3
"""Stage 4: precision error in pcm against mesh size, from the raw CSVs.

Usage: stage4_pcm.py [out.svg] [file.csv ...]
Defaults: figures/stage4_pcm.svg and results/stage4_*.csv. Standard library only.

Rows are labelled A (FP64 at the default stopping rule), Aref (FP64 at tol_k
below 1e-9), C and B. The error is the reactivity difference from TOPIC.md,
(1/k_ref - 1/k) x 1e5 pcm: C and B against A (same stopping rule: roundoff),
and A against Aref (unfinished iteration). If a case was run twice, the last
row wins; rows are never edited."""
import csv
import glob
import math
import os
import sys


def label(row):
    if row["precision_config"] == "A" and float(row["tol_k"]) < 1e-9:
        return "Aref"
    return row["precision_config"]


def pcm(k, k_ref):
    return (1 / k_ref - 1 / k) * 1e5


def load(paths):
    runs = {}
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if not (row["nx"] == row["ny"] == row["nz"]) or row["groups"] != "1":
                    continue
                runs[(label(row), int(row["nx"]))] = row
    return runs


# Each series: name, the run compared, the reference, colour, marker.
SERIES = [
    ("B vs A: FP32 incl. sums", "B", "A", "#c0392b", "square"),
    ("C vs A: FP32, FP64 sums", "C", "A", "#1f6fb2", "circle"),
    ("A vs Aref: unfinished iteration", "A", "Aref", "#7a7a7a", "triangle"),
]


def svg_plot(points, path):
    """Log-log plot of |delta rho| against N. points: name -> [(N, pcm)]."""
    W, H, L, R, T, B = 680, 420, 70, 230, 30, 50
    vals = [abs(v) for pts in points.values() for _, v in pts if v != 0]
    ns = sorted({n for pts in points.values() for n, _ in pts})
    if not vals or not ns:
        return False
    y0, y1 = math.floor(math.log10(min(vals))), math.ceil(math.log10(max(vals)))
    if y1 == y0:
        y1 += 1
    x0, x1 = math.log2(ns[0]) - 0.3, math.log2(ns[-1]) + 0.3

    def px(n):
        return L + (math.log2(n) - x0) / (x1 - x0) * (W - L - R)

    def py(v):
        return H - B - (math.log10(v) - y0) / (y1 - y0) * (H - T - B)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'font-family="sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>']
    for e in range(y0, y1 + 1):
        y = py(10.0 ** e)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/>')
        out.append(f'<text x="{L - 8}" y="{y + 4:.1f}" text-anchor="end">1e{e}</text>')
    for n in ns:
        x = px(n)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}" stroke="#eee"/>')
        out.append(f'<text x="{x:.1f}" y="{H - B + 18}" text-anchor="middle">{n}</text>')
    out.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" '
               f'fill="none" stroke="#333"/>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 10}" text-anchor="middle">'
               f'cells per side N (100 cm cube, one group)</text>')
    out.append(f'<text x="18" y="{(T + H - B) / 2}" text-anchor="middle" '
               f'transform="rotate(-90 18 {(T + H - B) / 2})">|delta rho| (pcm)</text>')
    for i, (name, _, _, colour, marker) in enumerate(SERIES):
        pts = [(n, abs(v)) for n, v in points.get(name, []) if v != 0]
        if len(pts) > 1:
            d = " ".join(f"{px(n):.1f},{py(v):.1f}" for n, v in pts)
            out.append(f'<polyline points="{d}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for n, v in pts:
            x, y = px(n), py(v)
            if marker == "circle":
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colour}"/>')
            elif marker == "square":
                out.append(f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="{colour}"/>')
            else:
                out.append(f'<polygon points="{x:.1f},{y - 6:.1f} {x - 6:.1f},{y + 5:.1f} '
                           f'{x + 6:.1f},{y + 5:.1f}" fill="{colour}"/>')
        ly = T + 20 + 22 * i
        out.append(f'<line x1="{W - R + 15}" x2="{W - R + 35}" y1="{ly}" y2="{ly}" '
                   f'stroke="{colour}" stroke-width="3"/>')
        out.append(f'<text x="{W - R + 42}" y="{ly + 4}">{name}</text>')
    out.append(f'<text x="{W - R + 15}" y="{T + 20 + 22 * len(SERIES) + 10}" fill="#555">'
               f'stopping rule tol_k 1e-6</text>')
    out.append("</svg>")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    return True


def main(argv):
    svg = argv[1] if len(argv) > 1 else "figures/stage4_pcm.svg"
    paths = argv[2:] or sorted(glob.glob("results/stage4_*.csv"))
    if not paths:
        print("no CSVs found (expected results/stage4_*.csv)")
        return 1
    runs = load(paths)
    points = {}
    for n in sorted({n for _, n in runs}):
        print(f"N={n}")
        for cfg in ("A", "Aref", "C", "B"):
            r = runs.get((cfg, n))
            if r:
                print(f"  {cfg:4s} k={r['k_eff']} outer={r['outer_iters']} "
                      f"hit_cap={r['hit_cap']} t_total={float(r['t_total']):.2f} s "
                      f"bytes_per_sweep={r['bytes_per_sweep']}")
        for name, run, ref, _, _ in SERIES:
            a, b = runs.get((run, n)), runs.get((ref, n))
            if a and b:
                v = pcm(float(a["k_eff"]), float(b["k_eff"]))
                capped = " (a run hit the cap)" if "1" in (a["hit_cap"], b["hit_cap"]) else ""
                print(f"  {name}: delta rho = {v:+.4f} pcm{capped}")
                points.setdefault(name, []).append((n, v))
    if svg_plot(points, svg):
        print(f"wrote {svg} (zero differences are not drawn on the log axis)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
