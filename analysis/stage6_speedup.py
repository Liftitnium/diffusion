#!/usr/bin/env python3
"""Stage 6: OpenMP speedup against thread count, from results/stage6.csv.

Usage: stage6_speedup.py [out.svg] [file.csv]
Defaults: figures/stage6_speedup.svg and results/stage6.csv. Standard library only.

Per precision and mesh: the median time per outer iteration over the repeats,
the speedup over 1 thread and the parallel efficiency; for the converged 128^3
runs also the largest k difference from 1 thread. Writes speedup against
threads (log2 axes, with the ideal line)."""
import csv
import math
import os
import statistics
import sys


def load(path):
    groups = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            prec = "fp64" if r["precision_config"] == "A" else "fp32"
            groups.setdefault((prec, int(r["nx"]), int(r["omp_threads"])), []).append(r)
    return groups


def svg(series, path):
    W, H, L, R, T, B = 680, 420, 70, 220, 30, 50
    ts = sorted({t for pts in series.values() for t, _ in pts})
    top = max(max(ts), max(s for pts in series.values() for _, s in pts))
    x1, y1 = math.log2(max(ts)) + 0.3, math.log2(top) + 0.3

    def px(t):
        return L + (math.log2(t) + 0.3) / (x1 + 0.3) * (W - L - R)

    def py(s):
        return H - B - (math.log2(s) + 0.3) / (y1 + 0.3) * (H - T - B)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'font-family="sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>']
    for t in ts:
        out.append(f'<line x1="{px(t):.1f}" x2="{px(t):.1f}" y1="{T}" y2="{H - B}" stroke="#eee"/>')
        out.append(f'<text x="{px(t):.1f}" y="{H - B + 18}" text-anchor="middle">{t}</text>')
        if t <= top:
            out.append(f'<line x1="{L}" x2="{W - R}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke="#eee"/>')
            out.append(f'<text x="{L - 8}" y="{py(t) + 4:.1f}" text-anchor="end">{t}</text>')
    out.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="none" stroke="#333"/>')
    out.append(f'<line x1="{px(1):.1f}" y1="{py(1):.1f}" x2="{px(max(ts)):.1f}" '
               f'y2="{py(max(ts)):.1f}" stroke="#999" stroke-dasharray="4 4"/>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 10}" text-anchor="middle">OpenMP threads</text>')
    out.append(f'<text x="18" y="{(T + H - B) / 2}" text-anchor="middle" '
               f'transform="rotate(-90 18 {(T + H - B) / 2})">speedup over 1 thread</text>')
    colours = ["#1f6fb2", "#7fb3e0", "#c0392b", "#e8a39b"]
    for i, (name, pts) in enumerate(sorted(series.items())):
        c = colours[i % len(colours)]
        d = " ".join(f"{px(t):.1f},{py(s):.1f}" for t, s in pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="{c}" stroke-width="2"/>')
        for t, s in pts:
            out.append(f'<circle cx="{px(t):.1f}" cy="{py(s):.1f}" r="4" fill="{c}"/>')
        ly = T + 20 + 22 * i
        out.append(f'<line x1="{W - R + 15}" x2="{W - R + 35}" y1="{ly}" y2="{ly}" stroke="{c}" stroke-width="3"/>')
        out.append(f'<text x="{W - R + 42}" y="{ly + 4}">{name}</text>')
    ly = T + 20 + 22 * len(series)
    out.append(f'<line x1="{W - R + 15}" x2="{W - R + 35}" y1="{ly}" y2="{ly}" stroke="#999" stroke-dasharray="4 4"/>')
    out.append(f'<text x="{W - R + 42}" y="{ly + 4}">ideal</text>')
    out.append("</svg>")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def main(argv):
    path_svg = argv[1] if len(argv) > 1 else "figures/stage6_speedup.svg"
    groups = load(argv[2] if len(argv) > 2 else "results/stage6.csv")
    series = {}
    for prec in ("fp64", "fp32"):
        for n in sorted({n for p, n, _ in groups if p == prec}):
            base = groups.get((prec, n, 1))
            if not base:
                continue
            t1 = statistics.median(float(r["t_per_outer"]) for r in base)
            k1 = float(base[0]["k_eff"])
            print(f"{prec} N={n} ({'converged' if base[0]['hit_cap'] == '0' else 'fixed outer count'}), "
                  f"1 thread {t1 * 1e3:.2f} ms per outer")
            for t in sorted(th for p, nn, th in groups if p == prec and nn == n):
                rows = groups[(prec, n, t)]
                tm = statistics.median(float(r["t_per_outer"]) for r in rows)
                spread = (max(float(r["t_per_outer"]) for r in rows) / min(float(r["t_per_outer"]) for r in rows) - 1)
                line = (f"  {t:2d} threads: {tm * 1e3:8.2f} ms per outer, speedup {t1 / tm:5.2f}x, "
                        f"efficiency {t1 / tm / t:4.0%}, repeat spread {spread:.1%}, outer {rows[0]['outer_iters']}")
                if base[0]["hit_cap"] == "0":
                    dk = max(abs(float(r["k_eff"]) - k1) / k1 for r in rows)
                    line += f", k vs 1 thread {dk:.1e}"
                split = {p: statistics.median(float(r[p]) / float(r["t_total"]) for r in rows)
                         for p in ("t_sweep", "t_halo", "t_reduce")}
                line += " | " + ", ".join(f"{p[2:]} {v:.0%}" for p, v in split.items())
                print(line)
                series.setdefault(f"{prec} {n}^3", []).append((t, t1 / tm))
    svg(series, path_svg)
    print(f"wrote {path_svg}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
