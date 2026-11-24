#!/usr/bin/env python3
"""Stage 9: scaling plots and tables from the raw CSVs. Standard library only.

Usage: stage9.py [results_dir] [figures_dir]   (defaults: results, figures)

Reads results/stage9_*.csv and writes
  figures/stage9_strong.svg      strong-scaling speedup, 1 and 2 nodes, with the ideal line
  figures/stage9_efficiency.svg  strong and weak parallel efficiency
  figures/stage9_hybrid.svg      time to solution for ranks x threads = 32 cores
and prints the numbers behind them, plus the one-node vs two-node and the CPU
vs GPU comparisons. Times are per outer iteration (t_per_outer): the weak runs
stop after a fixed 500 outers, and every strong run on one mesh takes the same
outer count. Each point is the median of the repeats; error bars span the
minimum to the maximum."""
import csv
import glob
import math
import os
import statistics
import sys


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def group(rows, key):
    out = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def stats(rows, col="t_per_outer"):
    v = [float(r[col]) for r in rows]
    return statistics.median(v), min(v), max(v)


def share(rows, cols):
    return statistics.median(sum(float(r[c]) for c in cols) / float(r["t_total"]) for r in rows)


def svg_plot(path, title, xlabel, ylabel, series, logy=False, ideal=None, ymin=None, ymax=None):
    """series: {name: [(x, y, ylo, yhi)]} with x > 0 (log2 axis)."""
    W, H, L, R, T, B = 720, 440, 75, 230, 40, 55
    xs = sorted({p[0] for pts in series.values() for p in pts})
    ys = [v for pts in series.values() for p in pts for v in p[1:]]
    if ideal:
        ys += [ideal(x) for x in xs]
    lo = ymin if ymin is not None else min(ys)
    hi = ymax if ymax is not None else max(ys)
    if logy:
        lo, hi = math.log2(lo) - 0.2, math.log2(hi) + 0.2
    else:
        pad = (hi - lo) * 0.05 or 1
        lo, hi = (lo - pad if ymin is None else lo), hi + pad
    x0, x1 = math.log2(xs[0]) - 0.3, math.log2(xs[-1]) + 0.3

    def px(x):
        return L + (math.log2(x) - x0) / (x1 - x0) * (W - L - R)

    def py(y):
        v = math.log2(y) if logy else y
        return H - B - (v - lo) / (hi - lo) * (H - T - B)

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{L}" y="22" font-size="14" font-weight="bold">{title}</text>']
    for x in xs:
        o.append(f'<line x1="{px(x):.1f}" x2="{px(x):.1f}" y1="{T}" y2="{H - B}" stroke="#eee"/>')
        o.append(f'<text x="{px(x):.1f}" y="{H - B + 18}" text-anchor="middle">{x}</text>')
    if logy:
        ticks = [2 ** e for e in range(math.ceil(lo), math.floor(hi) + 1)]
    else:
        step = 10 ** math.floor(math.log10((hi - lo) / 4))
        step *= 5 if (hi - lo) / step > 20 else 2 if (hi - lo) / step > 8 else 1
        ticks = [k * step for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]
    for t in ticks:
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke="#eee"/>')
        o.append(f'<text x="{L - 8}" y="{py(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    o.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="none" stroke="#333"/>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 12}" text-anchor="middle">{xlabel}</text>')
    o.append(f'<text x="18" y="{(T + H - B) / 2}" text-anchor="middle" transform="rotate(-90 18 {(T + H - B) / 2})">{ylabel}</text>')
    if ideal:
        d = " ".join(f"{px(x):.1f},{py(ideal(x)):.1f}" for x in xs)
        o.append(f'<polyline points="{d}" fill="none" stroke="#999" stroke-dasharray="4 4"/>')
    colours = ["#1f6fb2", "#c0392b", "#2e8b57", "#8e44ad"]
    for i, (name, pts) in enumerate(series.items()):
        c = colours[i % len(colours)]
        pts = sorted(pts)
        if len(pts) > 1:
            d = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y, _, _ in pts)
            o.append(f'<polyline points="{d}" fill="none" stroke="{c}" stroke-width="2"/>')
        for x, y, a, b in pts:
            o.append(f'<line x1="{px(x):.1f}" x2="{px(x):.1f}" y1="{py(a):.1f}" y2="{py(b):.1f}" stroke="{c}" stroke-width="1.5"/>')
            o.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="4" fill="{c}"/>')
        ly = T + 20 + 22 * i
        o.append(f'<line x1="{W - R + 15}" x2="{W - R + 35}" y1="{ly}" y2="{ly}" stroke="{c}" stroke-width="3"/>')
        o.append(f'<text x="{W - R + 42}" y="{ly + 4}">{name}</text>')
    if ideal:
        ly = T + 20 + 22 * len(series)
        o.append(f'<line x1="{W - R + 15}" x2="{W - R + 35}" y1="{ly}" y2="{ly}" stroke="#999" stroke-dasharray="4 4"/>')
        o.append(f'<text x="{W - R + 42}" y="{ly + 4}">ideal</text>')
    o.append(f'<text x="{W - R + 15}" y="{H - B}" fill="#555">median of repeats;</text>')
    o.append(f'<text x="{W - R + 15}" y="{H - B + 15}" fill="#555">bars: min to max</text>')
    o.append("</svg>")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(o) + "\n")
    print(f"wrote {path}")


def main(argv):
    res = argv[1] if len(argv) > 1 else "results"
    fig = argv[2] if len(argv) > 2 else "figures"
    strong1 = load(f"{res}/stage9_strong.csv")
    strong2 = load(f"{res}/stage9_strong_2node.csv")
    weak1 = load(f"{res}/stage9_weak.csv")
    weak2 = load(f"{res}/stage9_weak_2node.csv")
    hybrid = load(f"{res}/stage9_hybrid.csv")
    cpu256 = load(f"{res}/stage9_cpu256.csv")
    gpu = load(f"{res}/stage9_gpu.csv")
    print("inputs:", ", ".join(sorted(os.path.basename(p) for p in glob.glob(f"{res}/stage9_*.csv"))))

    # Strong scaling: speedup and efficiency against the 1-rank median.
    s1 = group(strong1, lambda r: int(r["mpi_ranks"]))
    s2 = group(strong2, lambda r: int(r["mpi_ranks"]))
    speed, eff = {}, {}
    if 1 in s1:
        t1 = stats(s1[1])[0]
        print(f"strong 128^3: 1 rank {t1 * 1e3:.2f} ms per outer, outer {s1[1][0]['outer_iters']}")
        for label, g in (("1 node", s1), ("2 nodes", s2)):
            for p, rows in sorted(g.items()):
                m, a, b = stats(rows)
                speed.setdefault(label, []).append((p, t1 / m, t1 / b, t1 / a))
                eff.setdefault(f"strong, {label}", []).append((p, t1 / m / p, t1 / b / p, t1 / a / p))
                print(f"  {label} {p:2d} ranks: {m * 1e3:8.2f} ms (min {a * 1e3:.2f}, max {b * 1e3:.2f}), "
                      f"S={t1 / m:6.2f}, E={t1 / m / p:4.0%}, halo {share(rows, ['t_halo']):.0%}, "
                      f"reduce {share(rows, ['t_reduce']):.0%}, k={rows[0]['k_eff']}")
        svg_plot(f"{fig}/stage9_strong.svg", "Strong scaling, 128^3, MPI ranks x 1 thread",
                 "MPI ranks", "speedup T1 / Tp", speed, logy=True, ideal=lambda x: x)

    # Weak scaling: 128 x 128 x 32 cells per rank, efficiency T1 / Tp.
    w = group(weak1 + weak2, lambda r: (int(r["mpi_ranks"]), int(r["nodes"])))
    if (1, 1) in w:
        t1 = stats(w[(1, 1)])[0]
        print(f"weak 128x128x32 per rank: 1 rank {t1 * 1e3:.2f} ms per outer")
        for (p, nodes), rows in sorted(w.items()):
            m, a, b = stats(rows)
            eff.setdefault(f"weak, {nodes} node{'s' if nodes > 1 else ''}", []).append((p, t1 / m, t1 / b, t1 / a))
            print(f"  {nodes} node(s) {p:2d} ranks (nz={rows[0]['nz']}): {m * 1e3:8.2f} ms, E={t1 / m:4.0%}, "
                  f"halo {share(rows, ['t_halo']):.0%}, reduce {share(rows, ['t_reduce']):.0%}")
    if eff:
        svg_plot(f"{fig}/stage9_efficiency.svg", "Parallel efficiency (strong: T1/(p Tp); weak: T1/Tp)",
                 "MPI ranks", "efficiency", eff, ymin=0, ymax=1.1)

    # Ranks x threads at 32 cores.
    h = group(hybrid, lambda r: (int(r["mpi_ranks"]), int(r["omp_threads"])))
    if h:
        print("hybrid 128^3, 32 cores (time to solution, median of repeats):")
        pts = []
        for (p, t), rows in sorted(h.items()):
            m, a, b = stats(rows, "t_total")
            pts.append((p, m, a, b))
            print(f"  {p:2d} ranks x {t:2d} threads: {m:.3f} s (min {a:.3f}, max {b:.3f}), "
                  f"halo {share(rows, ['t_halo']):.0%}, reduce {share(rows, ['t_reduce']):.0%}")
        svg_plot(f"{fig}/stage9_hybrid.svg", "Ranks x threads = 32 cores, 128^3",
                 "MPI ranks (threads per rank = 32 / ranks)", "time to solution (s)", {"128^3": pts}, ymin=0)

    # One node versus two at the same rank count.
    for p in sorted(set(s1) & set(s2)):
        a, b = stats(s1[p])[0], stats(s2[p])[0]
        print(f"one vs two nodes, {p} ranks: {a * 1e3:.2f} vs {b * 1e3:.2f} ms per outer "
              f"({b / a:.1f}x), halo {share(s1[p], ['t_halo']):.0%} vs {share(s2[p], ['t_halo']):.0%}")

    # CPU (best 32-core configuration) versus one GPU.
    g = group(gpu, lambda r: int(r["nx"]))
    best = min(h.items(), key=lambda kv: stats(kv[1], "t_total")[0]) if h else None
    for n, rows in sorted(g.items()):
        if n == 128 and best:
            cpu_rows, label = best[1], f"{best[0][0]} ranks x {best[0][1]} threads"
        elif n == 256 and cpu256:
            cpu_rows, label = cpu256, "32 ranks x 1 thread"
        else:
            continue
        for dev, rr in (("GPU", rows), (f"CPU {label}", cpu_rows)):
            sweep = statistics.median(float(r["t_sweep"]) / float(r["inner_sweeps"]) for r in rr)
            print(f"{n}^3 {dev}: per sweep {sweep * 1e3:.3f} ms, total {stats(rr, 't_total')[0]:.2f} s, "
                  f"per outer {stats(rr)[0] * 1e3:.2f} ms, transfers {share(rr, ['t_h2d', 't_d2h']):.1%}, "
                  f"outer {rr[0]['outer_iters']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
