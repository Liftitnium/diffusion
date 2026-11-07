#!/usr/bin/env python3
"""Stage 5: GPU against serial CPU, from results/stage5.csv.

Usage: stage5_timing.py [copy_GBs] [file.csv]
copy_GBs is the copy-kernel bandwidth printed by test_gpu (INFO line) for the
same GPU and precision; with it, the sweep bandwidth is also given as a percent.
Per device, precision and N: the median over repeats of the time per outer
iteration, the GPU speedup over one CPU core, and the sweep's effective
bandwidth (compulsory bytes per sweep / time per sweep). The first repeat is
kept in the data and only reported, as the protocol asks. Standard library only."""
import csv
import statistics
import sys


def main(argv):
    copy = float(argv[1]) if len(argv) > 1 else None
    path = argv[2] if len(argv) > 2 else "results/stage5.csv"
    groups = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            prec = "fp64" if r["precision_config"] == "A" else "fp32"
            groups.setdefault((r["device"], prec, int(r["nx"])), []).append(r)

    def per_outer(rows):
        return statistics.median(float(r["t_per_outer"]) for r in rows)

    for (dev, prec, n), rows in sorted(groups.items()):
        t = per_outer(rows)
        line = (f"{dev} {prec} N={n}: t_per_outer median {t * 1e3:.3f} ms "
                f"(min {min(float(r['t_per_outer']) for r in rows) * 1e3:.3f}, "
                f"max {max(float(r['t_per_outer']) for r in rows) * 1e3:.3f}, "
                f"{len(rows)} runs), outer={rows[0]['outer_iters']}, k={rows[0]['k_eff']}")
        if dev == "gpu":
            sweeps = statistics.median(float(r["t_sweep"]) / float(r["inner_sweeps"]) for r in rows)
            bw = float(rows[0]["bytes_per_sweep"]) / sweeps / 1e9
            line += f", sweep {sweeps * 1e3:.3f} ms = {bw:.0f} GB/s"
            if copy:
                line += f" ({bw / copy:.0%} of copy)"
            cpu = groups.get(("cpu", prec, n))
            if cpu:
                line += f", speedup vs 1 CPU core {per_outer(cpu) / t:.1f}x"
            split = {p: statistics.median(float(r[p]) / float(r["t_total"]) for r in rows)
                     for p in ("t_sweep", "t_halo", "t_reduce", "t_h2d", "t_d2h")}
            line += " | " + ", ".join(f"{p[2:]} {v:.0%}" for p, v in split.items())
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
