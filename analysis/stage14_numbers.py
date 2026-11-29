#!/usr/bin/env python3
"""Stage 14: extract every number cited in docs/REPORT.md from the raw CSVs.

Usage: python3 analysis/stage14_numbers.py [results_dir]

Standard library only. Prints labeled values to stdout so the report
can be verified against the data at any time. No files are written."""
import csv
import math
import os
import statistics
import sys

RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")


def load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        print(f"  WARNING: {name} not found", file=sys.stderr)
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def med(rows, col):
    return statistics.median(float(r[col]) for r in rows)


def pcm(k, kref):
    return (1.0 / kref - 1.0 / k) * 1e5


# ── Precision (stage 4) ────────────────────────────────────────────────────

def stage4():
    print("=== Precision (stage 4) ===")
    rows_A    = load("stage4_A.csv")
    rows_Aref = load("stage4_Aref.csv")
    rows_B    = load("stage4_B.csv")
    rows_C    = load("stage4_C.csv")
    if not (rows_A and rows_Aref and rows_B and rows_C):
        print("  (incomplete data)")
        return

    def mesh_rows(rows):
        d = {}
        for r in rows:
            if r["nx"] == r["ny"] == r["nz"] and r["groups"] == "1":
                n = int(r["nx"])
                d.setdefault(n, []).append(r)
        return d

    mA, mAr, mB, mC = (mesh_rows(x) for x in [rows_A, rows_Aref, rows_B, rows_C])
    meshes = sorted(set(mA) & set(mAr) & set(mB) & set(mC))
    for n in meshes:
        kA  = med(mA[n],  "k_eff")
        kAr = med(mAr[n], "k_eff")
        kB  = med(mB[n],  "k_eff")
        kC  = med(mC[n],  "k_eff")
        err_stop = pcm(kA, kAr)   # stopping-rule error (A vs tight Aref)
        err_B    = pcm(kB, kA)    # FP32 roundoff, FP32 accum (B vs A, same stopping rule)
        err_C    = pcm(kC, kA)    # FP32 roundoff, FP64 accum (C vs A, same stopping rule)
        print(f"  {n:3d}^3: stop_err={err_stop:+.1f} pcm  B_roundoff={err_B:+.1f} pcm  C_roundoff={err_C:+.1f} pcm")
    print()


# ── GPU speedup vs 1 CPU core (stage 5) ────────────────────────────────────

def stage5():
    print("=== GPU vs 1 CPU core (stage 5) ===")
    rows = load("stage5.csv")
    if not rows:
        return
    gpu  = {}
    cpu1 = {}
    for r in rows:
        n = int(r["nx"])
        if r["nx"] == r["ny"] == r["nz"] and r["groups"] == "1" and int(r["mpi_ranks"]) == 1:
            if r["device"] == "gpu":
                gpu.setdefault(n, []).append(r)
            elif r["device"] == "cpu" and int(r["omp_threads"]) == 1:
                cpu1.setdefault(n, []).append(r)
    for n in sorted(set(gpu) & set(cpu1)):
        t_gpu = med(gpu[n], "t_per_outer")
        t_cpu = med(cpu1[n], "t_per_outer")
        spdup = t_cpu / t_gpu
        bw_pct = statistics.median(
            float(r["t_sweep"]) / float(r["t_total"]) * 100 for r in gpu[n]
        )
        print(f"  {n:3d}^3: GPU {t_gpu*1e3:.3f} ms  CPU {t_cpu*1e3:.3f} ms  speedup={spdup:.1f}x  sweep%={bw_pct:.0f}%")
    print()


# ── OpenMP scaling (stage 6) ───────────────────────────────────────────────

def stage6():
    print("=== OpenMP scaling (stage 6) ===")
    rows = load("stage6.csv")
    if not rows:
        return
    r128 = [r for r in rows if int(r["nx"]) == 128 and r["nx"] == r["ny"] == r["nz"]
            and int(r["mpi_ranks"]) == 1 and r["device"] == "cpu"]
    by_t = {}
    for r in r128:
        by_t.setdefault(int(r["omp_threads"]), []).append(r)
    t1 = med(by_t.get(1, []), "t_per_outer") if 1 in by_t else None
    for t in sorted(by_t):
        tm = med(by_t[t], "t_per_outer")
        s  = (t1 / tm) if t1 else float("nan")
        halo_pct = statistics.median(
            float(r["t_halo"]) / float(r["t_total"]) * 100 for r in by_t[t]
        )
        print(f"  {t:2d} threads: {tm*1e3:.2f} ms/outer  S={s:.2f}x  halo={halo_pct:.0f}%")
    print()


# ── MPI strong scaling (stage 9) ──────────────────────────────────────────

def stage9_strong():
    print("=== MPI strong scaling (stage 9) ===")
    rows1 = load("stage9_strong.csv")
    rows2 = load("stage9_strong_2node.csv")
    if not rows1:
        return
    by_r = {}
    for r in rows1:
        by_r.setdefault(int(r["mpi_ranks"]), []).append(r)
    t1 = med(by_r.get(1, []), "t_per_outer") if 1 in by_r else None
    print("  One node (128^3):")
    for ranks in sorted(by_r):
        tm = med(by_r[ranks], "t_per_outer")
        s  = (t1 / tm) if t1 else float("nan")
        eff = s / ranks * 100
        halo_pct = statistics.median(
            float(r["t_halo"]) / float(r["t_total"]) * 100 for r in by_r[ranks]
        )
        red_pct = statistics.median(
            float(r["t_reduce"]) / float(r["t_total"]) * 100 for r in by_r[ranks]
        )
        print(f"    {ranks:2d} ranks: {tm*1e3:.2f} ms  S={s:.2f}  E={eff:.0f}%  halo={halo_pct:.0f}%  reduce={red_pct:.0f}%")
    if rows2:
        by_r2 = {}
        for r in rows2:
            by_r2.setdefault(int(r["mpi_ranks"]), []).append(r)
        print("  Two nodes (128^3):")
        for ranks in sorted(by_r2):
            tm2 = med(by_r2[ranks], "t_per_outer")
            tm1 = med(by_r.get(ranks, []), "t_per_outer") if ranks in by_r else None
            ratio = (tm2 / tm1) if tm1 else float("nan")
            halo_pct = statistics.median(
                float(r["t_halo"]) / float(r["t_total"]) * 100 for r in by_r2[ranks]
            )
            print(f"    {ranks:2d} ranks: {tm2*1e3:.2f} ms  {ratio:.1f}x slower than 1-node  halo={halo_pct:.0f}%")
    print()


# ── MPI weak scaling (stage 9) ────────────────────────────────────────────

def stage9_weak():
    print("=== MPI weak scaling (stage 9) ===")
    rows = load("stage9_weak.csv")
    if not rows:
        return
    by_r = {}
    for r in rows:
        by_r.setdefault(int(r["mpi_ranks"]), []).append(r)
    t1 = med(by_r.get(1, []), "t_per_outer") if 1 in by_r else None
    for ranks in sorted(by_r):
        tm = med(by_r[ranks], "t_per_outer")
        eff = (t1 / tm) * 100 if t1 else float("nan")
        halo_pct = statistics.median(
            float(r["t_halo"]) / float(r["t_total"]) * 100 for r in by_r[ranks]
        )
        sweep_ms = statistics.median(float(r["t_sweep"]) for r in by_r[ranks]) * 1e3
        print(f"  {ranks:2d} ranks (nz={int(by_r[ranks][0]['nz'])}): {tm*1e3:.2f} ms/outer  E={eff:.0f}%  sweep={sweep_ms:.2f} ms  halo={halo_pct:.0f}%")
    print()


# ── Hybrid ranks x threads (stage 9) ──────────────────────────────────────

def stage9_hybrid():
    print("=== Hybrid ranks x threads (stage 9) ===")
    rows = load("stage9_hybrid.csv")
    if not rows:
        return
    by_rt = {}
    for r in rows:
        key = (int(r["mpi_ranks"]), int(r["omp_threads"]))
        by_rt.setdefault(key, []).append(r)
    for (ranks, threads) in sorted(by_rt):
        g = by_rt[(ranks, threads)]
        tm = statistics.median(float(r["t_total"]) for r in g)
        halo_pct = statistics.median(
            float(r["t_halo"]) / float(r["t_total"]) * 100 for r in g
        )
        print(f"  {ranks:2d}r x {threads:2d}t: {tm:.3f} s total  halo={halo_pct:.0f}%")
    print()


# ── GPU vs 32 CPU cores (stage 9) ─────────────────────────────────────────

def stage9_gpu():
    print("=== GPU vs 32 CPU cores (stage 9) ===")
    gpu_rows  = load("stage9_gpu.csv")
    cpu_rows  = load("stage9_cpu256.csv")
    strong    = load("stage9_strong.csv")
    if not gpu_rows:
        return

    gpu_by_n = {}
    for r in gpu_rows:
        gpu_by_n.setdefault(int(r["nx"]), []).append(r)

    # 128^3 CPU is in stage9_strong (32 ranks, converged)
    cpu128 = [r for r in strong if int(r["nx"]) == 128 and int(r["mpi_ranks"]) == 32]

    pairs = []
    if 128 in gpu_by_n and cpu128:
        pairs.append((128, gpu_by_n[128], cpu128, "converged"))
    if 256 in gpu_by_n and cpu_rows:
        pairs.append((256, gpu_by_n[256], cpu_rows, "300 outers"))

    for (n, gpu, cpu, label) in pairs:
        tg = statistics.median(float(r["t_total"]) for r in gpu)
        tc = statistics.median(float(r["t_total"]) for r in cpu)
        spdup = tc / tg
        sw_g  = statistics.median(float(r["t_sweep"]) / float(r["outer_iters"]) for r in gpu) * 1e3
        sw_c  = statistics.median(float(r["t_sweep"]) / float(r["outer_iters"]) for r in cpu) * 1e3
        xfr_pct = statistics.median(
            (float(r["t_h2d"]) + float(r["t_d2h"])) / float(r["t_total"]) * 100 for r in gpu
        )
        print(f"  {n:3d}^3 ({label}):")
        print(f"    GPU total={tg:.3f} s  CPU(32r) total={tc:.3f} s  speedup={spdup:.1f}x")
        print(f"    sweep: GPU {sw_g:.3f} ms/outer  CPU {sw_c:.3f} ms/outer  ({sw_c/sw_g:.1f}x)")
        print(f"    GPU transfers={xfr_pct:.1f}% of total")
    print()


if __name__ == "__main__":
    stage4()
    stage5()
    stage6()
    stage9_strong()
    stage9_weak()
    stage9_hybrid()
    stage9_gpu()
