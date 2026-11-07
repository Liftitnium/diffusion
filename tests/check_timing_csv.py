#!/usr/bin/env python3
"""Stage 2 check: every row of a results CSV is complete and its phase times
add up to t_total within 2%. Usage: check_timing_csv.py file.csv"""
import csv
import sys

# The schema from docs/BUILD.md, plus hit_cap (stage 2) and stalled_stop (stage 5).
SCHEMA = ("run_id date_utc git_commit build_flags_hash case precision_config device "
          "nodes mpi_ranks omp_threads node_name cpu_model gpu_model nx ny nz groups "
          "omega tol_k tol_src outer_iters inner_sweeps k_eff t_total t_per_outer "
          "t_sweep t_halo t_reduce t_h2d t_d2h bytes_per_sweep halo_bytes repeat_idx "
          "hit_cap stalled_stop").split()
PHASES = ("t_sweep", "t_halo", "t_reduce", "t_h2d", "t_d2h")
TOL = 0.02


def main(path):
    failures = 0
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in SCHEMA if c not in (reader.fieldnames or [])]
        if missing:
            print(f"FAIL csv columns: missing {missing}")
            return 1
        rows = list(reader)
    if not rows:
        print(f"FAIL csv rows: {path} has a header but no rows")
        return 1

    for row in rows:
        rid = row["run_id"]
        empty = [c for c in SCHEMA if row[c] == ""]
        if empty:
            print(f"FAIL row complete, {rid}: empty fields {empty}")
            failures += 1
        else:
            print(f"PASS row complete, {rid}: all {len(SCHEMA)} fields present")

        total = float(row["t_total"])
        parts = sum(float(row[p]) for p in PHASES)
        rel = abs(parts - total) / total if total > 0 else float("inf")
        ok = rel < TOL
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'} phase sum, {rid}: "
              f"sweep+halo+reduce+h2d+d2h={parts:.6f} s total={total:.6f} s "
              f"rel diff={rel:.2e} tol={TOL:.0e} "
              f"(sweep {float(row['t_sweep'])/total:.1%}, halo {float(row['t_halo'])/total:.1%}, "
              f"reduce {float(row['t_reduce'])/total:.1%})")
        if row["hit_cap"] != "0":
            print(f"WARN {rid}: iteration cap was hit; k is not converged")
        if row["stalled_stop"] != "0":
            print(f"WARN {rid}: stopped with dk exactly 0 (k criterion met by stagnation)")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
