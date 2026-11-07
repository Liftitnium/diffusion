/* Wall-clock timers, run information and the one-row-per-run CSV writer.
 * The CSV columns follow the schema in docs/BUILD.md, plus hit_cap and
 * stalled_stop at the end. */
#ifndef TIMERS_H
#define TIMERS_H

#include <stddef.h>
#include "precision.h"

typedef struct {
    wtime_t total;   /* the whole solve */
    wtime_t sweep;   /* red-black half-sweeps */
    wtime_t halo;    /* ghost refresh: physical boundary now, MPI exchange from stage 7 */
    wtime_t reduce;  /* fission-source sums, normalization, convergence norms */
    wtime_t h2d;     /* host-to-device copies (GPU runs, stage 5) */
    wtime_t d2h;     /* device-to-host copies */
} PhaseTimes;

/* MPI_Wtime in MPI builds, a monotonic clock otherwise. */
wtime_t wtime_now(void);

typedef struct {
    char    run_id[64];
    char    date_utc[32];
    const char *git_commit;
    const char *build_flags_hash;
    const char *case_name;
    const char *precision_config;
    const char *device;
    int     nodes, mpi_ranks, omp_threads;
    char    node_name[128];
    char    cpu_model[128];
    const char *gpu_model;
    int     nx, ny, nz, groups;
    real    omega;
    accum_t tol_k, tol_src;
    int     outer_iters;
    long    inner_sweeps;
    accum_t k_eff;
    PhaseTimes t;
    size_t  bytes_per_sweep, halo_bytes;
    int     repeat_idx;
    int     hit_cap;
    int     stalled_stop;
} RunRecord;

/* Fill the fields that describe the machine and the moment: run_id, date_utc,
 * node_name, cpu_model, and nodes / omp_threads from the environment. */
void runinfo_fill(RunRecord *r);

/* Append one row, writing the header first if the file is new or empty.
 * Returns 0 on success. */
int csv_append(const char *path, const RunRecord *r);

#endif
