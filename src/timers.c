/* Feature macros for clock_gettime, gethostname, gmtime_r and getpid under -std=c11. */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include "timers.h"

wtime_t wtime_now(void)
{
#ifdef USE_MPI
    return MPI_Wtime();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (wtime_t)ts.tv_sec + (wtime_t)ts.tv_nsec / (wtime_t)1000000000;
#endif
}

static void cpu_model(char *buf, size_t len)
{
    snprintf(buf, len, "unknown");
#if defined(__APPLE__)
    size_t n = len;
    if (sysctlbyname("machdep.cpu.brand_string", buf, &n, NULL, 0) != 0)
        snprintf(buf, len, "unknown");
#else
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "model name", 10) == 0) {
            char *v = strchr(line, ':');
            if (v) {
                v += 1 + (v[1] == ' ');
                v[strcspn(v, "\n")] = '\0';
                snprintf(buf, len, "%s", v);
            }
            break;
        }
    }
    fclose(f);
#endif
}

/* Commas would break the CSV row; no field here is quoted. */
static void strip_commas(char *s)
{
    for (; *s; ++s)
        if (*s == ',') *s = ';';
}

void runinfo_fill(RunRecord *r)
{
    static int counter = 0;
    time_t now = time(NULL);
    struct tm tm;
    gmtime_r(&now, &tm);
    strftime(r->date_utc, sizeof r->date_utc, "%Y-%m-%dT%H:%M:%SZ", &tm);
    char stamp[32];
    strftime(stamp, sizeof stamp, "%Y%m%dT%H%M%SZ", &tm);
    snprintf(r->run_id, sizeof r->run_id, "%s_%ld_%d", stamp, (long)getpid(), ++counter);

    if (gethostname(r->node_name, sizeof r->node_name) != 0)
        snprintf(r->node_name, sizeof r->node_name, "unknown");
    r->node_name[sizeof r->node_name - 1] = '\0';
    cpu_model(r->cpu_model, sizeof r->cpu_model);
    strip_commas(r->node_name);
    strip_commas(r->cpu_model);

    const char *nn = getenv("SLURM_JOB_NUM_NODES");
    r->nodes = nn ? atoi(nn) : 1;
#ifdef _OPENMP
    r->omp_threads = omp_get_max_threads();
#else
    r->omp_threads = 1;
#endif
}

int csv_append(const char *path, const RunRecord *r)
{
    FILE *f = fopen(path, "a");
    if (!f) return 1;
    /* In append mode glibc may report position 0 for a non-empty file until the
     * first write, so look at the real end before deciding on the header. */
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "run_id,date_utc,git_commit,build_flags_hash,case,precision_config,device,"
                   "nodes,mpi_ranks,omp_threads,node_name,cpu_model,gpu_model,"
                   "nx,ny,nz,groups,omega,tol_k,tol_src,outer_iters,inner_sweeps,k_eff,"
                   "t_total,t_per_outer,t_sweep,t_halo,t_reduce,t_h2d,t_d2h,"
                   "bytes_per_sweep,halo_bytes,repeat_idx,hit_cap,stalled_stop\n");
    fprintf(f, "%s,%s,%s,%s,%s,%s,%s,%d,%d,%d,%s,%s,%s,%d,%d,%d,%d,%.17g,%.3e,%.3e,%d,%ld,%.17g,"
               "%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%zu,%zu,%d,%d,%d\n",
            r->run_id, r->date_utc, r->git_commit, r->build_flags_hash, r->case_name,
            r->precision_config, r->device, r->nodes, r->mpi_ranks, r->omp_threads,
            r->node_name, r->cpu_model, r->gpu_model, r->nx, r->ny, r->nz, r->groups,
            (double)r->omega, (double)r->tol_k, (double)r->tol_src,
            r->outer_iters, r->inner_sweeps, (double)r->k_eff,
            r->t.total, r->outer_iters > 0 ? r->t.total / r->outer_iters : (wtime_t)0,
            r->t.sweep, r->t.halo, r->t.reduce, r->t.h2d, r->t.d2h,
            r->bytes_per_sweep, r->halo_bytes, r->repeat_idx, r->hit_cap, r->stalled_stop);
    return fclose(f) != 0;
}
