/* Stage 7 tests: the slab-decomposed solver on P ranks (srun -n P) against the
 * same solver on one rank without MPI calls (the serial code, which make test
 * checks against the oracle), run on rank 0. Built only with MPI=1. */
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/comm.h"
#include "../src/solver.h"

static int rank, nranks, failures = 0;

typedef struct {
    double k;
    store_t *phi;        /* rank 0: the whole mesh, laid out as a one-rank grid */
    Grid global;
    SolverResult res;
} Run;

/* One solve; split = 1 decomposes over all ranks, split = 0 solves the whole
 * mesh on this rank alone (no MPI calls). tol 0 means exactly max_outer outers. */
static Run solve(int split, const Problem *pb, double lx, double ly, double lz,
                 int nx, int ny, int nz, int max_outer, double tol_k, double tol_src)
{
    Run r;
    grid_init(&r.global, nx, ny, nz, pb->ng, (real)lx, (real)ly, (real)lz);
    Grid g = r.global;
    if (split && grid_split_k(&g, rank, nranks)) {
        if (rank == 0) printf("FAIL cannot split nz=%d over %d ranks\n", nz, nranks);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    SolverOpts opt = { R(1.0), 5, max_outer, (accum_t)tol_k, (accum_t)tol_src };
    store_t *phi = grid_alloc(&g);
    if (!phi || power_iteration(&g, pb, &opt, phi, &r.res)) {
        printf("FAIL rank %d out of memory\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    r.k = (double)r.res.k;
    if (split) {
        r.phi = rank == 0 ? grid_alloc(&r.global) : NULL;
        gather_flux(&g, phi, r.phi);
        free(phi);
    } else {
        r.phi = phi;
    }
    return r;
}

#if !defined(USE_FP32)
/* Largest |a - b| over planes 1..nz (interior and x/y ghosts), relative to the largest |a|. */
static double flux_diff(const Run *a, const Run *b)
{
    const Grid *G = &a->global;
    double dmax = 0, amax = 0;
    for (int g = 0; g < G->ng; ++g)
        for (size_t m = G->stride_k; m < ((size_t)G->nz + 1) * G->stride_k; ++m) {
            size_t c = (size_t)g * G->ngrid + m;
            double d = fabs((double)a->phi[c] - (double)b->phi[c]), v = fabs((double)a->phi[c]);
            if (d > dmax) dmax = d;
            if (v > amax) amax = v;
        }
    return amax > 0 ? dmax / amax : dmax;
}

static void check(const char *name, double got, double tol)
{
    int ok = got < tol;
    printf("%s %s: relerr=%.2e tol=%.0e\n", ok ? "PASS" : "FAIL", name, got, tol);
    if (!ok) ++failures;
}

static void report(const char *who, const Run *r, const Problem *pb, int nx, int ny, int nz, double tol_k)
{
    printf("     %s, %d-group %dx%dx%d: k=%.17g outer=%d%s\n", who, pb->ng, nx, ny, nz, r->k,
           r->res.outer_iters, r->res.hit_cap ? (tol_k > 0 ? " CAP HIT" : " (fixed count)") : "");
    if (r->res.hit_cap && tol_k > 0) {
        printf("FAIL iteration cap hit; result is not converged\n");
        ++failures;
    }
}

/* P ranks against one rank on one case. */
static void versus_serial(const char *label, const Problem *pb, double lx, double ly, double lz,
                          int nx, int ny, int nz, int max_outer, double tol_k, double tol_src)
{
    Run d = solve(1, pb, lx, ly, lz, nx, ny, nz, max_outer, tol_k, tol_src);
    if (rank != 0) return;
    Run s = solve(0, pb, lx, ly, lz, nx, ny, nz, max_outer, tol_k, tol_src);
    char who[64], name[160];
    snprintf(who, sizeof who, "%d rank(s)", nranks);
    report(who, &d, pb, nx, ny, nz, tol_k);
    report("serial  ", &s, pb, nx, ny, nz, tol_k);
    snprintf(name, sizeof name, "%d ranks vs serial k, %s", nranks, label);
    check(name, fabs(d.k - s.k) / fabs(s.k), 1e-12);
    snprintf(name, sizeof name, "%d ranks vs serial flux (max diff / max flux), %s", nranks, label);
    check(name, flux_diff(&s, &d), 1e-10);
    if (d.res.outer_iters != s.res.outer_iters) {
        printf("FAIL outer iterations differ, %s: serial %d, %d ranks %d\n", label,
               s.res.outer_iters, nranks, d.res.outer_iters);
        ++failures;
    }
    int same_flux = 1;
    for (int g = 0; g < s.global.ng; ++g)
        same_flux &= !memcmp(s.phi + (size_t)g * s.global.ngrid + s.global.stride_k,
                             d.phi + (size_t)g * s.global.ngrid + s.global.stride_k,
                             (size_t)s.global.nz * s.global.stride_k * sizeof(store_t));
    printf("     bit-identical to serial: k %s, flux %s\n", d.k == s.k ? "yes" : "no",
           same_flux ? "yes" : "no");
    free(d.phi);
    free(s.phi);
}
#endif

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    Problem p2 = { 0 };
    p2.ng = 2;
    p2.D[0] = R(1.5);         p2.D[1] = R(0.4);
    p2.sig_r[0] = R(0.030);   p2.sig_r[1] = R(0.080);
    p2.nusig_f[0] = R(0.005); p2.nusig_f[1] = R(0.135);
    p2.chi[0] = R(1.0);       p2.chi[1] = R(0.0);
    p2.sig_s[0][1] = R(0.020);

    if (rank == 0) printf("== stage 7: %d rank(s)\n", nranks);
#if !defined(USE_FP32)
    Problem p1 = { 0 };
    p1.ng = 1;
    p1.D[0] = R(1.2);  p1.sig_r[0] = R(0.020);  p1.nusig_f[0] = R(0.022);  p1.chi[0] = R(1.0);
    /* 64 planes: even slabs for 1, 2, 4, 8 ranks. 23 planes: uneven for 2, 4, 8.
     * 8 planes: one plane per rank at 8 ranks. */
    versus_serial("1-group 64^3, 50 outer", &p1, 100, 100, 100, 64, 64, 64, 50, 0, 0);
    versus_serial("2-group 17x19x23 converged", &p2, 80, 100, 120, 17, 19, 23, 200000, 1e-12, 1e-10);
    versus_serial("1-group 16x16x8 converged", &p1, 100, 100, 50, 16, 16, 8, 200000, 1e-12, 1e-10);
#else
    if (rank == 0) printf("SKIP ranks vs serial: tolerances are defined for FP64 only (stage 7)\n");
#endif

    /* Two identical decomposed runs, bit for bit. */
    Run a = solve(1, &p2, 100, 100, 100, 32, 32, 32, 40, 0, 0);
    Run b = solve(1, &p2, 100, 100, 100, 32, 32, 32, 40, 0, 0);
    if (rank == 0) {
        int same = a.k == b.k
                && !memcmp(a.phi, b.phi, (size_t)a.global.ng * a.global.ngrid * sizeof(store_t));
        printf("%s determinism, 2-group 32^3, 40 outer, %d ranks: k=%.17g, %s\n",
               same ? "PASS" : "FAIL", nranks, a.k, same ? "k and flux identical" : "runs differ");
        failures += !same;
        printf("== %s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    }
    free(a.phi);
    free(b.phi);
    MPI_Bcast(&failures, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return failures ? 1 : 0;
}
