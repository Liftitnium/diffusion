/* Stage 8 tests: the GPU solver on P ranks (one GPU each, or all sharing one)
 * against the single-GPU solve and the serial CPU solve, both run on rank 0.
 * Built only with MPI=1 GPU=1; run with srun -n P. */
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/comm.h"
#include "../src/gpu.h"

static int rank, nranks, failures = 0;

typedef struct {
    double k;
    store_t *phi;        /* rank 0: the whole mesh, laid out as a one-rank grid */
    Grid global;
    SolverResult res;
} Run;

/* mode 0: GPU over all ranks; 1: GPU on this rank alone; 2: CPU on this rank alone.
 * tol 0 means exactly max_outer outer iterations. */
static Run solve(int mode, const Problem *pb, double lx, double ly, double lz,
                 int nx, int ny, int nz, int max_outer, double tol_k, double tol_src)
{
    Run r;
    grid_init(&r.global, nx, ny, nz, pb->ng, (real)lx, (real)ly, (real)lz);
    Grid g = r.global;
    if (mode == 0 && grid_split_k(&g, rank, nranks)) {
        if (rank == 0) printf("FAIL cannot split nz=%d over %d ranks\n", nz, nranks);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    SolverOpts opt = { R(1.0), 5, max_outer, (accum_t)tol_k, (accum_t)tol_src };
    store_t *phi = grid_alloc(&g);
    if (!phi || (mode == 2 ? power_iteration(&g, pb, &opt, phi, &r.res)
                           : power_iteration_gpu(&g, pb, &opt, phi, &r.res))) {
        printf("FAIL rank %d out of memory\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    r.k = (double)r.res.k;
    if (mode == 0) {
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

static void compare(const char *what, const char *label, const Run *ref, const Run *d)
{
    char name[200];
    snprintf(name, sizeof name, "%d-rank GPU vs %s k, %s", nranks, what, label);
    double rk = fabs(d->k - ref->k) / fabs(ref->k), rf = flux_diff(ref, d);
    printf("%s %s: relerr=%.2e tol=1e-12\n", rk < 1e-12 ? "PASS" : "FAIL", name, rk);
    snprintf(name, sizeof name, "%d-rank GPU vs %s flux (max diff / max flux), %s", nranks, what, label);
    printf("%s %s: relerr=%.2e tol=1e-10\n", rf < 1e-10 ? "PASS" : "FAIL", name, rf);
    failures += !(rk < 1e-12) + !(rf < 1e-10);
    if (d->res.outer_iters != ref->res.outer_iters) {
        printf("FAIL outer iterations differ, %s: %s %d, %d-rank GPU %d\n", label, what,
               ref->res.outer_iters, nranks, d->res.outer_iters);
        ++failures;
    }
}

/* P-rank GPU against one-rank GPU and serial CPU on one case. */
static void versus_single(const char *label, const Problem *pb, double lx, double ly, double lz,
                          int nx, int ny, int nz, int max_outer, double tol_k, double tol_src)
{
    Run d = solve(0, pb, lx, ly, lz, nx, ny, nz, max_outer, tol_k, tol_src);
    if (rank != 0) return;
    Run g1 = solve(1, pb, lx, ly, lz, nx, ny, nz, max_outer, tol_k, tol_src);
    Run c = solve(2, pb, lx, ly, lz, nx, ny, nz, max_outer, tol_k, tol_src);
    printf("     %d-rank GPU k=%.17g outer=%d | 1-rank GPU k=%.17g | CPU k=%.17g outer=%d%s\n",
           nranks, d.k, d.res.outer_iters, g1.k, c.k, c.res.outer_iters,
           d.res.hit_cap ? (tol_k > 0 ? " CAP HIT" : " (fixed count)") : "");
    if (d.res.hit_cap && tol_k > 0) {
        printf("FAIL iteration cap hit; result is not converged\n");
        ++failures;
    }
    compare("1-rank GPU", label, &g1, &d);
    compare("CPU", label, &c, &d);
    free(d.phi);
    free(g1.phi);
    free(c.phi);
}
#endif

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    char name[256];
    if (gpu_init(name, sizeof name)) {
        printf("FAIL rank %d: no CUDA device visible\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (rank == 0) printf("== stage 8: %d rank(s), device %s\n", nranks, name);

    Problem p2 = { 0 };
    p2.ng = 2;
    p2.D[0] = R(1.5);         p2.D[1] = R(0.4);
    p2.sig_r[0] = R(0.030);   p2.sig_r[1] = R(0.080);
    p2.nusig_f[0] = R(0.005); p2.nusig_f[1] = R(0.135);
    p2.chi[0] = R(1.0);       p2.chi[1] = R(0.0);
    p2.sig_s[0][1] = R(0.020);
#if !defined(USE_FP32)
    Problem p1 = { 0 };
    p1.ng = 1;
    p1.D[0] = R(1.2);  p1.sig_r[0] = R(0.020);  p1.nusig_f[0] = R(0.022);  p1.chi[0] = R(1.0);
    versus_single("1-group 64^3, 50 outer", &p1, 100, 100, 100, 64, 64, 64, 50, 0, 0);
    versus_single("2-group 17x19x23 converged", &p2, 80, 100, 120, 17, 19, 23, 200000, 1e-12, 1e-10);
#else
    if (rank == 0) printf("SKIP GPU ranks vs single: tolerances are defined for FP64 only\n");
#endif

    Run a = solve(0, &p2, 100, 100, 100, 32, 32, 32, 40, 0, 0);
    Run b = solve(0, &p2, 100, 100, 100, 32, 32, 32, 40, 0, 0);
    if (rank == 0) {
        int same = a.k == b.k
                && !memcmp(a.phi, b.phi, (size_t)a.global.ng * a.global.ngrid * sizeof(store_t));
        printf("%s determinism, 2-group 32^3, 40 outer, %d-rank GPU: k=%.17g, %s\n",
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
