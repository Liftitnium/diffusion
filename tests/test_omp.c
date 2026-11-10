/* Stage 6 tests: the OpenMP solver on 1, 2, 3, 4 and 8 threads against itself
 * on one thread (which is the serial code, checked against the oracle by make
 * test), and two runs on 8 threads bit for bit. Built only with OMP=1. */
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/solver.h"

static int failures = 0;

typedef struct {
    double k;
    store_t *phi;
    size_t n;
    SolverResult res;
} Run;

/* One solve on the given number of threads; tol 0 means exactly max_outer outers. */
static Run run(int threads, const Problem *pb, double lx, double ly, double lz,
               int nx, int ny, int nz, int max_outer, double tol_k, double tol_src)
{
    omp_set_num_threads(threads);
    Grid g;
    grid_init(&g, nx, ny, nz, pb->ng, (real)lx, (real)ly, (real)lz);
    SolverOpts opt = { R(1.0), 5, max_outer, (accum_t)tol_k, (accum_t)tol_src };
    Run r;
    r.n = (size_t)pb->ng * g.ngrid;
    r.phi = grid_alloc(&g);
    if (!r.phi || power_iteration(&g, pb, &opt, r.phi, &r.res)) {
        printf("FAIL out of memory at %d x %d x %d\n", nx, ny, nz);
        exit(1);
    }
    r.k = (double)r.res.k;
    printf("     %d thread(s), %d-group %dx%dx%d: k=%.17g outer=%d%s t_total=%.3f s\n", threads,
           pb->ng, nx, ny, nz, r.k, r.res.outer_iters,
           r.res.hit_cap ? (tol_k > 0 ? " CAP HIT" : " (fixed count)") : "",
           (double)r.res.t.total);
    if (r.res.hit_cap && tol_k > 0) {
        printf("FAIL iteration cap hit; result is not converged\n");
        ++failures;
    }
    return r;
}

/* Largest |a - b| over every cell, relative to the largest |a|. */
static double flux_diff(const Run *a, const Run *b)
{
    double dmax = 0, amax = 0;
    for (size_t m = 0; m < a->n; ++m) {
        double d = fabs((double)a->phi[m] - (double)b->phi[m]), v = fabs((double)a->phi[m]);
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

/* Thread counts 2, 3, 4, 8 against one thread on one case. 3 threads split the
 * rows unevenly, which is where an indexing or chunking bug would show. */
static void consistency(const char *label, const Problem *pb, double lx, double ly, double lz,
                        int nx, int ny, int nz, int max_outer, double tol_k, double tol_src)
{
    const int threads[] = { 2, 3, 4, 8 };
    Run one = run(1, pb, lx, ly, lz, nx, ny, nz, max_outer, tol_k, tol_src);
    for (size_t t = 0; t < sizeof threads / sizeof threads[0]; ++t) {
        Run r = run(threads[t], pb, lx, ly, lz, nx, ny, nz, max_outer, tol_k, tol_src);
        char name[160];
        snprintf(name, sizeof name, "%d vs 1 thread k, %s", threads[t], label);
        check(name, fabs(r.k - one.k) / fabs(one.k), 1e-12);
        snprintf(name, sizeof name, "%d vs 1 thread flux (max diff / max flux), %s", threads[t], label);
        check(name, flux_diff(&one, &r), 1e-10);
        if (r.res.outer_iters != one.res.outer_iters) {
            printf("FAIL outer iterations differ, %s: 1 thread %d, %d threads %d\n", label,
                   one.res.outer_iters, threads[t], r.res.outer_iters);
            ++failures;
        }
        printf("     bit-identical to 1 thread: k %s, flux %s\n", r.k == one.k ? "yes" : "no",
               memcmp(one.phi, r.phi, one.n * sizeof(store_t)) ? "no" : "yes");
        free(r.phi);
    }
    free(one.phi);
}

int main(void)
{
    Problem p1 = { 0 }, p2 = { 0 };
    p1.ng = 1;
    p1.D[0] = R(1.2);  p1.sig_r[0] = R(0.020);  p1.nusig_f[0] = R(0.022);  p1.chi[0] = R(1.0);
    p2.ng = 2;
    p2.D[0] = R(1.5);         p2.D[1] = R(0.4);
    p2.sig_r[0] = R(0.030);   p2.sig_r[1] = R(0.080);
    p2.nusig_f[0] = R(0.005); p2.nusig_f[1] = R(0.135);
    p2.chi[0] = R(1.0);       p2.chi[1] = R(0.0);
    p2.sig_s[0][1] = R(0.020);

    printf("== OpenMP: up to %d threads available\n", omp_get_max_threads());
#if !defined(USE_FP32)
    printf("== stage 6: 2, 3, 4, 8 threads vs 1, same outer count\n");
    consistency("1-group 64^3, 50 outer", &p1, 100, 100, 100, 64, 64, 64, 50, 0, 0);
    printf("== stage 6: 2, 3, 4, 8 threads vs 1, converged (tol_k 1e-12), odd mesh\n");
    consistency("2-group 17x19x23 converged", &p2, 80, 100, 120, 17, 19, 23, 200000, 1e-12, 1e-10);
#else
    printf("SKIP thread consistency: tolerances are defined for FP64 only (stage 6)\n");
#endif

    printf("== stage 6: two identical runs on 8 threads, bit for bit\n");
    Run a = run(8, &p2, 100, 100, 100, 64, 64, 64, 40, 0, 0);
    Run b = run(8, &p2, 100, 100, 100, 64, 64, 64, 40, 0, 0);
    int same_k = memcmp(&a.res.k, &b.res.k, sizeof a.res.k) == 0;
    int same_phi = memcmp(a.phi, b.phi, a.n * sizeof(store_t)) == 0;
    printf("%s determinism, 2-group 64^3, 40 outer, 8 threads: k %s, flux %s\n",
           same_k && same_phi ? "PASS" : "FAIL", same_k ? "identical" : "differs",
           same_phi ? "identical" : "differs");
    failures += !(same_k && same_phi);
    free(a.phi);
    free(b.phi);

    printf("== %s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
