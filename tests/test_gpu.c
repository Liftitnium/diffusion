/* Stage 5 tests: the GPU solver against the CPU solver (the CPU code in this
 * build, which make test checks against the frozen oracle), and against itself.
 * Built only with GPU=1, run inside a GPU job. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/gpu.h"

static int failures = 0;

/* Illustrative data as in tests/test_box.c: one group, and two groups (fast 1, thermal 2). */
#if !defined(USE_FP32)
static Problem one_group(void)
{
    Problem pb = { 0 };
    pb.ng = 1;
    pb.D[0] = R(1.2);  pb.sig_r[0] = R(0.020);  pb.nusig_f[0] = R(0.022);  pb.chi[0] = R(1.0);
    return pb;
}

#endif

static Problem two_group(void)
{
    Problem pb = { 0 };
    pb.ng = 2;
    pb.D[0] = R(1.5);        pb.D[1] = R(0.4);
    pb.sig_r[0] = R(0.030);  pb.sig_r[1] = R(0.080);
    pb.nusig_f[0] = R(0.005); pb.nusig_f[1] = R(0.135);
    pb.chi[0] = R(1.0);      pb.chi[1] = R(0.0);
    pb.sig_s[0][1] = R(0.020);
    return pb;
}

typedef struct {
    double k;
    store_t *phi;
    SolverResult res;
} Run;

/* One solve; max_outer with tol 0 means "exactly this many outer iterations". */
static Run run(int gpu, const Problem *pb, double lx, double ly, double lz,
               int nx, int ny, int nz, int max_outer, double tol_k, double tol_src)
{
    Grid g;
    grid_init(&g, nx, ny, nz, pb->ng, (real)lx, (real)ly, (real)lz);
    SolverOpts opt = { R(1.0), 5, max_outer, (accum_t)tol_k, (accum_t)tol_src };
    Run r;
    r.phi = grid_alloc(&g);
    if (!r.phi || (gpu ? power_iteration_gpu(&g, pb, &opt, r.phi, &r.res)
                       : power_iteration(&g, pb, &opt, r.phi, &r.res))) {
        printf("FAIL out of memory at %d x %d x %d\n", nx, ny, nz);
        exit(1);
    }
    r.k = (double)r.res.k;
    printf("     %s %d-group %dx%dx%d: k=%.17g outer=%d%s t_total=%.3f s\n", gpu ? "gpu" : "cpu",
           pb->ng, nx, ny, nz, r.k, r.res.outer_iters,
           r.res.hit_cap ? (tol_k > 0 ? " CAP HIT" : " (fixed count)") : "",
           (double)r.res.t.total);
    if (r.res.hit_cap && tol_k > 0) {
        printf("FAIL iteration cap hit; result is not converged\n");
        ++failures;
    }
    return r;
}

#if !defined(USE_FP32)
/* Largest |a - b| over every cell, relative to the largest |a|. */
static double flux_diff(const store_t *a, const store_t *b, size_t n)
{
    double dmax = 0, amax = 0;
    for (size_t m = 0; m < n; ++m) {
        double d = fabs((double)a[m] - (double)b[m]), v = fabs((double)a[m]);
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

/* GPU against CPU on one case: k and the whole flux array. */
static void versus_cpu(const char *label, const Problem *pb, double lx, double ly, double lz,
                       int nx, int ny, int nz, int max_outer, double tol_k, double tol_src)
{
    Run c = run(0, pb, lx, ly, lz, nx, ny, nz, max_outer, tol_k, tol_src);
    Run g = run(1, pb, lx, ly, lz, nx, ny, nz, max_outer, tol_k, tol_src);
    size_t n = (size_t)pb->ng * ((size_t)nx + 2) * ((size_t)ny + 2) * ((size_t)nz + 2);
    char name[160];
    snprintf(name, sizeof name, "gpu vs cpu k, %s", label);
    check(name, fabs(g.k - c.k) / fabs(c.k), 1e-12);
    snprintf(name, sizeof name, "gpu vs cpu flux (max diff / max flux), %s", label);
    check(name, flux_diff(c.phi, g.phi, n), 1e-10);
    if (g.res.outer_iters != c.res.outer_iters) {
        printf("FAIL outer iterations differ, %s: cpu %d gpu %d\n", label,
               c.res.outer_iters, g.res.outer_iters);
        ++failures;
    }
    printf("     bit-identical: k %s, flux %s\n", g.k == c.k ? "yes" : "no",
           memcmp(c.phi, g.phi, n * sizeof(store_t)) ? "no" : "yes");
    free(c.phi);
    free(g.phi);
}
#endif

int main(void)
{
    char name[256];
    if (gpu_init(name, sizeof name)) {
        printf("FAIL no CUDA device visible\n");
        return 1;
    }
    printf("== device: %s, store_t %zu bytes, accum_t %zu bytes\n", name,
           sizeof(store_t), sizeof(accum_t));
    printf("INFO copy-kernel bandwidth: %.1f GB/s (2^26 values, 20 copies)\n",
           gpu_copy_bandwidth((size_t)1 << 26, 20));

    const Problem p2 = two_group();

#if !defined(USE_FP32)
    const Problem p1 = one_group();
    printf("== stage 5: GPU vs CPU after the same number of outer iterations\n");
    versus_cpu("1-group 64^3, 50 outer", &p1, 100, 100, 100, 64, 64, 64, 50, 0, 0);
    versus_cpu("2-group 32x40x48, 30 outer", &p2, 80, 100, 120, 32, 40, 48, 30, 0, 0);
    printf("== stage 5: GPU vs CPU converged (tol_k 1e-12)\n");
    versus_cpu("1-group 16x20x24 converged", &p1, 80, 100, 120, 16, 20, 24, 200000, 1e-12, 1e-10);
    versus_cpu("2-group 16^3 converged", &p2, 100, 100, 100, 16, 16, 16, 200000, 1e-12, 1e-10);
#else
    printf("SKIP GPU vs CPU comparison: tolerances are defined for FP64 only (stage 5)\n");
#endif

    printf("== stage 5: two identical GPU runs, bit for bit\n");
    Run a = run(1, &p2, 100, 100, 100, 64, 64, 64, 40, 0, 0);
    Run b = run(1, &p2, 100, 100, 100, 64, 64, 64, 40, 0, 0);
    size_t n = (size_t)p2.ng * 66 * 66 * 66;
    int same = memcmp(&a.res.k, &b.res.k, sizeof a.res.k) == 0
            && memcmp(a.phi, b.phi, n * sizeof(store_t)) == 0;
    printf("%s determinism, 2-group 64^3, 40 outer: k %s, flux %s\n", same ? "PASS" : "FAIL",
           a.res.k == b.res.k ? "identical" : "differs",
           memcmp(a.phi, b.phi, n * sizeof(store_t)) ? "differs" : "identical");
    failures += !same;
    free(a.phi);
    free(b.phi);

    printf("== %s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
