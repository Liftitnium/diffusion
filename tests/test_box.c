/* Stage 1 tests: one-group bare box against the analytic formulas in
 * docs/TOPIC.md. The reference values are computed here in double on purpose:
 * this file is the judge of the solver, not part of it. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../src/solver.h"

static const double D = 1.2, SIG_A = 0.020, NUSIG_F = 0.022;
static int failures = 0;

static double k_continuous(double lx, double ly, double lz)
{
    const double pi = acos(-1.0);
    double b2 = pow(pi / lx, 2) + pow(pi / ly, 2) + pow(pi / lz, 2);
    return NUSIG_F / (SIG_A + D * b2);
}

/* Cell-centred mesh with ghost = -cell: each (pi/a)^2 becomes (4/h^2) sin^2(pi/2N). */
static double bh2(double len, int n)
{
    const double pi = acos(-1.0), h = len / n, s = sin(pi / (2.0 * n));
    return 4.0 / (h * h) * s * s;
}

static double k_discrete(double lx, double ly, double lz, int nx, int ny, int nz)
{
    double b2 = bh2(lx, nx) + bh2(ly, ny) + bh2(lz, nz);
    return NUSIG_F / (SIG_A + D * b2);
}

static double solve(double lx, double ly, double lz, int nx, int ny, int nz)
{
    Grid g;
    grid_init(&g, nx, ny, nz, 1, (real)lx, (real)ly, (real)lz);
    Problem pb = { (real)D, (real)SIG_A, (real)NUSIG_F };
    SolverOpts opt = { R(1.0), 5, 200000, 1e-12, 1e-10 };
    store_t *phi = grid_alloc(&g);
    SolverResult res;
    if (!phi || power_iteration(&g, &pb, &opt, phi, &res)) {
        printf("FAIL out of memory at %d x %d x %d\n", nx, ny, nz);
        exit(1);
    }
    free(phi);
    printf("     solve %gx%gx%g cm, %dx%dx%d: k=%.15f outer=%d sweeps=%ld last_dk=%.1e last_dsrc=%.1e%s\n",
           lx, ly, lz, nx, ny, nz, (double)res.k, res.outer_iters, res.total_sweeps,
           (double)res.last_dk, sqrt((double)res.last_dsrc2), res.hit_cap ? " CAP HIT" : "");
    if (res.hit_cap) {
        printf("FAIL iteration cap hit; result is not converged\n");
        ++failures;
    }
    return (double)res.k;
}

static void check(const char *name, double got, double want, double tol)
{
    double rel = fabs(got - want) / fabs(want);
    int ok = rel < tol;
    printf("%s %s: got=%.15f want=%.15f relerr=%.2e tol=%.0e\n",
           ok ? "PASS" : "FAIL", name, got, want, rel, tol);
    if (!ok) ++failures;
}

static void check_ratio(const char *name, double ratio, double lo, double hi)
{
    int ok = ratio > lo && ratio < hi;
    printf("%s %s: error ratio=%.4f allowed=(%.1f, %.1f)\n",
           ok ? "PASS" : "FAIL", name, ratio, lo, hi);
    if (!ok) ++failures;
}

/* Tests 1 and 2 (or 3, for a non-cubic box): discrete k at every mesh and the
 * roughly fourfold drop of the error against the continuous k per halving. */
static void ladder(const char *label, double lx, double ly, double lz,
                   const int base[3], int levels, double *k_out)
{
    const double kc = k_continuous(lx, ly, lz);
    double prev_err = 0;
    char name[128];
    for (int l = 0; l < levels; ++l) {
        int s = 1 << l, nx = base[0] * s, ny = base[1] * s, nz = base[2] * s;
        double k = solve(lx, ly, lz, nx, ny, nz);
        if (l == 0 && k_out) *k_out = k;

        snprintf(name, sizeof name, "%s discrete k, %dx%dx%d", label, nx, ny, nz);
        check(name, k, k_discrete(lx, ly, lz, nx, ny, nz), 1e-9);

        double err = fabs(k - kc);
        if (l > 0) {
            snprintf(name, sizeof name, "%s convergence order, %dx%dx%d vs half", label, nx, ny, nz);
            check_ratio(name, prev_err / err, 3.9, 4.1);
        }
        prev_err = err;
    }
}

int main(void)
{
    const int cube[3] = { 16, 16, 16 }, box[3] = { 16, 20, 24 }, swapped[3] = { 24, 20, 16 };
    double k_box, k_swapped;

    printf("== stage 1: 100 cm cube, N = 16 to 128\n");
    ladder("cube", 100, 100, 100, cube, 4, NULL);

    printf("== stage 1: 80 x 100 x 120 cm box, h = 5 to 1.25 cm\n");
    ladder("box", 80, 100, 120, box, 3, &k_box);

    printf("== stage 1: x and z swapped (lengths and counts together)\n");
    k_swapped = solve(120, 100, 80, swapped[0], swapped[1], swapped[2]);
    check("axis swap, 16x20x24 vs 24x20x16", k_swapped, k_box, 1e-10);

    printf("== %s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
