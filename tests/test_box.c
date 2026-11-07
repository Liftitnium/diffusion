/* Stage 1 and 3 tests: one- and two-group bare boxes against the analytic
 * formulas in docs/TOPIC.md. The reference values are computed here in double on purpose:
 * this file is the judge of the solver, not part of it. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../src/solver.h"

static const double D = 1.2, SIG_A = 0.020, NUSIG_F = 0.022;
/* Illustrative two-group data (not a real reactor): fast 1, thermal 2. */
static const double D1 = 1.5, D2 = 0.4, SA1 = 0.010, S12 = 0.020, SA2 = 0.080,
                    NF1 = 0.005, NF2 = 0.135;
static int failures = 0;

/* FP64 runs converge far tighter than any check. FP32 cannot resolve changes
 * below about 6e-8, so it runs at the spec default stopping rule and the k check
 * is loosened to 10 pcm (proposed in NOTES.md, stage 4): iteration error there is
 * about 1e-5, while a coupling or boundary bug is at the percent level. The
 * order and axis-swap checks need FP64 resolution and are skipped in FP32. */
#ifdef USE_FP32
static const double TOL_K = 1e-6, TOL_SRC = 1e-5, K_REL = 1e-4;
static const int CUBE_LEVELS = 2, BOX_LEVELS = 1, FINE_CHECKS = 0;
#else
static const double TOL_K = 1e-12, TOL_SRC = 1e-10, K_REL = 1e-9;
static const int CUBE_LEVELS = 4, BOX_LEVELS = 3, FINE_CHECKS = 1;
#endif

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

/* Two-group k with buckling b2: the thermal flux is fed only by slowing down,
 * phi2 = S12 phi1 / (D2 B^2 + SA2), and the fast equation then gives k. */
static double k_two_group(double b2)
{
    return (NF1 + NF2 * S12 / (D2 * b2 + SA2)) / (D1 * b2 + SA1 + S12);
}

static Problem one_group(void)
{
    Problem pb = { 0 };
    pb.ng = 1;
    pb.D[0] = (real)D;  pb.sig_r[0] = (real)SIG_A;  pb.nusig_f[0] = (real)NUSIG_F;
    pb.chi[0] = R(1.0);
    return pb;
}

static Problem two_group(void)
{
    Problem pb = { 0 };
    pb.ng = 2;
    pb.D[0] = (real)D1;          pb.D[1] = (real)D2;
    pb.sig_r[0] = (real)(SA1 + S12);  pb.sig_r[1] = (real)SA2;
    pb.nusig_f[0] = (real)NF1;   pb.nusig_f[1] = (real)NF2;
    pb.chi[0] = R(1.0);          pb.chi[1] = R(0.0);   /* all fission neutrons born fast */
    pb.sig_s[0][1] = (real)S12;                        /* 1 -> 2 only: no up-scatter */
    return pb;
}

static double solve_pb(const Problem *pb, double lx, double ly, double lz, int nx, int ny, int nz)
{
    Grid g;
    grid_init(&g, nx, ny, nz, pb->ng, (real)lx, (real)ly, (real)lz);
    SolverOpts opt = { R(1.0), 5, 200000, (accum_t)TOL_K, (accum_t)TOL_SRC };
    store_t *phi = grid_alloc(&g);
    SolverResult res;
    if (!phi || power_iteration(&g, pb, &opt, phi, &res)) {
        printf("FAIL out of memory at %d x %d x %d\n", nx, ny, nz);
        exit(1);
    }
    free(phi);
    printf("     solve %d-group %gx%gx%g cm, %dx%dx%d: k=%.15f outer=%d sweeps=%ld last_dk=%.1e last_dsrc=%.1e%s%s\n",
           pb->ng, lx, ly, lz, nx, ny, nz, (double)res.k, res.outer_iters, res.total_sweeps,
           (double)res.last_dk, sqrt((double)res.last_dsrc2), res.hit_cap ? " CAP HIT" : "",
           res.stalled_stop ? " STALLED STOP (dk = 0)" : "");
    if (res.hit_cap) {
        printf("FAIL iteration cap hit; result is not converged\n");
        ++failures;
    }
    return (double)res.k;
}

static double solve(double lx, double ly, double lz, int nx, int ny, int nz)
{
    Problem pb = one_group();
    return solve_pb(&pb, lx, ly, lz, nx, ny, nz);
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
        check(name, k, k_discrete(lx, ly, lz, nx, ny, nz), K_REL);

        double err = fabs(k - kc);
        if (l > 0 && FINE_CHECKS) {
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

    printf("== %s: tol_k %.0e, tol_src %.0e, k checked to %.0e relative\n",
           FINE_CHECKS ? "FP64" : "FP32", TOL_K, TOL_SRC, K_REL);
    printf("== stage 1: 100 cm cube, N = 16 to %d\n", cube[0] << (CUBE_LEVELS - 1));
    ladder("cube", 100, 100, 100, cube, CUBE_LEVELS, NULL);

    printf("== stage 1: 80 x 100 x 120 cm box, finest h = %g cm\n", 5.0 / (1 << (BOX_LEVELS - 1)));
    ladder("box", 80, 100, 120, box, BOX_LEVELS, &k_box);

    if (FINE_CHECKS) {
        printf("== stage 1: x and z swapped (lengths and counts together)\n");
        k_swapped = solve(120, 100, 80, swapped[0], swapped[1], swapped[2]);
        check("axis swap, 16x20x24 vs 24x20x16", k_swapped, k_box, 1e-10);
    } else {
        printf("SKIP convergence order and axis swap: need FP64 resolution\n");
    }

    printf("== stage 3: two groups, discrete formula\n");
    const Problem pb2 = two_group();
    const struct { double lx, ly, lz; int nx, ny, nz; } c2[] = {
        { 100, 100, 100, 16, 16, 16 }, { 100, 100, 100, 32, 32, 32 }, { 80, 100, 120, 16, 20, 24 },
    };
    for (size_t t = 0; t < sizeof c2 / sizeof c2[0]; ++t) {
        double k = solve_pb(&pb2, c2[t].lx, c2[t].ly, c2[t].lz, c2[t].nx, c2[t].ny, c2[t].nz);
        double b2 = bh2(c2[t].lx, c2[t].nx) + bh2(c2[t].ly, c2[t].ny) + bh2(c2[t].lz, c2[t].nz);
        char name[96];
        snprintf(name, sizeof name, "two-group discrete k, %gx%gx%g cm %dx%dx%d",
                 c2[t].lx, c2[t].ly, c2[t].lz, c2[t].nx, c2[t].ny, c2[t].nz);
        check(name, k, k_two_group(b2), K_REL);
    }

    printf("== %s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
