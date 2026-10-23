/* Command-line driver: one bare-box k-eff solve, results as key=value lines. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "solver.h"

static void usage(const char *prog)
{
    fprintf(stderr,
        "usage: %s [--n N | --nx N --ny N --nz N] [--lx L --ly L --lz L]\n"
        "          [--D v --sigr v --nusigf v] [--omega w] [--inner n]\n"
        "          [--max-outer n] [--tol-k t] [--tol-src t]\n", prog);
}

int main(int argc, char **argv)
{
    int nx = 32, ny = 32, nz = 32;
    real lx = R(100.0), ly = R(100.0), lz = R(100.0);
    Problem pb = { R(1.2), R(0.020), R(0.022) };
    SolverOpts opt = { R(1.0), 5, 100000, 1e-6, 1e-5 };   /* spec defaults */

    for (int a = 1; a < argc; ++a) {
        const char *key = argv[a];
        if (a + 1 >= argc) { usage(argv[0]); return 2; }
        const char *val = argv[++a];
        if      (!strcmp(key, "--n"))         nx = ny = nz = atoi(val);
        else if (!strcmp(key, "--nx"))        nx = atoi(val);
        else if (!strcmp(key, "--ny"))        ny = atoi(val);
        else if (!strcmp(key, "--nz"))        nz = atoi(val);
        else if (!strcmp(key, "--lx"))        lx = (real)strtod(val, NULL);
        else if (!strcmp(key, "--ly"))        ly = (real)strtod(val, NULL);
        else if (!strcmp(key, "--lz"))        lz = (real)strtod(val, NULL);
        else if (!strcmp(key, "--D"))         pb.D = (real)strtod(val, NULL);
        else if (!strcmp(key, "--sigr"))      pb.sig_r = (real)strtod(val, NULL);
        else if (!strcmp(key, "--nusigf"))    pb.nusig_f = (real)strtod(val, NULL);
        else if (!strcmp(key, "--omega"))     opt.omega = (real)strtod(val, NULL);
        else if (!strcmp(key, "--inner"))     opt.inner_sweeps = atoi(val);
        else if (!strcmp(key, "--max-outer")) opt.max_outer = atoi(val);
        else if (!strcmp(key, "--tol-k"))     opt.tol_k = (accum_t)strtod(val, NULL);
        else if (!strcmp(key, "--tol-src"))   opt.tol_src = (accum_t)strtod(val, NULL);
        else { usage(argv[0]); return 2; }
    }
    if (nx < 1 || ny < 1 || nz < 1 || opt.inner_sweeps < 1 || opt.max_outer < 1) {
        fprintf(stderr, "mesh counts, --inner and --max-outer must be positive\n");
        return 2;
    }

    Grid g;
    grid_init(&g, nx, ny, nz, 1, lx, ly, lz);
    store_t *phi = grid_alloc(&g);
    SolverResult res;
    if (!phi || power_iteration(&g, &pb, &opt, phi, &res)) {
        fprintf(stderr, "out of memory for %d x %d x %d\n", nx, ny, nz);
        return 1;
    }

    /* 17 significant digits recover every bit of an FP64 k. */
    printf("k_eff=%.17g\nouter_iters=%d\ninner_sweeps=%ld\nhit_cap=%d\n"
           "last_dk=%.3e\nlast_dsrc=%.3e\nnx=%d ny=%d nz=%d\n",
           res.k, res.outer_iters, res.total_sweeps, res.hit_cap,
           res.last_dk, sqrt(res.last_dsrc2), nx, ny, nz);
    if (res.hit_cap)
        fprintf(stderr, "WARNING: iteration cap of %d outer iterations hit\n", opt.max_outer);
    free(phi);
    return res.hit_cap ? 3 : 0;
}
