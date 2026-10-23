#include <stdlib.h>
#include "solver.h"

/* One red-black Gauss-Seidel/SOR half-sweep over the cells with
 * (i + j + k) % 2 == color. Every neighbour of a cell has the other colour, so
 * the update order inside a half-sweep does not matter (this is what lets the
 * OpenMP and CUDA versions reproduce it). The right-hand side is fsrc / k. */
static void rb_half_sweep(const Grid *gp, const Problem *pb, real omega, real inv_k,
                          store_t *phi, const store_t *fsrc, int color)
{
    const real cx = pb->D / (gp->hx * gp->hx);
    const real cy = pb->D / (gp->hy * gp->hy);
    const real cz = pb->D / (gp->hz * gp->hz);
    const real inv_diag = R(1.0) / (R(2.0) * (cx + cy + cz) + pb->sig_r);
    const size_t sj = gp->stride_j, sk = gp->stride_k;

    for (int k = 1; k <= gp->nz; ++k)
        for (int j = 1; j <= gp->ny; ++j) {
            int i0 = 1 + ((1 + j + k + color) & 1);   /* first i of this colour */
            for (int i = i0; i <= gp->nx; i += 2) {
                size_t c = IDX(gp, 0, i, j, k);
                real nb = cx * ((real)phi[c - 1]  + (real)phi[c + 1])
                        + cy * ((real)phi[c - sj] + (real)phi[c + sj])
                        + cz * ((real)phi[c - sk] + (real)phi[c + sk]);
                real gs  = (inv_k * (real)fsrc[c] + nb) * inv_diag;
                real old = (real)phi[c];
                phi[c] = (store_t)(old + omega * (gs - old));
            }
        }
}

/* Recompute the fission source from phi, normalize both so the source sums to 1,
 * and return the raw (pre-normalization) source total. Also returns the squared
 * L2 norms of the change in the normalized source and of the new source. */
static accum_t update_source(const Grid *gp, const Problem *pb, store_t *phi, store_t *fsrc,
                             accum_t *diff2, accum_t *norm2)
{
    accum_t total = 0;
    for (int k = 1; k <= gp->nz; ++k)
        for (int j = 1; j <= gp->ny; ++j)
            for (int i = 1; i <= gp->nx; ++i)
                total += (accum_t)(pb->nusig_f * (real)phi[IDX(gp, 0, i, j, k)]);

    const real scale = (real)(1 / total);
    accum_t d2 = 0, n2 = 0;
    for (int k = 1; k <= gp->nz; ++k)
        for (int j = 1; j <= gp->ny; ++j)
            for (int i = 1; i <= gp->nx; ++i) {
                size_t c = IDX(gp, 0, i, j, k);
                real p = (real)phi[c] * scale;
                real s = pb->nusig_f * p;
                accum_t d = (accum_t)s - (accum_t)fsrc[c];
                d2 += d * d;
                n2 += (accum_t)s * (accum_t)s;
                phi[c]  = (store_t)p;
                fsrc[c] = (store_t)s;
            }
    *diff2 = d2;
    *norm2 = n2;
    return total;
}

int power_iteration(const Grid *gp, const Problem *pb, const SolverOpts *opt,
                    store_t *phi, SolverResult *res)
{
    store_t *fsrc = grid_alloc(gp);
    if (!fsrc) return 1;

    PhaseTimes t = { 0 };
    wtime_t t_start = wtime_now(), t0;

    /* Flat positive guess; the first update_source normalizes it. fsrc starts
     * at zero, so the first source change is 100% and can never stop the loop. */
    for (int k = 1; k <= gp->nz; ++k)
        for (int j = 1; j <= gp->ny; ++j)
            for (int i = 1; i <= gp->nx; ++i)
                phi[IDX(gp, 0, i, j, k)] = (store_t)R(1.0);
    accum_t d2, n2;
    t0 = wtime_now();
    update_source(gp, pb, phi, fsrc, &d2, &n2);
    t.reduce += wtime_now() - t0;

    /* k is a ratio of reductions, so it lives in accum_t, like the sums. */
    accum_t k = 1, dk = 0, dsrc2 = 0;
    long sweeps = 0;
    int it, converged = 0;
    for (it = 1; it <= opt->max_outer; ++it) {
        const real inv_k = (real)(1 / k);
        for (int s = 0; s < opt->inner_sweeps; ++s) {
            /* The ghosts mirror the boundary cells, so refresh them after every
             * half-sweep that may have changed those cells. */
            for (int color = 0; color < 2; ++color) {
                t0 = wtime_now();
                grid_zero_flux_ghosts(gp, phi, 0);
                wtime_t t1 = wtime_now();
                rb_half_sweep(gp, pb, opt->omega, inv_k, phi, fsrc, color);
                t.sweep += wtime_now() - t1;
                t.halo  += t1 - t0;
            }
            ++sweeps;
        }

        /* The old source was normalized to sum 1, so the ratio of totals is just
         * the new total. */
        t0 = wtime_now();
        accum_t total = update_source(gp, pb, phi, fsrc, &d2, &n2);
        t.reduce += wtime_now() - t0;
        accum_t k_new = k * total;
        dk = k_new > k ? k_new - k : k - k_new;
        k = k_new;
        dsrc2 = d2 / n2;

        /* Compare squares to avoid sqrt, which has a different name per type. */
        if (dk < opt->tol_k && dsrc2 < opt->tol_src * opt->tol_src) {
            converged = 1;
            break;
        }
    }
    t0 = wtime_now();
    grid_zero_flux_ghosts(gp, phi, 0);
    t.halo += wtime_now() - t0;
    t.total = wtime_now() - t_start;

    res->t            = t;
    res->k            = k;
    res->outer_iters  = converged ? it : opt->max_outer;
    res->total_sweeps = sweeps;
    res->hit_cap      = !converged;
    res->last_dk      = dk;
    res->last_dsrc2   = dsrc2;
    free(fsrc);
    return 0;
}
