#include <stdlib.h>
#include "solver.h"
#include "comm.h"
#include "threads.h"

/* One red-black Gauss-Seidel/SOR half-sweep of group g over the cells with
 * (i + j + k) % 2 == color. Every neighbour of a cell has the other colour, so
 * the update order inside a half-sweep does not matter (this is what lets the
 * OpenMP and CUDA versions reproduce it). The right-hand side is
 * chi_g * fsrc / k plus scattering into g from the faster groups, which were
 * already updated in this outer iteration. */
static void rb_half_sweep(const Grid *gp, const Problem *pb, int g, real omega, real inv_k,
                          store_t *phi, const store_t *fsrc, int color)
{
    const real cx = pb->D[g] / (gp->hx * gp->hx);
    const real cy = pb->D[g] / (gp->hy * gp->hy);
    const real cz = pb->D[g] / (gp->hz * gp->hz);
    const real inv_diag = R(1.0) / (R(2.0) * (cx + cy + cz) + pb->sig_r[g]);
    const real chi_k = pb->chi[g] * inv_k;
    const size_t sj = gp->stride_j, sk = gp->stride_k;
    store_t *ph = phi + (size_t)g * gp->ngrid;

    OMP_PARALLEL_FOR_ROWS
    for (int k = 1; k <= gp->nz; ++k)
        for (int j = 1; j <= gp->ny; ++j) {
            /* First i of this colour; the colour uses the global plane index. */
            int i0 = 1 + ((1 + j + gp->k0 + k + color) & 1);
            for (int i = i0; i <= gp->nx; i += 2) {
                size_t c = IDX(gp, 0, i, j, k);
                real scat = R(0.0);
                for (int from = 0; from < g; ++from)
                    scat += pb->sig_s[from][g] * (real)phi[(size_t)from * gp->ngrid + c];
                real nb = cx * ((real)ph[c - 1]  + (real)ph[c + 1])
                        + cy * ((real)ph[c - sj] + (real)ph[c + sj])
                        + cz * ((real)ph[c - sk] + (real)ph[c + sk]);
                /* Written so that one group (chi = 1, scat = 0) rounds exactly as
                 * the stage 1 oracle did: chi*inv_k and scat + nb are exact there. */
                real gs  = (chi_k * (real)fsrc[c] + (scat + nb)) * inv_diag;
                real old = (real)ph[c];
                ph[c] = (store_t)(old + omega * (gs - old));
            }
        }
}

/* Fission source of cell c: sum over groups of nusig_f * phi. */
static real cell_fission(const Grid *gp, const Problem *pb, const store_t *phi, size_t c)
{
    real s = pb->nusig_f[0] * (real)phi[c];
    for (int g = 1; g < pb->ng; ++g)
        s += pb->nusig_f[g] * (real)phi[(size_t)g * gp->ngrid + c];
    return s;
}

/* Recompute the fission source from phi, normalize both so the source sums to 1,
 * and return the raw (pre-normalization) source total. Also returns the squared
 * L2 norms of the change in the normalized source and of the new source.
 *
 * Sums: each thread adds its own contiguous rows in the serial order into a
 * partial, and the partials are added in thread order. That is deterministic for
 * a fixed thread count and, with one thread (or no OpenMP), exactly the serial
 * sum. part holds 3 * max_threads() values. No omp reduction clause and no
 * atomics: those combine in whatever order the threads finish. */
static accum_t update_source(const Grid *gp, const Problem *pb, store_t *phi, store_t *fsrc,
                             accum_t *part, accum_t *diff2, accum_t *norm2)
{
    const int nt = max_threads();
    for (int t = 0; t < 3 * nt; ++t) part[t] = 0;

    OMP_PARALLEL
    {
        accum_t s = 0;
        OMP_FOR_ROWS
        for (int k = 1; k <= gp->nz; ++k)
            for (int j = 1; j <= gp->ny; ++j)
                for (int i = 1; i <= gp->nx; ++i)
                    s += (accum_t)cell_fission(gp, pb, phi, IDX(gp, 0, i, j, k));
        part[thread_id()] = s;
    }
    accum_t total = 0;
    for (int t = 0; t < nt; ++t) total += part[t];
    sum_over_ranks(gp, &total, 1);

    const real scale = (real)(1 / total);
    OMP_PARALLEL
    {
        accum_t d2 = 0, n2 = 0;
        OMP_FOR_ROWS
        for (int k = 1; k <= gp->nz; ++k)
            for (int j = 1; j <= gp->ny; ++j)
                for (int i = 1; i <= gp->nx; ++i) {
                    size_t c = IDX(gp, 0, i, j, k);
                    for (int g = 0; g < pb->ng; ++g) {
                        size_t cg = (size_t)g * gp->ngrid + c;
                        phi[cg] = (store_t)((real)phi[cg] * scale);
                    }
                    real s = cell_fission(gp, pb, phi, c);
                    accum_t d = (accum_t)s - (accum_t)fsrc[c];
                    d2 += d * d;
                    n2 += (accum_t)s * (accum_t)s;
                    fsrc[c] = (store_t)s;
                }
        part[nt + thread_id()] = d2;
        part[2 * nt + thread_id()] = n2;
    }
    accum_t sums[2] = { 0, 0 };
    for (int t = 0; t < nt; ++t) {
        sums[0] += part[nt + t];
        sums[1] += part[2 * nt + t];
    }
    sum_over_ranks(gp, sums, 2);
    *diff2 = sums[0];
    *norm2 = sums[1];
    return total;
}

int power_iteration(const Grid *gp, const Problem *pb, const SolverOpts *opt,
                    store_t *phi, SolverResult *res)
{
    /* The fission source is one value per cell, not per group: one padded block. */
    store_t *fsrc = calloc(gp->ngrid, sizeof(store_t));
    accum_t *part = calloc(3 * (size_t)max_threads(), sizeof(accum_t));
    if (!fsrc || !part) {
        free(fsrc);
        free(part);
        return 1;
    }

    PhaseTimes t = { 0 };
    wtime_t t_start = wtime_now(), t0;

    /* Flat positive guess in every group; the first update_source normalizes it.
     * fsrc starts at zero, so the first source change is 100% and can never stop
     * the loop. With OpenMP this loop is the first touch of phi, in the same row
     * split as the sweeps, so each thread's rows are placed near its core. */
    for (int g = 0; g < pb->ng; ++g) {
        OMP_PARALLEL_FOR_ROWS
        for (int k = 1; k <= gp->nz; ++k)
            for (int j = 1; j <= gp->ny; ++j)
                for (int i = 1; i <= gp->nx; ++i)
                    phi[IDX(gp, g, i, j, k)] = (store_t)R(1.0);
    }
    accum_t d2, n2;
    t0 = wtime_now();
    update_source(gp, pb, phi, fsrc, part, &d2, &n2);
    t.reduce += wtime_now() - t0;

    /* k is a ratio of reductions, so it lives in accum_t, like the sums. */
    accum_t k = 1, dk = 0, dsrc2 = 0;
    long sweeps = 0;
    int it, converged = 0;
    for (it = 1; it <= opt->max_outer; ++it) {
        const real inv_k = (real)(1 / k);
        /* Fast to thermal: with down-scatter only, one pass is exact. */
        for (int g = 0; g < pb->ng; ++g)
            for (int s = 0; s < opt->inner_sweeps; ++s) {
                /* The ghosts mirror the boundary cells, so refresh them after
                 * every half-sweep that may have changed those cells. With
                 * slabs that includes the neighbour's planes: a black cell on
                 * the slab edge must see the neighbour's freshly updated red
                 * cells, so the exchange happens before every half-sweep, not
                 * once per sweep. */
                for (int color = 0; color < 2; ++color) {
                    t0 = wtime_now();
                    grid_zero_flux_ghosts(gp, phi, g);
                    halo_exchange(gp, phi, g);
                    wtime_t t1 = wtime_now();
                    rb_half_sweep(gp, pb, g, opt->omega, inv_k, phi, fsrc, color);
                    t.sweep += wtime_now() - t1;
                    t.halo  += t1 - t0;
                }
                ++sweeps;
            }

        /* The old source was normalized to sum 1, so the ratio of totals is just
         * the new total. */
        t0 = wtime_now();
        accum_t total = update_source(gp, pb, phi, fsrc, part, &d2, &n2);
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
    for (int g = 0; g < pb->ng; ++g) {
        grid_zero_flux_ghosts(gp, phi, g);
        halo_exchange(gp, phi, g);
    }
    t.halo += wtime_now() - t0;
    t.total = wtime_now() - t_start;

    res->t            = t;
    res->k            = k;
    res->outer_iters  = converged ? it : opt->max_outer;
    res->total_sweeps = sweeps / pb->ng;   /* every group got the same count */
    res->hit_cap      = !converged;
    res->stalled_stop = converged && dk == 0;
    res->last_dk      = dk;
    res->last_dsrc2   = dsrc2;
    free(part);
    free(fsrc);
    return 0;
}
