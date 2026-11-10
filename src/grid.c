#include <stdlib.h>
#include "grid.h"
#include "threads.h"

void grid_init(Grid *gp, int nx, int ny, int nz, int ng, real lx, real ly, real lz)
{
    gp->nx = nx;  gp->ny = ny;  gp->nz = nz;  gp->ng = ng;
    gp->hx = lx / (real)nx;
    gp->hy = ly / (real)ny;
    gp->hz = lz / (real)nz;
    gp->stride_j = (size_t)nx + 2;
    gp->stride_k = gp->stride_j * ((size_t)ny + 2);
    gp->ngrid    = gp->stride_k * ((size_t)nz + 2);
    gp->nz_global = nz;
    gp->k0 = 0;
    gp->rank = 0;
    gp->nranks = 1;
}

int grid_split_k(Grid *gp, int rank, int nranks)
{
    const int n = gp->nz_global, base = n / nranks, extra = n % nranks;
    if (nranks < 1 || nranks > n || rank < 0 || rank >= nranks) return 1;
    gp->nz = base + (rank < extra);
    gp->k0 = rank * base + (rank < extra ? rank : extra);
    gp->rank = rank;
    gp->nranks = nranks;
    gp->ngrid = gp->stride_k * ((size_t)gp->nz + 2);
    return 0;
}

store_t *grid_alloc(const Grid *gp)
{
    return calloc((size_t)gp->ng * gp->ngrid, sizeof(store_t));
}

/* Zero flux on the cell faces: the ghost is minus its neighbour, so the linear
 * interpolation to the face (halfway between the two centres) is exactly zero.
 * Edge and corner ghosts are never read by the 7-point stencil, so skip them. */
void grid_zero_flux_ghosts(const Grid *gp, store_t *a, int g)
{
    const int nx = gp->nx, ny = gp->ny, nz = gp->nz;

    OMP_PARALLEL_FOR_ROWS
    for (int k = 1; k <= nz; ++k)
        for (int j = 1; j <= ny; ++j) {
            a[IDX(gp, g, 0, j, k)]      = -a[IDX(gp, g, 1, j, k)];
            a[IDX(gp, g, nx + 1, j, k)] = -a[IDX(gp, g, nx, j, k)];
        }
    OMP_PARALLEL_FOR_ROWS
    for (int k = 1; k <= nz; ++k)
        for (int i = 1; i <= nx; ++i) {
            a[IDX(gp, g, i, 0, k)]      = -a[IDX(gp, g, i, 1, k)];
            a[IDX(gp, g, i, ny + 1, k)] = -a[IDX(gp, g, i, ny, k)];
        }
    /* The z faces are physical only at the ends of the global mesh; between
     * slabs the ghost planes come from the neighbouring rank (halo_exchange). */
    const int lo = gp->k0 == 0, hi = gp->k0 + nz == gp->nz_global;
    OMP_PARALLEL_FOR_ROWS
    for (int j = 1; j <= ny; ++j)
        for (int i = 1; i <= nx; ++i) {
            if (lo) a[IDX(gp, g, i, j, 0)]      = -a[IDX(gp, g, i, j, 1)];
            if (hi) a[IDX(gp, g, i, j, nz + 1)] = -a[IDX(gp, g, i, j, nz)];
        }
}
