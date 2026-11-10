/* Uniform Cartesian mesh with one padded ghost layer on every side.
 * Index: i fastest, then j, then k, with the group index outermost, so each
 * group's flux is one contiguous block. */
#ifndef GRID_H
#define GRID_H

#include <stddef.h>
#include "precision.h"

typedef struct {
    int    nx, ny, nz;          /* interior cells per direction (nz: this rank's planes) */
    int    ng;                  /* energy groups */
    real   hx, hy, hz;          /* mesh spacing, cm (hz from the global mesh) */
    size_t stride_j, stride_k;  /* (nx+2) and (nx+2)*(ny+2) */
    size_t ngrid;               /* padded cells per group: (nx+2)*(ny+2)*(nz+2) */
    /* 1D slabs along k (stage 7): local plane k is global plane k0 + k. One
     * rank (the default) owns the whole mesh: k0 = 0, nz_global = nz. */
    int    nz_global, k0, rank, nranks;
} Grid;

/* size_t arithmetic throughout: a padded 512^3 mesh overflows a 32-bit int. */
#define IDX(gp, g, i, j, k) ((size_t)(g) * (gp)->ngrid + (size_t)(k) * (gp)->stride_k \
                             + (size_t)(j) * (gp)->stride_j + (size_t)(i))

void     grid_init(Grid *gp, int nx, int ny, int nz, int ng, real lx, real ly, real lz);
/* Make gp this rank's slab of the global mesh it describes: nz_global / nranks
 * planes, one more on the first nz_global % nranks ranks. Returns nonzero, and
 * changes nothing, if some rank would get no plane (nranks > nz). */
int      grid_split_k(Grid *gp, int rank, int nranks);
store_t *grid_alloc(const Grid *gp);   /* ng padded blocks, zero-filled; NULL on failure */
/* Zero-flux ghosts on the physical faces only: the x and y faces always, the
 * bottom z face on the first slab and the top z face on the last. */
void     grid_zero_flux_ghosts(const Grid *gp, store_t *a, int g);

#endif
