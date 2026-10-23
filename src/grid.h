/* Uniform Cartesian mesh with one padded ghost layer on every side.
 * Index: i fastest, then j, then k, with the group index outermost, so each
 * group's flux is one contiguous block. */
#ifndef GRID_H
#define GRID_H

#include <stddef.h>
#include "precision.h"

typedef struct {
    int    nx, ny, nz;          /* interior cells per direction */
    int    ng;                  /* energy groups */
    real   hx, hy, hz;          /* mesh spacing, cm */
    size_t stride_j, stride_k;  /* (nx+2) and (nx+2)*(ny+2) */
    size_t ngrid;               /* padded cells per group: (nx+2)*(ny+2)*(nz+2) */
} Grid;

/* size_t arithmetic throughout: a padded 512^3 mesh overflows a 32-bit int. */
#define IDX(gp, g, i, j, k) ((size_t)(g) * (gp)->ngrid + (size_t)(k) * (gp)->stride_k \
                             + (size_t)(j) * (gp)->stride_j + (size_t)(i))

void     grid_init(Grid *gp, int nx, int ny, int nz, int ng, real lx, real ly, real lz);
store_t *grid_alloc(const Grid *gp);   /* ng padded blocks, zero-filled; NULL on failure */
void     grid_zero_flux_ghosts(const Grid *gp, store_t *a, int g);

#endif
