#include <stdlib.h>
#include "comm.h"
#ifdef USE_MPI
#include <mpi.h>

/* The MPI types that match the precision typedefs. */
#define MPI_STORE (sizeof(store_t) == sizeof(double) ? MPI_DOUBLE : MPI_FLOAT)
#define MPI_ACCUM (sizeof(accum_t) == sizeof(double) ? MPI_DOUBLE : MPI_FLOAT)
#endif

void exchange_planes(const Grid *gp, const store_t *send_lo, const store_t *send_hi,
                     store_t *recv_lo, store_t *recv_hi)
{
#ifdef USE_MPI
    if (gp->nranks == 1) return;
    const int down = gp->rank > 0 ? gp->rank - 1 : MPI_PROC_NULL;
    const int up   = gp->rank < gp->nranks - 1 ? gp->rank + 1 : MPI_PROC_NULL;
    const int n    = (int)gp->stride_k;   /* one padded plane */
    /* Sendrecv pairs every send with a receive, so no rank blocks in a send
     * that nobody receives; MPI_PROC_NULL turns the ends into no-ops. */
    MPI_Sendrecv(send_hi, n, MPI_STORE, up,   0, recv_lo, n, MPI_STORE, down, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_lo, n, MPI_STORE, down, 1, recv_hi, n, MPI_STORE, up,   1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
#else
    (void)gp; (void)send_lo; (void)send_hi; (void)recv_lo; (void)recv_hi;
#endif
}

void halo_exchange(const Grid *gp, store_t *phi, int g)
{
    if (gp->nranks == 1) return;
    store_t *ph = phi + (size_t)g * gp->ngrid;
    /* My bottom and top interior planes go out; the ghost planes come in. */
    exchange_planes(gp, ph + gp->stride_k, ph + (size_t)gp->nz * gp->stride_k,
                    ph, ph + (size_t)(gp->nz + 1) * gp->stride_k);
}

void sum_over_ranks(const Grid *gp, accum_t *vals, int n)
{
#ifdef USE_MPI
    if (gp->nranks == 1) return;
    /* Not MPI_Allreduce: it does not promise the order of the additions, nor
     * the same bits on every rank. Gather every rank's partials instead and add
     * them in rank order, the same way on all ranks. */
    accum_t *all = malloc((size_t)gp->nranks * (size_t)n * sizeof(accum_t));
    if (!all) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Allgather(vals, n, MPI_ACCUM, all, n, MPI_ACCUM, MPI_COMM_WORLD);
    for (int v = 0; v < n; ++v) {
        accum_t s = 0;
        for (int r = 0; r < gp->nranks; ++r) s += all[(size_t)r * (size_t)n + (size_t)v];
        vals[v] = s;
    }
    free(all);
#else
    (void)gp; (void)vals; (void)n;
#endif
}

void gather_flux(const Grid *gp, const store_t *phi, store_t *global)
{
#ifdef USE_MPI
    const int P = gp->nranks;
    int *counts = NULL, *displs = NULL;
    if (gp->rank == 0) {
        counts = malloc((size_t)P * sizeof(int));
        displs = malloc((size_t)P * sizeof(int));
        if (!counts || !displs) MPI_Abort(MPI_COMM_WORLD, 1);
    }
    /* Every rank's slab: its plane count and first global plane. */
    const int mine[2] = { gp->nz, gp->k0 };
    int *all = gp->rank == 0 ? malloc(2 * (size_t)P * sizeof(int)) : NULL;
    MPI_Gather(mine, 2, MPI_INT, all, 2, MPI_INT, 0, MPI_COMM_WORLD);
    const size_t gstride = gp->stride_k * ((size_t)gp->nz_global + 2);   /* global ngrid */
    for (int g = 0; g < gp->ng; ++g) {
        if (gp->rank == 0)
            for (int r = 0; r < P; ++r) {
                counts[r] = all[2 * r] * (int)gp->stride_k;
                displs[r] = (1 + all[2 * r + 1]) * (int)gp->stride_k;
            }
        MPI_Gatherv(phi + (size_t)g * gp->ngrid + gp->stride_k, gp->nz * (int)gp->stride_k,
                    MPI_STORE, global ? global + (size_t)g * gstride : NULL, counts, displs,
                    MPI_STORE, 0, MPI_COMM_WORLD);
    }
    free(all);
    free(counts);
    free(displs);
#else
    /* One rank: the local array already is the global one. */
    for (size_t m = 0; m < (size_t)gp->ng * gp->ngrid; ++m) global[m] = phi[m];
#endif
}
