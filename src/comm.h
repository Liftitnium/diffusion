/* MPI for the 1D slab decomposition along k (stage 7). Every function is a
 * no-op, or the identity, when the grid has one rank, so serial builds and
 * one-rank runs do exactly the serial arithmetic and make no MPI calls. */
#ifndef COMM_H
#define COMM_H

#include "grid.h"

/* Exchange the ghost k-planes of group g with the ranks below and above: send
 * my bottom and top interior planes, receive into my bottom and top ghost
 * planes. Whole padded planes, so one contiguous message each way. */
void halo_exchange(const Grid *gp, store_t *phi, int g);

/* The same exchange from four plane buffers of stride_k values each: send_lo
 * goes to the rank below and recv_lo comes from it, send_hi / recv_hi likewise
 * with the rank above. A missing neighbour leaves its receive buffer untouched.
 * The GPU solver calls this with pinned host copies of its planes, so the CUDA
 * code never includes mpi.h. */
void exchange_planes(const Grid *gp, const store_t *send_lo, const store_t *send_hi,
                     store_t *recv_lo, store_t *recv_hi);

/* Replace vals[0..n-1] (this rank's partial sums) by the global sums, added in
 * rank order on every rank: the same bits on every rank and from run to run. */
void sum_over_ranks(const Grid *gp, accum_t *vals, int n);

/* Collect the interior k-planes 1..nz of every group onto rank 0, into a
 * global padded array laid out by a one-rank grid of the full mesh (only rank 0
 * passes a non-NULL global). For tests; needs fewer than 2^31 values per rank. */
void gather_flux(const Grid *gp, const store_t *phi, store_t *global);

#endif
