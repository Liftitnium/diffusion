#ifndef SOLVER_H
#define SOLVER_H

#include "grid.h"
#include "problem.h"
#include "timers.h"

typedef struct {
    real    omega;         /* relaxation: 1 = Gauss-Seidel, (1,2) = SOR */
    int     inner_sweeps;  /* red-black sweeps per outer iteration (fixed rule) */
    int     max_outer;     /* iteration cap */
    accum_t tol_k;         /* stop when |dk| < tol_k ... */
    accum_t tol_src;       /* ... and the relative L2 change of the fission source < tol_src */
} SolverOpts;

typedef struct {
    accum_t k;
    int     outer_iters;
    long    total_sweeps;  /* full sweeps: one red-black sweep of every group counts once */
    int     hit_cap;       /* 1 if max_outer was reached before both criteria held */
    int     stalled_stop;  /* 1 if it stopped with dk exactly 0: k stopped moving at all,
                            * so the k criterion may hold by stagnation, not convergence */
    accum_t last_dk;
    accum_t last_dsrc2;    /* squared relative L2 change of the fission source, last outer */
    PhaseTimes t;          /* wall time per phase; h2d and d2h stay 0 on the CPU */
} SolverResult;

/* Power iteration for a homogeneous multigroup bare box (groups fast to
 * thermal, down-scatter only; check with problem_check first). phi must hold
 * ng * ngrid values; on return it is the eigenvector normalized to total
 * fission source 1.
 * Returns 0 on success, nonzero if memory could not be allocated. */
int power_iteration(const Grid *gp, const Problem *pb, const SolverOpts *opt,
                    store_t *phi, SolverResult *res);

#endif
