/* The CUDA solver (src/gpu.cu), callable from C. Only in builds with GPU=1. */
#ifndef GPU_H
#define GPU_H

#include <stddef.h>
#include "solver.h"

/* Select device 0, write "<name> (cc X.Y)" into name, and pay the one-time
 * CUDA costs (context creation, kernel loading) so they stay out of timings.
 * Returns nonzero if no GPU is visible. */
int gpu_init(char *name, size_t len);

/* Same contract as power_iteration in solver.h, on the GPU. */
int power_iteration_gpu(const Grid *gp, const Problem *pb, const SolverOpts *opt,
                        store_t *phi, SolverResult *res);

/* Effective bandwidth of a device-to-device copy kernel over n store_t values,
 * averaged over reps copies, in GB/s (bytes read plus bytes written). */
double gpu_copy_bandwidth(size_t n, int reps);

#endif
