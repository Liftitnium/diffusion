/* OpenMP in one place (stage 6). Builds without OpenMP (the serial and GPU
 * builds) see empty macros and a single "thread", so the same loops compile to
 * the serial code unchanged.
 *
 * Every parallel loop over cells splits the (k, j) rows into contiguous static
 * chunks handed out in thread order (OpenMP guarantees this for
 * schedule(static) with no chunk size). The flux is first touched in the same
 * pattern, so each thread's rows live in memory near its core. */
#ifndef THREADS_H
#define THREADS_H

#ifdef _OPENMP
#include <omp.h>
#define OMP_PARALLEL_FOR_ROWS _Pragma("omp parallel for collapse(2) schedule(static)")
#define OMP_PARALLEL          _Pragma("omp parallel")
#define OMP_FOR_ROWS          _Pragma("omp for collapse(2) schedule(static)")
static inline int max_threads(void) { return omp_get_max_threads(); }
static inline int thread_id(void)   { return omp_get_thread_num(); }
#else
#define OMP_PARALLEL_FOR_ROWS
#define OMP_PARALLEL
#define OMP_FOR_ROWS
static inline int max_threads(void) { return 1; }
static inline int thread_id(void)   { return 0; }
#endif

#endif
