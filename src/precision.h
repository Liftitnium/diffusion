/* The only place floating-point types are chosen. Solver code never writes
 * bare double/float or bare floating literals; it uses these names and R(). */
#ifndef PRECISION_H
#define PRECISION_H

#if defined(USE_FP32)
typedef float  real;     /* arithmetic type */
typedef float  store_t;  /* storage type of the big arrays */
#else
typedef double real;
typedef double store_t;
#endif

/* Reductions. double unless a build flag asks for the all-FP32 variant (config B). */
#if defined(ACC_IS_REAL)
typedef real   accum_t;
#else
typedef double accum_t;
#endif

/* Wall-clock times are measurements, not part of the precision study: always double. */
typedef double wtime_t;

/* R(0.5) instead of 0.5, so a constant never promotes an FP32 expression to double. */
#define R(x) ((real)(x))

#endif
