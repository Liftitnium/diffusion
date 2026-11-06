/* Cross sections for one homogeneous material, multigroup. Group 0 is the
 * fastest. Stage 10 adds per-cell materials. */
#ifndef PROBLEM_H
#define PROBLEM_H

#include "precision.h"

#define MAX_GROUPS 8

typedef struct {
    int  ng;                           /* number of groups */
    real D[MAX_GROUPS];                /* diffusion coefficient, cm */
    real sig_r[MAX_GROUPS];            /* removal: absorption + scattering out of g, 1/cm */
    real nusig_f[MAX_GROUPS];          /* nu * fission, 1/cm */
    real chi[MAX_GROUPS];              /* fission spectrum, sums to 1 */
    real sig_s[MAX_GROUPS][MAX_GROUPS];/* sig_s[from][to], 1/cm; diagonal unused */
} Problem;

/* Returns NULL if the data can be solved by one fast-to-thermal pass per outer
 * iteration (no up-scatter, sane values), otherwise a message saying why not. */
const char *problem_check(const Problem *pb);

#endif
