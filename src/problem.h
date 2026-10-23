/* Cross sections. Stage 1: one group, one homogeneous material, so three
 * constants are enough. Stage 3 adds groups; stage 10 adds per-cell materials. */
#ifndef PROBLEM_H
#define PROBLEM_H

#include "precision.h"

typedef struct {
    real D;        /* diffusion coefficient, cm */
    real sig_r;    /* removal cross section, 1/cm (absorption, in one group) */
    real nusig_f;  /* nu * fission cross section, 1/cm */
} Problem;

#endif
