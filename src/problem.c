#include "problem.h"

const char *problem_check(const Problem *pb)
{
    if (pb->ng < 1 || pb->ng > MAX_GROUPS) return "number of groups must be 1 to 8";

    real chi_sum = R(0.0), fission = R(0.0);
    for (int g = 0; g < pb->ng; ++g) {
        if (!(pb->D[g] > R(0.0)))       return "D must be positive in every group";
        if (!(pb->sig_r[g] > R(0.0)))   return "removal must be positive in every group";
        if (pb->nusig_f[g] < R(0.0))    return "nu*fission must not be negative";
        if (pb->chi[g] < R(0.0))        return "chi must not be negative";
        chi_sum += pb->chi[g];
        fission += pb->nusig_f[g];
        for (int to = 0; to < pb->ng; ++to) {
            if (pb->sig_s[g][to] < R(0.0)) return "scattering must not be negative";
            /* One fast-to-thermal pass is exact only without up-scatter. */
            if (to < g && pb->sig_s[g][to] != R(0.0)) return "up-scatter is not supported";
        }
    }
    if (!(fission > R(0.0))) return "no group has fission";
    if (chi_sum < R(0.999999) || chi_sum > R(1.000001)) return "chi must sum to 1";
    return 0;
}
