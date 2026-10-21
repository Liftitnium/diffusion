/* Stage 0 smoke program: prints which precision and MPI setup this build has.
 * Built with MPI only when the Makefile is given MPI=1 (needs mpicc, cluster). */
#include <stdio.h>
#include "precision.h"
#ifdef USE_MPI
#include <mpi.h>
#endif

int main(int argc, char **argv)
{
    int rank = 0, size = 1;
#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    char host[MPI_MAX_PROCESSOR_NAME];
    int len;
    MPI_Get_processor_name(host, &len);
#else
    (void)argc; (void)argv;
    const char *host = "local";
#endif
    printf("hello rank %d of %d on %s: sizeof(real)=%zu sizeof(store_t)=%zu sizeof(accum_t)=%zu\n",
           rank, size, host, sizeof(real), sizeof(store_t), sizeof(accum_t));
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 0;
}
