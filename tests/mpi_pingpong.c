/* MPI latency probe (before stage 9): where each rank runs, then a ping-pong
 * between the first and the last rank at the halo plane sizes the solver
 * sends, and the cost of the solver's Allgather of partial sums. Built with
 * MPI=1; run with srun -n 2 (or more) in different placements. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* This process's allowed CPUs, from /proc (Linux). */
static void cpus_allowed(char *buf, size_t len)
{
    FILE *f = fopen("/proc/self/status", "r");
    char line[512];
    snprintf(buf, len, "unknown");
    if (!f) return;
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, "Cpus_allowed_list:", 18)) {
            char *p = line + 18;
            while (*p == ' ' || *p == '\t') ++p;
            p[strcspn(p, "\n")] = 0;
            snprintf(buf, len, "%s", p);
        }
    fclose(f);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char host[MPI_MAX_PROCESSOR_NAME], cpus[512], line[900];
    int len;
    MPI_Get_processor_name(host, &len);
    cpus_allowed(cpus, sizeof cpus);
    snprintf(line, sizeof line, "rank %d on %s, cpus %s", rank, host, cpus);
    char *all = rank == 0 ? malloc((size_t)size * sizeof line) : NULL;
    MPI_Gather(line, sizeof line, MPI_CHAR, all, sizeof line, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int r = 0; r < size; ++r) printf("  %s\n", all + (size_t)r * sizeof line);
        free(all);
    }
    if (size < 2) {
        MPI_Finalize();
        return 0;
    }

    /* One padded k-plane of doubles at 32^3, 64^3, 128^3, 256^3, and 8 bytes. */
    const int bytes[] = { 8, 34 * 34 * 8, 66 * 66 * 8, 130 * 130 * 8, 258 * 258 * 8 };
    const int reps[]  = { 2000, 1000, 500, 200, 100 };
    const int peer = size - 1;
    char *buf = calloc(258 * 258 * 8, 1);
    for (size_t s = 0; s < sizeof bytes / sizeof bytes[0]; ++s) {
        for (int pass = 0; pass < 2; ++pass) {   /* pass 0 warms up */
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            for (int r = 0; r < reps[s]; ++r) {
                if (rank == 0) {
                    MPI_Send(buf, bytes[s], MPI_CHAR, peer, 0, MPI_COMM_WORLD);
                    MPI_Recv(buf, bytes[s], MPI_CHAR, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                } else if (rank == peer) {
                    MPI_Recv(buf, bytes[s], MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    MPI_Send(buf, bytes[s], MPI_CHAR, 0, 0, MPI_COMM_WORLD);
                }
            }
            double half = (MPI_Wtime() - t0) / reps[s] / 2;
            if (pass && rank == 0)
                printf("ping-pong rank 0 <-> %d, %7d bytes: %9.2f us one way, %8.1f MB/s\n",
                       peer, bytes[s], half * 1e6, bytes[s] / half / 1e6);
        }
    }

    /* The solver's global sum: an Allgather of 2 doubles per rank. */
    double v[2] = { 1, 2 }, *g = malloc((size_t)size * 2 * sizeof(double));
    for (int pass = 0; pass < 2; ++pass) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int r = 0; r < 1000; ++r)
            MPI_Allgather(v, 2, MPI_DOUBLE, g, 2, MPI_DOUBLE, MPI_COMM_WORLD);
        double t = (MPI_Wtime() - t0) / 1000;
        if (pass && rank == 0) printf("Allgather of 2 doubles over %d ranks: %.2f us\n", size, t * 1e6);
    }
    free(g);
    free(buf);
    MPI_Finalize();
    return 0;
}
