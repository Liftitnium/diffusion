/* Syntax-check stub, NOT an MPI implementation: declares the MPI calls this
 * project uses so the MPI code can be compiled with -fsyntax-only on a machine
 * without MPI (the owner's Mac):
 *   gcc -std=c11 -fsyntax-only -Wall -Wextra -DUSE_MPI -Itools/stubs -Ibuild/<dir> src/main.c ... */
#pragma once
typedef int MPI_Comm; typedef int MPI_Datatype; typedef struct { int s; } MPI_Status;
#define MPI_COMM_WORLD 0
#define MPI_DOUBLE 1
#define MPI_FLOAT 2
#define MPI_INT 3
#define MPI_CHAR 4
#define MPI_PROC_NULL (-2)
#define MPI_STATUS_IGNORE ((MPI_Status *)0)
#define MPI_MAX_PROCESSOR_NAME 256
#define MPI_THREAD_FUNNELED 1
int MPI_Init(int *, char ***); int MPI_Init_thread(int *, char ***, int, int *);
int MPI_Finalize(void); int MPI_Abort(MPI_Comm, int);
int MPI_Comm_size(MPI_Comm, int *); int MPI_Comm_rank(MPI_Comm, int *);
int MPI_Barrier(MPI_Comm); double MPI_Wtime(void); int MPI_Get_processor_name(char *, int *);
int MPI_Send(const void *, int, MPI_Datatype, int, int, MPI_Comm);
int MPI_Recv(void *, int, MPI_Datatype, int, int, MPI_Comm, MPI_Status *);
int MPI_Sendrecv(const void *, int, MPI_Datatype, int, int, void *, int, MPI_Datatype, int, int, MPI_Comm, MPI_Status *);
int MPI_Allgather(const void *, int, MPI_Datatype, void *, int, MPI_Datatype, MPI_Comm);
int MPI_Gather(const void *, int, MPI_Datatype, void *, int, MPI_Datatype, int, MPI_Comm);
int MPI_Gatherv(const void *, int, MPI_Datatype, void *, const int *, const int *, MPI_Datatype, int, MPI_Comm);
int MPI_Bcast(void *, int, MPI_Datatype, int, MPI_Comm);
