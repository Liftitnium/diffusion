/* CUDA power iteration on one GPU: the same algorithm as solver.c, kernel by
 * kernel. The flux and the fission source stay on the device for the whole
 * solve; each outer iteration copies back only the per-block partial sums of
 * the reductions (a few kB), and the flux comes back once at the end.
 *
 * Bit-for-bit plan: the sweep evaluates exactly the same expression as the CPU,
 * in the same order, and the build uses --fmad=false (the CPU has
 * -ffp-contract=off), so a sweep of the same input gives the same bits. Only
 * the reductions add in a different order (blocks, then warps, then the host),
 * so k and the flux normalization differ from the CPU in the last bits. That
 * order is fixed (RED_BLOCKS x RED_THREADS, no atomics), so two runs give
 * identical bits, on any GPU. */
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
extern "C" {
#include "comm.h"
#include "gpu.h"
}

#define CUDA_CHECK(call) do {                                                  \
    cudaError_t e_ = (call);                                                   \
    if (e_ != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),    \
                __FILE__, __LINE__);                                           \
        exit(1);                                                               \
    }                                                                          \
} while (0)

/* Fixed reduction shape: the summation order depends only on these, not on the
 * GPU model, so the result is reproducible across devices too. */
#define RED_BLOCKS  512
#define RED_THREADS 256
/* Sweep block: threadIdx.x runs along i (the contiguous index), 32 wide. */
#define SW_X 32
#define SW_Y 4

/* ---------------------------------------------------------------- kernels */

/* Zero-flux ghosts of one group, as grid_zero_flux_ghosts: ghost = -neighbour
 * on the physical faces, edges and corners untouched. blockIdx.z picks the face
 * pair (0: x faces over (j,k), 1: y faces over (i,k), 2: z faces over (i,j));
 * the z faces are physical only at the ends of the global mesh (lo, hi). */
__global__ void ghost_kernel(Grid G, store_t *ph, int lo, int hi)
{
    const int a = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int b = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int nx = G.nx, ny = G.ny, nz = G.nz;
    if (blockIdx.z == 0) {                    /* a = j, b = k */
        if (a > ny || b > nz) return;
        ph[IDX(&G, 0, 0, a, b)]      = -ph[IDX(&G, 0, 1, a, b)];
        ph[IDX(&G, 0, nx + 1, a, b)] = -ph[IDX(&G, 0, nx, a, b)];
    } else if (blockIdx.z == 1) {             /* a = i, b = k */
        if (a > nx || b > nz) return;
        ph[IDX(&G, 0, a, 0, b)]      = -ph[IDX(&G, 0, a, 1, b)];
        ph[IDX(&G, 0, a, ny + 1, b)] = -ph[IDX(&G, 0, a, ny, b)];
    } else {                                  /* a = i, b = j */
        if (a > nx || b > ny) return;
        if (lo) ph[IDX(&G, 0, a, b, 0)]      = -ph[IDX(&G, 0, a, b, 1)];
        if (hi) ph[IDX(&G, 0, a, b, nz + 1)] = -ph[IDX(&G, 0, a, b, nz)];
    }
}

/* Scattering into group g from the faster groups, one coefficient per source group. */
struct ScatIn { real s[MAX_GROUPS]; };

/* One red-black half-sweep of group g. Each thread owns one cell of the given
 * colour: thread t of row (j, k) takes i = i0 + 2t, with i0 the first i of that
 * colour, so no thread idles (the CUDA.md version launches every cell and lets
 * half return). Every neighbour has the other colour, so threads never read a
 * value another thread writes in the same launch: no race, no ordering effect. */
__global__ void rb_sweep_kernel(Grid G, int g, ScatIn sc, real cx, real cy, real cz,
                                real inv_diag, real chi_k, real omega,
                                store_t *__restrict__ phi, const store_t *__restrict__ fsrc,
                                int color)
{
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int k = blockIdx.z + 1;
    if (j > G.ny) return;
    /* The colour uses the global plane index, as on the CPU. */
    const int i = 1 + ((1 + j + G.k0 + k + color) & 1) + 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i > G.nx) return;

    const size_t sj = G.stride_j, sk = G.stride_k;
    const size_t c = IDX(&G, 0, i, j, k);
    store_t *ph = phi + (size_t)g * G.ngrid;

    /* Same expression, same order as rb_half_sweep in solver.c. */
    real scat = R(0.0);
    for (int from = 0; from < g; ++from)
        scat += sc.s[from] * (real)phi[(size_t)from * G.ngrid + c];
    real nb = cx * ((real)ph[c - 1]  + (real)ph[c + 1])
            + cy * ((real)ph[c - sj] + (real)ph[c + sj])
            + cz * ((real)ph[c - sk] + (real)ph[c + sk]);
    real gs  = (chi_k * (real)fsrc[c] + (scat + nb)) * inv_diag;
    real old = (real)ph[c];
    ph[c] = (store_t)(old + omega * (gs - old));
}

/* Fission source of interior cell c, as cell_fission in solver.c. */
struct FisIn { int ng; real nf[MAX_GROUPS]; };

__device__ real cell_fission(const Grid &G, const FisIn &f, const store_t *phi, size_t c)
{
    real s = f.nf[0] * (real)phi[c];
    for (int g = 1; g < f.ng; ++g)
        s += f.nf[g] * (real)phi[(size_t)g * G.ngrid + c];
    return s;
}

/* Interior cell number n (0 .. nx*ny*nz-1, i fastest) to its padded index. */
__device__ size_t interior_idx(const Grid &G, size_t n)
{
    const size_t nx = (size_t)G.nx, ny = (size_t)G.ny;
    const size_t i = n % nx, j = (n / nx) % ny, k = n / (nx * ny);
    return IDX(&G, 0, i + 1, j + 1, k + 1);
}

/* Warp sum by shuffles: lane 0 ends with the sum of its warp's 32 values, in a
 * fixed tree order. */
__device__ accum_t warp_sum(accum_t v)
{
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

/* Block sum of v into out[blockIdx.x]: warps first, then warp 0 sums the warp
 * totals. Every thread of the block must call it (it has a barrier). */
__device__ void block_sum(accum_t v, accum_t *out)
{
    __shared__ accum_t wsum[RED_THREADS / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < RED_THREADS / 32) ? wsum[lane] : (accum_t)0;
        v = warp_sum(v);
        if (lane == 0) out[blockIdx.x] = v;
    }
    __syncthreads();   /* wsum is reused by the next call in the same kernel */
}

/* Pass 1 of update_source: per-block partial sums of the cell fission source. */
__global__ void fission_total_kernel(Grid G, FisIn f, const store_t *__restrict__ phi,
                                     accum_t *partial)
{
    const size_t n = (size_t)G.nx * G.ny * G.nz;
    accum_t acc = 0;
    for (size_t m = (size_t)blockIdx.x * blockDim.x + threadIdx.x; m < n;
         m += (size_t)gridDim.x * blockDim.x)
        acc += (accum_t)cell_fission(G, f, phi, interior_idx(G, m));   /* convert, then add */
    block_sum(acc, partial);
}

/* Pass 2: scale every group's flux, recompute the source, store it, and form
 * per-block partials of |s_new - s_old|^2 and |s_new|^2. */
__global__ void normalize_kernel(Grid G, FisIn f, real scale, store_t *__restrict__ phi,
                                 store_t *__restrict__ fsrc, accum_t *part_d2, accum_t *part_n2)
{
    const size_t n = (size_t)G.nx * G.ny * G.nz;
    accum_t d2 = 0, n2 = 0;
    for (size_t m = (size_t)blockIdx.x * blockDim.x + threadIdx.x; m < n;
         m += (size_t)gridDim.x * blockDim.x) {
        const size_t c = interior_idx(G, m);
        for (int g = 0; g < f.ng; ++g) {
            const size_t cg = (size_t)g * G.ngrid + c;
            phi[cg] = (store_t)((real)phi[cg] * scale);
        }
        const real s = cell_fission(G, f, phi, c);
        const accum_t d = (accum_t)s - (accum_t)fsrc[c];
        d2 += d * d;
        n2 += (accum_t)s * (accum_t)s;
        fsrc[c] = (store_t)s;
    }
    block_sum(d2, part_d2);
    block_sum(n2, part_n2);
}

/* Device-to-device copy, for the bandwidth ceiling (CUDA.md exercise 3). */
__global__ void copy_kernel(const store_t *__restrict__ in, store_t *__restrict__ out, size_t n)
{
    for (size_t m = (size_t)blockIdx.x * blockDim.x + threadIdx.x; m < n;
         m += (size_t)gridDim.x * blockDim.x)
        out[m] = in[m];
}

/* ---------------------------------------------------------------- host side */

/* A chain of events: every operation is followed by one event, and the time
 * between consecutive events is charged to that operation's phase. The chain
 * never breaks, so the phases add up to the GPU timeline from the first event
 * to the last, including launch gaps. Read (and reset) after a synchronization. */
struct EventChain {
    std::vector<cudaEvent_t> ev;
    std::vector<wtime_t *> phase;   /* phase[m] receives the time from ev[m] to ev[m+1] */
    size_t used = 0;
    void start() {
        if (ev.empty()) grow();
        CUDA_CHECK(cudaEventRecord(ev[0]));
        used = 1;
        phase.clear();
    }
    void grow() {
        cudaEvent_t e;
        CUDA_CHECK(cudaEventCreate(&e));
        ev.push_back(e);
    }
    void mark(wtime_t *ph) {   /* after enqueueing an operation that belongs to *ph */
        if (used == ev.size()) grow();
        CUDA_CHECK(cudaEventRecord(ev[used]));
        phase.push_back(ph);
        ++used;
    }
    /* Add the elapsed times to their phases; the last event becomes the new start.
     * The last event was recorded after a synchronous copy returned, so wait for it. */
    void collect() {
        CUDA_CHECK(cudaEventSynchronize(ev[used - 1]));
        for (size_t m = 0; m + 1 < used; ++m) {
            float ms;   /* the API's type, not a precision choice */
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev[m], ev[m + 1]));
            *phase[m] += (wtime_t)ms / (wtime_t)1000;
        }
        std::swap(ev[0], ev[used - 1]);
        used = 1;
        phase.clear();
    }
    ~EventChain() { for (cudaEvent_t e : ev) CUDA_CHECK(cudaEventDestroy(e)); }
};

static accum_t sum_partials(const accum_t *p)
{
    accum_t s = 0;
    for (int b = 0; b < RED_BLOCKS; ++b) s += p[b];   /* fixed index order */
    return s;
}

/* Pinned host copies of one group's four boundary planes, for the MPI halo. */
struct HaloBufs {
    store_t *send_lo = nullptr, *send_hi = nullptr, *recv_lo = nullptr, *recv_hi = nullptr;
};

/* Ghost refresh of group g: the physical faces on the device, then, with more
 * than one rank, the staged exchange of the z planes: device to pinned host,
 * MPI (comm.c), host to device. Each piece is charged to its own phase: the
 * kernel and the MPI call to halo, the copies to d2h and h2d. */
static void ghosts(const Grid &G, store_t *d_phi, int g, const HaloBufs &hb,
                   EventChain &ch, PhaseTimes &t)
{
    const int a = G.nx > G.ny ? G.nx : G.ny;
    const int b = G.nz > G.ny ? G.nz : G.ny;
    const int lo = G.k0 == 0, hi = G.k0 + G.nz == G.nz_global;
    store_t *ph = d_phi + (size_t)g * G.ngrid;
    dim3 block(32, 8, 1), grid((a + 31) / 32, (b + 7) / 8, 3);
    ghost_kernel<<<grid, block>>>(G, ph, lo, hi);
    CUDA_CHECK(cudaGetLastError());
    ch.mark(&t.halo);
    if (G.nranks == 1) return;

    const size_t pb = G.stride_k * sizeof(store_t);   /* one padded plane */
    if (!lo) CUDA_CHECK(cudaMemcpy(hb.send_lo, ph + G.stride_k, pb, cudaMemcpyDeviceToHost));
    if (!hi) CUDA_CHECK(cudaMemcpy(hb.send_hi, ph + (size_t)G.nz * G.stride_k, pb,
                                   cudaMemcpyDeviceToHost));
    ch.mark(&t.d2h);
    exchange_planes(&G, hb.send_lo, hb.send_hi, hb.recv_lo, hb.recv_hi);
    ch.mark(&t.halo);   /* the GPU idles during MPI, so this interval is the MPI time */
    if (!lo) CUDA_CHECK(cudaMemcpy(ph, hb.recv_lo, pb, cudaMemcpyHostToDevice));
    if (!hi) CUDA_CHECK(cudaMemcpy(ph + (size_t)(G.nz + 1) * G.stride_k, hb.recv_hi, pb,
                                   cudaMemcpyHostToDevice));
    ch.mark(&t.h2d);
}

/* Both passes of update_source on the device; returns the raw source total and
 * the squared norms, like update_source in solver.c. */
static accum_t update_source_gpu(const Grid &G, const FisIn &f, store_t *d_phi, store_t *d_fsrc,
                                 accum_t *d_part, accum_t *h_part, EventChain &ch,
                                 PhaseTimes &t, accum_t *diff2, accum_t *norm2)
{
    fission_total_kernel<<<RED_BLOCKS, RED_THREADS>>>(G, f, d_phi, d_part);
    CUDA_CHECK(cudaGetLastError());
    ch.mark(&t.reduce);
    CUDA_CHECK(cudaMemcpy(h_part, d_part, RED_BLOCKS * sizeof(accum_t), cudaMemcpyDeviceToHost));
    ch.mark(&t.d2h);
    accum_t total = sum_partials(h_part);
    sum_over_ranks(&G, &total, 1);   /* rank order on every rank; no-op on one rank */

    const real scale = (real)(1 / total);
    normalize_kernel<<<RED_BLOCKS, RED_THREADS>>>(G, f, scale, d_phi, d_fsrc,
                                                   d_part, d_part + RED_BLOCKS);
    CUDA_CHECK(cudaGetLastError());
    ch.mark(&t.reduce);
    CUDA_CHECK(cudaMemcpy(h_part, d_part, 2 * RED_BLOCKS * sizeof(accum_t),
                          cudaMemcpyDeviceToHost));
    ch.mark(&t.d2h);
    accum_t sums[2] = { sum_partials(h_part), sum_partials(h_part + RED_BLOCKS) };
    sum_over_ranks(&G, sums, 2);
    *diff2 = sums[0];
    *norm2 = sums[1];
    return total;
}

extern "C" int power_iteration_gpu(const Grid *gp, const Problem *pb, const SolverOpts *opt,
                                   store_t *phi, SolverResult *res)
{
    const Grid G = *gp;
    const size_t bytes = (size_t)G.ng * G.ngrid * sizeof(store_t);
    store_t *d_phi, *d_fsrc;
    accum_t *d_part, *h_part;
    CUDA_CHECK(cudaMalloc(&d_phi, bytes));   /* out of device memory exits here with a message */
    CUDA_CHECK(cudaMalloc(&d_fsrc, G.ngrid * sizeof(store_t)));
    CUDA_CHECK(cudaMalloc(&d_part, 2 * RED_BLOCKS * sizeof(accum_t)));
    CUDA_CHECK(cudaMallocHost(&h_part, 2 * RED_BLOCKS * sizeof(accum_t)));   /* pinned */
    HaloBufs hb;
    if (G.nranks > 1) {
        const size_t pb = G.stride_k * sizeof(store_t);
        CUDA_CHECK(cudaMallocHost(&hb.send_lo, pb));
        CUDA_CHECK(cudaMallocHost(&hb.send_hi, pb));
        CUDA_CHECK(cudaMallocHost(&hb.recv_lo, pb));
        CUDA_CHECK(cudaMallocHost(&hb.recv_hi, pb));
    }

    FisIn f;
    f.ng = pb->ng;
    for (int g = 0; g < MAX_GROUPS; ++g) f.nf[g] = g < pb->ng ? pb->nusig_f[g] : R(0.0);

    /* The same flat guess as the CPU, built on the host and copied once. The
     * calloc'd ghosts are zero, as on the CPU. */
    for (int g = 0; g < G.ng; ++g)
        for (int k = 1; k <= G.nz; ++k)
            for (int j = 1; j <= G.ny; ++j)
                for (int i = 1; i <= G.nx; ++i)
                    phi[IDX(gp, g, i, j, k)] = (store_t)R(1.0);

    PhaseTimes t = { 0, 0, 0, 0, 0, 0 };
    EventChain ch;
    CUDA_CHECK(cudaDeviceSynchronize());
    wtime_t t_start = wtime_now();
    ch.start();
    CUDA_CHECK(cudaMemcpy(d_phi, phi, bytes, cudaMemcpyHostToDevice));
    ch.mark(&t.h2d);
    CUDA_CHECK(cudaMemset(d_fsrc, 0, G.ngrid * sizeof(store_t)));
    ch.mark(&t.h2d);

    accum_t d2, n2;
    update_source_gpu(G, f, d_phi, d_fsrc, d_part, h_part, ch, t, &d2, &n2);
    ch.collect();

    /* Rows of one colour have ceil(nx/2) cells at most; one block row of threads
     * covers SW_X of them, and blockIdx.z is the k plane. */
    const dim3 sw_block(SW_X, SW_Y, 1);
    const dim3 sw_grid(((G.nx + 1) / 2 + SW_X - 1) / SW_X, (G.ny + SW_Y - 1) / SW_Y, G.nz);

    accum_t k = 1, dk = 0, dsrc2 = 0;
    long sweeps = 0;
    int it, converged = 0;
    for (it = 1; it <= opt->max_outer; ++it) {
        const real inv_k = (real)(1 / k);
        for (int g = 0; g < pb->ng; ++g) {
            /* The per-group constants, computed exactly as in rb_half_sweep. */
            const real cx = pb->D[g] / (G.hx * G.hx);
            const real cy = pb->D[g] / (G.hy * G.hy);
            const real cz = pb->D[g] / (G.hz * G.hz);
            const real inv_diag = R(1.0) / (R(2.0) * (cx + cy + cz) + pb->sig_r[g]);
            const real chi_k = pb->chi[g] * inv_k;
            ScatIn sc;
            for (int from = 0; from < MAX_GROUPS; ++from)
                sc.s[from] = from < g ? pb->sig_s[from][g] : R(0.0);
            for (int s = 0; s < opt->inner_sweeps; ++s) {
                for (int color = 0; color < 2; ++color) {
                    ghosts(G, d_phi, g, hb, ch, t);
                    rb_sweep_kernel<<<sw_grid, sw_block>>>(G, g, sc, cx, cy, cz, inv_diag,
                                                           chi_k, opt->omega, d_phi, d_fsrc, color);
                    CUDA_CHECK(cudaGetLastError());
                    ch.mark(&t.sweep);
                }
                ++sweeps;
            }
        }
        /* The memcpy of the partials synchronizes, so every event is complete
         * after this call and the chain can be read. */
        accum_t total = update_source_gpu(G, f, d_phi, d_fsrc, d_part, h_part, ch, t, &d2, &n2);
        ch.collect();
        accum_t k_new = k * total;
        dk = k_new > k ? k_new - k : k - k_new;
        k = k_new;
        dsrc2 = d2 / n2;
        if (dk < opt->tol_k && dsrc2 < opt->tol_src * opt->tol_src) {
            converged = 1;
            break;
        }
    }
    for (int g = 0; g < pb->ng; ++g)
        ghosts(G, d_phi, g, hb, ch, t);
    CUDA_CHECK(cudaMemcpy(phi, d_phi, bytes, cudaMemcpyDeviceToHost));
    ch.mark(&t.d2h);
    CUDA_CHECK(cudaDeviceSynchronize());
    ch.collect();
    t.total = wtime_now() - t_start;

    res->t            = t;
    res->k            = k;
    res->outer_iters  = converged ? it : opt->max_outer;
    res->total_sweeps = sweeps / pb->ng;
    res->hit_cap      = !converged;
    res->stalled_stop = converged && dk == 0;
    res->last_dk      = dk;
    res->last_dsrc2   = dsrc2;
    if (G.nranks > 1) {
        CUDA_CHECK(cudaFreeHost(hb.send_lo));
        CUDA_CHECK(cudaFreeHost(hb.send_hi));
        CUDA_CHECK(cudaFreeHost(hb.recv_lo));
        CUDA_CHECK(cudaFreeHost(hb.recv_hi));
    }
    CUDA_CHECK(cudaFreeHost(h_part));
    CUDA_CHECK(cudaFree(d_part));
    CUDA_CHECK(cudaFree(d_fsrc));
    CUDA_CHECK(cudaFree(d_phi));
    return 0;
}

extern "C" int gpu_init(char *name, size_t len)
{
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));   /* no driver or no device: exits with the reason */
    if (ndev < 1) return 1;
    CUDA_CHECK(cudaSetDevice(0));   /* Slurm --gres=gpu:1 exposes exactly one device */
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    snprintf(name, len, "%s (cc %d.%d)", p.name, p.major, p.minor);
    for (char *q = name; *q; ++q)   /* the name goes into a CSV field */
        if (*q == ',') *q = ' ';
    /* Pay the one-time costs (context, lazy kernel loading) before any timing:
     * launch every kernel once on an empty range. */
    Grid z = { 0, 0, 0, 1, R(1.0), R(1.0), R(1.0), 2, 4, 8, 0, 0, 0, 1 };
    FisIn f;
    f.ng = 1;
    f.nf[0] = R(0.0);
    ScatIn sc;
    sc.s[0] = R(0.0);
    accum_t *d;
    CUDA_CHECK(cudaMalloc(&d, 2 * RED_BLOCKS * sizeof(accum_t)));
    ghost_kernel<<<dim3(1, 1, 3), dim3(32, 8, 1)>>>(z, NULL, 1, 1);
    rb_sweep_kernel<<<1, 32>>>(z, 0, sc, R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(1.0),
                               NULL, NULL, 0);
    fission_total_kernel<<<RED_BLOCKS, RED_THREADS>>>(z, f, NULL, d);
    normalize_kernel<<<RED_BLOCKS, RED_THREADS>>>(z, f, R(1.0), NULL, NULL, d, d + RED_BLOCKS);
    copy_kernel<<<1, 32>>>(NULL, NULL, 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d));
    return 0;
}

/* A measurement, like the timers, so it is plain double, not a precision type. */
extern "C" double gpu_copy_bandwidth(size_t n, int reps)
{
    store_t *a, *b;
    CUDA_CHECK(cudaMalloc(&a, n * sizeof(store_t)));
    CUDA_CHECK(cudaMalloc(&b, n * sizeof(store_t)));
    CUDA_CHECK(cudaMemset(a, 0, n * sizeof(store_t)));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    const int blocks = 4 * p.multiProcessorCount;
    copy_kernel<<<blocks, 256>>>(a, b, n);   /* warm-up */
    CUDA_CHECK(cudaGetLastError());
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int r = 0; r < reps; ++r) copy_kernel<<<blocks, 256>>>(a, b, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms;   /* the API's type */
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    /* Each copy reads and writes n values. */
    return 2.0 * (double)n * sizeof(store_t) * reps / (ms * 1e-3) / 1e9;
}
