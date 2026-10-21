# CUDA for the Neutron Diffusion Project: What You Need to Know

Oct 21, 2026 · @Raji Nasr Allah

This project needs about eight CUDA ideas, not the whole toolkit: the thread hierarchy, memory spaces, a bandwidth-bound stencil kernel, a reduction, host-device transfers, event timing, MPI with GPUs, and mixed precision. You are fluent in C, so every example below is plain C-style CUDA, and each section ends in something you can run and check against your CPU code.

## The mental model: grid, block, warp, thread

A CUDA kernel is a C function that thousands of threads run at once, each on a different piece of data. For this project, one thread updates one mesh cell.

Threads are organized in three levels:

- **Thread:** the smallest unit. It has its own registers and a position it can look up through `threadIdx`, `blockIdx` and `blockDim`.
- **Block:** a group of up to 1024 threads that run on one streaming multiprocessor (SM), can share fast on-chip memory, and can synchronize with `__syncthreads()`. Blocks cannot synchronize with each other inside a kernel.
- **Grid:** all the blocks of one kernel launch. Blocks run in any order, on any SM, so a correct kernel never depends on block order.

Inside a block, the hardware runs threads in **warps** of 32. A warp executes one instruction at a time for all 32 threads. Two consequences matter for you: when threads in a warp take different branches the warp runs both paths one after the other (divergence), and when the 32 threads of a warp read 32 consecutive addresses the memory system serves them in a few wide transactions (coalescing).

A 3D grid of `nx × ny × nz` cells maps naturally onto a 3D launch. Use `x` for the fastest-varying array index, so that neighbouring threads touch neighbouring memory:

```cpp
dim3 block(32, 4, 2);                         // 256 threads, x is the warp direction
dim3 grid((nx + block.x - 1) / block.x,
          (ny + block.y - 1) / block.y,
          (nz + block.z - 1) / block.z);
sweep<<<grid, block>>>(args...);
```

The rounding-up division means the last blocks may hang over the edge of the mesh, so every kernel starts with a bounds check: `if (i >= nx || j >= ny || k >= nz) return;`.

A kernel launch is asynchronous. The CPU queues it and carries on, which is why timing code needs events or a synchronize call (see the host workflow section).

## Memory spaces and where the solver lives

The solver's flux and source arrays live in global memory, and almost every optimization is about touching them fewer times. The sizes below are typical orders of magnitude; read your GPU's real numbers from `cudaGetDeviceProperties` or `nvidia-smi -q`.

| Space | Who can see it | Speed (relative) | Typical size | Use in this project |
| --- | --- | --- | --- | --- |
| Registers | One thread | Fastest | up to 255 per thread | Loop indices, the stencil sum, coefficients read once |
| Shared memory | One block | Very fast, on chip | tens of KB per block | Tile of the flux with a halo, for the tiled sweep |
| L1 / L2 cache | Automatic | Fast | L2 several MB to tens of MB | Catches reuse of neighbouring cells without any code |
| Constant memory | All threads, read-only | Fast when all threads read the same address | 64 KB | Few-group constants such as cross sections per material, if the table is small |
| Global memory | All threads and the host | Slowest on the GPU, still far above PCIe | Many GB | Flux, fission source, diffusion coefficients, material map |
| Host memory | The CPU | Reached over PCIe or NVLink | Node RAM | Input data, results, MPI buffers unless CUDA-aware MPI is used |

Two rules follow from the table. Keep data on the GPU for the whole run and copy only small results back (k, norms, a final flux), because the host link is one to two orders of magnitude slower than global memory. And write kernels so that global reads are coalesced: thread `i` reads `a[base + i]`, never `a[i * stride]`.

Store arrays with `i` fastest, so the index is `idx = (k * ny + j) * nx + i`. The `i ± 1` neighbours are then adjacent in memory, the `j ± 1` neighbours are `nx` apart, and the `k ± 1` neighbours are `nx * ny` apart. Those last two are what the tiled kernel later tries to reuse.

## Why the stencil is bandwidth-bound

A 7-point stencil does about a dozen floating-point operations per cell but must move tens of bytes, so the GPU spends its time waiting on memory, not computing. This is the reason precision matters for the project: fewer bytes per value means a shorter sweep.

The measure is arithmetic intensity, flops per byte moved:

```latex
I = \frac{\text{floating-point operations}}{\text{bytes moved to and from global memory}}
```

A data-center GPU can do on the order of 5 to 10 FP64 flops for every byte its memory delivers. A stencil sweep sits near 0.2 to 1 flop per byte, so memory is the limit by roughly an order of magnitude. A lower bound on sweep time then follows without running anything:

```latex
t_{\text{sweep}} \ge \frac{\text{bytes per cell} \times N_{\text{cells}}}{\text{memory bandwidth}}
```

Worked example, with assumptions stated. Take a 256³ mesh (16.8 million cells), one group, and per cell: read the flux (8 bytes), write the flux (8), read the source (8) and read three face coefficient arrays (24), which is 48 bytes in FP64. At an assumed 1 TB/s that is 16.8 million × 48 B ≈ 0.8 GB, so at least 0.8 ms per sweep. The same sweep in FP32 moves 24 bytes and has a floor near 0.4 ms. Your measured time will be higher; the ratio of measured to floor is how close you are to the hardware limit.

To measure this, compute the **effective bandwidth** of each kernel as bytes moved divided by kernel time, and compare it with a plain device-to-device copy on the same GPU (or the `bandwidthTest` sample). A well-written sweep reaches roughly 70 to 90 percent of the copy bandwidth. If yours reaches 20 percent, the problem is access pattern or launch shape, not arithmetic.

Three consequences for the project:

- Optimizing flops (fused multiply-add tricks, unrolling) buys almost nothing; reducing bytes and improving coalescing buys a lot.
- FP32 should speed a bandwidth-bound sweep by close to 2×, and FP16 storage by close to 4× on the bytes that dominate, if the accuracy survives. That is a prediction you can test.
- The roofline plot in the Ceiling tier is just this reasoning drawn on a chart: bandwidth ceiling on the left, peak flops on the right, and your kernel's point far to the left.

## Host workflow: allocate, copy, launch, check, time

Every CUDA program follows the same five steps, and the two habits that save the most debugging time are checking every call and timing with events.

1. Allocate device arrays with `cudaMalloc`.
2. Copy inputs host to device with `cudaMemcpy` (once).
3. Launch kernels many times, with no copies in between.
4. Copy small results back (k, norms) every iteration and big ones (flux) rarely.
5. Free with `cudaFree`.

**Check every call.** CUDA errors are silent unless you look. Wrap runtime calls in a macro, and check kernel launches separately, because a launch returns nothing:

```cpp
#define CUDA_CHECK(call) do {                                         \
    cudaError_t e = (call);                                           \
    if (e != cudaSuccess) {                                           \
        fprintf(stderr, "CUDA error %s at %s:%d\n",                   \
                cudaGetErrorString(e), __FILE__, __LINE__);           \
        exit(1);                                                      \
    }                                                                 \
} while (0)

// after a launch:
CUDA_CHECK(cudaGetLastError());        // bad launch configuration
CUDA_CHECK(cudaDeviceSynchronize());   // errors inside the kernel (debug builds)
```

Keep `cudaDeviceSynchronize()` after launches in debug builds only; in timed runs it hides overlap and adds latency.

**Allocation and copies.**

```cpp
real *d_phi, *d_src;                       // 'real' is the precision typedef
size_t bytes = (size_t)nx * ny * nz * sizeof(real);
CUDA_CHECK(cudaMalloc(&d_phi, bytes));
CUDA_CHECK(cudaMalloc(&d_src, bytes));
CUDA_CHECK(cudaMemcpy(d_phi, h_phi, bytes, cudaMemcpyHostToDevice));
// ... iterate on the device ...
CUDA_CHECK(cudaMemcpy(h_phi, d_phi, bytes, cudaMemcpyDeviceToHost));
```

For buffers you copy often, such as halo planes headed to MPI, allocate the host side with `cudaMallocHost` (pinned memory). Pinned copies run faster and are required for truly asynchronous `cudaMemcpyAsync`.

**Time with events, not `clock()`.** Kernels are asynchronous, so a CPU timer around a launch measures only the launch:

```cpp
cudaEvent_t t0, t1;
CUDA_CHECK(cudaEventCreate(&t0));  CUDA_CHECK(cudaEventCreate(&t1));
CUDA_CHECK(cudaEventRecord(t0));
for (int s = 0; s < nsweeps; ++s) sweep<<<grid, block>>>(/* ... */);
CUDA_CHECK(cudaEventRecord(t1));
CUDA_CHECK(cudaEventSynchronize(t1));
float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
```

Time many sweeps and divide, run a few warm-up sweeps first (the first launch pays one-time costs), and report transfers and kernels as separate numbers. The project plan asks for CPU to GPU transfer time separately, so give each `cudaMemcpy` its own pair of events.

**Choosing the GPU.** On a node with several GPUs, pick one per MPI rank from the node-local rank, not the global rank, or ranks will pile onto device 0 (see the MPI section). With Slurm and `--gres=gpu:1` each job usually sees exactly one device, so `cudaSetDevice(0)` is enough there.

## First kernel: one 7-point sweep

Start with a Jacobi sweep for one group on a uniform mesh, because it reads one array and writes another, so no thread can race with another. For constant coefficients the finite-difference equation at cell (i, j, k) is:

```latex
\left(\frac{6D}{h^2} + \Sigma_a\right)\phi_{i,j,k} - \frac{D}{h^2}\left(\phi_{i\pm1,j,k} + \phi_{i,j\pm1,k} + \phi_{i,j,k\pm1}\right) = S_{i,j,k}
```

Solving for the centre value gives the Jacobi update. Pad each array with one ghost layer on every side so the kernel needs no boundary branches; the boundary condition is applied by filling the ghost cells between sweeps.

```cpp
#define IDX(i,j,k) ( ((size_t)(k) * (ny + 2) + (j)) * (nx + 2) + (i) )

__global__ void jacobi_sweep(const real* __restrict__ phi_old,
                             real*       __restrict__ phi_new,
                             const real* __restrict__ src,
                             int nx, int ny, int nz,
                             real cn, real cc)   // cn = D/h^2, cc = 1/(6D/h^2 + Sigma_a)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;   // +1 skips the ghost layer
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i > nx || j > ny || k > nz) return;

    real nb = phi_old[IDX(i-1,j,k)] + phi_old[IDX(i+1,j,k)]
            + phi_old[IDX(i,j-1,k)] + phi_old[IDX(i,j+1,k)]
            + phi_old[IDX(i,j,k-1)] + phi_old[IDX(i,j,k+1)];
    phi_new[IDX(i,j,k)] = cc * (src[IDX(i,j,k)] + cn * nb);
}
```

What to notice:

- `const` and `__restrict__` promise the compiler that the arrays do not overlap, which allows more aggressive loads.
- `IDX` uses `size_t` arithmetic, because a 512³ padded mesh has over 135 million cells and a 32-bit `int` product can overflow on larger meshes.
- The constants `cn` and `cc` are of type `real`, so an FP32 build does FP32 arithmetic. Writing a bare literal such as `0.5` silently promotes the expression to double; write `(real)0.5` or `0.5f` as appropriate.
- After each sweep, swap the `phi_old` and `phi_new` pointers on the host. Do not copy the array.

**How to check it.** Write the same Jacobi sweep in plain C on the CPU, run both for 100 sweeps on a 64³ mesh from the same starting vector, and compare the arrays. In FP64 the maximum relative difference should be around 1e-13 to 1e-15; it is not exactly zero because the compiler may reorder additions differently on the two sides. A difference near 1e-3 means an indexing bug, most often a swapped `j` and `k` stride or a ghost layer off by one.

Only after this passes do you move to the solver that the project really uses, which is the next section.

## Red-black Gauss-Seidel on the GPU

Plain Gauss-Seidel updates cells in place in a fixed order, which is serial by nature. Red-black ordering removes the dependency: colour each cell by `(i + j + k) % 2`. On a 7-point stencil every neighbour of a red cell is black and vice versa, so all red cells can be updated at once, then all black cells.

```cpp
__global__ void rb_sweep(real* __restrict__ phi, const real* __restrict__ src,
                         int nx, int ny, int nz, real cn, real cc,
                         real omega, int color)       // color = 0 (red) or 1 (black)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i > nx || j > ny || k > nz) return;
    if (((i + j + k) & 1) != color) return;            // half the threads idle per launch

    size_t c = IDX(i,j,k);
    real nb = phi[IDX(i-1,j,k)] + phi[IDX(i+1,j,k)]
            + phi[IDX(i,j-1,k)] + phi[IDX(i,j+1,k)]
            + phi[IDX(i,j,k-1)] + phi[IDX(i,j,k+1)];
    real gs = cc * (src[c] + cn * nb);
    phi[c] = phi[c] + omega * (gs - phi[c]);           // omega = 1 is Gauss-Seidel, 1 < omega < 2 is SOR
}

// one full sweep on the host side:
rb_sweep<<<grid, block>>>(d_phi, d_src, nx, ny, nz, cn, cc, omega, 0);
// (update ghost cells / halos here when the boundary or MPI needs it)
rb_sweep<<<grid, block>>>(d_phi, d_src, nx, ny, nz, cn, cc, omega, 1);
```

The two launches act as a global barrier: the second does not start until the first finishes, which is exactly the ordering you need. No `__syncthreads()` is involved, since that only synchronizes within a block.

**Why this is safe.** A red thread reads only black cells and writes only its own red cell, so no thread reads a value another thread is writing in the same launch. The result does not depend on thread scheduling, so it is deterministic and matches a CPU red-black implementation to rounding. That makes it a clean validation target. Compare the GPU against a CPU red-black loop, not against a lexicographic Gauss-Seidel loop, which converges differently and will not agree step by step.

**The costs.** Half of each launch's threads exit immediately, and the stride-2 access pattern into the array wastes some cache line bandwidth. For a first version that is fine. A later refinement packs red and black cells into separate arrays so every thread works and every read is contiguous; do that only if the profiler shows the sweep well below copy bandwidth.

**Convergence note.** Gauss-Seidel needs about half as many iterations as Jacobi for this problem, and SOR with a tuned `omega` near 2 is far faster still, but the best `omega` depends on mesh size and an untuned value can diverge. Keep `omega` as a runtime parameter, log the iteration count, and use the same value in every precision configuration so that iteration counts remain comparable.

## Reductions for norms and k-eff

The outer loop needs sums over the whole mesh: the total fission source (to update k) and a residual or difference norm (to test convergence). A reduction is the one pattern here where threads must cooperate, and it is also where reduced precision does the most damage, so write it with a separate accumulator type.

The standard structure has three levels: each thread sums a strided slice of the array in a register, each warp combines its 32 values with shuffles, and each block writes one partial sum. A few hundred partials are then summed on the host in a fixed order.

```cpp
typedef double accum_t;       // keep FP64 even when real is float (configuration C)

__inline__ __device__ accum_t warp_sum(accum_t v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__global__ void sum_kernel(const real* __restrict__ x, size_t n, accum_t* partial)
{
    accum_t acc = 0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        acc += (accum_t)x[i];                 // convert BEFORE adding

    acc = warp_sum(acc);
    __shared__ accum_t wsum[32];              // one slot per warp, max 32 warps per block
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        acc = (lane < (blockDim.x + 31) / 32) ? wsum[lane] : 0;
        acc = warp_sum(acc);
        if (lane == 0) partial[blockIdx.x] = acc;
    }
}
// host: launch with ~ (number of SMs * 4) blocks of 256 threads, copy 'partial' back,
// then add the partials in index order in FP64.
```

Decisions in this kernel that matter for the study:

- **Accumulator type.** Summing N values of FP32 magnitude one at a time can lose accuracy that grows with N. With 16.8 million cells, a long serial FP32 sum can lose several digits (the error typically grows like the square root of N times the FP32 rounding unit of about 6e-8, and in the worst case like N times it), and an error of 1e-4 in a sum is already about 10 pcm in k. Configuration C of the precision study is exactly this kernel with `accum_t = double` versus `float`.
- **Fixed order, no atomics.** `atomicAdd` on a shared total is shorter to write but adds in whatever order threads arrive, so two identical runs can differ in the last bits. That noise would blur the small differences you are trying to measure. Summing per-block partials on the host in index order makes the result repeatable from run to run on the same GPU and launch configuration.
- **Convert before adding.** `acc += (accum_t)x[i]` promotes each term first. Writing `acc += x[i] * x[i]` in FP32 and then converting performs the multiply in FP32 and loses the benefit.

**How to check it.** Fill an array with known values (all ones should give exactly N; a cosine product should match the analytic integral to discretization error) and compare against a CPU sum done in long double. Then run twice and confirm the two results are bit-identical.

## Optimizing the sweep: coalescing, tiling, occupancy

Optimize in this order, and measure effective bandwidth after each change. Stop when the kernel is within roughly 80 percent of copy bandwidth, because past that point the hardware is the limit.

**1. Get coalescing right.** Make `threadIdx.x` the fastest array index and keep `blockDim.x` a multiple of 32 (32 is the usual choice). Check by comparing the sweep's effective bandwidth to a device copy: a kernel far below it almost always has a strided access pattern or a tiny block.

**2. Tune the block shape.** For the 7-point stencil, shapes such as 32×4×1, 32×8×1 and 32×4×2 are good starting points. Time several with the event timer and keep the fastest on your GPU. `cudaOccupancyMaxPotentialBlockSize` suggests a block size, but it ignores your memory pattern, so treat it as a hint.

**3. Check occupancy and register use.** Occupancy is the fraction of an SM's thread slots that are filled. Low occupancy leaves memory latency uncovered. Compile with `nvcc -Xptxas -v` to see registers per thread; if a kernel uses so many that only a few blocks fit per SM, reduce them with `__launch_bounds__(256)` or simpler indexing. More occupancy is not always faster, so confirm with timing.

**4. Reuse neighbours with shared memory (the tiled kernel).** In the naive sweep each cell is loaded up to seven times from global memory, though caches absorb much of that. A tiled kernel loads a tile of the flux plus a one-cell halo into shared memory once, and each thread then reads its neighbours from there. The standard 3D form tiles in x and y and marches through z, holding the cells below, at and above in registers:

```cpp
#define TX 32
#define TY 8
__global__ void tiled_sweep(const real* __restrict__ in, real* __restrict__ out,
                            const real* __restrict__ src, int nx, int ny, int nz,
                            real cn, real cc)
{
    __shared__ real tile[TY + 2][TX + 2];
    int i = blockIdx.x * TX + threadIdx.x + 1;
    int j = blockIdx.y * TY + threadIdx.y + 1;
    int tx = threadIdx.x + 1, ty = threadIdx.y + 1;
    bool inside = (i <= nx && j <= ny);

    real below = inside ? in[IDX(i,j,0)] : 0;         // k-1 in a register
    real here  = inside ? in[IDX(i,j,1)] : 0;         // k   in a register
    for (int k = 1; k <= nz; ++k) {
        real above = inside ? in[IDX(i,j,k+1)] : 0;   // k+1 in a register
        tile[ty][tx] = here;
        if (threadIdx.x == 0)       tile[ty][0]      = in[IDX(i-1,j,k)];
        if (threadIdx.x == TX - 1)  tile[ty][TX + 1] = in[IDX(i+1,j,k)];
        if (threadIdx.y == 0)       tile[0][tx]      = in[IDX(i,j-1,k)];
        if (threadIdx.y == TY - 1)  tile[TY + 1][tx] = in[IDX(i,j+1,k)];
        __syncthreads();                               // tile complete before anyone reads it
        if (inside) {
            real nb = tile[ty][tx-1] + tile[ty][tx+1] + tile[ty-1][tx] + tile[ty+1][tx]
                    + below + above;
            out[IDX(i,j,k)] = cc * (src[IDX(i,j,k)] + cn * nb);
        }
        __syncthreads();                               // everyone done before the tile is overwritten
        below = here;  here = above;
    }
}
// launch: grid = (ceil(nx/TX), ceil(ny/TY), 1), block = (TX, TY, 1)
```

This sketch is meant to teach the pattern, not to be pasted in untested. Edge threads outside the mesh must still reach both `__syncthreads()` calls, which is why the code uses an `inside` flag instead of an early `return`. A thread that returns before a barrier can hang the block.

**Be honest about the payoff.** On recent GPUs the L1 and L2 caches already capture much of the neighbour reuse, so a tiled kernel may be only 10 to 30 percent faster than a well-shaped naive one, and sometimes not faster at all. That is a legitimate result to report. The Ceiling tier lists this kernel as an optimization candidate; implement it only after the naive version is validated and profiled.

## Mixed precision on the GPU

The CUDA side of the precision study comes down to three type choices: the storage type of the big arrays, the type used for arithmetic, and the type of the accumulators. Make each one a `typedef` so a build flag switches it.

```cpp
#include <cuda_fp16.h>
#ifdef STORE_FP16
  typedef __half store_t;     // configuration F: stored as 16-bit
#elif defined(USE_FP32)
  typedef float  store_t;     // configurations B, C, D
#else
  typedef double store_t;     // configurations A, E
#endif
typedef float  compute_t;     // FP32 arithmetic in F; set to double for A
typedef double accum_t;       // reductions in FP64 (configuration C onward)

__device__ inline compute_t ld(const store_t* p, size_t i) {
#ifdef STORE_FP16
    return __half2float(p[i]);
#else
    return (compute_t)p[i];
#endif
}
__device__ inline void st(store_t* p, size_t i, compute_t v) {
#ifdef STORE_FP16
    p[i] = __float2half(v);   // rounds to nearest even
#else
    p[i] = (store_t)v;
#endif
}
```

The sweep kernels then read with `ld(...)`, do arithmetic in `compute_t`, and write with `st(...)`, so the same kernel source serves every configuration.

**What each type can and cannot do.**

| Type | Bytes | Relative rounding unit | Largest value | Smallest normal value |
| --- | --- | --- | --- | --- |
| FP64 (`double`) | 8 | about 1.1e-16 | about 1.8e308 | about 2.2e-308 |
| FP32 (`float`) | 4 | about 6e-8 | about 3.4e38 | about 1.2e-38 |
| FP16 (`__half`) | 2 | about 4.9e-4 | 65504 | about 6.1e-5 |

FP16 has two separate problems. **Range:** anything below about 6e-5 loses precision (subnormals) and below about 6e-8 becomes zero, while anything above 65504 overflows to infinity. Keep the stored flux in a safe band by normalizing it every outer iteration, for example scaling so the maximum is 1, which power iteration needs anyway to keep the eigenvector from growing or shrinking. **Resolution:** with a rounding unit near 5e-4, an update smaller than about 0.05 percent of a cell's value rounds away to nothing, so plain iteration stalls at a flux error near 1e-3 however long it runs. That is a prediction for configuration F, and the usual remedies are to keep the flux correction in FP32 or to store a residual-based update separately. Expect to report this as a negative or partial result with the reason.

**Other practical points.**

- Consumer GPUs run FP64 at a small fraction of their FP32 rate (often 1/32 or 1/64), while data-center GPUs run it at half rate. For a bandwidth-bound sweep this matters less than it sounds, but it does shift the FP64 timing, so record the GPU model with every result.
- `__half` arithmetic and conversions need compute capability 5.3 or higher; set `-arch=sm_XX` for your GPU. Check the real value with `nvidia-smi --query-gpu=name,compute_cap --format=csv`.
- Avoid `--use_fast_math` in all precision runs: it replaces divisions and functions with lower-accuracy versions and would mix a second error source into your measurements. Use identical compiler flags for every configuration and record them.
- Fused multiply-add is on by default and changes rounding slightly versus separate multiply and add. Leave it on, keep it the same everywhere, and note it in `REPRODUCE.md`.

## CUDA with MPI: one rank per GPU and halo exchange

When the mesh is split across GPUs, each MPI rank owns one GPU and one slab of the mesh. The new work is moving the boundary planes (halos) between neighbouring slabs. With 1D slabs along the slowest axis (k), a halo plane is contiguous in memory, which makes this easy.

**Bind each rank to a GPU.** Use the node-local rank, which you get by splitting the communicator by node:

```cpp
MPI_Comm local;
MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
int lrank;  MPI_Comm_rank(local, &lrank);
int ndev;   CUDA_CHECK(cudaGetDeviceCount(&ndev));
CUDA_CHECK(cudaSetDevice(lrank % ndev));        // do this before any other CUDA call
```

Under Slurm with one GPU per task the device list is often already restricted and `ndev` is 1; the code above handles both cases.

**Staged halo exchange (works everywhere).** Copy the boundary plane from the GPU to a pinned host buffer, exchange with MPI, copy the received plane into the GPU's ghost layer:

```cpp
size_t plane = (size_t)(nx + 2) * (ny + 2);          // one k-plane including ghosts
size_t pbytes = plane * sizeof(store_t);
// send my top interior plane up, receive my bottom ghost plane from below
CUDA_CHECK(cudaMemcpy(h_send, d_phi + IDX(0,0,nz), pbytes, cudaMemcpyDeviceToHost));
MPI_Sendrecv(h_send, plane, MPI_TYPE, up,   0,
             h_recv, plane, MPI_TYPE, down, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
CUDA_CHECK(cudaMemcpy(d_phi + IDX(0,0,0), h_recv, pbytes, cudaMemcpyHostToDevice));
// repeat in the other direction; use MPI_PROC_NULL for the ends of the chain
```

This costs two PCIe copies per halo, so halo time will often dominate on the GPU and is an obvious target for the optimization stage. The MPI datatype must match `store_t` (`MPI_FLOAT`, `MPI_DOUBLE`, or `MPI_UINT16_T` for raw `__half` bits).

**CUDA-aware MPI (optional).** If the OpenMPI build on your cluster is CUDA-aware, you can pass device pointers directly to `MPI_Sendrecv` and skip the explicit copies. Do not assume it: the cluster's `OpenMPI/4.1.5-GCC-12.3.0` module may not be built with CUDA support. Check with `ompi_info --parsable --all | grep mpi_built_with_cuda_support:value` (it prints `true` when supported), and test with a small program before relying on it.

**Overlap (the optimization).** Update the interior cells first, which need no halo data, while the halo exchange is in flight, then update the boundary planes once the halos arrive. On the GPU this uses two CUDA streams and `cudaMemcpyAsync` with pinned buffers, with MPI progressing on the CPU in between. It is easy to get wrong, so do it only after the plain staged exchange is validated, and compare results bit for bit against the non-overlapped version.

**Reductions across ranks.** Each rank reduces its slab on the GPU, copies one FP64 partial sum to the host, and calls `MPI_Allreduce` with `MPI_DOUBLE`. Note that `MPI_Allreduce` itself does not guarantee the summation order, so two runs on different rank counts may differ in the last bits. That is expected; compare across rank counts to a tolerance, not exactly.

## Profiling and debugging tools

Use a correctness tool first, a timeline profiler second, and a kernel profiler last. All four run from the command line, so they work inside Slurm jobs; copy the report files off the cluster and open them in the Nsight GUI on your own machine.

```bash
# build for debugging and for profiling
nvcc -O0 -g -G  -arch=sm_XX -o diff_dbg  src/*.cu     # -G: device debug info, slow, debug only
nvcc -O3 -lineinfo -arch=sm_XX -o diff    src/*.cu     # -lineinfo: source lines in profiles

# 1. correctness: out-of-bounds, races, uninitialized reads, bad barriers
compute-sanitizer --tool memcheck  ./diff_dbg small_case
compute-sanitizer --tool racecheck ./diff_dbg small_case
compute-sanitizer --tool initcheck ./diff_dbg small_case
compute-sanitizer --tool synccheck ./diff_dbg small_case

# 2. timeline: where does time go across kernels, copies and MPI?
nsys profile -o report_timeline --stats=true ./diff case

# 3. one kernel in depth: bandwidth, occupancy, stall reasons
ncu --set full -k jacobi_sweep -o report_kernel ./diff case
```

**What each tool answers.**

| Question | Tool | What to look at |
| --- | --- | --- |
| Does the kernel read or write out of bounds? | `compute-sanitizer --tool memcheck` | Reports the kernel, thread and address; run on a tiny mesh because it is slow |
| Is there a data race, as in a Gauss-Seidel sweep that is not really red-black? | `--tool racecheck` | Shared-memory hazards; for global-memory races, compare results across runs |
| Is time going to compute, halo copies, or MPI? | Nsight Systems | The timeline rows for kernels, memcpy and MPI; the stats table of total time per kernel |
| Is a kernel near the bandwidth limit? | Nsight Compute | Memory throughput as a percent of peak, DRAM bytes, and the roofline section |
| Why is a kernel slow? | Nsight Compute | Achieved occupancy, warp stall reasons, uncoalesced access warnings |

**Debugging habits that save days.**

- Keep a CPU reference for every kernel and a test that compares the two. Most GPU bugs are visible as a diff on a 16³ mesh long before they matter.
- Shrink the problem: a 1-block, 1-thread launch (`<<<1,1>>>`) running your kernel serially isolates logic bugs from race bugs.
- `printf` works inside kernels but floods the output; gate it on one thread, for example `if (i == 5 && j == 5 && k == 5)`.
- NaNs spread: add a debug check that scans the flux for `isnan` after each phase to find which kernel produced the first one.
- Remember asynchrony. A kernel error may be reported by a later, unrelated CUDA call; the `CUDA_CHECK` plus `cudaDeviceSynchronize()` pattern in debug builds points at the right line.

The project asks for profiling evidence of the bottleneck. The Nsight Systems timeline plus one Nsight Compute bandwidth figure for the sweep kernel is that evidence.

## Learning path: exercises in order

Do these in sequence, each in its own small file before touching the solver. Each one introduces one idea from this document and has a pass check; move on only when it passes. With no deadline, take as long as each needs.

1. **Hello GPU.** Print the device name, compute capability, SM count, memory size and memory clock from `cudaGetDeviceProperties`. *Pass:* you can state your GPU's theoretical bandwidth in GB/s from the memory clock and bus width.
2. **Vector add.** `c[i] = a[i] + b[i]` for 10 million elements, with `CUDA_CHECK` everywhere. *Pass:* matches the CPU result exactly, and you can explain why the grid size uses a rounding-up division.
3. **Measure bandwidth.** Time a device-to-device copy kernel with events and compute GB/s. *Pass:* within about 20 percent of the theoretical number; this is your ceiling for every later kernel.
4. **3D indexing.** Fill a padded 3D array so each cell holds `i + 100*j + 10000*k`, copy back and verify. *Pass:* every cell correct, including that ghost cells are untouched.
5. **Jacobi sweep.** The kernel from the first-kernel section against a CPU twin. *Pass:* 100 sweeps agree to about 1e-13 in FP64.
6. **Red-black sweep.** Against a CPU red-black twin. *Pass:* same agreement, and convergence about twice as fast as Jacobi in iteration count.
7. **Sum reduction.** The reduction kernel with FP64 and FP32 accumulators on an array of 16.8 million values. *Pass:* the FP64 version matches a long-double CPU sum to about 1e-15 relative; you can show the FP32 accumulator is worse, and two runs are bit-identical.
8. **Whole GPU solver.** One-group power iteration entirely on the device, copying back only k each outer step. *Pass:* reproduces the analytic cosine-mode k from the topic document to discretization error.
9. **Bandwidth check of the sweep.** Effective GB/s of the red-black sweep versus exercise 3. *Pass:* you know what percent of the ceiling you reach and have one hypothesis for the gap.
10. **Precision typedefs.** Build the solver with `store_t` as double and float. *Pass:* both run; the FP32 k differs from FP64 by a number you can report in pcm.
11. **Halo exchange with two ranks.** Staged copies through pinned host memory on two GPUs or two ranks. *Pass:* the same flux as a single-GPU run, to tolerance.
12. **Profile.** One Nsight Systems timeline and one Nsight Compute report of the sweep. *Pass:* you can say in one sentence what the bottleneck is, with a number from the report.
13. **Optional: tiled kernel and FP16 storage.** Only after step 12. *Pass:* a before-and-after time and an honest account of the accuracy.

## References to read

I wrote this document from general knowledge and did not open these sources while drafting, so they are listed by name without links, and API details and flags should be checked against the current NVIDIA documentation for the CUDA version installed on your cluster (`nvcc --version`).

- NVIDIA, *CUDA C++ Programming Guide*: the chapters on the programming model, memory hierarchy and shared memory.
- NVIDIA, *CUDA C++ Best Practices Guide*: coalescing, occupancy and the profile-optimize loop.
- NVIDIA, *Nsight Systems* and *Nsight Compute* user guides, and the `compute-sanitizer` documentation.
- NVIDIA Developer Blog, "Finite Difference Methods in CUDA C++" (Paulius Micikevicius): the 3D tiling approach used in the optimization section.
- Mark Harris, "Optimizing Parallel Reduction in CUDA": the classic walk-through behind the reduction kernel.
- David Kirk and Wen-mei Hwu, *Programming Massively Parallel Processors*: a textbook treatment of stencils, reductions and tiling.
- Your MPI implementation's documentation on CUDA-aware MPI (for OpenMPI, the "CUDA" section of its FAQ).
