# Precision and Parallelism in a 3D Neutron Diffusion Solver

A finite-difference power-iteration solver for the 3D neutron diffusion eigenvalue equation, built to study floating-point precision requirements and parallel scaling on a modern HPC node.

**k-eff** (the effective multiplication factor) is the dominant eigenvalue of the diffusion operator. Reactor calculations need it to within a few pcm (1 pcm = 10⁻⁵). This project asks: how much floating-point precision does that actually require, and how does each parallelisation strategy scale?

## Key results

| Question | Answer |
|---|---|
| Can FP32 replace FP64? | With FP64 accumulators (config C), roundoff is +1 pcm at 256³ — sufficient |
| FP32 accumulators (config B)? | −60 pcm at 256³ — same magnitude as the stopping-rule error |
| OpenMP at 32 threads, 128³ | 11.4× speedup, E=36% |
| MPI at 32 ranks, 128³ | 21.0× speedup, E=66% (no fork/join overhead) |
| GPU vs 32 CPU cores, 256³ | 6.9× faster (bandwidth-bound; advantage grows with mesh size) |
| Two-node TCP scaling | 7.6–51.5× **slower** than one-node — negative result; InfiniBand required |
| Weak scaling at 32 ranks | E=14% — collapses due to L3 cache overflow, not network |

## Solver

- **Algorithm**: power iteration (outer), red-black Gauss–Seidel sweeps (inner), 7-point finite-difference stencil
- **Parallelism**: serial C, OpenMP, MPI with 1D z-slab decomposition, CUDA (one thread per cell), MPI+CUDA
- **Precision**: three configs controlled by `src/precision.h`; no `-ffast-math`; FMA pinned off (`-ffp-contract=off`, `--fmad=false`)
- **Validation**: matches discrete box analytic formula to 10⁻¹²; SciPy eigensolver to 5×10⁻¹³; second-order convergence confirmed (ratio 3.998–4.000)

## Precision configurations

| Config | Compute | Accum | Roundoff at 256³ |
|---|---|---|---|
| A (oracle) | FP64 | FP64 | — |
| B | FP32 | FP32 | −60 pcm |
| C | FP32 | FP64 | +1 pcm |

Config C is the mixed-precision analogue of FP16 forward pass + FP32 gradient accumulation in LLM training.

## Repository layout

```
src/           solver source (C + CUDA)
analysis/      Python scripts to regenerate all figures from committed CSVs
results/       raw timing CSVs (committed; standard library only to read)
figures/       SVG figures for the report
docs/          REPORT.md, BUILD.md (stage spec), TOPIC.md (physics), CUDA.md
slurm/         Slurm job scripts for the iesci cluster
tests/         correctness tests (make test)
env/           module load scripts (modules.sh, modules_gpu.sh)
tools/         MPI stub header for local syntax checks
```

## Reproduce

Regenerate all figures from committed CSVs on any machine with Python 3 (no cluster, no CUDA):

```bash
python3 analysis/stage4_pcm.py      # Figure 1: precision error
python3 analysis/stage5_timing.py   # Figure 2: GPU vs 1 CPU core
python3 analysis/stage6_speedup.py  # Figure 3: OpenMP speedup
python3 analysis/stage9.py          # Figures 4–6: MPI scaling
python3 analysis/stage14_numbers.py # All numbers cited in docs/REPORT.md
```

Full reproduction (rerunning cluster jobs) is documented in `REPRODUCE.md`.

## Build

```bash
make                        # FP64 serial (config A)
make PREC=fp32              # FP32 compute, FP64 accum (config C)
make PREC=fp32 ACC=real     # FP32 throughout (config B)
make OMP=1                  # OpenMP
make MPI=1                  # MPI
make MPI=1 OMP=1            # Hybrid
make GPU=1                  # CUDA (cluster only; requires Apptainer container)
make test                   # correctness tests
```

Cluster environment: `source env/modules.sh` (CPU/MPI) or `source env/modules_gpu.sh` (CUDA). See `REPRODUCE.md` for exact module versions.

## Hardware

- **CPU node (haskell)**: 2× AMD EPYC 9755, 128 cores, 2 sockets, ~192 MB L3 total
- **GPU**: NVIDIA RTX 6000 Ada (compute capability 8.9, ~672 GB/s memory bandwidth)
- **Network**: OpenMPI ob1/TCP — 300 µs latency, 35 MB/s bandwidth (UCX unavailable)

## Report

`docs/REPORT.md` — full write-up with all results, bottleneck analysis, and EuroHPC scale-up plan.
