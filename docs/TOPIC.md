# Neutron Diffusion and Precision: The Topic in Depth

Oct 21, 2026 · @Raji Nasr Allah

The project computes k-eff, the largest eigenvalue of a coupled diffusion problem, on a 3D grid, and asks how many bits of floating-point precision that eigenvalue needs. This document builds the physics, the numerics and the floating-point theory in that order, so that each experiment in the build guide has a reason behind it.

## From chain reaction to k-eff

The quantity the project computes, k-eff, is the ratio of neutrons produced in one generation to neutrons lost in the previous one, and a reactor at steady power has k-eff equal to 1.

A neutron in a reactor core ends in one of three ways: it causes a fission, it is captured without fission, or it leaks out of the core. A fission releases on average a little over two new neutrons (about 2.4 for thermal fission of uranium-235). So the population in the next generation is:

```latex
k_{\text{eff}} = \frac{\text{neutrons produced by fission}}{\text{neutrons absorbed} + \text{neutrons leaked}}
```

- **k-eff = 1:** critical. The chain reaction sustains itself at constant power.
- **k-eff < 1:** subcritical. The population shrinks each generation.
- **k-eff > 1:** supercritical. It grows.

**Reactivity and pcm.** Deviations from criticality are tiny, so they are quoted as reactivity, and its unit is the pcm (per cent mille, one part in 100,000):

```latex
\rho = \frac{k_{\text{eff}} - 1}{k_{\text{eff}}}, \qquad 1\ \text{pcm} = 10^{-5}
```

For scale: the fraction of neutrons that are emitted with a delay after fission, which is what makes a reactor controllable, is roughly 650 pcm for uranium-235 fuel (approximate; it varies with fuel). A k-eff error of a few hundred pcm is therefore a physically large error, while verification of production codes is reported at the level of a few pcm. That gap is the reason the project asks what precision is enough.

**Why it is an eigenvalue problem.** A real reactor at steady power exactly balances production and loss, but a computer model with slightly wrong inputs will not. To make the steady equations solvable for any inputs, we divide the fission source by a number k, and ask which k makes a non-zero steady flux possible. That k is the largest eigenvalue of the problem, and the flux that goes with it is the eigenvector. The eigenvector also gives the power distribution, since fission power at each point is proportional to the local flux times the fission cross section.

So the solver produces two things, and the project reports both: **k-eff** (a single number, very sensitive to roundoff) and the **power shape** (a field, usually more robust). They can disagree in how much precision they need.

## Why diffusion, and where it fails

Diffusion theory replaces the full neutron transport equation with a much cheaper approximation that works well in the bulk of a reactor core and badly near strong absorbers and boundaries, which is why it is the standard whole-core method and also why its results are not the final word.

**What it replaces.** The exact neutron transport (Boltzmann) equation tracks neutrons as a function of position (3 variables), direction (2), energy (1) and time. That is up to six dimensions plus time and is expensive to solve for a whole core. Diffusion theory reduces it to one unknown per energy group and position, the scalar flux φ, by assuming neutrons behave like a gas spreading from high concentration to low (Fick's law):

```latex
\mathbf{J} = -D\,\nabla\phi, \qquad D = \frac{1}{3\,\Sigma_{tr}}
```

Here J is the net neutron current, D is the diffusion coefficient and Σ\_tr is the transport cross section (the inverse of the average distance a neutron travels before its direction is effectively randomized).

**When the assumption holds.** The approximation needs the neutron directions to be nearly isotropic. That is true deep inside a large region where absorption is weak compared with scattering, far from boundaries and sources.

**When it fails.**

- Near a vacuum boundary or the core edge, where neutrons stream outward and directions are far from isotropic. Codes compensate with boundary conditions such as an extrapolated boundary or a Marshak condition.
- Next to strong absorbers such as control rods, which depress the flux sharply over distances comparable to a neutron's mean free path.
- Around voids or low-density gaps, where neutrons stream rather than diffuse.
- At interfaces between very different materials, unless the interface coupling is treated carefully (see the discretization section).

**How industry uses it.** Production reactor analysis typically runs in two steps. A transport calculation on a single fuel assembly produces few-group cross sections averaged over the assembly. A 3D diffusion calculation (usually with a nodal method that has much coarser meshes than the one in this project) then solves the whole core with those cross sections. Our solver is the second step in a simplified form, using finite differences on a fine Cartesian mesh.

**What this means for the project.** Diffusion error against exact transport is a modelling error, and it is not what you are studying. The benchmark gives cross sections and a reference solution that were produced for the diffusion model itself, so your solver's job is to reproduce that model's answer. The precision study then asks how much further floating-point rounding moves the answer away from the FP64 result of the same model.

## The multigroup equations

Neutrons born in fission are fast, but most fissions are caused by slow (thermal) neutrons, so the model splits neutron energy into G groups and writes one balance equation per group, with groups coupled through scattering and fission. For group g:

```latex
-\nabla\cdot D_g \nabla\phi_g + \Sigma_{r,g}\,\phi_g = \sum_{g'\neq g}\Sigma_{s,g'\to g}\,\phi_{g'} + \frac{\chi_g}{k}\sum_{g'}\nu\Sigma_{f,g'}\,\phi_{g'}
```

Read it as a bookkeeping statement for neutrons in group g at each point: the left side is what is lost (leakage by diffusion, plus removal), the right side is what arrives (scattering in from other groups, plus fission neutrons born into group g).

| Symbol | Meaning | Units |
| --- | --- | --- |
| φ\_g | Scalar flux in group g (the unknown) | neutrons per cm² per s |
| D\_g | Diffusion coefficient of group g | cm |
| Σ\_r,g | Removal cross section: absorption plus scattering out of group g | 1/cm |
| Σ\_s,g'→g | Scattering cross section from group g' into group g | 1/cm |
| νΣ\_f,g' | Neutrons per fission times fission cross section | 1/cm |
| χ\_g | Fraction of fission neutrons born in group g (sums to 1) | none |
| k | Eigenvalue: the multiplication factor k-eff | none |

**Two groups, the usual test case.** Group 1 is fast and group 2 is thermal. Fission neutrons are all born fast (χ₁ = 1, χ₂ = 0), and neutrons only slow down (no scattering up in energy):

```latex
\begin{aligned}
-\nabla\cdot D_1\nabla\phi_1 + \Sigma_{r,1}\,\phi_1 &= \tfrac{1}{k}\left(\nu\Sigma_{f,1}\,\phi_1 + \nu\Sigma_{f,2}\,\phi_2\right)\\
-\nabla\cdot D_2\nabla\phi_2 + \Sigma_{a,2}\,\phi_2 &= \Sigma_{s,1\to2}\,\phi_1
\end{aligned}
```

where Σ\_r,1 = Σ\_a,1 + Σ\_s,1→2. The fast group is fed by fission, the thermal group is fed only by slowing down from the fast group, and the fission source needs both fluxes. That cross-coupling is what makes the problem an eigenvalue problem rather than a set of independent solves.

**Matrix form.** After discretization, stack the unknown fluxes of all groups and all cells into one vector φ. The equations become:

```latex
M\,\phi = \frac{1}{k}\,F\,\phi
```

M is the loss operator (leakage, removal, minus scattering in), F is the fission production operator. Both are huge sparse matrices that you never form explicitly in a stencil code. The eigenvalue k is the largest eigenvalue of M⁻¹F, and the flux is its eigenvector. Because the largest eigenvalue is positive and simple and the eigenvector is positive everywhere, simple iteration converges to it (next sections).

## Discretization: the 7-point stencil

On a Cartesian grid with the unknown at each cell centre, the diffusion operator for one group becomes a 7-point stencil: each cell couples to its six face neighbours, and the resulting matrix is sparse, symmetric and positive definite.

**The cell balance.** Integrate the group equation over one cell and apply the divergence theorem. The leakage becomes a sum over the six faces of the net current through each face, and Fick's law turns each current into a flux difference:

```latex
\sum_{f=1}^{6}\frac{D_f}{h_f^{2}}\left(\phi_c-\phi_{n(f)}\right) + \Sigma_{r}\,\phi_c = Q_c
```

Here c is the cell, n(f) its neighbour across face f, h\_f the mesh spacing in the direction of that face, D\_f the diffusion coefficient at the face, and Q\_c the right-hand side (scattering and fission source) at the cell. Written as a matrix row, the diagonal entry is the sum of all D\_f/h\_f² plus Σ\_r, and each of the six off-diagonal entries is minus D\_f/h\_f².

**Interface diffusion coefficient.** When two neighbouring cells have different materials, D\_f is not the average of the two values. Requiring the current to be continuous across the face gives the harmonic mean (for equal cell widths):

```latex
D_f = \frac{2\,D_c\,D_n}{D_c + D_n}
```

Using a plain arithmetic mean instead is a classic mistake. It still looks smooth but moves k-eff, and it is the first thing to check when a heterogeneous benchmark disagrees with its reference.

**Boundary conditions.** A boundary face has no neighbour cell, so its term is replaced:

- **Reflective or symmetry plane:** zero net current, so that face contributes nothing to the sum. This is how quarter-core symmetry is used.
- **Vacuum (Marshak):** no neutrons return from outside. For a face a distance h/2 from the cell centre, matching Fick's law to the vacuum current condition gives a boundary face term of 2D / (h (h + 4D)) added to the diagonal in place of D/h²:

```latex
\frac{2D}{h\,(h + 4D)}\,\phi_c \quad \text{(vacuum face, cell-centred mesh)}
```

The benchmark specification states which boundary condition to use on each face, sometimes as an albedo or as a zero-flux condition at an extrapolated boundary. Use exactly what it states.

**Accuracy and what to expect.** On smooth problems the scheme is second-order: halving h cuts the error in k by about a factor of four, which is the test in the build guide. With material discontinuities the observed order can fall below two, so a convergence study on the heterogeneous benchmark will show less than a fourfold improvement. That is normal, and it should not be mistaken for a bug.

**Properties you can rely on.** For each group the operator is an M-matrix: positive diagonal, non-positive off-diagonals, and diagonally dominant. That guarantees Gauss-Seidel and SOR converge and conjugate gradients applies, and it also guarantees the discrete solution stays positive.

## Power iteration and the inner solves

Power iteration finds the largest eigenvalue by applying M⁻¹F over and over; each application needs one sparse solve per energy group, and the stopping rule you choose decides how much of your measured error is precision and how much is unfinished iteration.

**The outer loop.** Starting from a positive guess for the flux and k = 1:

1. Compute the fission source S = Fφ from the current flux.
2. Solve the group equations with S/k as the source, one group at a time from fast to thermal, to get a new flux. With down-scatter only, one pass through the groups is exact; with up-scatter you iterate over groups.
3. Recompute the fission source from the new flux, and update k by the ratio of new to old total fission source: k\_new = k\_old × (ΣS\_new / ΣS\_old).
4. Normalize the flux (for example total fission source equal to 1). Without this the flux grows or shrinks every iteration, which is also essential for FP16 storage.
5. Stop when both k and the fission source have stopped changing within tolerance; otherwise go back to step 2.

**The inner solves.** Each group solve is a sparse system with a symmetric positive-definite 7-point matrix. Options, from simplest to best:

- Red-black Gauss-Seidel or SOR sweeps: trivial to parallelize on CPU and GPU, slow when the mesh is fine.
- Conjugate gradients with a simple preconditioner (diagonal, or symmetric Gauss-Seidel): faster, needs dot products, so it adds the global reductions that make precision interesting.
- Multigrid: far faster on fine meshes, and the plan lists it only as the scaling answer for the EuroHPC outline.

Inner solves do not need to be exact. A common practice is a fixed small number of sweeps per outer iteration, or a residual reduction of 10 to 100 times, because the outer iteration is still changing the source. Pick one rule and keep it the same in every precision configuration.

**How fast the outer loop converges.** The error shrinks each outer iteration by a factor called the dominance ratio d, the ratio of the second-largest eigenvalue to the largest. For a large, finely meshed core d is close to 1, for example 0.99 or higher, which means hundreds or thousands of outer iterations. Acceleration methods exist (Chebyshev extrapolation, Wielandt shift, coarse-mesh rebalance, CMFD) and production codes rely on them, but plain power iteration is enough for this project as long as you log the iteration count.

**Stopping rules, and why they matter for this study.** Two traps:

- **Resolution floor.** Float32 cannot represent changes smaller than about 6e-8 relative to the value, so a rule such as |Δk| < 1e-10 will never be satisfied in FP32 and the run goes on until the iteration cap. Use tolerances every configuration can reach. A reasonable starting point (adjust after looking at your data) is |Δk| < 1e-6 (about 0.1 pcm) and a relative L2 change in the fission source below 1e-5.
- **Unfinished iteration looks like precision error.** When d is near 1, the true error in the eigenvector can be about 1 / (1 − d) times the last change you saw. So the FP64 reference should be converged much tighter than the test runs, for example |Δk| < 1e-12, so that convergence error in the low-precision run is not mistaken for roundoff.

It is also worth running a second experiment at a fixed iteration count in every configuration, comparing the states after exactly N sweeps, because it removes the stopping rule from the comparison altogether.

## The solver loop, drawn

&#91;embedded content: power iteration · 5 steps, 1 decision, 1 loop\]

Each outer iteration updates the fission source, solves each group in turn, then updates k and tests convergence; the group solves are where memory traffic, and so precision, matters most.

## Analytic checks you can compute by hand

A bare homogeneous box has an exact eigenvalue you can compute with a calculator, and, better, the finite-difference version of the same box also has an exact eigenvalue, so you can test your solver to rounding level before any benchmark data is involved.

**One group, continuous answer.** For a box with sides a, b, c, uniform cross sections, and zero flux on the faces, the fundamental mode is a product of sines (a cosine product if you put the origin at the centre; it is the same function). Substituting it into the diffusion equation gives the buckling B² and k:

```latex
B^2 = \left(\frac{\pi}{a}\right)^2 + \left(\frac{\pi}{b}\right)^2 + \left(\frac{\pi}{c}\right)^2, \qquad k = \frac{\nu\Sigma_f}{\Sigma_a + D\,B^2}
```

Illustrative numbers (not a real reactor): D = 1.2 cm, Σ\_a = 0.020 /cm, νΣ\_f = 0.022 /cm, a 100 cm cube. Then B² = 3 × (π/100)² ≈ 2.961e-3 /cm², D·B² ≈ 3.553e-3 /cm, and k = 0.022 / (0.020 + 0.003553) ≈ 0.9341. Check this against your own arithmetic before using it as a test.

**One group, discrete answer.** On a cell-centred mesh of N cells per side with zero flux imposed at the faces (a ghost value equal to minus the cell value), the discrete eigenvectors are exactly sampled sines, and the discrete buckling replaces each (π/a)² by:

```latex
B_{h,x}^2 = \frac{4}{h_x^{2}}\,\sin^2\!\left(\frac{\pi}{2N_x}\right)
```

So the exact discrete k is the same formula with B\_h² = B²\_h,x + B²\_h,y + B²\_h,z. Your solver's k must match this to the iteration tolerance, whatever the mesh size. If it matches the continuous k but not the discrete k, or the other way round, the cause is the boundary treatment, not roundoff.

**Two groups.** From the two-group equations, the thermal flux equation gives φ₂ = Σ\_s,1→2 φ₁ / (D₂B² + Σ\_a,2), and substituting into the fast equation gives:

```latex
k = \frac{\nu\Sigma_{f,1} + \nu\Sigma_{f,2}\,\dfrac{\Sigma_{s,1\to2}}{D_2B^2 + \Sigma_{a,2}}}{D_1B^2 + \Sigma_{r,1}}
```

The same substitution of B\_h² for B² gives the exact discrete two-group value.

**The tests this gives you.**

| Test | What to compare | What a failure means |
| --- | --- | --- |
| Discrete check | Solver k against the discrete formula | Error should be near the iteration tolerance; anything larger is a bug in coupling, boundaries or the solver |
| Convergence order | Solver k against the continuous formula for N = 16, 32, 64, 128 | Error should fall about 4× per doubling; a flat or erratic curve points at the boundary condition or a loop bound |
| Flux shape | Solver flux against the sine product, normalized | Maximum relative difference should shrink as the mesh refines |
| Non-cubic box | Same box, different aspect ratios (a ≠ b ≠ c) | Catches swapped axes, which a cube hides |

Use a non-cubic box for at least one test. A cube is symmetric under swapping i, j and k, so an indexing bug that exchanges two axes passes silently.

## The IAEA 3D PWR benchmark

The IAEA 3D PWR problem is a classic two-group, three-dimensional diffusion benchmark of a pressurized-water reactor core, and it is the validation target for the Mid tier. Everything in this section is from general knowledge and marked approximate; the cross sections, geometry, boundary conditions and reference values must be taken from the benchmark specification itself, which I have not opened for this document.

**What it is, roughly.** The problem comes from the Argonne Code Center benchmark problem book (report ANL-7416 and its supplements). As I remember it: a PWR core of 177 fuel assemblies of 20 cm pitch, about 340 cm of active height with 20 cm axial reflectors, two energy groups, several material regions (fuel types, reflector) and a configuration with control rods partly inserted. It is usually run with quarter-core symmetry, using reflective faces on the symmetry planes and vacuum faces on the outside. A published reference k-eff is near 1.029 (approximate; the specification gives the exact value and the reference assembly power distribution).

**Why it is hard for a finite-difference code.**

- Control rods and the reflector are strong, sharp material changes, exactly where diffusion flux varies fastest and where finite differences converge slowest.
- The assembly pitch of 20 cm is far coarser than the mesh a plain finite-difference code needs. Expect to subdivide each assembly into 2×2, 4×4 or finer cells per side, and to study how k-eff and the assembly powers change as you refine.
- The benchmark reference is not the FP64 answer of your code on any mesh. It is a published answer from other codes, so even a correct solver shows a discretization difference from it that shrinks with mesh refinement.

**What this means for the precision study.** Keep two comparisons separate:

| Comparison | What it measures | Used for |
| --- | --- | --- |
| Your FP64 result versus the published reference | Discretization and modelling difference | Validation: show it shrinks with refinement and ends within the spread of published codes |
| Your FP32 or mixed result versus your own FP64 result on the same mesh | Precision error only | The research question |

The second row is the headline of the project. Do the precision study on one fixed mesh, fine enough that the first row is already small, and never subtract the published reference from a low-precision run and call the result precision error.

**Validation checks on this case.**

- Run FP64 on a sequence of meshes and plot k-eff against the number of cells per assembly side; it should approach a limit near the published value.
- Compare assembly-average powers with the published reference distribution; report the maximum and RMS relative difference, and the power peaking factor.
- Check symmetry: if the model is symmetric, the computed flux must be too, to tolerance. A symmetric input with an asymmetric output points at an indexing or boundary bug.
- Run the same case on 1, 2 and 4 ranks and 1 and 4 threads; k-eff must agree within the iteration tolerance.

**Take from the specification, do not guess:** the cross-section table for each material, the group constants including D and the scattering and fission data, the exact geometry and material map per axial layer, the control-rod positions of the configuration you run, the boundary condition on each face, the reference k-eff and the reference power distribution. If you cannot obtain the specification, fall back to a simpler heterogeneous 3D core you define yourself (the project plan already lists a simpler homogeneous core as the fallback), and say so in the report.

## Floating-point precision from first principles

Every floating-point operation rounds its exact result to the nearest representable number, so each addition or multiplication carries a relative error up to the format's unit roundoff u, and the formats differ in u by a factor of millions.

A floating-point number has a sign bit, an exponent that sets its magnitude, and a mantissa that sets its precision. The formats the project compares:

| Format | Bits (sign / exponent / mantissa) | Machine epsilon (2^-m) | Unit roundoff u | Decimal digits | Largest value | Smallest normal value |
| --- | --- | --- | --- | --- | --- | --- |
| FP64 | 64 (1 / 11 / 52) | about 2.2e-16 | about 1.1e-16 | about 16 | about 1.8e308 | about 2.2e-308 |
| FP32 | 32 (1 / 8 / 23) | about 1.2e-7 | about 6e-8 | about 7 | about 3.4e38 | about 1.2e-38 |
| FP16 | 16 (1 / 5 / 10) | about 9.8e-4 | about 4.9e-4 | about 3 | 65504 | about 6.1e-5 |
| BF16 | 16 (1 / 8 / 7) | about 7.8e-3 | about 3.9e-3 | about 2 | about 3.4e38 | about 1.2e-38 |

Machine epsilon is the gap between 1 and the next representable number; unit roundoff is half of it, the largest relative error of one correctly rounded operation. BF16 keeps the range of FP32 with far less precision and is not in the plan, but it is the reason FP16's narrow range matters. A useful rule: FP32 resolves about one part in 16 million, FP16 about one part in 2000.

**The model of one operation.** For a correctly rounded operation, the computed result is the exact result times (1 + δ) with |δ| at most u. Errors then enter in four ways that matter here:

- **Absorption.** Adding a small number to a large one can lose the small one completely. In FP32, 1 + 1e-8 equals 1.
- **Cancellation.** Subtracting two nearly equal numbers leaves a result whose leading digits cancelled, so the relative error of the difference is the rounding error of the inputs divided by the size of the difference.
- **Accumulation.** Summing N numbers one after another accumulates a worst-case relative error that grows like N times u, and a typical error that grows like the square root of N times u. Pairwise (tree) summation reduces the worst case to about log N times u, and Kahan (compensated) summation nearly removes it at the cost of extra operations. GPU block reductions are tree-like, so they behave much better than a serial loop.
- **Overflow and underflow.** Values outside the format's range become infinity or zero; FP16 hits both easily.

**Iterative refinement.** To solve A x = b with a low-precision solver and a high-precision answer, repeat: compute the residual r = b − A x in high precision, solve A d = r approximately in low precision, update x = x + d in high precision. Each cycle gains about as many digits as the low-precision solver delivers, and the loop reaches the accuracy of the high-precision residual as long as A is not too ill-conditioned. This is configuration D of the study. Its usefulness depends on the cost of the high-precision residual (one matrix-vector product, bandwidth-bound like the sweep itself) against the savings in the solves.

## Where precision error enters this solver

Roundoff reaches k-eff through five different routes in this solver, and the six precision configurations are designed so that each route can be switched on or off separately. The estimates below are order-of-magnitude reasoning to guide what you test, not results.

**1. Cancellation inside the stencil.** The stencil sums a large diagonal term and six large neighbour terms that nearly cancel for a smooth flux. The leakage term is the small difference left over, and its size relative to the individual terms is about (h/L)², with h the cell size and L the length over which the flux varies. For a mesh of 256 cells across a core, (L/h)² is about 65,000, so FP32 roundoff of about 6e-8 per term can become a relative error near 4e-3 in the leakage term of one cell. Rounding errors are random from cell to cell and largely average out in global quantities, so the effect on k is much smaller, but the argument predicts the **precision error grows as the mesh is refined**. That is directly testable by running configuration B at several mesh sizes.

**2. Stagnation of the iteration.** Gauss-Seidel and SOR update the flux by adding a correction. When a correction falls below half the spacing of representable numbers next to the stored value, it vanishes on rounding and the iteration stops improving, whatever the tolerance. The floor is near 6e-8 relative in FP32 and near 5e-4 in FP16, so FP16 storage should stall far above FP32.

**3. Global sums.** k is a ratio of sums over millions of cells (the new and old fission source), and the convergence norms are sums as well. Serial FP32 summation loses digits as N grows, tree-style GPU reductions much less, and an atomic-add reduction is also non-repeatable run to run. Configuration C isolates this route.

**4. Perturbed inputs.** Storing cross sections in FP32 changes each coefficient by up to about 6e-8 relative, which shifts k by an amount of the same order, roughly 0.006 pcm. This is negligible next to routes 1 to 3, so the input representation is unlikely to matter. Worth one test to confirm rather than assume.

**5. Message and storage rounding.** Sending halos in FP32 (configuration E) rounds only boundary-plane values, a small fraction of the cells, and storing the flux in FP16 (configuration F) rounds every value on every iteration.

**The backward-error view.** A floating-point solver does not return the exact answer to your problem. It returns something very close to the exact answer of a slightly different problem, where the difference is a perturbation of order u times a growth factor that depends on the problem. For k-eff, that reads: precision error in k is about u times a sensitivity that you can measure by comparing runs, and it can differ greatly between the eigenvalue and the power shape.

**Hypotheses, as predictions you can fail.**

| Config | Main route it isolates | Prediction to test |
| --- | --- | --- |
| B. FP32 everywhere | All routes at once | k-eff error of a few pcm to tens of pcm on a fine mesh, growing as the mesh is refined |
| C. FP32, FP64 reductions | Route 3 | Removes most of B's error if sums dominate; if not, sums were not the problem |
| D. FP32 inner, FP64 outer | Routes 1 and 2 | Recovers FP64-level k at a cost close to FP32 time, if the refinement converges |
| E. FP32 halos | Route 5 (communication) | Error much smaller than B; time saving appears only when halo time is a large share of runtime |
| F. FP16 storage | Routes 2 and 5 | Stalls near 1e-3 in flux unless corrections are stored in higher precision; likely partial or negative |

Every prediction here is a guess. If your data contradict one, that is a finding, and the build guide's experiment protocol tells you how to make the contradiction trustworthy.

## Measuring error in pcm, and separating its sources

The error you report is the difference between a low-precision run and the FP64 run of the same code on the same mesh, expressed as reactivity in pcm, and it only means something once you know the run-to-run noise floor.

**The formulas.** For a computed k and a reference k\_ref, the reactivity difference in pcm is:

```latex
\Delta\rho\ [\text{pcm}] = \left(\frac{1}{k_{\text{ref}}} - \frac{1}{k}\right)\times 10^{5}
```

For k close to 1 this is almost the same as (k − k\_ref) × 10⁵; use the reactivity form consistently and say so in the report. For the power distribution, define the cell power as P = Σ\_g νΣ\_f,g φ\_g, normalize so the sum over fuel cells is 1, and compare cell by cell:

```latex
e_i = \frac{P_i - P_i^{\text{ref}}}{P_i^{\text{ref}}}, \qquad e_{\max} = \max_i |e_i|, \qquad e_{\text{RMS}} = \sqrt{\tfrac{1}{N}\sum_i e_i^2}
```

Compute these only over fuel cells, and ignore cells whose reference power is below about 1 percent of the maximum, because dividing by a tiny reference inflates the relative error without meaning anything physically. The power peaking factor is the maximum cell power divided by the mean over fuel cells; report its difference as well.

**Where the total error comes from.** Against the published benchmark, the difference of your answer has several additive sources, and only one of them is the research question:

| Source | How to isolate it | Controlled by |
| --- | --- | --- |
| Modelling and discretization | FP64 run, tightly converged, versus the published reference; repeat on finer meshes | Mesh refinement |
| Unfinished iteration | FP64 at the working tolerance versus FP64 at a far tighter tolerance | Stopping rule |
| Roundoff (the question) | Low-precision run versus the FP64 run on the same mesh with the same stopping rule | Precision configuration |
| Parallel reordering noise | FP64 on 1, 2, 4, 8 ranks and thread counts, compared to each other | Reduction order |
| Hardware noise | The same job repeated on the same resources | Nondeterministic kernels |

**The noise floor.** Different rank counts change the order of summation, so even FP64 results differ in the last bits. Run FP64 on several rank and thread counts and record the spread of k in pcm. A precision error smaller than that spread cannot be distinguished from reordering, so state it as "below the noise floor of X pcm" rather than as a measured number.

**Protocol points that make the numbers trustworthy.**

- Use one mesh per comparison, one set of cross sections, one stopping rule, one `omega`, and identical compiler flags across all configurations.
- Converge the FP64 reference much tighter than the others so that the comparison is a precision comparison.
- Run each configuration several times (the plan says 5 to 10) and report the median with the spread, for time and for error.
- Report the error in k and in the power shape separately, and report the iteration counts, since a configuration may reach a similar error in more iterations and so cost more time.
- Always give the cost next to the error: time to solution, time per iteration, bytes moved per sweep, and halo bytes per exchange. The study is the trade-off, and a table of errors alone is not an answer.

## Glossary

| Term | Meaning in this project |
| --- | --- |
| k-eff | Effective multiplication factor: neutrons produced per neutron lost in one generation; the eigenvalue being computed |
| pcm | One part in 100,000 of reactivity (10⁻⁵) |
| Reactivity ρ | (k − 1) / k; the measure of distance from criticality |
| Flux φ | Neutron flux; the eigenvector, one value per cell per group |
| Group | One energy range of neutrons; the model uses few groups, often two |
| Cross section Σ | Probability per unit path length that a neutron undergoes a given reaction (1/cm) |
| D | Diffusion coefficient; sets how fast neutrons spread (cm) |
| Removal Σ\_r | Absorption plus scattering out of a group |
| νΣ\_f | Neutrons per fission times fission cross section; the production term |
| Fission source | Fission neutrons produced per cell, νΣ\_f times flux summed over groups |
| Power iteration | Repeated apply-and-normalize loop that converges to the largest eigenvalue |
| Dominance ratio | Ratio of second to first eigenvalue; controls how many power iterations are needed |
| Outer / inner iteration | Outer: power iteration on the fission source. Inner: the linear solve per group |
| Stencil | The pattern of neighbours one cell update reads; here 7 points |
| Halo (ghost) cells | Copies of neighbouring subdomain cells needed to apply the stencil at a boundary |
| Red-black ordering | Colouring cells by (i + j + k) parity so each colour updates in parallel |
| Buckling B² | Geometric curvature of the fundamental mode; sets the leakage in a bare box |
| Unit roundoff u | Largest relative error of one correctly rounded floating-point operation |
| Iterative refinement | Solve in low precision, compute residuals and update in high precision |
| Mixed precision | Using different number formats for storage, arithmetic and sums within one calculation |
| Bandwidth-bound | Run time set by memory traffic rather than by arithmetic |
| Strong / weak scaling | Fixed total problem on more processors / fixed work per processor on more processors |

## Reading to do first

These are listed by name from general knowledge; I did not open them while writing this document, so check each exists and says what is claimed before relying on it. The papers on GPU and MPI diffusion solvers, with links, are in the Related work table of the project plan.

**Reactor physics**

- Duderstadt and Hamilton, *Nuclear Reactor Analysis*: chapters on neutron diffusion, multigroup theory and numerical methods. A standard first textbook.
- Lewis, *Fundamentals of Nuclear Reactor Physics*: a shorter alternative with a clear treatment of criticality and multigroup diffusion.
- The Argonne Code Center benchmark problem book (ANL-7416 and supplements): the source of the IAEA 3D PWR problem. Obtain the actual specification before running the Mid tier.

**Numerics**

- Saad, *Iterative Methods for Sparse Linear Systems*: Gauss-Seidel, SOR, red-black ordering and conjugate gradients.
- Briggs, Henson and McCormick, *A Multigrid Tutorial*: only for the Ceiling tier and the scaling discussion.

**Floating point and mixed precision**

- David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic": the standard introduction to rounding, cancellation and absorption.
- Nicholas Higham, *Accuracy and Stability of Numerical Algorithms*: summation error, compensated summation and backward error.
- Work by Carson and Higham on mixed-precision iterative refinement, for configuration D.

**Order of reading.** Start with the first physics chapters until the multigroup equations feel routine, then Goldberg's paper, then the summation chapter in Higham. Leave the benchmark book until you are ready to run the Mid tier.
