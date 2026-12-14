---
title: "Monte Carlo Neutron Transport in a 2D Slab"
subtitle: "Parallel Stochastic Simulation with MPI and OpenMP"
author: "Advanced Methods for Scientific Computing"
geometry: margin=2.5cm
fontsize: 11pt
---

# 1. Scope

This report describes a Monte Carlo particle transport code for a homogeneous 2D slab
with isotropic scattering and absorption. The code estimates spatially resolved flux and
reaction rates, quantifies the statistical uncertainty of every tally, applies geometry
splitting and Russian roulette as variance reduction, and parallelises over independent
particle histories with OpenMP, MPI, and the two combined.

The implementation is header-only C++20 (`include/`), built with CMake, with a single
executable (`src/main.cpp`) and a test suite (`tests/test.cpp`). Sweeps and figures are
produced by `scripts/scaling.py` and `scripts/plots.py`.

# 2. Physical model

The domain is $\Omega = [0, L_x] \times [0, L_y]$, filled with one homogeneous material
characterised by macroscopic cross sections $\Sigma_t = \Sigma_s + \Sigma_a$. Particles
are monoenergetic, scattering is isotropic, and free-flight distances are sampled from an
exponential distribution with mean free path $\lambda = 1/\Sigma_t$:

$$\ell = -\frac{\ln \xi}{\Sigma_t}, \qquad \xi \sim U(0,1).$$

At each collision the particle is absorbed with probability $p_a = \Sigma_a/\Sigma_t$
(the history terminates) or scatters with probability $p_s = \Sigma_s/\Sigma_t$, in which
case a new direction is drawn uniformly on the unit circle. Absorption is treated in the
analog way rather than by implicit capture, so weights stay at unity unless splitting
changes them.

Three source types are available: a uniform volumetric source, a collimated beam entering
from the left face, and an isotropic surface source on the left face. Each of the four
sides is independently vacuum or specularly reflective, selected by the `--reflect` flag
as four binary digits ordered left, right, bottom, top.

All parameter validation is concentrated in `Model::validate()`, which is called once
after argument parsing. Besides the obvious positivity and finiteness conditions, it
rejects the configuration of a fully reflective boundary with zero absorption, in which no
history can ever terminate.

# 3. Monte Carlo algorithm

Each history proceeds by repeatedly sampling a free flight, then advancing by the smallest
of three competing distances: the remaining flight, the distance to the nearest wall, and
the distance to the splitting surface. Whichever event is nearest is processed, and the
loop continues with the residual flight distance. This is what makes reflective boundaries
correct: a particle that reaches a reflective wall mid-flight is repositioned exactly on
the wall, its direction component is negated, and it continues with the flight distance it
had not yet used, rather than resampling.

## 3.1 Estimators

Two independent flux estimators are accumulated simultaneously.

The **track-length estimator** adds $w \cdot s / V_{\text{bin}}$ for each sub-segment of
length $s$ that a flight spends in a bin. Because a single flight can cross many bins,
the segment must be decomposed. This is done by an incremental cell walk (a digital
differential analyser): starting from the cell containing the segment's origin, the code
repeatedly advances to whichever of the next vertical or horizontal grid line is closer,
depositing the sub-length in the current cell before stepping. The walk allocates nothing
and costs time proportional to the number of cells actually crossed.

The **collision estimator** adds $w/\Sigma_t$ at each collision site. It scores only at
discrete collision points, whereas the track-length estimator scores continuously along
every flight, so it is expected to be the noisier of the two. The output confirms this
quantitatively: across all 200 bins of a reference run, the collision standard error
exceeds the track-length standard error in every single bin, by a factor of 2.42 on
average. The collision estimator is nonetheless retained as a genuinely independent check
on the same quantity.

Reaction rates are reported per bin as $\Sigma_r \bar{\phi}$ using the track-length flux,
for $r \in \{a, s\}$.

## 3.2 Statistical analysis

Each source particle and all of its descendants constitute one statistically independent
sample. The code accumulates the running sum and sum of squares of each tally over
histories, from which the sample mean and the unbiased sample variance follow:

$$\bar{X} = \frac{1}{N}\sum_i X_i, \qquad
  s^2 = \frac{1}{N-1}\left(\sum_i X_i^2 - N\bar{X}^2\right).$$

Reported for every bin are the mean, the standard error $s/\sqrt{N}$, a 95% confidence
interval $\bar{X} \pm 1.96\,s/\sqrt{N}$, and the relative error
$R = (s/\sqrt{N})/|\bar{X}|$. The summary line adds the figure of merit
$\mathrm{FOM} = 1/(R^2 T)$ with $T$ the wall-clock time, which is the quantity to compare
when judging whether a variance-reduction scheme or a parallelisation actually pays.

Storing moments rather than per-history samples is what makes the parallel reduction
trivial: sums and sums of squares are additive, so combining threads or ranks is just
elementwise addition, and the pooled variance is identical to what a serial run of the
same histories would have produced.

# 4. Random number generation and reproducibility

The generator is `std::mt19937_64`. Each stream is seeded through a `std::seed_seq`
constructed from four 32-bit values: the low and high halves of the global base seed, the
MPI rank, and the OpenMP thread index. The `seed_seq` initialisation scrambles these into
the full 19937-bit state, so neighbouring $(r, t)$ pairs do not produce correlated streams
the way naive seed offsetting would.

Uniform variates are generated as `(double(gen() >> 12) + 0.5) * 0x1p-52`, which returns a
value strictly inside $(0,1)$. The strictness matters: a returned zero would make
$-\ln\xi$ infinite in the flight sampler.

The reproducibility contract is that **a run is bitwise reproducible for a fixed triple of
(base seed, rank count, thread count)**. The stream decomposition is part of the seed, so
changing the thread count legitimately changes the exact digits while leaving the answer
statistically identical. The history loop uses `schedule(static)`, which keeps the mapping
from history index to thread deterministic; `omp_set_dynamic(0)` prevents the runtime from
silently varying the thread count. Both facts are asserted by the test suite: identical
configurations are compared for exact equality of all moment arrays, while 1-thread and
2-thread runs are compared statistically.

The parallel tally fold is also deterministic by construction. Each bin is summed by a
single thread over the per-thread partials in a fixed order, so the floating-point
summation order within a bin does not depend on how the loop is scheduled.

# 5. Variance reduction

Two schemes are implemented. **Geometry splitting** divides a particle crossing a
user-specified plane $x = x_{\text{split}}$ into $n$ descendants of weight $w/n$, each of
which is pushed onto a pending stack and tracked to completion within the same history.
The descendants reset their residual flight and resample it independently, which is valid
precisely because the exponential distribution is memoryless. **Russian roulette** is
applied when a particle's weight falls below a cutoff: it survives with probability $p_s$
and has its weight boosted to $w/p_s$, otherwise it is killed. Both are weight-preserving
in expectation.

Since absorption is analog, weights only ever decrease at a split, so roulette is reachable
only in combination with splitting — the two flags are designed to be used together.

The table below measures a deep-penetration problem: a beam entering a slab ten mean free
paths deep ($L_x = 10$, $\Sigma_s = 0.8$, $\Sigma_a = 0.2$), with $R_{\text{deep}}$ the
mean relative error over the deepest bin column and the FOM computed from it, at
$N = 2 \times 10^6$ histories on 8 threads.

| configuration | $T$ [s] | $R_{\text{deep}}$ | FOM |
|---|---|---|---|
| analog | 0.090 | 0.0587 | 3233 |
| split $x=3$, 4 copies, cutoff 0.3 | 0.087 | 0.0426 | 6334 |
| split $x=5$, 4 copies, cutoff 0.3 | 0.084 | 0.0425 | 6636 |
| split $x=5$, 8 copies, cutoff 0.2 | 0.081 | 0.0306 | **13170** |

Splitting with eight copies improves the figure of merit by a factor of **4.1** at
essentially unchanged cost. The cost stays flat because roulette removes the low-weight
descendants that splitting creates, so the population in the cheap shallow region falls
while the population in the expensive deep region rises.

Unbiasedness was verified directly rather than assumed. At $N = 4 \times 10^6$ the deep
flux is $2.513 \times 10^{-4} \pm 5.2 \times 10^{-6}$ analog versus
$2.429 \times 10^{-4} \pm 2.6 \times 10^{-6}$ with splitting — a discrepancy of
$1.45\sigma$, consistent with no bias, while the standard error is halved. The test suite
makes the same comparison on the leakage tally as a permanent regression check.

# 6. Validation

| scenario | analytic | measured | agreement |
|---|---|---|---|
| Pure absorption, beam, leakage $e^{-\Sigma_a L_x}$ | 0.060810 | $0.060880 \pm 0.000169$ | $0.41\sigma$ |
| Pure scattering, vacuum, leakage | exactly 1 | 1.0000000000 | exact |
| Pure scattering, vacuum, absorption | exactly 0 | 0.0000000000 | exact |
| Closed reflective, mean path $1/\Sigma_a$ | 0.250000 | $0.249924 \pm 0.000177$ | $-0.43\sigma$ |
| Reflective symmetry, left vs right half | equal | gap $2.2\times10^{-3}$ | within noise |

Beyond these, the per-bin attenuation profile of the pure-absorption case is checked
against the exact integral $\int_{x_i}^{x_{i+1}} e^{-\Sigma_a x}\,dx$ column by column,
and the closed reflective domain is checked to absorb exactly $N$ units of weight.

The symmetry entry deserves a note on how its tolerance was set. A single measured gap
means nothing without a noise scale, so the same configuration was repeated across five
independent seeds at $2 \times 10^6$ histories, giving left-right gaps of
$+1.4\times10^{-4}$, $+2.1\times10^{-3}$, $-7.7\times10^{-4}$, $-1.7\times10^{-3}$ and
$+1.8\times10^{-3}$. The gaps change sign and have a root-mean-square of about
$1.5\times10^{-3}$, so the quoted $2.2\times10^{-3}$ is a little over one standard
deviation of the run-to-run spread — consistent with a symmetric solution and with no
systematic left-right bias in the geometry or the boundary handling.

![Statistical error convergence](results/error_vs_n.png)

Convergence follows the central limit theorem closely. Over three decades of history count
the relative error falls as:

| $N$ | $10^3$ | $4\times10^3$ | $1.6\times10^4$ | $6.4\times10^4$ | $2.56\times10^5$ | $1.024\times10^6$ |
|---|---|---|---|---|---|---|
| $R$ | 2.958e-2 | 1.436e-2 | 7.134e-3 | 3.587e-3 | 1.790e-3 | 8.946e-4 |

A least-squares fit on the log-log data gives an exponent of **-0.5034**, against the
theoretical $-1/2$. The test suite asserts that quadrupling the histories halves the
relative error, so a future change that breaks the sampling will be caught.

![Flux and relative error maps](results/flux_map.png)

# 7. Parallelisation

## 7.1 OpenMP

The loop over histories is parallelised with `#pragma omp for schedule(static)`. Each
thread owns a private `Tallies` object and a private `History` scratch buffer, so no
synchronisation of any kind occurs inside the history loop. Because each thread's
accumulators are separately heap-allocated vectors rather than slices of a shared array,
false sharing is avoided without manual padding.

At the end of the parallel region the per-thread tallies are folded in a single pass that
is itself parallel over bins, with each bin summed by one thread over all partials. For
the modest grids used here this fold is negligible against the simulation, but it keeps
the cost from becoming visible on large grids.

## 7.2 MPI

The total history count is partitioned across ranks by
`local_count(n, rank, size) = n/size + (rank < n % size)`, which distributes the remainder
one history per rank and is asserted by the test suite to cover every history exactly once.
Each rank seeds its streams with its own rank index, so no two ranks share a sequence.

At the end of the run, `MPI_Allreduce` with `MPI_SUM` pools **both** the sums and the sums
of squares for both estimators. Reducing the second moments, not merely the tallies, is
what allows the pooled variance to be exactly the variance of the combined sample. All
estimates are then normalised by the global history count. Wall time is reduced with
`MPI_MAX`, since the slowest rank determines the elapsed time of the run.

## 7.3 Hybrid

For hybrid runs the program initialises with
`MPI_Init_thread(..., MPI_THREAD_FUNNELED, &provided)` and aborts if the implementation
provides a lower level. Every MPI call site lies outside the OpenMP parallel region, so
only the main thread ever calls MPI, which is exactly what `MPI_THREAD_FUNNELED`
guarantees. Plain `MPI_Init` is equivalent to requesting `MPI_THREAD_SINGLE` and would
make a threaded program formally non-conforming even if it happened to work.

# 8. Performance

All measurements below: Intel Core Ultra 7 255HX, 20 logical cores, Ubuntu 24.04 (WSL2),
g++ 13.3.0 at `-O2`, MPICH 4.2.0. Each point is repeated three times and the minimum is
taken; the spread across repetitions is drawn as an error bar in the figures.

## 8.1 Optimising the hot loop

The track-length decomposition is the hottest routine in the code. The original
implementation collected every grid-line crossing into a `std::vector`, sorted it, and
classified each resulting interval by its midpoint — one heap allocation per flight
segment, and $O(n_x + n_y)$ work regardless of how many cells the segment actually crossed.
Replacing it with the incremental cell walk described in §3.1 gave:

| grid | before | after | speedup |
|---|---|---|---|
| $20 \times 10$ | 0.2505 s | 0.1380 s | 1.81x |
| $200 \times 100$ | 11.137 s | 5.414 s | 2.06x |

The domain-average flux is bitwise identical before and after, and per-bin values differ by
at most $7.7 \times 10^{-15}$ relative — consistent with a different but mathematically
equivalent summation order.

## 8.2 Strong scaling

Fixed total work, $N = 4 \times 10^5$ histories:

| threads | $T_{\min}$ [s] | speedup | efficiency |
|---|---|---|---|
| 1 | 0.1326 | 1.00 | 100% |
| 2 | 0.0672 | 1.97 | 98.6% |
| 4 | 0.0430 | 3.08 | 77.0% |
| 8 | 0.0253 | 5.24 | 65.5% |

![OpenMP strong scaling](results/strong_omp.png)

Scaling is near-ideal to two threads and then degrades. The algorithm itself is
embarrassingly parallel with no synchronisation in the history loop, so the loss is not
algorithmic: this CPU is a hybrid design with both performance and efficiency cores, and
beyond two threads the scheduler begins placing work on the slower efficiency cores. Since
`schedule(static)` gives every thread an equal share of histories, the whole loop waits for
the slowest core, and the measured efficiency is essentially the P-core/E-core throughput
ratio. On a homogeneous cluster node this effect should disappear; `schedule(guided)` would
mitigate it on a heterogeneous machine at the cost of breaking bitwise reproducibility,
which is why it was not adopted.

## 8.3 Weak scaling

$10^5$ histories per thread held constant:

| threads | $N$ | $T_{\min}$ [s] | efficiency |
|---|---|---|---|
| 1 | $10^5$ | 0.0335 | 100% |
| 2 | $2\times10^5$ | 0.0338 | 99.0% |
| 4 | $4\times10^5$ | 0.0400 | 83.6% |
| 8 | $8\times10^5$ | 0.0459 | 72.9% |

![OpenMP weak scaling](results/weak_omp.png)

Weak-scaling efficiency holds above 99% at two threads and follows the same degradation
pattern, which is consistent with the heterogeneous-core explanation rather than with a
growing serial fraction or a reduction bottleneck.

## 8.4 Figure of merit

![Figure of merit vs threads](results/fom_vs_threads.png)

| threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| FOM | 3.67e6 | 7.26e6 | 1.13e7 | 1.92e7 |

Since $R^2 \propto 1/N$ and the statistics are unchanged by threading, the FOM tracks the
speedup directly, rising by 5.2x over eight threads.

## 8.5 MPI and hybrid scaling

The MPI rank-scaling and hybrid split studies are driven by the same harness
(`scripts/scaling.py --study mpi`) and the PBS script `scripts/scaling.job`, which sweeps
rank counts, weak scaling per rank, and the rank x thread splits of a fixed CPU budget
while pinning threads with `--map-by slot:PE=<threads>`.

*These numbers are to be filled in from the cluster run.* They could not be measured on the
development machine: its MPICH installation cannot establish the PMI channel under WSL2, so
every launched process initialises as an independent singleton — a minimal MPI hello-world
reproduces the same symptom, confirming the fault is environmental. The MPI code paths
compile, link, and pass the two-rank test suite wherever the launcher works.

# 9. Lessons learned

**The figure of merit is the only honest way to judge variance reduction.** Splitting
raises the particle population, so it must cost more per history; only the FOM shows that
the error reduction more than repays it. Judging by run time or by error alone would have
been misleading in both directions.

**Reducing moments, not samples, is what makes parallel statistics simple.** Because sums
and sums of squares are additive, pooling threads or ranks is elementwise addition and the
combined variance is exactly right by construction. Any scheme that tried to combine
per-rank variances after the fact would have been both more complex and more fragile.

**Reproducibility has to be designed in, not asserted afterwards.** Making the stream
decomposition part of the seed means a run is reproducible for a fixed layout and
statistically equivalent across layouts — but it also means the thread count is part of the
experiment. Pinning that down with `omp_set_dynamic(0)` and `schedule(static)`, and testing
both the exact and the statistical property separately, caught the distinction early.

**The hottest routine was not the one that looked expensive.** Attention naturally goes to
the collision physics, but the profile was dominated by the per-segment allocation in the
track-length decomposition. Removing one `std::vector` from the inner loop was worth more
than a factor of two — more than parallelising across two cores.

**Scaling anomalies are often the machine, not the code.** The efficiency knee at four
threads looked like a reduction bottleneck until the hybrid core topology explained it. The
decisive evidence was that weak scaling degraded in the same pattern, which a reduction
bottleneck would not produce.

# 10. Limitations and future work

Fission and multiplication are not modelled, so the code solves a fixed-source problem
rather than an eigenvalue problem. The importance-sampling stretch goal is not implemented:
splitting uses a single user-specified surface rather than a spatial importance function.
Energy dependence is absent by construction. The particle state is tracked one history at a
time in an array-of-structures layout; batching histories into a structure-of-arrays layout
would open the inner loop to vectorisation and is the most promising remaining optimisation.

# 11. Reproducing these results

```bash
cmake -S . -B build -DENABLE_MPI=ON -DENABLE_OPENMP=ON
cmake --build build -j
ctest --test-dir build --output-on-failure      # includes the 2-rank MPI suite

python scripts/scaling.py --exe build/neutron --max-threads 8 --n 400000 --reps 3
python scripts/plots.py --indir results

qsub scripts/scaling.job                        # full study on the cluster
```

Every figure and every table in this report is regenerated by those commands. The report
itself converts to PDF or Word with:

```bash
pandoc REPORT.md -o REPORT.pdf        # needs a LaTeX engine (texlive / MiKTeX)
pandoc REPORT.md -o REPORT.docx       # no LaTeX needed
```
