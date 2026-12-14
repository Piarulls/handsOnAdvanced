---
title: "Monte Carlo Neutron Transport in a 2D Slab"
subtitle: "Parallel Stochastic Simulation with MPI and OpenMP"
author: "Advanced Methods for Scientific Computing"
geometry: margin=2.2cm
fontsize: 10pt
---

# 1. Scope

A Monte Carlo transport code for a homogeneous 2D slab with isotropic scattering and
absorption. It estimates spatially resolved flux and reaction rates, quantifies the
uncertainty of every tally, applies splitting and Russian roulette as variance reduction,
and parallelises over independent histories with OpenMP, MPI, and the two combined. The
implementation is header-only C++20 built with CMake, with one executable and a test suite;
sweeps and figures come from `scripts/scaling.py` and `scripts/plots.py`.

# 2. Physical model

The domain is $\Omega = [0, L_x] \times [0, L_y]$ with $\Sigma_t = \Sigma_s + \Sigma_a$.
Particles are monoenergetic, scattering is isotropic, and free flights are sampled as
$\ell = -\ln(\xi)/\Sigma_t$ with $\xi \sim U(0,1)$. At each collision the particle is
absorbed with probability $p_a = \Sigma_a/\Sigma_t$ and terminates, or scatters with
probability $p_s = \Sigma_s/\Sigma_t$ and redraws a direction uniformly on the unit circle.
Absorption is analog rather than implicit capture, so weights stay at unity unless splitting
changes them.

Three sources are available: uniform volumetric, a collimated beam on the left face, and an
isotropic surface source on the left face. The surface source is uniform in angle over the
inward half-circle; a source whose *angular flux* is isotropic inside the medium would
instead need $\cos\theta$ weighting, so the validations in §6 use the collimated beam and do
not depend on the choice. Each side is independently vacuum or specularly reflective.

`Model::validate()` concentrates all parameter checking and runs once after argument
parsing. Besides positivity and finiteness it rejects a fully reflective boundary with zero
absorption, in which no history can terminate.

# 3. Algorithm

Each history repeatedly samples a flight and advances by the smallest of three competing
distances: the remaining flight, the distance to the nearest wall, and the distance to the
splitting surface. The nearest event is processed and the loop continues with the residual
distance — which is what makes reflection correct, a particle reaching a wall mid-flight
being repositioned on it, its normal component negated, and continuing with the distance not
yet used rather than resampling.

**Estimators.** The track-length estimator adds $w s / V_{\text{bin}}$ for each sub-segment
of length $s$ a flight spends in a bin. Since one flight crosses many bins, the segment is
decomposed by an incremental cell walk: from the cell containing the origin, advance to
whichever of the next vertical or horizontal grid line is closer, depositing the sub-length
before stepping. It allocates nothing and costs time proportional to cells actually crossed.
The collision estimator adds $w/\Sigma_t$ at each collision site; scoring at discrete points
rather than continuously, it is noisier, and measurably so — its standard error exceeds the
track-length one in all 200 bins of a reference run, by 2.42x on average. Reaction rates are
reported per bin as $\Sigma_r \bar{\phi}$ from the track-length flux.

**Statistics.** Each source particle and its descendants form one independent sample. Running
sums and sums of squares give the mean and the unbiased variance
$s^2 = (\sum_i X_i^2 - N\bar{X}^2)/(N-1)$. Reported per bin are the mean, the standard error
$s/\sqrt{N}$, a 95% interval $\bar{X} \pm 1.96 s/\sqrt{N}$, and the relative error
$R = (s/\sqrt{N})/|\bar{X}|$; the summary adds $\mathrm{FOM} = 1/(R^2 T)$ with $T$ the wall
time. Storing moments rather than samples is what makes the parallel reduction trivial: sums
and sums of squares are additive, so combining threads or ranks is elementwise addition and
the pooled variance is exactly that of a serial run over the same histories.

# 4. Random numbers and reproducibility

The generator is `std::mt19937_64`, each stream seeded through a `std::seed_seq` built from
four 32-bit values: the two halves of the base seed, the MPI rank, and the OpenMP thread
index. The `seed_seq` scrambles these into the full state, avoiding the correlated streams
that naive seed offsetting gives. Uniform variates are
`(double(gen() >> 12) + 0.5) * 0x1p-52`, strictly inside $(0,1)$ — a returned zero would
make $-\ln\xi$ infinite in the flight sampler.

The contract is that **a run is bitwise reproducible for a fixed (base seed, rank count,
thread count)**. The stream decomposition is part of the seed, so changing the thread count
legitimately changes the digits while leaving the answer statistically identical.
`schedule(static)` keeps the history-to-thread map deterministic and `omp_set_dynamic(0)`
stops the runtime varying the thread count silently. Both are asserted: identical
configurations are compared for exact equality of all moment arrays, while 1- and 2-thread
runs are compared statistically. The parallel tally fold is deterministic too, each bin being
summed by one thread over the partials in fixed order.

Reproducing a result also requires knowing which problem produced it, so every summary row
repeats the full configuration and the sweep driver carries those columns into the study
CSVs. Arguments are parsed strictly: a token not consumed in full is rejected, so `--nx 8.9`
fails rather than silently meaning 8.

# 5. Variance reduction

**Splitting** divides a particle crossing $x = x_{\text{split}}$ into $n$ descendants of
weight $w/n$, each tracked within the same history; descendants reset and resample their
residual flight, valid precisely because the exponential is memoryless. **Russian roulette**
kills a particle below a weight cutoff unless it survives with probability $p_s$, in which
case its weight becomes $w/p_s$. Both preserve weight in expectation. Since absorption is
analog, weights only fall at a split, so roulette is reachable only together with splitting.

The table below is a deep-penetration problem — a beam into a slab ten mean free paths deep
($L_x = 10$, $\Sigma_s = 0.8$, $\Sigma_a = 0.2$) — with $R_{\text{deep}}$ the mean relative
error over the deepest bin column, at $N = 2\times10^6$ on 8 threads.

| configuration | $T$ [s] | $R_{\text{deep}}$ | FOM |
|---|---|---|---|
| analog | 0.075 | 0.0587 | 3846 |
| split $x=3$, 4 copies, cutoff 0.3 | 0.082 | 0.0426 | 6742 |
| split $x=5$, 4 copies, cutoff 0.3 | 0.074 | 0.0425 | 7455 |
| split $x=5$, 8 copies, cutoff 0.2 | 0.077 | 0.0306 | **13898** |

Eight copies improve the FOM by **3.6x** at essentially unchanged cost: roulette removes the
low-weight descendants splitting creates, so the population falls in the cheap shallow region
and rises in the expensive deep one. Unbiasedness was verified, not assumed — at
$N = 4\times10^6$ the deep flux is $2.513\times10^{-4} \pm 5.2\times10^{-6}$ analog against
$2.429\times10^{-4} \pm 2.6\times10^{-6}$ with splitting, a $1.45\sigma$ discrepancy with
the standard error halved. The suite makes the same comparison on leakage as a regression
check.

# 6. Validation

| scenario | analytic | measured | agreement |
|---|---|---|---|
| Pure absorption, beam, leakage $e^{-\Sigma_a L_x}$ | 0.060810 | $0.060880 \pm 0.000169$ | $0.41\sigma$ |
| Pure scattering, vacuum, leakage | exactly 1 | 1.0000000000 | exact |
| Pure scattering, vacuum, absorption | exactly 0 | 0.0000000000 | exact |
| Closed reflective, mean path $1/\Sigma_a$ | 0.250000 | $0.249924 \pm 0.000177$ | $-0.43\sigma$ |
| Reflective symmetry, left vs right half | equal | gap $2.2\times10^{-3}$ | $\approx 1.4\sigma$ |
| Weight balance, leakage + absorption | exactly 1 | 1.0000000000 | exact |
| Track-length vs collision estimator | equal | $\lvert z\rvert_{\max} = 1.29$, 32 bins | consistent |

The per-bin attenuation profile is additionally checked against
$\int_{x_i}^{x_{i+1}} e^{-\Sigma_a x}dx$ column by column.

Three rows need comment. **Weight balance** is an exact invariant, not a statistical one:
every history leaks or is absorbed carrying unit weight, so the tallies must sum to the
history count with no rounding slack — they do, exercising boundary and collision logic
jointly. **Estimator agreement** is the only check covering the collision estimator, an
entirely separate scoring path; over 32 bins the normalised discrepancy has mean
$|z| = 0.43$ and maximum 1.29. For **symmetry**, a single gap means nothing without a noise
scale, so five seeds were run, giving sign-changing gaps with RMS
$\approx 1.5\times10^{-3}$ — the quoted value is about one standard deviation of that spread.

![Statistical error convergence](results/error_vs_n.png){width=50%}

Convergence follows the central limit theorem over three decades:

| $N$ | $10^3$ | $4\times10^3$ | $1.6\times10^4$ | $6.4\times10^4$ | $2.56\times10^5$ | $1.024\times10^6$ |
|---|---|---|---|---|---|---|
| $R$ | 2.958e-2 | 1.436e-2 | 7.134e-3 | 3.587e-3 | 1.790e-3 | 8.946e-4 |

A log-log fit gives an exponent of **-0.5034** against the theoretical $-1/2$. The suite
asserts that quadrupling the histories halves the relative error.

![Flux and relative error maps](results/flux_map.png){width=76%}

# 7. Parallelisation

**OpenMP.** The history loop uses `#pragma omp for schedule(static)`. Each thread owns a
private `Tallies` and `History`, so no synchronisation occurs inside the loop; because the
accumulators are separately heap-allocated vectors rather than slices of a shared array,
false sharing is avoided without padding. The per-thread tallies are then folded in a single
pass that is itself parallel over bins.

**MPI.** Histories are partitioned as `n/size + (rank < n % size)`, the remainder spread one
per rank; the suite asserts this covers every history exactly once. Each rank seeds with its
own index. `MPI_Allreduce` with `MPI_SUM` then pools **both** the sums and the sums of
squares for both estimators — reducing the second moments, not merely the tallies, is what
makes the pooled variance exactly that of the combined sample. Wall time is reduced with
`MPI_MAX`, the slowest rank determining elapsed time.

**Hybrid.** Initialisation is
`MPI_Init_thread(..., MPI_THREAD_FUNNELED, &provided)`, aborting if less is provided. Every
MPI call lies outside the parallel region, so only the main thread calls MPI, exactly what
FUNNELED guarantees. Plain `MPI_Init` requests `MPI_THREAD_SINGLE` and would make a threaded
program formally non-conforming even where it happens to work.

# 8. Performance

Intel Core Ultra 7 255HX (8 performance + 12 efficiency cores, one thread per core), Ubuntu
24.04 under WSL2, g++ 13.3.0 at `-O2`, MPICH 4.2.0. Each point is repeated five times and
the minimum taken. The problem size was chosen so the shortest timing exceeds 0.2 s, after an
earlier sweep at $N = 4\times10^5$ gave 25 ms timings whose spread rivalled the effect being
measured.

## 8.1 Optimising the hot loop

The original track-length decomposition collected every grid-line crossing into a
`std::vector`, sorted it, and classified each interval by its midpoint: one heap allocation
per flight segment and $O(n_x + n_y)$ work regardless of cells crossed. Replacing it with the
incremental cell walk of §3 gave:

Timings are pinned to one core and the best of seven, with the history count scaled per grid
so each run lasts of order a second:

| grid | before | after | speedup |
|---|---|---|---|
| $20 \times 10$ (default) | 0.2325 s | 0.1326 s | **1.75x** |
| $60 \times 30$ | 0.8298 s | 0.6433 s | 1.29x |
| $200 \times 100$ | 1.7504 s | 1.4930 s | 1.17x |
| $500 \times 250$ | 3.9061 s | 3.8096 s | 1.03x |

No profiler was used: a 1.75x whole-program speedup from one routine implies it was about 43%
of run time on the default grid.

The speedup *shrinks* with refinement, which locates the benefit. It comes from removing the
per-segment heap allocation, a fixed cost per flight that matters most when the surrounding
work is small; on fine grids the routine becomes bound instead by tally memory traffic, which
both versions pay equally. At $500 \times 250$ the accumulators exceed 4 MB and the two
converge. The optimisation is worth having at the resolutions this study uses and worth
nothing where bandwidth dominates. An earlier single-shot run had reported 2.06x at
$200 \times 100$; repeating it showed a 25% spread, wider than the effect itself. A
performance number taken once is not a measurement.

The domain-average flux is bitwise identical before and after and per-bin values differ by at
most $7.7\times10^{-15}$ relative — the rewrite changed the cost, not the physics.

## 8.2 Strong scaling

Fixed total work, $N = 4\times10^6$:

| threads | $T_{\min}$ [s] | speedup | efficiency | | threads | $N$ | $T_{\min}$ [s] | weak eff. |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.3495 | 1.00 | 100% | | 1 | $10^6$ | 0.3330 | 100% |
| 2 | 0.6712 | 2.01 | 100.5% | | 2 | $2\times10^6$ | 0.3340 | 99.7% |
| 4 | 0.4185 | 3.22 | 80.6% | | 4 | $4\times10^6$ | 0.4202 | 79.3% |
| 8 | 0.2247 | 6.01 | 75.1% | | 8 | $8\times10^6$ | 0.4477 | 74.4% |

The right half is the weak-scaling study, $10^6$ histories per thread held constant. The
two-thread efficiency of 100.5% is not superlinear speedup, which this workload cannot
produce; it is the measurement floor, and it fixes the precision of every efficiency figure
here at roughly one percentage point.

![OpenMP strong scaling](results/strong_omp.png){width=80%}

![OpenMP weak scaling](results/weak_omp.png){width=50%}

Scaling is ideal to two threads then flattens. The loss is not algorithmic — the history loop
has no synchronisation — so three experiments were run to locate it:

| experiment | result | conclusion |
|---|---|---|
| Efficiency at $N = 4\!\times\!10^6$, $2\!\times\!10^7$, $10^8$ | 69.9%, 73.4%, 73.2% | Flat to within the scatter over 25x in work, and unchanged between the two largest sizes, where timings are longest and most reliable. A fixed serial cost such as the tally fold would drive efficiency steadily upward instead |
| Unpinned / pinned to cores 0–7 / pinned to alternate cores | 0.2285, 0.2267, 0.2255 s | Under 1.5% apart, so migration and core placement are not responsible |
| One thread on core 0, rest idle vs rest loaded | 1.327 vs 1.590 s | **1.20x slower on the same core with the same input**, so the loss is external to the code |

The third is decisive: nothing in the program is shared between those runs. The cause is the
processor lowering its clock as cores become active, ordinary all-core turbo behaviour. The
sweep stops at eight threads since this processor pairs eight performance with twelve
efficiency cores and going further would confound frequency with core type; on a homogeneous
node these figures should be a pessimistic bound.

Weak efficiency tracks strong efficiency to within the measurement precision established
above (99.7 vs 100.5, 79.3 vs 80.6, 74.4 vs 75.1), which is itself diagnostic: a serial
fraction or reduction cost enters the two differently, since weak scaling grows the work and
amortises a fixed overhead while strong scaling does not, whereas a per-thread throughput
loss affects both identically.

**Figure of merit.** FOM rises 3.61e6, 7.26e6, 1.17e7, 2.17e7 over 1, 2, 4, 8 threads. The
relative error is 4.53e-4 at every thread count, as it must be when the histories are
identical and only their distribution changes, so the FOM tracks the speedup directly. This
is the sense in which parallelisation is free: it buys time without costing variance, unlike
variance reduction, which trades one against the other.

## 8.3 MPI and hybrid scaling

The rank-scaling and hybrid studies use the same harness (`scripts/scaling.py --study mpi`)
and the PBS script `scripts/scaling.job`, sweeping rank counts, weak scaling per rank, and
the rank x thread splits of a fixed CPU budget, pinning with `--map-by slot:PE=<threads>`.

*These numbers are to be filled in from the cluster run.* They could not be measured on the
development machine, whose MPICH cannot establish the PMI channel under WSL2, so every
process initialises as an independent singleton; a minimal MPI hello-world reproduces the
symptom, confirming the fault is environmental. The MPI paths compile, link, and pass the
two-rank suite wherever the launcher works.

# 9. Lessons learned

**The FOM is the only honest way to judge variance reduction.** Splitting raises the particle
population and must cost more per history; only the FOM shows the error reduction repays it.
Run time or error alone would mislead in both directions.

**Reducing moments, not samples, makes parallel statistics simple.** Sums and sums of squares
are additive, so pooling threads or ranks is elementwise addition and the combined variance
is right by construction. Combining per-rank variances afterwards would be more fragile.

**Reproducibility must be designed in.** Making the stream decomposition part of the seed
gives reproducibility for a fixed layout and statistical equivalence across layouts, but also
makes the thread count part of the experiment — which is why the exact and statistical
properties are tested separately.

**An optimisation's worth is a property of the configuration, not of the code alone.**
Attention goes naturally to the collision physics, but the cost sat in a per-segment heap
allocation in the track-length decomposition; removing it was worth 1.75x on the default
grid, almost as much as a second core and free to run. Refining the grid shrank that benefit
to nothing, the routine becoming bound by tally memory traffic both versions pay.

**A plausible story about a performance result is worth little until a measurement
distinguishes it from the alternatives.** The efficiency knee first looked like a reduction
bottleneck, then like the scheduler migrating work onto efficiency cores. Both were
plausible; neither survived the size sweep or the pinning test. Without those checks this
report would have carried a confident and incorrect explanation of its own central result.

# 10. Limitations and future work

Fission is not modelled, so this is a fixed-source rather than an eigenvalue problem. The
importance-sampling stretch goal is absent: splitting uses one user-specified surface rather
than a spatial importance function. Energy dependence is absent by construction.

Russian roulette is applied once, when a particle leaves the pending stack, rather than
continuously — consistent with analog absorption, under which weight changes only at a split.
It does leave the surviving weight far below unity for a large splitting factor: with 64
copies and survival one half, a descendant is boosted from $1/64$ only to $1/32$, where an
iterated roulette targeting a fixed weight would reduce dispersion further. This costs
variance, not correctness.

Particle state is tracked one history at a time in an array-of-structures layout; batching
into a structure-of-arrays layout would open the inner loop to vectorisation, and is the most
promising remaining optimisation now that the allocation is gone.

# 11. Reproducing these results

Every figure and table here is regenerated by these commands, and this document by
`pandoc REPORT.md --reference-doc=scripts/reference.docx -o REPORT.docx`.

```bash
cmake -S . -B build -DENABLE_MPI=ON -DENABLE_OPENMP=ON && cmake --build build -j
ctest --test-dir build --output-on-failure      # includes the 2-rank MPI suite
python scripts/scaling.py --exe build/neutron --n 4000000 --per-unit 1000000 --reps 5
python scripts/plots.py --indir results         # qsub scripts/scaling.job on the cluster
```
