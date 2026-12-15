# Monte Carlo neutron transport: Group 2 hands-on report

Dec 15, 2026 · @rui

## 1. The problem

We estimate the neutron flux and reaction rates in a homogeneous 2D slab with Monte Carlo, then parallelize the independent particle histories with OpenMP and MPI.

### Slide 1: Physical model

- Domain Ω = \[0, Lx\] × \[0, Ly\], one homogeneous material. Defaults: Lx = 4, Ly = 2, Σs = 0.8, Σa = 0.2, so Σt = 1 and the mean free path is 1.
- Monoenergetic particles, isotropic scattering, absorption ends the history.
- Three sources: uniform in the slab, a normal beam on the left face, or an isotropic source on the left face.
- Each of the four sides is either vacuum (the particle escapes) or reflective (specular reflection).

```latex
\Sigma_t = \Sigma_s + \Sigma_a, \qquad \ell = -\frac{\ln \xi}{\Sigma_t},\ \xi \sim U(0,1), \qquad p_a = \frac{\Sigma_a}{\Sigma_t},\quad p_s = \frac{\Sigma_s}{\Sigma_t}
```

### Slide 2: What we estimate

- One history: sample a position and a direction on the unit circle, fly a distance ℓ, handle any wall on the way, score the track, then collide. The particle is absorbed with probability pa; otherwise it scatters into a new direction.
- Track-length estimator: w × (track length in the bin) / V\_bin. Collision estimator: w / Σt at each collision.
- Per bin we report the flux, the absorption rate Σa φ and the scattering rate Σs φ. Over the whole slab we report the leakage and absorption fractions.
- Each history is one i.i.d. sample. We report the mean, the unbiased variance, a 95% confidence interval, the relative error R and the figure of merit.

```latex
\bar X = \frac{1}{N}\sum_{i=1}^{N} X_i, \qquad s^2 = \frac{1}{N-1}\sum_{i=1}^{N}(X_i-\bar X)^2, \qquad R = \frac{s/\sqrt{N}}{|\bar X|}, \qquad \mathrm{FOM} = \frac{1}{R^2 T}
```

## 2. Work organization and contributions

We split the project into 12 tasks across three areas. Each task was committed separately on a shared `main` branch, and the `ctest` suite was run after each change.

### Slide 3: Who did what

- **Ivan:** simulator integration, CMake, OpenMP, MPI and physical validation.
- **Rui:** algorithmic optimizations, statistics and benchmarks.
- **Leonardo:** code quality, documentation and final experimental results.

| # | Task | Owner |
| --- | --- | --- |
| 01 | Build configuration | Ivan |
| 02 | OpenMP parallelization | Ivan |
| 03 | CLI and CSV output | Ivan |
| 04 | Geometry and analytical tests | Ivan |
| 05 | Grid traversal optimization | Rui |
| 06 | Parallel tally aggregation | Rui |
| 07 | MPI and hybrid execution | Ivan |
| 08 | Variance reduction tests | Rui |
| 09 | Statistical and parallel tests | Rui |
| 10 | Code formatting | Leonardo |
| 11 | Benchmarks and visualization | Rui |
| 12 | Documentation and results | Leonardo |

The physics core came before these 12 tasks, between 7 and 12 December: the model and RNG, wall handling, tallies, splitting and roulette.

## 3. Architecture and key code

The solver is a header-only C++20 library. Each concern has its own header, and all hot functions are `inline`, so the compiler can inline across modules. Input is checked once, before the run starts; the transport loop itself has no assertions and throws no exceptions.

### Slide 4: One header per concern

| File | Responsibility |
| --- | --- |
| `model.hpp` | Geometry, cross sections, boundaries, variance-reduction settings; `validate()` runs once |
| `random.hpp` | `std::mt19937_64` seeded with `std::seed_seq{seed, rank, thread}`; samples in (0, 1), never 0 |
| `geometry.hpp` | Distance to the wall, specular reflection, cell-by-cell traversal of the grid |
| `tally.hpp` | Per-history scores, running sums and squares, standard errors, merging |
| `transport.hpp` | Source sampling, Russian roulette, splitting, the history loop |
| `parallel.hpp` | OpenMP history loop with per-thread tallies, MPI `Allreduce` of the moments |
| `main.cpp` | Command-line options, per-cell CSV, one-row summary with the full configuration |
| `tests/test.cpp` | Analytic, statistical and parallel checks, run by `ctest` (also on 2 MPI ranks) |

*Diagram: Histories run independently; tallies meet only at two reductions (one run through the code · from parallel.hpp, tally.hpp, main.cpp)*

Threads share nothing while histories run. Tallies are combined only twice: across threads in `merge_all`, then across ranks in `MPI_Allreduce`.

### Slide 5: Exact track-length tally by grid traversal

Each flight is split exactly at the grid lines it crosses. The loop steps from cell to cell using the distance to the next vertical and horizontal grid line (an Amanatides–Woo traversal). The cost is proportional to the number of cells crossed, and each step adds only one value. This implements the brief's tip to "decompose the segment and accumulate proportionally in each bin".

```cpp
for (double done = 0;;) {
    double next = std::min({tx, ty, l});            // next grid line or end of flight
    out[std::size_t(j) * m.nx + i] += w * (next - done);
    if (next >= l) return;
    done = next;
    if (tx <= ty) { i += d.x > 0 ? 1 : -1; tx += sx; }  // cross a vertical line
    else          { j += d.y > 0 ? 1 : -1; ty += sy; }  // cross a horizontal line
    i = std::clamp(i, 0, m.nx - 1);                   // guard against rounding only
    j = std::clamp(j, 0, m.ny - 1);
}
```

A flight that hits a reflective wall keeps its remaining distance and continues after the reflection.

### Slide 6: Variance reduction inside one history

- **Splitting:** a particle that crosses the surface x = split\_x in the +x direction becomes n copies of weight w/n. Each copy samples a fresh flight distance, which the memoryless exponential allows.
- **Russian roulette:** below the weight w\_cut, a particle survives with probability ps and its weight becomes w/ps; otherwise it is killed.
- Copies wait on a small stack inside the history and all score into the same `History`. The history therefore stays one i.i.d. sample, and the variance estimate remains valid with variance reduction switched on.

### Slide 7: Parallel design and reproducibility

- **RNG streams:** each (rank, thread) pair gets its own stream from `seed_seq{seed_lo, seed_hi, rank, thread}`.
- **Deterministic mapping:** `schedule(static)` always gives a thread the same histories. A run with the same N, ranks, threads and seed is therefore bitwise identical.
- **OpenMP:** each thread fills a private `Tallies`, so there are no atomics and no shared writes in the loop. `merge_all` then reduces bin by bin in parallel, adding the threads in a fixed order.
- **MPI:** `local_count` spreads the remainder of N over the first ranks. `MPI_Allreduce` sums the raw sums and squares, so the global standard error is computed from pooled moments, not from averaged errors.
- **Hybrid:** `MPI_THREAD_FUNNELED` is used; only the main thread calls MPI, outside the OpenMP regions. The reported time is the maximum over ranks.

## 4. Main results

The solver reproduces every analytic case we test within 5 standard errors, and its relative error falls as N^(-1/2). The measured numbers below still have to be filled in from a Release build on the presentation machine.

### Slide 8: Validation against analytic cases

| Case | Setup | Expected | Pass criterion |
| --- | --- | --- | --- |
| Pure absorber, leakage | Beam at x = 0, Σa = 0.7, Lx = 4 | e^(−Σa Lx) = 0.0608 | within 5 SE |
| Pure absorber, flux per bin | Same, 4 bins in x | (e^(−Σa x\_i) − e^(−Σa x\_i+1)) / Σa | absolute error < 0.012 |
| Closed reflective box | All sides reflective, Σa = 0.5 | mean path 1/Σa = 2; every history absorbed | within 5 SE; exact count |
| Pure scatterer, vacuum | Σa = 0 | every history leaks | exact count |
| Two estimators | Default slab, 200k histories | track-length = collision, in every bin | within 4 combined SE |
| Variance reduction | 4 copies at x = 2, roulette below 0.3 | same leakage as the analog run | within 5 combined SE |
| OpenMP | 2 threads vs 1 thread | same domain-average flux | within 5 combined SE |
| MPI | 2 ranks; exact moment probe + analytic leakage | pooled sums exact; leakage = 0.0608 | exact; within 5 SE |

### Slide 9: Statistical convergence

- The unit test checks that 4× more histories halves R (ratio 2 ± 0.2).
- `error_vs_n.png` plots R against N from 1,000 to 1,024,000 histories, with a fitted slope and an N^(-1/2) guide line.
- Fitted slope: **\[fill in, theory −0.5\]**.

### Slide 10: Parallel scalability

- `strong_omp.png`, `strong_mpi.png`: speedup and efficiency at a fixed N = 200,000.
- `weak_omp.png`, `weak_mpi.png`: efficiency with 100,000 histories per thread or per rank.
- `fom_vs_threads.png`: FOM against thread count. `hybrid.png`: rank × thread splits of one CPU budget.
- Each point is timed 3 times. The plot uses the fastest run and draws the spread as an error bar.
- Machine and results: **\[fill in: CPU, cores, speedup and efficiency at the largest thread and rank count\]**.

### Slide 11: Flux map

- `flux_map.png` shows the track-length flux over the Nx × Ny grid next to its relative-error map. The relative error should be lowest where the flux is highest.

To generate the numbers and plots:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build
cmake -S . -B build-mpi -DENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build-mpi -j
python scripts/scaling.py --exe build/neutron --mpi-exe build-mpi/neutron --study all
python scripts/plots.py --indir results
```

## 5. Comments and further developments

The baseline and the MPI+OpenMP stretch goal are complete. The next steps would make variance reduction more effective and remove the remaining per-history overheads.

### Slide 12: Lessons and next steps

- **Implicit capture:** today weights change only at a split, so roulette acts only on split copies. Survival biasing at each collision (w ← w · ps) would let roulette work everywhere.
- **Importance function I(x):** several splitting surfaces driven by an importance map, instead of the single surface we have now (stretch goal 4.2).
- **Sparse per-history tallies:** clear and accumulate only the bins a history touched. Today every history costs O(Nx × Ny), which dominates on fine grids.
- **Per-history RNG streams** (a counter-based generator such as PCG or Philox, keyed by history index): results would no longer depend on the thread and rank layout, and dynamic scheduling would become possible.
- **Batched SoA particle states** for vectorization, as the brief suggests.
- **Fission** Σf and a k-eigenvalue iteration, the optional extension in the brief.

## 6. Internal check: code against the brief

The code implements every required feature of the brief, plus the hybrid MPI+OpenMP stretch goal. The gaps are in the deliverables and the validation: no build instructions, no written report, no generated plots, no symmetry test with reflective boundaries, and no FOM comparison for variance reduction. This section is for the team; remove it before presenting.

### Requirements coverage

| Requirement (brief section) | Status | Where | Note |
| --- | --- | --- | --- |
| 2D slab, Σt = Σs + Σa (1.1) | Done | `model.hpp` | Fission (optional) not implemented |
| Uniform or boundary source (1.2) | Done | `transport.hpp` `source()` | `left` samples uniformly in angle over the inward half, not cosine-weighted; state this choice |
| Vacuum or reflective per side (1.2) | Done | `geometry.hpp` `reflect()`, `--reflect` |  |
| Transport assumptions and core loop (1.3, 2.1) | Done | `random.hpp`, `transport.hpp` `simulate()` | Remaining distance kept after a reflection |
| Track-length, collision estimators, reaction rates (2.2, 5.1) | Done | `geometry.hpp` `track()`, `main.cpp` CSV | Exact multi-bin decomposition |
| Mean, unbiased variance, 95% CI, R, FOM (2.3) | Done | `tally.hpp` `estimate()`, `main.cpp` | FOM computed only for the domain-average flux |
| RNG and per-rank, per-thread seeding (3.1, 3.2) | Done | `random.hpp` | `mt19937_64` + `seed_seq{seed, rank, thread}` |
| Russian roulette and splitting (4.1) | Done | `transport.hpp` | One splitting surface, +x crossings only |
| Importance function (4.2, stretch) | Missing |  |  |
| Per-thread tallies and manual reduction (5.1, 6.2) | Done | `parallel.hpp`, `merge_all` |  |
| MPI split, own streams, `Allreduce` (6.1) | Done | `parallel.hpp`, `main.cpp` |  |
| Hybrid MPI+OpenMP (6.3, stretch) | Done | `main.cpp` | `MPI_THREAD_FUNNELED` |
| Milestone 1: pure absorption decay | Done | `tests/test.cpp` | Leakage and per-bin flux against e^(−Σa x) |
| Milestone 1: scattering-only leakage vs mean free path | Partial | `tests/test.cpp` | Test only checks that every history leaks, which is always true when Σa = 0 |
| Milestone 2: CI and FOM with variance reduction | Partial | `tests/test.cpp` | VR is shown unbiased; no FOM comparison against the analog run |
| Milestone 3: parallel tallies match serial | Partial | `tests/test.cpp` | Only the domain average, at 2 threads; bins not compared; no repeatability test with threads > 1 |
| Milestone 4: strong and weak scaling, FOM vs threads | Partial | `scripts/scaling.py`, `scripts/plots.py` | Scripts complete; not run yet |
| Symmetry check with reflective boundaries (10) | Missing |  |  |
| Relative error O(N^(-1/2)) (10) | Done | `tests/test.cpp`, `error_vs_n.png` |  |
| Source with CMake build instructions (8) | Partial | `CMakeLists.txt`, `README.md` | README is 2 lines with a typo ("prothon"), no instructions |
| Plots of error, speedup, efficiency (8) | Partial | `scripts/plots.py` | No figures in the repo yet |
| Report, 4–6 pages, with RNG seeding details (8) | Missing |  |  |
| Debug assertions for probability and boundaries (9) | Missing |  | Add under `#ifdef NT_DEBUG`, which also follows the professor's note on checks |

### Issues found in the code

1. **No default build type** (`CMakeLists.txt`). A plain `cmake -S . -B build` with a single-config generator compiles without optimization, so every benchmark runs slow. Default `CMAKE_BUILD_TYPE` to `Release`.
2. **`merge_all` ignores `--threads`** (`tally.hpp:91`, `tally.hpp:104`). Its `omp parallel for` uses the default team size, so `--threads 1` still reduces on every core. `scaling.py` sets `OMP_NUM_THREADS`, so the sweeps are unaffected, but direct runs are. Pass `num_threads(threads)`.
3. **O(Nx × Ny) work per history** (`tally.hpp:19`, `tally.hpp:68`). `clear()` and `add()` touch every bin for every history, even though one history crosses only a few dozen cells. This costs little on the default 20 × 10 grid but dominates on fine grids, which allow up to 1000 × 1000 bins.
4. **One heap allocation per history** (`transport.hpp:49`). The `pending` vector is created for every history; reuse one buffer per thread.
5. **Repeated arithmetic at every collision** (`transport.hpp:60`, `transport.hpp:96`). `m.total()` and `m.absorb / m.total()` are recomputed at each step. Precompute 1/Σt and pa, and mark `total()`, `area()`, `bins()` and `index()` `constexpr`, as the professor suggests.

The professor's point on checks is already met. All validation happens once, in `main.cpp` and `Model::validate()`. The hot path contains only `std::clamp` rounding guards (`geometry.hpp:13`, `geometry.hpp:87`).

### To do before the presentation

- [ ] Make `Release` the default build type
- [ ] Pass `num_threads(threads)` to the two loops in `merge_all`
- [ ] README: how to build, test, run and plot (task 12)
- [ ] Run `scaling.py` and `plots.py` on the presentation machine; fill in slides 9 and 10
- [ ] Symmetry test: full slab with vacuum sides against a half slab reflective at x = Lx/2
- [ ] FOM of the analog run against splitting, for a deep-penetration beam
- [ ] Per-bin serial vs 2-thread comparison, and a 2-thread bitwise repeatability test
- [ ] Write the 4–6 page report (deliverable 8)
