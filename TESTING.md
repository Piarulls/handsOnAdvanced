# Build, test and performance study

## Build

From the project directory, configure and build without MPI:

```bash
cmake -S . -B build -DENABLE_MPI=OFF -DENABLE_OPENMP=ON
cmake --build build -j
```

OpenMP can be disabled with `-DENABLE_OPENMP=OFF` if it is unavailable. For the
hybrid build use `-DENABLE_MPI=ON`; the program then calls `MPI_Init_thread`
requesting `MPI_THREAD_FUNNELED` and aborts if the implementation cannot provide it.

## Test

```bash
ctest --test-dir build --output-on-failure
```

With `-DENABLE_MPI=ON` this registers a second test, `unit_tests_mpi`, that runs the
same suite on two ranks. That is the only thing that exercises `allreduce()`, so run
it before trusting any multi-rank result. To run one test on its own:

```bash
ctest --test-dir build -R unit_tests_mpi --output-on-failure
./build/unit_tests                      # fastest iteration: no ctest wrapper
```

## Run

```bash
./build/neutron --n 10000 --threads 2 --out flux.csv
mpirun -n 4 ./build/neutron --n 1000000 --threads 2 --out flux.csv
```

The per-cell CSV goes to `--out`; a one-row summary (wall time, flux, relative error,
FOM, leakage, absorption) goes to stdout.

## Performance study and plots

`scripts/scaling.py` drives the sweeps and writes one CSV per study into `results/`:

```bash
python scripts/scaling.py --exe build/neutron --max-threads 8 --n 400000 --reps 3
```

Add the MPI studies (strong, weak, and hybrid rank x thread splits) with:

```bash
python scripts/scaling.py --exe build/neutron --mpi-exe build/neutron \
    --launcher "mpirun --map-by slot:PE=1" --study all --max-ranks 4 --cpus 8
```

Then render the figures (needs `matplotlib` and `numpy`):

```bash
python scripts/plots.py --indir results
```

This produces error-vs-N with a fitted convergence exponent, speedup and parallel
efficiency for both OpenMP and MPI, weak-scaling efficiency, FOM vs threads, the
hybrid split comparison, and a flux heat map with its relative-error map.

Every timing repetition is recorded in the CSVs. The plots aggregate with the minimum
and draw the spread as an error bar, because wall times on a shared machine vary run
to run while the physics digits do not.

## On the cluster

`scripts/scaling.job` is a PBS script that builds, runs `ctest`, performs the full
sweep and plots it:

```bash
qsub scripts/scaling.job
```

It pins threads with `--map-by slot:PE=<threads>` and prints `--report-bindings`, so
check that output: an unpinned hybrid job oversubscribes cores and the timings become
meaningless.

## The report

`REPORT.md` converts to a 6-page document with the bundled template:

```bash
pandoc REPORT.md --reference-doc=scripts/reference.docx -o REPORT.docx
```

`scripts/reference.docx` sets A4, 10 pt body text and single spacing. Without it pandoc's
default styling runs the same content to ten pages. With a LaTeX engine installed,
`pandoc REPORT.md -o REPORT.pdf` uses the geometry in the document's own front matter
instead.
