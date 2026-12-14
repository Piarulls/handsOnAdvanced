# Build, test and performance study

## Build

Run these commands from the project directory to build with OpenMP.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_OPENMP=ON
cmake --build build -j
```

Build with MPI in a separate directory.

```bash
cmake -S . -B build-mpi -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_MPI=ON -DENABLE_OPENMP=ON
cmake --build build-mpi -j
```

Use `-DENABLE_OPENMP=OFF` for a build without OpenMP.

## Test

```bash
ctest --test-dir build --output-on-failure
ctest --test-dir build-mpi --output-on-failure
```

The MPI build also registers `unit_tests_mpi`, which runs on two ranks and
verifies the reduction of distributed tallies.

## Run

```bash
./build/neutron --n 10000 --threads 2 --out flux.csv
mpirun -n 4 ./build-mpi/neutron --n 1000000 --out flux.csv
```

The per-cell CSV goes to `--out`; a one-row summary (wall time, flux, relative error,
FOM, leakage, absorption) goes to stdout.

## Performance study and plots

`scripts/scaling.py` writes one CSV per study into `results/`. Use the OpenMP
build for the convergence, strong-scaling and weak-scaling studies.

```bash
python3 scripts/scaling.py --exe build/neutron --max-threads 8 \
    --n 4000000 --per-unit 1000000 --reps 5
```

For strong and weak scaling with Open MPI, place one rank on each core.
Set `--max-ranks` to fit the cores available on the machine. Using `--cpus 1`
limits the additional hybrid sweep to a one-rank, one-thread baseline.

```bash
python3 scripts/scaling.py --exe build/neutron --mpi-exe build-mpi/neutron \
    --launcher "mpirun --map-by core --bind-to core" --study mpi \
    --max-ranks 4 --cpus 1 --n 4000000 --per-unit 1000000 --reps 5
```

Generate the plots with NumPy and Matplotlib installed.

```bash
python3 scripts/plots.py --indir results
```

This produces error-vs-N with a fitted convergence exponent, speedup and parallel
efficiency for both OpenMP and MPI, weak-scaling efficiency, FOM vs threads, the
hybrid split comparison, and a flux heat map with its relative-error map.

Each CSV retains every repetition. The scaling plots use the minimum wall time.
The speedup error bars show the spread across repetitions at each resource count.
