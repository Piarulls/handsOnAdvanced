# Build and test

From the project directory, configure and build without MPI:

```bash
cmake -S . -B build -DENABLE_MPI=OFF -DENABLE_OPENMP=ON
cmake --build build -j
```

Run the tests:

```bash
ctest --test-dir build --output-on-failure
```

Run a simulation:

```bash
./build/neutron --n 10000 --threads 2 --out flux.csv
```

OpenMP can be disabled with `-DENABLE_OPENMP=OFF` if it is unavailable.
