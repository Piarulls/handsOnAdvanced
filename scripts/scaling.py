#!/usr/bin/env python3
"""Convergence and parallel-scaling driver for the neutron transport solver.

Sweeps history counts, OpenMP thread counts and MPI rank counts, parsing the
one-row summary CSV the solver writes to stdout. Every timing repetition is
recorded; aggregate with the minimum and quote the spread, since wall times on a
shared machine vary run to run while the physics digits do not.

Studies
  error        relative error vs history count, single thread
  strong-omp   fixed total histories, threads 1..max          -> speedup
  weak-omp     fixed histories *per thread*, threads 1..max   -> efficiency
  strong-mpi   fixed total histories, ranks 1..max
  weak-mpi     fixed histories *per rank*, ranks 1..max
  hybrid       rank x thread splits at a fixed CPU budget
  reference    one run that also writes flux.csv for the flux map

Examples
  python scripts/scaling.py --exe build/neutron
  python scripts/scaling.py --exe build/neutron --mpi-exe build-mpi/neutron --study mpi --cpus 1
  python scripts/scaling.py --exe build/neutron --max-threads 8 --n 400000 --reps 5
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

SUMMARY = [
    "n",
    "ranks",
    "threads",
    "seed",
    "seconds",
    "flux",
    "se",
    "relative",
    "fom",
    "leakage",
    "leakage_se",
    "absorption",
    "absorption_se",
    # The solver repeats its configuration on every summary row; carry it through so
    # a study CSV records which problem each timing came from.
    "lx",
    "ly",
    "nx",
    "ny",
    "scatter",
    "absorb",
    "source",
    "reflect",
    "split_x",
    "copies",
    "cutoff",
    "survival",
]


def ladder(limit: int) -> list[int]:
    """Powers of two up to limit, with limit itself appended when it is not one."""
    out, k = [], 1
    while k <= limit:
        out.append(k)
        k *= 2
    if out and out[-1] != limit:
        out.append(limit)
    return out


def invoke(exe, n, threads, ranks, launcher, out_file, extra):
    cmd = []
    if ranks > 1:
        if not launcher:
            raise RuntimeError("ranks > 1 needs --launcher (mpirun/mpiexec)")
        cmd += launcher + ["-n", str(ranks)]
    cmd += [str(exe), "--n", str(n), "--threads", str(threads), "--out", str(out_file)] + list(
        extra
    )
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)  # Match the OpenMP runtime to the requested team size.
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{proc.stderr.strip()}")
    rows = list(csv.DictReader(io.StringIO(proc.stdout)))
    if not rows:
        raise RuntimeError(f"no summary row from: {' '.join(cmd)}\n{proc.stdout}")
    return rows[0]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["rep"] + SUMMARY)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in ["rep"] + SUMMARY})
    print(f"  wrote {path}  ({len(rows)} rows)")


def sweep(cfg, cases, reps, exe, launcher, label):
    """cases: list of (n, threads, ranks). Returns rows tagged with repetition index."""
    rows = []
    for n, threads, ranks in cases:
        for rep in range(reps):
            row = invoke(exe, n, threads, ranks, launcher, os.devnull, cfg.extra)
            row["rep"] = rep
            rows.append(row)
        last = rows[-1]
        print(
            f"    {label}: n={n} ranks={ranks} threads={threads} "
            f"t={float(last['seconds']):.4f}s R={float(last['relative']):.3e}"
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--exe", default="build/neutron", help="serial/OpenMP binary")
    ap.add_argument("--mpi-exe", default=None, help="binary built with ENABLE_MPI=ON")
    ap.add_argument(
        "--launcher", default=None, help="MPI launcher, e.g. 'mpirun' or 'mpirun --bind-to none'"
    )
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--n", type=int, default=200_000, help="histories for the strong studies")
    ap.add_argument(
        "--per-unit",
        type=int,
        default=100_000,
        help="histories per thread/rank for the weak studies",
    )
    ap.add_argument("--max-threads", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--max-ranks", type=int, default=4)
    ap.add_argument("--cpus", type=int, default=8, help="CPU budget for the hybrid split study")
    ap.add_argument("--reps", type=int, default=3, help="timing repetitions per point")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--study",
        default="serial",
        choices=["serial", "mpi", "all"],
        help="serial: error + omp studies; mpi: rank studies; all: both",
    )
    ap.add_argument(
        "--extra",
        nargs=argparse.REMAINDER,
        default=[],
        help="extra solver flags, after everything else",
    )
    cfg = ap.parse_args()

    exe = Path(cfg.exe)
    if not exe.exists():
        print(f"error: {exe} not found -- build first, or pass --exe", file=sys.stderr)
        return 1
    out = Path(cfg.outdir)
    launcher = cfg.launcher.split() if cfg.launcher else None
    if launcher is None:
        found = shutil.which("mpirun") or shutil.which("mpiexec")
        launcher = [found] if found else None

    want_mpi = cfg.study in ("mpi", "all")
    want_serial = cfg.study in ("serial", "all")

    if want_serial:
        print("[error] relative error vs history count")
        cases = [(n, 1, 1) for n in [1000, 4000, 16_000, 64_000, 256_000, 1_024_000]]
        write(out / "error_vs_n.csv", sweep(cfg, cases, 1, exe, None, "error"))

        print(f"[strong-omp] fixed n={cfg.n}, threads {ladder(cfg.max_threads)}")
        cases = [(cfg.n, t, 1) for t in ladder(cfg.max_threads)]
        write(out / "strong_omp.csv", sweep(cfg, cases, cfg.reps, exe, None, "strong-omp"))

        print(f"[weak-omp] {cfg.per_unit} histories per thread")
        cases = [(cfg.per_unit * t, t, 1) for t in ladder(cfg.max_threads)]
        write(out / "weak_omp.csv", sweep(cfg, cases, cfg.reps, exe, None, "weak-omp"))

        print("[reference] single run that also writes flux.csv")
        invoke(exe, cfg.n, 1, 1, None, out / "flux.csv", cfg.extra)
        print(f"  wrote {out / 'flux.csv'}")

    if want_mpi:
        if not cfg.mpi_exe:
            print("skipping MPI studies: pass --mpi-exe", file=sys.stderr)
        elif not launcher:
            print("skipping MPI studies: no mpirun/mpiexec found", file=sys.stderr)
        elif not Path(cfg.mpi_exe).exists():
            print(f"skipping MPI studies: {cfg.mpi_exe} not found", file=sys.stderr)
        else:
            mexe = Path(cfg.mpi_exe)
            print(f"[strong-mpi] fixed n={cfg.n}, ranks {ladder(cfg.max_ranks)}")
            cases = [(cfg.n, 1, r) for r in ladder(cfg.max_ranks)]
            write(out / "strong_mpi.csv", sweep(cfg, cases, cfg.reps, mexe, launcher, "strong-mpi"))

            print(f"[weak-mpi] {cfg.per_unit} histories per rank")
            cases = [(cfg.per_unit * r, 1, r) for r in ladder(cfg.max_ranks)]
            write(out / "weak_mpi.csv", sweep(cfg, cases, cfg.reps, mexe, launcher, "weak-mpi"))

            # Use rank counts that divide the available CPU budget.
            splits = [(r, cfg.cpus // r) for r in ladder(cfg.cpus) if cfg.cpus % r == 0]
            print(f"[hybrid] rank x thread splits of {cfg.cpus} CPUs: {splits}")
            cases = [(cfg.n, t, r) for (r, t) in splits]
            write(out / "hybrid.csv", sweep(cfg, cases, cfg.reps, mexe, launcher, "hybrid"))

    print("\ndone. plot with:  python scripts/plots.py --indir", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
