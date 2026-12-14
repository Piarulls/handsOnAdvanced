#!/usr/bin/env python3
"""Plots for the neutron transport report, from the CSVs scaling.py writes.

Produces, where the matching CSV exists:
  error_vs_n.png     relative error vs histories, log-log, against an N^(-1/2) guide
  strong_omp.png     speedup and parallel efficiency vs threads
  weak_omp.png       weak-scaling efficiency vs threads
  fom_vs_threads.png figure of merit vs threads
  strong_mpi.png     speedup and efficiency vs ranks
  weak_mpi.png       weak-scaling efficiency vs ranks
  hybrid.png         wall time across rank x thread splits of one CPU budget
  flux_map.png       track-length flux heat map, plus its relative-error map

Timings are aggregated by the minimum over repetitions (the least-contended run);
the spread across repetitions is drawn as an error bar so variability stays visible.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    print("error: needs matplotlib and numpy  (conda install matplotlib numpy)", file=sys.stderr)
    raise SystemExit(1)


def number(v):
    """Numeric fields become floats; configuration fields such as source and reflect are
    text and are kept as they are, so a row stays self-describing."""
    if v in ("", None):
        return float("nan")
    try:
        return float(v)
    except ValueError:
        return v


def load(path: Path):
    if not path.exists():
        return None
    with path.open(newline="") as fh:
        rows = [{k: number(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    return rows or None


def by(rows, key):
    """Group rows by an integer key, returning {value: [rows]} in ascending order."""
    g = defaultdict(list)
    for r in rows:
        g[int(r[key])].append(r)
    return dict(sorted(g.items()))


def times(group):
    """Per key: best time, and the (low, high) spread over repetitions."""
    keys = list(group)
    best = [min(r["seconds"] for r in group[k]) for k in keys]
    lo = [min(r["seconds"] for r in group[k]) for k in keys]
    hi = [max(r["seconds"] for r in group[k]) for k in keys]
    return keys, np.array(best), np.array(lo), np.array(hi)


def finish(fig, out: Path):
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")


def plot_error(rows, out):
    n = np.array([r["n"] for r in rows])
    rel = np.array([r["relative"] for r in rows])
    order = np.argsort(n)
    n, rel = n[order], rel[order]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.loglog(n, rel, "o-", label="measured relative error $R$")
    ax.loglog(n, rel[0] * np.sqrt(n[0] / n), "k--", alpha=0.6, label=r"$N^{-1/2}$ reference")
    # Fitted exponent is the headline number for the convergence section.
    slope = np.polyfit(np.log(n), np.log(rel), 1)[0]
    ax.set_xlabel("histories $N$")
    ax.set_ylabel("relative error $R = (s/\\sqrt{N})/|\\bar{X}|$")
    ax.set_title(f"Statistical error convergence (fitted slope {slope:.3f})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    finish(fig, out)
    return slope


def plot_strong(rows, out, unit, title):
    g = by(rows, unit)
    keys, best, lo, hi = times(g)
    base = best[0]
    speedup = base / best
    ideal = np.array(keys, dtype=float)
    eff = speedup / ideal
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    a1.errorbar(keys, speedup, yerr=[speedup - base / hi, base / lo - speedup],
                fmt="o-", capsize=3, label="measured")
    a1.plot(keys, ideal, "k--", alpha=0.6, label="ideal")
    a1.set_xlabel(unit)
    a1.set_ylabel("speedup")
    a1.set_title(f"{title}: speedup")
    a1.grid(True, alpha=0.3)
    a1.legend()
    a2.plot(keys, 100 * eff, "s-", color="tab:orange")
    a2.axhline(100, color="k", ls="--", alpha=0.6)
    a2.set_xlabel(unit)
    a2.set_ylabel("parallel efficiency [%]")
    a2.set_title(f"{title}: efficiency")
    a2.set_ylim(0, 115)
    a2.grid(True, alpha=0.3)
    finish(fig, out)


def plot_weak(rows, out, unit, title):
    g = by(rows, unit)
    keys, best, _, _ = times(g)
    # Weak scaling holds work per unit fixed, so ideal is constant time.
    eff = 100 * best[0] / best
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(keys, eff, "s-", color="tab:green", label="measured")
    ax.axhline(100, color="k", ls="--", alpha=0.6, label="ideal")
    ax.set_xlabel(unit)
    ax.set_ylabel("weak-scaling efficiency [%]")
    ax.set_title(f"{title} (work per {unit[:-1]} held fixed)")
    ax.set_ylim(0, 115)
    ax.grid(True, alpha=0.3)
    ax.legend()
    finish(fig, out)


def plot_fom(rows, out):
    g = by(rows, "threads")
    keys = list(g)
    fom = [max(r["fom"] for r in g[k]) for k in keys]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(keys, fom, "D-", color="tab:purple")
    ax.set_xlabel("threads")
    ax.set_ylabel(r"figure of merit  $1/(R^2 T)$")
    ax.set_title("Figure of merit vs threads")
    ax.grid(True, alpha=0.3)
    finish(fig, out)


def plot_hybrid(rows, out):
    labels, best = [], []
    seen = {}
    for r in rows:
        key = (int(r["ranks"]), int(r["threads"]))
        seen.setdefault(key, []).append(r["seconds"])
    for (ranks, threads) in sorted(seen):
        labels.append(f"{ranks}x{threads}")
        best.append(min(seen[(ranks, threads)]))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(labels, best, color="tab:blue")
    ax.set_xlabel("ranks x threads")
    ax.set_ylabel("wall time [s]")
    ax.set_title("Hybrid MPI+OpenMP splits at a fixed CPU budget")
    ax.grid(True, axis="y", alpha=0.3)
    finish(fig, out)


def plot_flux(path, out):
    with path.open(newline="") as fh:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    xs = sorted({r["x"] for r in rows})
    ys = sorted({r["y"] for r in rows})
    flux = np.full((len(ys), len(xs)), np.nan)
    rel = np.full((len(ys), len(xs)), np.nan)
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}
    for r in rows:
        flux[yi[r["y"]], xi[r["x"]]] = r["flux"]
        rel[yi[r["y"]], xi[r["x"]]] = r["relative"]
    extent = [min(xs), max(xs), min(ys), max(ys)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    im1 = a1.imshow(flux, origin="lower", extent=extent, aspect="auto", cmap="viridis")
    a1.set_title("Track-length flux")
    a1.set_xlabel("x")
    a1.set_ylabel("y")
    fig.colorbar(im1, ax=a1)
    im2 = a2.imshow(100 * rel, origin="lower", extent=extent, aspect="auto", cmap="magma")
    a2.set_title("Relative error [%]")
    a2.set_xlabel("x")
    a2.set_ylabel("y")
    fig.colorbar(im2, ax=a2)
    finish(fig, out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", default="results")
    ap.add_argument("--outdir", default=None, help="defaults to --indir")
    cfg = ap.parse_args()
    src = Path(cfg.indir)
    dst = Path(cfg.outdir) if cfg.outdir else src
    dst.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        print(f"error: {src} not found -- run scripts/scaling.py first", file=sys.stderr)
        return 1

    made = 0
    if (rows := load(src / "error_vs_n.csv")):
        slope = plot_error(rows, dst / "error_vs_n.png")
        print(f"    fitted convergence exponent: {slope:.4f}  (theory -0.5)")
        made += 1
    if (rows := load(src / "strong_omp.csv")):
        plot_strong(rows, dst / "strong_omp.png", "threads", "OpenMP strong scaling")
        plot_fom(rows, dst / "fom_vs_threads.png")
        made += 2
    if (rows := load(src / "weak_omp.csv")):
        plot_weak(rows, dst / "weak_omp.png", "threads", "OpenMP weak scaling")
        made += 1
    if (rows := load(src / "strong_mpi.csv")):
        plot_strong(rows, dst / "strong_mpi.png", "ranks", "MPI strong scaling")
        made += 1
    if (rows := load(src / "weak_mpi.csv")):
        plot_weak(rows, dst / "weak_mpi.png", "ranks", "MPI weak scaling")
        made += 1
    if (rows := load(src / "hybrid.csv")):
        plot_hybrid(rows, dst / "hybrid.png")
        made += 1
    if (src / "flux.csv").exists():
        plot_flux(src / "flux.csv", dst / "flux_map.png")
        made += 1

    if made == 0:
        print(f"no input CSVs in {src} -- run scripts/scaling.py first", file=sys.stderr)
        return 1
    print(f"\n{made} figure(s) in {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
