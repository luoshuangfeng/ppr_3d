#!/usr/bin/env python3
"""Run the quadratic Maxwell example and compare with the archived midpoint errors."""

import argparse
import csv
import io
import math
import os
from pathlib import Path
import subprocess
import sys

from convergence_plot import plot

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference" / "errors.csv"
METHODS = ("original", "paired", "corrected")
REGIONS = ("all", "paired", "one_sided")
LEVELS = tuple(range(2, 8))
FAMILIES = (1, 2)
ERROR_RTOL = 1e-4  # Regression tolerance on the errors, separate from MINRES.


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", type=int, choices=LEVELS,
                        help="levels to run (default 2 3 4, or 2 through 7 for archived data)")
    parser.add_argument("--families", nargs="+", type=int, choices=FAMILIES,
                        default=FAMILIES, help="element families (default 1 2)")
    parser.add_argument("--threads", type=int, default=2, help="OpenMP threads (default 2)")
    parser.add_argument("--output", type=Path, help="directory for generated CSV and SVG files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--executable", type=Path, help="use a prebuilt executable")
    mode.add_argument("--reference-only", action="store_true",
                      help="tabulate archived results without building or solving")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    args.levels = sorted(set(args.levels or (LEVELS if args.reference_only else LEVELS[:3])))
    args.families = sorted(set(args.families))
    args.output = args.output or ROOT / "results" / ("archive" if args.reference_only else "run")
    if args.output.resolve() == REFERENCE.parent:
        parser.error("choose an output directory outside reference/")
    return args


def build():
    directory = ROOT / "build"
    subprocess.run(["cmake", "-S", str(ROOT), "-B", str(directory),
                    "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", str(directory), "--parallel", "2"], check=True)
    return directory / "quadratic"


def read_errors(stream):
    records = {}
    for row in csv.DictReader(stream):
        key = int(row["family"]), int(row["level"]), row["region"]
        if key in records or key[2] not in REGIONS:
            raise ValueError(f"Duplicate or unexpected record {key}")
        row["edges"] = int(row["edges"])
        if row["edges"] <= 0:
            raise ValueError(f"Empty edge set {key}")
        for method in METHODS:
            value = float(row[method])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {method} error for {key}")
            row[method] = value
        records[key] = row
    return records


def check_partition(rows):
    all_edges, interior, one_sided = rows
    if all_edges["edges"] != interior["edges"] + one_sided["edges"]:
        raise ValueError("Inconsistent free-edge counts")
    if one_sided["original"] != one_sided["paired"]:
        raise ValueError("Pairing changed the single-patch result on a one-sided edge set")
    for m in METHODS:
        combined = math.hypot(interior[m], one_sided[m])
        if not math.isclose(all_edges[m], combined, rel_tol=1e-10):
            raise ValueError(f"Inconsistent partition of {m} error")


def solve(executable, family, level, threads, reference):
    job = subprocess.run([str(executable), str(level), str(family)], check=True,
                         stdout=subprocess.PIPE, text=True,
                         env=dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE"))
    data = read_errors(io.StringIO(job.stdout))
    keys = [(family, level, region) for region in REGIONS]
    if set(data) != set(keys):
        raise ValueError("Executable returned an unexpected family, level or edge set")
    rows = [data[k] for k in keys]
    check_partition(rows)
    maximum = 0.0
    for key, row in zip(keys, rows):
        target = reference[key]
        if row["edges"] != target["edges"]:
            raise ValueError(f"Different number of edges for {key}")
        for method in METHODS:
            difference = abs(row[method] / target[method] - 1)
            if difference > ERROR_RTOL:
                raise ValueError(f"{key} {method}: obtained {row[method]:.12g}, "
                                 f"expected {target[method]:.12g}, relative difference {difference:.3g}")
            maximum = max(maximum, difference)
    print(f"  PASS F{family} L{level}   corrected {rows[0]['corrected']:.8e}"
          f"   max. relative difference {maximum:.2e}", flush=True)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(directory, runs, source):
    summary, groups = [], []
    previous = {}
    for (family, level), rows in sorted(runs.items()):
        n = 2**level
        whole = rows[0]
        info = dict(source=source, family=family, level=level, n=n, cells=6*n**3)
        entry = dict(info)
        for m in METHODS:
            entry[m] = whole[m]
            prior = previous.get((family, level - 1))
            entry[m + "_order"] = math.log2(prior[m] / whole[m]) if prior else ""
        entry["corrected_pct_of_original"] = 100 * whole["corrected"] / whole["original"]
        summary.append(entry)
        previous[family, level] = whole
        for row in rows[1:]:
            scale = math.sqrt(n**3 / row["edges"])
            group = dict(info, region=row["region"], edges=row["edges"])
            for m in METHODS:
                group[m + "_rms"] = row[m] * scale
            group["paired_over_corrected"] = row["paired"] / row["corrected"]
            groups.append(group)

    write_csv(directory / "convergence.csv", summary)
    write_csv(directory / "edge_rms.csv", groups)
    plot(directory / "convergence.svg", summary, source)


def main():
    args = parse_args()
    with REFERENCE.open(encoding="utf-8", newline="") as stream:
        reference = read_errors(stream)
    if set(reference) != {(f, l, r) for f in FAMILIES for l in LEVELS for r in REGIONS}:
        raise ValueError("Incomplete or unexpected reference data")
    args.output.mkdir(parents=True, exist_ok=True)
    source = "archive" if args.reference_only else "computed"
    if args.reference_only:
        print("Using archived errors only. No new solves.")
    else:
        executable = args.executable.resolve() if args.executable else build()
        print("Checking each run against reference/errors.csv", flush=True)

    runs = {}
    for level in args.levels:
        for family in args.families:
            if args.reference_only:
                rows = [reference[family, level, r] for r in REGIONS]
                check_partition(rows)
            else:
                rows = solve(executable, family, level, args.threads, reference)
                # Preserve completed solves even if a subsequent fine level is interrupted.
                write_csv(args.output / f"F{family}_L{level}.csv", rows)
            runs[family, level] = rows
    report(args.output, runs, source)
    print(f"{len(runs)} cases ({source}). Results in {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Error: {exc}")
