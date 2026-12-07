#!/usr/bin/env python3
"""Check an exact witness and optionally score the fixed contact-release search."""
import argparse
from csv import DictReader
from fractions import Fraction
from itertools import combinations
from pathlib import Path

SCALE = 10**15


def feasible(circles):
    return all(
        0 < radius < min(x, y, SCALE - x, SCALE - y) for x, y, radius in circles
    ) and all(
        (x - u)**2 + (y - v)**2 > (radius + other_radius)**2
        for (x, y, radius), (u, v, other_radius) in combinations(circles, 2)
    )


def strict_score(circles):
    """Find the smallest uniform integer decrement that makes the candidate strict."""
    high = min(radius for _, _, radius in circles) - 1
    if high < 0:
        return None

    def shrunk(decrement):
        return [(x, y, radius - decrement) for x, y, radius in circles]

    if not feasible(shrunk(high)):
        return None
    low = 0
    while low < high:
        middle = (low + high) // 2
        if feasible(shrunk(middle)):
            high = middle
        else:
            low = middle + 1
    return Fraction(sum(radius for _, _, radius in shrunk(low)), SCALE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("witness", type=Path)
    parser.add_argument("search_directory", type=Path, nargs="?")
    parser.add_argument("--disks", type=int, choices=(26, 32), default=26)
    args = parser.parse_args()
    with args.witness.open(newline="") as stream:
        witness = [tuple(Fraction(row[key]) * SCALE for key in ("x", "y", "radius"))
                   for row in DictReader(stream)]
    if len(witness) != args.disks or not feasible(witness):
        parser.error(f"witness must contain {args.disks} strictly feasible disks")
    baseline = sum(radius for _, _, radius in witness) / SCALE
    print(f"Exact feasible witness: {baseline}")
    if args.search_directory is None:
        return

    import numpy as np

    candidates = sorted(args.search_directory.glob("layer_*/*.npz"))
    if not candidates:
        parser.error("search directory has no contact-release endpoints")
    scores = []
    for candidate in candidates:
        with np.load(candidate, allow_pickle=False) as archive:
            coordinates = archive["z"].reshape(args.disks, 3)
            circles = [tuple(round(float(value) * SCALE) for value in row) for row in coordinates]
        score = strict_score(circles)
        if score is not None:
            scores.append((score, candidate.relative_to(args.search_directory)))

    if not scores:
        parser.error("no candidate could be made strictly feasible at the scoring precision")
    best, path = max(scores)
    print(f"Strict witnesses: {len(scores)}/{len(candidates)} endpoints")
    print(f"Best strict endpoint: {path} (sum {best})")
    print(f"Best endpoint minus published score: {float(best - baseline):+.12g}")
    print(f"Strictly feasible improvement: {best > baseline}")


if __name__ == "__main__":
    main()
