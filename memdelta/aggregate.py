"""Summarize a complete PERMA Core run or the three-benchmark macro average."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from .cli import PERMA_CORE


def aggregate(results):
    results = list(results)
    for row in results:
        if any(type(row[k]) is not bool for k in ("projection", "gated")):
            raise ValueError("Expected boolean writer flags")
    fields = ("seed", "stage", "compiler_sha256", "writer_type", "projection", "gated")
    if len({tuple(row[k] for k in fields) for row in results}) != 1:
        raise ValueError("Expected one seed, stage, compiler and writer configuration")
    scores, perma = {}, {v: {} for v in PERMA_CORE}
    counts = {v: 0 for v in PERMA_CORE}
    for r in results:
        name, n = r["benchmark"], r["n"]
        if (
            type(n) is not int
            or type(r["correct"]) is not int
            or n <= 0
            or not 0 <= r["correct"] <= n
        ):
            raise ValueError("Invalid sample count")
        if not math.isfinite(r["accuracy"]) or abs(r["accuracy"] - 100 * r["correct"] / n) > 1e-6:
            raise ValueError("Inconsistent per-fold accuracy")
        if name == "perma":
            v, user = r["variant"], r["test_user"]
            if v not in perma or type(user) is not int or user in perma[v]:
                raise ValueError("Unknown or duplicate PERMA fold")
            perma[v][user] = r["accuracy"]
            counts[v] += n
        elif name in ("prefeval", "personamem_v2"):
            if name in scores or n != {"prefeval": 1620, "personamem_v2": 5000}[name]:
                raise ValueError("Incomplete or duplicate evaluation")
            scores[name] = r["accuracy"]
        else:
            raise ValueError("Unknown benchmark")
    users = set(perma["clean_sd"])
    if len(users) != 10 or any(set(folds) != users for folds in perma.values()):
        raise ValueError("Provide the same ten distinct users for every PERMA Core variant")
    if any(counts[v] != (705 if v.endswith("_sd") else 389) for v in PERMA_CORE):
        raise ValueError("Incomplete PERMA Core evaluation")
    if len(scores) == 1:
        raise ValueError("Add both PrefEval and PersonaMem-v2, or neither")
    scores["perma"] = mean(mean(folds.values()) for folds in perma.values())
    if len(scores) == 3:
        scores["macro"] = mean(scores.values())
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(aggregate([json.loads(p.read_text()) for p in args.reports]), indent=2))


if __name__ == "__main__":
    main()
