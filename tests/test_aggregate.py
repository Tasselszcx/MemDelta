"""Toy outcomes for the fold and task weighting rules."""

from copy import deepcopy

import pytest

from memdelta.aggregate import aggregate
from memdelta.cli import PERMA_CORE


def row(name, count, hits, variant=None, user=None):
    return {
        "benchmark": name,
        "seed": 42,
        "stage": "adapt",
        "compiler_sha256": "example",
        "writer_type": "standard",
        "projection": True,
        "gated": True,
        "n": count,
        "correct": hits,
        "accuracy": 100 * hits / count,
        "variant": variant,
        "test_user": user,
    }


def complete():
    reports = []
    for variant in PERMA_CORE:
        n = 705 if variant.endswith("_sd") else 389
        reports.append(row("perma", n - 9, n - 9, variant, 0))
        reports.extend(row("perma", 1, 0, variant, i) for i in range(1, 10))
    return reports + [row("prefeval", 1620, 810), row("personamem_v2", 5000, 1500)]


def test_users_and_benchmarks_have_equal_weight():
    scores = aggregate(complete())
    assert scores == {"perma": 10, "prefeval": 50, "personamem_v2": 30, "macro": 30}
    assert aggregate(complete()[:40]) == {"perma": 10}


def test_incomplete_and_mismatched_runs_fail():
    rows = complete()
    for invalid in (rows[1:], rows[:-1], rows + [rows[0]], []):
        with pytest.raises(ValueError):
            aggregate(invalid)
    for field in ("test_user", "n", "accuracy", "seed", "stage", "compiler_sha256", "gated"):
        invalid = deepcopy(rows)
        invalid[0][field] = 1
        with pytest.raises(ValueError):
            aggregate(invalid)
