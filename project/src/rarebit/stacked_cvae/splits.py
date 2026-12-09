"""Donor folds and roles."""

from __future__ import annotations
import hashlib
import numpy as np
from rarebit.errors import InputError
from rarebit.provenance import stable_hash


def indices(data, names):
    """Rows of the cells of the named donors."""
    return np.flatnonzero(np.isin(data["donors"], names))


def role_rows(data, role, *, test_condition=None):
    """One outer fold's rows as every step uses them: development, final_optimize and final_checkpoint among the
    fit-eligible cells; temperature and threshold among the readout-eligible cells; test, every cell of the test
    donors (of test_condition only, when given)."""
    eligible = data["fit_eligible"]
    readout = data.get("readout_eligible", eligible)

    def among(names, mask):
        rows = indices(data, names)
        return rows[mask[rows]]

    test = indices(data, role["test"])
    if test_condition:
        test = test[data["condition"][test] == test_condition]
    return dict(development=among(role["development"], eligible), temperature=among(role["temperature"], readout),
                threshold=among(role["threshold"], readout), final_optimize=among(role["final_optimize"], eligible),
                final_checkpoint=among(role["final_checkpoint"], eligible), test=test)


def grouped_roles(donors, *, outer_folds=None, seed=20260906):
    """Donor roles per outer fold (test, temperature, threshold, development with inner folds), fixed by name hashes.
    outer_folds (None: one per donor) must be at least 1."""
    if outer_folds is not None and outer_folds < 1:
        raise InputError(f"--outer-folds {outer_folds}: must be at least 1")
    names = sorted(set(map(str, donors)))
    if len(names) < 8:
        raise InputError(
            "At least eight independent units are required for the separated fitting roles."
        )
    order = sorted(
        names, key=lambda x: hashlib.sha256(f"{seed}:{x}".encode()).hexdigest()
    )
    k = min(len(names), outer_folds or len(names))
    folds = []
    for i in range(k):
        test = order[i::k]
        available = sorted(
            set(names) - set(test),
            key=lambda x: hashlib.sha256(f"{seed}:{i}:{x}".encode()).hexdigest(),
        )
        t = 2 if len(available) >= 10 else 1
        temperature = available[:t]
        threshold = available[t : t + 2]
        dev = available[t + 2 :]
        if len(dev) < 4:
            raise InputError(
                "Grouped outer split leaves insufficient development units."
            )
        inner = []
        for j in range(3):
            assess = dev[j::3]
            remaining = [d for d in dev if d not in assess]
            if len(remaining) < 2:
                raise InputError(
                    "Inner fit has no distinct optimizer and checkpoint units."
                )
            inner.append(
                dict(
                    fold=f"inner_{j}",
                    optimize=remaining[1:],
                    checkpoint=remaining[:1],
                    assess=assess,
                )
            )
        row = dict(
            outer=f"fold_{i:02d}",
            test=sorted(test),
            temperature=temperature,
            threshold=threshold,
            development=dev,
            final_optimize=dev[1:],
            final_checkpoint=dev[:1],
            inner=inner,
        )
        groups = [
            set(row[n]) for n in ["test", "temperature", "threshold", "development"]
        ]
        assert set.union(*groups) == set(names) and all(
            not a & b for j, a in enumerate(groups) for b in groups[:j]
        )
        assert sorted(d for x in inner for d in x["assess"]) == sorted(dev)
        folds.append(row)
    assert sorted(d for r in folds for d in r["test"]) == names
    return {
        "outer_folds": folds,
        "seed": seed,
        "unit_count": len(names),
        "role_hash": stable_hash(folds),
        "authority": "physical_unit_exclusion_in_all_outer_upstream_fits",
        "one_temperature_unit_when_small_cohort": len(names) < 11,
    }
