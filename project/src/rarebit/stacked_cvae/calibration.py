"""Temperature and release thresholds: fitting them, and applying them to predictions."""

from __future__ import annotations
import numpy as np
import pandas as pd
from rarebit.errors import InputError
from rarebit.thresholds import (
    hierarchical_release,
    parent_probabilities,
    empirical_core_apply,
    empirical_core_fit,
    empirical_screen_apply,
    empirical_screen_fit,
)
from rarebit.temperature import apply_temperature_scaling, fit_temperature_scaling


def calibrated_prediction_frame(
    data,
    rows,
    method,
    scenario,
    p,
    cal,
    classes,
    *,
    novelty=None,
    residual=None,
    marker_flag=None,
):
    """Apply a fitted calibration: per cell, the call, its resolution and the calibrated probabilities."""
    p = apply_temperature_scaling(p, cal["temperature"])
    core = empirical_core_apply(p, cal["core"])
    strict = empirical_core_apply(p, cal["strict_core"])
    sets, _ = empirical_screen_apply(p, cal["screen"])
    prediction = np.asarray(classes)[p.argmax(1)]
    parentmap = data["contract"]["parent_by_class"]
    truth = data["truth"][rows]
    parentp, parents = parent_probabilities(p, classes, parentmap)
    parentcorrect = np.asarray(
        [
            parentmap.get(b, "unmapped") == a
            for a, b in zip(np.asarray(parents)[parentp.argmax(1)], truth)
        ]
    )
    novelty = np.zeros(len(rows), bool) if novelty is None else novelty
    residual = np.zeros(len(rows), bool) if residual is None else residual
    marker_flag = np.zeros(len(rows), bool) if marker_flag is None else marker_flag
    parentcore = empirical_core_apply(parentp, cal["parent_core"])
    release = hierarchical_release(
        p, classes, parentmap, strict, parentcore, novelty | residual | marker_flag
    )
    frame = pd.DataFrame(
        dict(
            cell_barcode=data["cells"][rows],
            donor_id=data["donors"][rows],
            condition=data["condition"][rows],
            reference_label=truth,
            method=method,
            scenario=scenario,
            prediction=prediction,
            core=core,
            strict_core=strict,
            screen_set=["|".join(c for c, b in zip(classes, row) if b) for row in sets],
            screen_size=sets.sum(1),
            latent_flag=novelty,
            residual_flag=residual,
            marker_flag=marker_flag,
            review=(~core) | novelty | residual | marker_flag,
            review_without_marker=(~core) | novelty | residual,
            parent_correct=parentcorrect,
            sampling_weight=data["sampling_weight"][rows],
            resolution=release["resolution"],
            released_label=release["identity"],
            parent_candidate=release["parent_candidate"],
            broad_qualified=release["broad_qualified"],
            parent_only=release["parent_only"],
            hierarchy_review=release["review_required"],
        )
    )
    for c, name in enumerate(classes):
        frame["p_" + name] = p[:, c]
    return frame


RELEASE_RULES = ("worst_donor", "donor_floor", "cluster_bound")
# opt-in settings of the every-donor release rules (release_options of rarebit library and rarebit release); support
# is a list that receives one per-type support table per fold
RELEASE_OPTIONS = ("target_error", "level", "minimum_calls", "minimum_donors", "support")
SUPPORT_BLOCKS = {"calls": "fewer calls than the minimum at confidence 0.5",
                  "donors": "enough calls, but too few donors with calls at every threshold",
                  "bound": "the bound exceeded the target at every threshold"}


RELEASE_FLAGS = {"target_error": "--release-target-error", "level": "--release-level",
                 "minimum_calls": "--release-min-calls", "minimum_donors": "--release-min-donors"}


def check_release_settings(rule, *, target_error=0.1, level=0.9, minimum_calls=12, minimum_calls_per_donor=12,
                           minimum_donors=3):
    """Refuse out-of-range settings of a pooled release rule (InputError): 0 < target_error < 1, 0.5 <= level < 1,
    minimum_calls >= 1, minimum_calls_per_donor >= 1 and minimum_donors >= 2; donor_floor refuses non-default level and
    minimum_donors."""
    def named(setting):
        return f"{setting} ({RELEASE_FLAGS[setting]})" if setting in RELEASE_FLAGS else setting

    if rule not in ("donor_floor", "cluster_bound"):
        raise InputError(f"unknown pooled release rule {rule!r}")
    if rule == "donor_floor":
        unused = [named(name) for name, value, default in (("level", level, 0.9),
                                                           ("minimum_donors", minimum_donors, 3)) if value != default]
        if unused:
            raise InputError(f"{' and '.join(unused)}: only the cluster_bound rule (every_donor_bound) uses "
                             f"{'this setting' if len(unused) == 1 else 'these settings'}, not donor_floor "
                             "(every_donor_floor)")
    if not 0 < target_error < 1:
        raise InputError(f"{named('target_error')} must be above 0 and below 1, got {target_error!r}")
    if not 0.5 <= level < 1:
        raise InputError(f"{named('level')} must be at least 0.5 and below 1, got {level!r}")
    if not minimum_calls >= 1:
        raise InputError(f"{named('minimum_calls')} must be at least 1, got {minimum_calls!r}")
    if not minimum_calls_per_donor >= 1:
        raise InputError(f"minimum_calls_per_donor must be at least 1, got {minimum_calls_per_donor!r}")
    if rule == "cluster_bound" and not minimum_donors >= 2:
        raise InputError(f"cluster_bound needs {named('minimum_donors')} of at least 2, got {minimum_donors!r}")


def pooled_core_fit(probability, labels, donors, *, rule, target_error=0.1, minimum_calls=12,
                    minimum_calls_per_donor=12, level=0.9, minimum_donors=3, support=False):
    """Per-class confidence thresholds for many calibration donors (rarebit library --calibration every_donor_*).

    For each class, the most permissive threshold on the grid 0.5-0.995 that keeps the class's calls at or below
    target_error:

    - donor_floor: the worst donor's error, over donors with at least minimum_calls_per_donor calls, and at
      least two such donors (empirical_core_fit's worst-donor rule, with small donors skipped instead of
      blocking the class).
    - cluster_bound: a one-sided level upper bound on the pooled error, using a donor-clustered standard
      error (never below the binomial one), with Student t on (donors - 1) degrees of freedom; at least
      minimum_donors (three) donors with calls.

    Both need minimum_calls calls in all. Returns the empirical_core_fit schema. check_release_settings checks the
    settings. The bound is approximate and the threshold is chosen after seeing the errors, so its level is nominal: in
    simulation it passed classes above target more often than 1 - level, mostly with few calls or donors that differ.

    support=True (opt-in) adds class_support, one record per class: true cells and donors holding the class, calls
    and donors with calls at confidence 0.5, the fitted threshold with its calls, donors, errors and bound, or the
    requirement that blocked the class (a key of SUPPORT_BLOCKS) with the smallest bound reached.
    """
    from scipy.stats import t as student_t

    from rarebit.temperature import normalize_probabilities
    from rarebit.thresholds import SCHEMA

    check_release_settings(rule, target_error=target_error, level=level, minimum_calls=minimum_calls,
                           minimum_calls_per_donor=minimum_calls_per_donor, minimum_donors=minimum_donors)
    p = normalize_probabilities(probability)
    y, d = np.asarray(labels, int), np.asarray(donors, str)
    prediction, confidence = p.argmax(1), p.max(1)
    names, codes = np.unique(d, return_inverse=True)
    fits, supports = [], []
    for c in range(p.shape[1]):
        rows, wrong = [], []
        for threshold in np.linspace(0.5, 0.995, 100):
            sel = (prediction == c) & (confidence >= threshold)
            calls = int(sel.sum())
            if calls < minimum_calls:
                continue
            n_d = np.bincount(codes[sel], minlength=len(names))
            w_d = np.bincount(codes[sel], weights=(y[sel] != c).astype(float), minlength=len(names))
            have = n_d > 0
            if rule == "donor_floor":
                big = n_d >= minimum_calls_per_donor
                if big.sum() < 2:
                    continue
                errors = w_d[big] / n_d[big]
                error, bound = float(errors.max()), float(errors.max())
            else:
                k = int(have.sum())
                if k < minimum_donors:
                    continue
                error = float(w_d.sum() / calls)
                cluster = np.sqrt(k / (k - 1) * np.sum((w_d[have] - error * n_d[have]) ** 2)) / calls
                q = (w_d.sum() + 0.5) / (calls + 1.0)
                binomial = np.sqrt(q * (1 - q) / calls)
                bound = float(error + student_t.ppf(level, k - 1) * max(cluster, binomial))
            rows.append(dict(threshold=float(threshold), calls=calls, donor_count=int(have.sum()), error=error,
                             bound=bound))
            wrong.append(int(round(w_d.sum())))
        feasible = [r for r in rows if r["bound"] <= target_error]
        fits.append(max(feasible, key=lambda r: (r["calls"], -r["bound"])) if feasible else None)
        if support:
            supports.append(_class_support(c, y, codes, prediction, confidence, rows, wrong, fits[-1], minimum_calls))
    out = dict(schema=SCHEMA, class_fits=fits, target_error=target_error, calibration_donors=sorted(set(d)),
               finite_sample_risk_guarantee=False, authority=f"pooled_calibration_{rule}", release_rule=rule,
               minimum_calls_per_donor=minimum_calls_per_donor, level=level,
               infeasible_policy="empty_core_for_unsupported_class")
    # keys beyond the default record appear only with the opt-in settings
    if minimum_calls != 12:
        out["minimum_calls"] = minimum_calls
    if minimum_donors != 3:
        out["minimum_donors"] = minimum_donors
    if support:
        out["class_support"] = supports
    return out


def _class_support(c, y, codes, prediction, confidence, rows, wrong, fit, minimum_calls):
    """One class's support record for pooled_core_fit(support=True)."""
    first = (prediction == c) & (confidence >= 0.5)  # the most permissive threshold of the grid
    rec = dict(cells=int((y == c).sum()), donors_with_cells=int(len(np.unique(codes[y == c]))),
               calls_any_confidence=int((prediction == c).sum()), calls=int(first.sum()),
               donors_with_calls=int(len(np.unique(codes[first]))), released=fit is not None, blocked_by="",
               threshold=None, calls_at_threshold=None, donors_at_threshold=None, errors_at_threshold=None,
               bound_at_threshold=None, smallest_bound=None, smallest_bound_threshold=None,
               smallest_bound_calls=None, smallest_bound_errors=None)
    if rows:
        i = min(range(len(rows)), key=lambda j: rows[j]["bound"])
        rec.update(smallest_bound=rows[i]["bound"], smallest_bound_threshold=rows[i]["threshold"],
                   smallest_bound_calls=rows[i]["calls"], smallest_bound_errors=wrong[i])
    if fit is not None:
        i = next(j for j, r in enumerate(rows) if r is fit)
        rec.update(threshold=fit["threshold"], calls_at_threshold=fit["calls"], donors_at_threshold=fit["donor_count"],
                   errors_at_threshold=wrong[i], bound_at_threshold=fit["bound"])
    elif rec["calls"] < minimum_calls:
        rec["blocked_by"] = "calls"
    elif not rows:
        rec["blocked_by"] = "donors"
    else:
        rec["blocked_by"] = "bound"
    return rec


def check_release_options(release_options, release_rule):
    """release_options as pooled_core_fit keywords and the support list (or None), checked before any work.

    release_rule is the rule they go to (worst_donor for held_out, donor_floor, cluster_bound). Refused (InputError):
    unknown settings, any setting with worst_donor, and what check_release_settings refuses."""
    options = dict(release_options or {})
    unknown = sorted(set(options) - set(RELEASE_OPTIONS))
    if unknown:
        raise InputError(f"unknown release options {unknown}; known: {list(RELEASE_OPTIONS)}")
    sink = options.pop("support", None)
    keywords = {k: v for k, v in options.items() if v is not None}
    if (keywords or sink is not None) and release_rule == "worst_donor":
        raise InputError("release options apply to the every-donor calibrations (every_donor_bound, "
                         "every_donor_floor), not to held_out")
    if release_rule != "worst_donor":
        check_release_settings(release_rule, **keywords)
    return keywords, sink


def fit_calibration(prob, data, temp, threshold, classes, *, release_rule="worst_donor", release_options=None):
    """Fit the temperature on rows temp and the thresholds on rows threshold.

    With data["noise_calibration"] set (--noise-aware-calibration), the label noise of the calibration
    donors is estimated first (rarebit.noise); when it reaches the guard, temperature and thresholds are fitted
    noise-aware. Otherwise, and always without the flag, the standard fit. release_rule sets how the
    strict and parent thresholds behind the release are fitted: worst_donor (the default, for two threshold
    donors) or one of the pooled rules of pooled_core_fit.

    release_options (pooled rules only; None changes nothing) maps any of RELEASE_OPTIONS to a value: target_error,
    level, minimum_calls and minimum_donors go to pooled_core_fit for the strict and the parent thresholds; support
    is a list to which this fit appends its per-type and per-parent support table.
    """
    if release_rule not in RELEASE_RULES:
        raise InputError(f"release_rule must be one of {RELEASE_RULES}")
    keywords, sink = check_release_options(release_options, release_rule)
    if release_rule != "worst_donor":
        if data.get("noise_calibration"):
            raise InputError("pooled release rules do not combine with noise-aware calibration")
        return _classic_calibration(prob, data, temp, threshold, classes, release_rule=release_rule,
                                    keywords=keywords, sink=sink)
    if data.get("noise_calibration"):
        from rarebit.noise import GUARD, noise_model, noise_summary

        rows = np.concatenate([temp, threshold])
        model = noise_model(prob[rows], data["y"][rows], len(classes))
        if model["rate"] >= GUARD:
            return _noise_aware_calibration(prob, data, temp, threshold, classes, model)
        cal = _classic_calibration(prob, data, temp, threshold, classes)
        cal["noise"] = noise_summary(model)
        return cal
    return _classic_calibration(prob, data, temp, threshold, classes)


def _parent_labels(data, classes, parents):
    return np.asarray(
        [parents.index(data["contract"]["parent_by_class"][classes[c]]) for c in data["y"]]
    )


def _noise_aware_calibration(prob, data, temp, threshold, classes, model):
    from rarebit.noise import (
        corrected_core_fit,
        fit_noise_aware_temperature,
        noise_summary,
        parent_transition,
    )

    T = model["transition"]
    tfit = fit_noise_aware_temperature(prob[temp], data["y"][temp], data["donors"][temp], T)
    t = dict(temperature=tfit["temperature"], loss=tfit["loss"], method=tfit["method"])
    p = apply_temperature_scaling(prob, t)
    parentmap = data["contract"]["parent_by_class"]
    parentp, parents = parent_probabilities(p, classes, parentmap)
    parent_y = _parent_labels(data, classes, parents)
    parent_index = [parents.index(parentmap[c]) for c in classes]
    class_mass = model["joint"].sum(0)
    TP = parent_transition(T, class_mass, parent_index, len(parents))
    y, d = data["y"][threshold], data["donors"][threshold]
    return dict(
        temperature=t,
        core=corrected_core_fit(p[threshold], y, d, T),
        strict_core=corrected_core_fit(
            p[threshold], y, d, T, minimum_calls_per_donor=12, donor_error_aggregation="worst"
        ),
        screen=empirical_screen_fit(p[threshold], y, d, classes),
        parent_core=corrected_core_fit(
            parentp[threshold], parent_y[threshold], d, TP,
            minimum_calls_per_donor=12, donor_error_aggregation="worst",
        ),
        noise=noise_summary(model),
    )


def _support_table(strict, parent, classes, parents, cells, donors):
    """One fold's support records: a row per type and per parent group (release_options["support"])."""
    table = []
    for level, fit, names in (("type", strict, classes), ("parent", parent, parents)):
        for name, rec in zip(names, fit["class_support"]):
            table.append(dict(level=level, name=name, calibration_cells=int(cells), calibration_donors=int(donors),
                              **rec))
    return table


def _classic_calibration(prob, data, temp, threshold, classes, release_rule="worst_donor", keywords=None, sink=None):
    t = fit_temperature_scaling(prob[temp], data["y"][temp], data["donors"][temp])
    p = apply_temperature_scaling(prob, t)
    parentp, parents = parent_probabilities(
        p, classes, data["contract"]["parent_by_class"]
    )
    parent_y = np.asarray(
        [
            parents.index(data["contract"]["parent_by_class"][classes[c]])
            for c in data["y"]
        ]
    )
    if release_rule != "worst_donor":
        y, d = data["y"][threshold], data["donors"][threshold]
        extra = dict(keywords or {})  # empty by default: the calls below are then the default ones
        if sink is not None:
            extra["support"] = True
        cal = dict(
            temperature=t,
            core=empirical_core_fit(p[threshold], y, d),
            strict_core=pooled_core_fit(p[threshold], y, d, rule=release_rule, **extra),
            screen=empirical_screen_fit(p[threshold], y, d, classes),
            parent_core=pooled_core_fit(parentp[threshold], parent_y[threshold], d, rule=release_rule, **extra),
            release_rule=release_rule,
        )
        if keywords:
            cal["release_options"] = dict(keywords)
        if sink is not None:
            sink.append(_support_table(cal["strict_core"], cal["parent_core"], classes, parents, len(threshold),
                                       len(set(d))))
        return cal
    return dict(
        temperature=t,
        core=empirical_core_fit(
            p[threshold], data["y"][threshold], data["donors"][threshold]
        ),
        strict_core=empirical_core_fit(
            p[threshold],
            data["y"][threshold],
            data["donors"][threshold],
            minimum_calls_per_donor=12,
            donor_error_aggregation="worst",
        ),
        screen=empirical_screen_fit(
            p[threshold], data["y"][threshold], data["donors"][threshold], classes
        ),
        parent_core=empirical_core_fit(
            parentp[threshold],
            parent_y[threshold],
            data["donors"][threshold],
            minimum_calls_per_donor=12,
            donor_error_aggregation="worst",
        ),
    )
