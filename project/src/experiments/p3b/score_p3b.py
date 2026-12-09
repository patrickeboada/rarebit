#!/usr/bin/env python3
"""P3b, Stage 1: scorer, gates Q-c and Q-b, the development rule (D1 to D4 with
Experiment 2's guards H1 to H4) and Experiment 2's keep rule, reported. Hashed before use.

    score_p3b.py check_scorer   # gate Q-c: on P3's libraries (arms B0s, R1, R2), reproduce P3's scores.csv and
                                # rules.json (every value to 1e-12, every decision and sentence); the rule self-test
    score_p3b.py selftest       # the D rule on made-up tables: all parts met, and each part failing alone
    score_p3b.py gate_b         # gate Q-b: B0* within 0.002 macro-F1 of P3's stored B0*, every set and root (reads
                                # B0* only)
    score_p3b.py score          # the single scoring: the passing arms against B0*; the development rule; Experiment
                                # 2's rule reported; wording; then the tables reported without a rule
    score_p3b.py members        # member-level macro-F1 and rare-type recall per family (reported, no rule)
    score_p3b.py side           # the tables reported without a rule, again, if `score` failed in them

Scored once: `score` writes results/SCORING_STARTED before it reads any arm and refuses to run when that marker exists
(a second scoring needs P3B_RESCORE_APPROVED=1 in the environment). The arms are those that
passed Stage 0 (results/stage0/stage0_decision.json). Measures, rare-type lists, groups and guards are Experiment
2's, as P3 used them (`score_p3.py`); P3's stored R1 is reported beside the arms.
"""
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

P3B = Path("<DATA_ROOT>/rarebit_p3b_20261130")
P3 = Path("<DATA_ROOT>/rarebit_p3_20261125")
EXP2 = Path("<DATA_ROOT>/rarebit_exp2_20261124")
CODE = P3B / "code" / "nbcvae"
OUT, RES, LOGS = P3B / "out", P3B / "results", P3B / "logs"
P3_OUT, P3_RES = P3 / "out", P3 / "results"
AD = Path("<LAB_STAGING>/20261115_nbcvae_algo_dev")
sys.path.insert(0, str(CODE / "class_kit"))
sys.path.insert(0, str(AD / "scripts"))
import kitlib  # noqa: E402

EXCLUDED = kitlib.EXCLUDED
PLAN_SHA = "86395fc821586673a6d0f81db638c5b011b55d9e557dc38453b8a9510a30f09a"
ROOTS = ["A", "B", "C"]
COMPARATOR = "B0s"
TRUST_ARMS = ("R3", "R4")
NAMES = {"R3": "R3 (trust-weighted re-training)", "R4": "R4 (agreement-filtered re-training)"}
LABELS = {"B0s": "B0*", "R3": "R3", "R4": "R4"}
KEPT_TAIL = "This is a result on development and Experiment 1 data, reused from Experiment 2 and P3; the package " \
            "default is unchanged."
# P3, for gate Q-c only (score_p3.py)
P3_ARMS, P3_VARIANTS = ["B0s", "R1", "R2"], {"R1": "R1", "R2": "R2"}
P3_NAMES = {"R1": "R1 (classifier re-training)", "R2": "R2 (normalized class weights)"}
P3_LABELS = {"B0s": "B0*", "R1": "R1", "R2": "R2"}
P3_TAIL = "This is a result on development and Experiment 1 data, reused from Experiment 2; the package default " \
          "is unchanged."
RARE_LISTS_SHA = "f8f5fe9018183cf7d8c1199f6de199af50b8545fe619a18acbcf8d9d4df8f520"
MLP = ["e7", "e8", "gate", "e8gate"]
G2_CLEAN = [f"g2_{g}_noise00_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
G2_NOISY = [f"g2_{g}_noise20_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
IFNB = ["ifnb_clean", "ifnb_uni20", "ifnb_nbr20"]
LAKE = ["lake_epi_devA", "lake_epi_devB"]
DEV = IFNB + LAKE + G2_CLEAN + G2_NOISY
TITR = [f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42) for p in ("2.5", "1.0", "0.5", "0.25")]
TITR_EXTRA = [f"g2_nb_noise00_s{s}_c3000__Common_A__p0.1" for s in (41, 42)]  # reported only
CITE = ["citeseq_clean", "citeseq_noise20"]
SETS = DEV + TITR + TITR_EXTRA + CITE
GROUPS = {"T": TITR, "P": CITE, "N": IFNB + G2_CLEAN + G2_NOISY}
FIXED_RARE = {**{s: ["Common_A"] for s in TITR + TITR_EXTRA}, **{s: ["HSPC", "pDC", "Plasmablast"] for s in CITE}}
REAL_CLEAN, REAL_NOISY = ["ifnb_clean", "lake_epi_devA", "lake_epi_devB", "citeseq_clean"], \
    ["ifnb_uni20", "ifnb_nbr20", "citeseq_noise20"]
NOISY7 = ["ifnb_uni20", "ifnb_nbr20", "citeseq_noise20"] + G2_NOISY  # the sets with 20% wrong labels
SIM_GROUPS = {"sims_clean": (G2_CLEAN, 0.003), "sims_noisy": (G2_NOISY, 0.005), "titration": (TITR, 0.003)}
SIM_NAMES = {"sims_clean": "the mean of the 4 clean G2 simulations",
             "sims_noisy": "the mean of the 4 G2 simulations with 20% wrong labels",
             "titration": "the mean of the 8 titration sets"}
SMALL14 = ["ASDC", "CD4 CTL", "CD4 Proliferating", "CD8 Proliferating", "Doublet", "Eryth", "HSPC", "ILC",
           "NK Proliferating", "NK_CD56bright", "Plasmablast", "cDC1", "dnT", "pDC"]
K1_BAR, K3_FLOOR, H1_FLOOR, H2_FLOOR, H4_FLOOR = 0.020, -0.010, 0.003, 0.005, -0.020
D1_BAR, D3_FLOOR, D4_FLOOR = 0.020, -0.010, -0.020
Q_C_TOL, Q_B_TOL = 1e-12, 0.002


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arms_passed():
    rec = json.loads((RES / "stage0" / "stage0_decision.json").read_text())
    return [a for a in TRUST_ARMS if a in rec["arms_passed"]]


def lib(s, arm, root, base=None):
    return (OUT if base is None else base) / s / "lib" / arm / f"root_{root}" / "library_predictions.csv.gz"


def frame(path):
    return pd.read_csv(path, usecols=["cell_barcode", "donor_id", "reference_label", "prediction", "resolution"],
                       dtype=str, keep_default_na=False)


def natural_rare(t):
    share = t.reference_label.value_counts(normalize=True)
    return sorted(share[share < 0.03].index)


def metrics(t, rare=None):
    """Pooled measures of one library frame; ``rare`` = the group's rare types (natural rare types when None)."""
    nat = natural_rare(t)
    f = t[t.reference_label != EXCLUDED]
    sc = kitlib.score(f)
    labs = sorted(f.reference_label.unique())
    p, r, f1, n = precision_recall_fscore_support(f.reference_label, f.prediction, labels=labs, zero_division=0)
    called = f.prediction.value_counts()
    per = pd.DataFrame(dict(type=labs, n_true=n, n_called=[int(called.get(x, 0)) for x in labs], precision=p,
                            recall=r, f1=f1))
    grp = nat if rare is None else list(rare)
    missing = sorted(set(grp) - set(labs))
    if missing:
        raise ValueError(f"rare types absent from the truth: {missing}")
    sel = per.set_index("type").loc[grp]
    rel = (f.resolution == "broad_identity").to_numpy()
    row = dict(cells=int(sc["cells"]), macro_f1=float(sc["macro_f1"]), accuracy=float(sc["accuracy"]),
               donor_macro_f1=float(sc["donor_macro_f1"]), rare_types=";".join(grp),
               rare_recall=float(sel.recall.mean()), rare_precision=float(sel.precision.mean()),
               rare_f1=float(sel.f1.mean()), natural_rare_types=";".join(nat),
               natural_rare_f1=float(np.mean(f1_score(f.reference_label, f.prediction, labels=nat, average=None)))
               if nat else np.nan, released=float(rel.mean()),
               error_released=float((f.prediction[rel] != f.reference_label[rel]).mean()) if rel.any() else np.nan)
    by_donor = []
    for d, g in f[f.reference_label.isin(grp)].groupby("donor_id"):
        for typ, h in g.groupby("reference_label"):
            by_donor.append(dict(donor=d, type=typ, n_true=len(h), recall=float((h.prediction == typ).mean())))
    return row, per, by_donor


def collect(base, arms, write_dir):
    """Score every set, arm and root of libraries under ``base``; write scores.csv, per_type.csv, rare_by_donor.csv."""
    rare_lists = json.loads((RES / "rare_lists.json").read_text())
    rows, per_types, donors = [], [], []
    for s in SETS:
        for arm in arms:
            for root in ROOTS:
                t = frame(lib(s, arm, root, base))
                rare = FIXED_RARE.get(s) or rare_lists["group"].get(s)
                m, per, by_donor = metrics(t, rare)
                if s in rare_lists["natural"] and m["natural_rare_types"] != ";".join(rare_lists["natural"][s]):
                    raise ValueError(f"{s} {arm} {root}: natural rare types differ from rare_lists.json")
                rows.append(dict(set=s, arm=arm, root=root, **m))
                per_types.append(per.assign(set=s, arm=arm, root=root))
                donors += [dict(set=s, arm=arm, root=root, **b) for b in by_donor]
    write_dir.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(write_dir / "scores.csv", index=False)
    pd.concat(per_types).to_csv(write_dir / "per_type.csv", index=False)
    pd.DataFrame(donors).to_csv(write_dir / "rare_by_donor.csv", index=False)
    return scores


def reported_only(scores, arms, labels):
    """The 0.1% titration sets, reported without a rule (description only); for three arms, P3's sentence."""
    v = scores.set_index(["set", "arm", "root"])
    out = {"sets": TITR_EXTRA, "per_arm": {}}
    for arm in arms:
        cols = {}
        for col in ("rare_recall", "rare_precision", "rare_f1", "macro_f1"):
            per_set = {s: float(np.mean([v.loc[(s, arm, r), col] for r in ROOTS])) for s in TITR_EXTRA}
            cols[col] = dict(per_set=per_set, mean=float(np.mean(list(per_set.values()))))
        out["per_arm"][arm] = cols
    rec = {a: out["per_arm"][a]["rare_recall"]["mean"] for a in arms}
    parts = [f"{rec[a]:.3f} under {labels[a]}" for a in arms]
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    out["wording"] = (f"At the 0.1% level (reported without a rule), recall of Common_A was {listed} (mean of the two "
                      "simulation seeds and three seed roots).")
    return out


def rules(scores, comparator, variants, names, kept_tail, extra=None):
    """Experiment 2's keep rule (K1-K3, H1-H4) and wording, each variant against ``comparator`` (P3's code)."""
    v = scores.set_index(["set", "arm", "root"])
    extra = extra or {}

    def val(s, arm, col):
        return np.array([v.loc[(s, arm, r), col] for r in ROOTS], float)

    def gain3(s, arm, col):
        return float(np.mean(val(s, arm, col) - val(s, comparator, col)))

    def b0_range(s, col):
        x = val(s, comparator, col)
        return float(x.max() - x.min())

    out = {}
    b0_ranges = {s: {c: b0_range(s, c) for c in ("macro_f1", "rare_recall", "rare_precision", "rare_f1")}
                 for s in SETS}
    for key, arm in variants.items():
        groups = {g: float(np.mean([gain3(s, arm, "rare_recall") for s in sets])) for g, sets in GROUPS.items()}
        groups_by_root = {g: {r: float(np.mean([v.loc[(s, arm, r), "rare_recall"]
                                                - v.loc[(s, comparator, r), "rare_recall"] for s in sets]))
                              for r in ROOTS} for g, sets in GROUPS.items()}
        delta = float(np.mean(list(groups.values())))
        delta_by_root = {r: float(np.mean([groups_by_root[g][r] for g in GROUPS])) for r in ROOTS}
        parts = {}
        parts["K1"] = dict(value=delta, limit=K1_BAR, met=delta >= K1_BAR,
                           text=f"Delta {delta:+.4f} (needed at least {K1_BAR:+.3f})")
        parts["K2"] = dict(value=delta_by_root, met=all(x > 0 for x in delta_by_root.values()),
                           text="Delta at roots A, B, C " + ", ".join(f"{delta_by_root[r]:+.4f}" for r in ROOTS)
                           + " (each must be above 0)")
        parts["K3"] = dict(value=groups, limit=K3_FLOOR, met=all(x >= K3_FLOOR for x in groups.values()),
                           text="group gains " + ", ".join(f"{g} {groups[g]:+.4f}" for g in GROUPS)
                           + f" (each at least {K3_FLOOR:+.3f})")
        guards = []
        for sets_, floor, name in ((REAL_CLEAN, H1_FLOOR, "H1"), (REAL_NOISY, H2_FLOOR, "H2")):
            for s in sets_:
                g, tol = gain3(s, arm, "macro_f1"), max(floor, b0_range(s, "macro_f1"))
                guards.append(dict(part=name, key=s, what=s, gain=g, tolerance=tol, met=g >= -tol))
        for gname, (sets_, floor) in SIM_GROUPS.items():
            m_arm = np.array([np.mean([v.loc[(s, arm, r), "macro_f1"] for s in sets_]) for r in ROOTS])
            m_b0 = np.array([np.mean([v.loc[(s, comparator, r), "macro_f1"] for s in sets_]) for r in ROOTS])
            g, tol = float(np.mean(m_arm - m_b0)), max(floor, float(m_b0.max() - m_b0.min()))
            guards.append(dict(part="H3", key=gname, what=SIM_NAMES[gname], gain=g, tolerance=tol, met=g >= -tol))
        for gname, sets_ in GROUPS.items():
            g = float(np.mean([gain3(s, arm, "rare_precision") for s in sets_]))
            guards.append(dict(part="H4", key=gname, what=f"group {gname} rare-type precision", gain=g,
                               tolerance=-H4_FLOOR, met=g >= H4_FLOOR))
        for part in ("H1", "H2", "H3", "H4"):
            parts[part] = dict(met=all(x["met"] for x in guards if x["part"] == part),
                               items=[x for x in guards if x["part"] == part])
        kept = all(p["met"] for p in parts.values())
        benefit = all(parts[k]["met"] for k in ("K1", "K2", "K3"))
        name = names[key]
        sentences = []
        if kept:
            sentences.append(
                f"In this experiment, {name} raised rare-type recall by {delta:+.4f} (mean of three set groups and "
                f"three seed roots; titration {groups['T']:+.4f}, protein-confirmed {groups['P']:+.4f}, natural "
                f"{groups['N']:+.4f}) without lowering macro-F1 beyond the default's spread across seed roots (at "
                "least 0.003, or 0.005 with wrong labels) on the seven real sets and the three simulation groups. "
                + kept_tail)
        else:
            if not benefit:
                failed = "; ".join(parts[k]["text"] for k in ("K1", "K2", "K3") if not parts[k]["met"])
                sentences.append(f"{name} did not raise rare-type recall enough to be kept: {failed}.")
                if delta < 0:
                    sentences.append(f"{name} lowered rare-type recall by {abs(delta):.4f}.")
            bad = [x for x in guards if not x["met"]]
            if bad:
                what = "; ".join(
                    (f"rare-type precision in group {x['key']} by {abs(x['gain']):.4f} (limit {-H4_FLOOR:.3f})"
                     if x["part"] == "H4" else
                     f"macro-F1 on {x['what']} by {abs(x['gain']):.4f} (limit {x['tolerance']:.4f})") for x in bad)
                lead = (f"{name} raised rare-type recall by {delta:+.4f} but lowered" if benefit else
                        f"{name} also lowered")
                sentences.append(f"{lead} {what}, so it was not kept.")
        if key in extra:
            sentences.append(extra[key])
        out[key] = dict(arm=arm, kept=kept, benefit_met=benefit, delta=delta, groups=groups,
                        groups_by_root=groups_by_root, parts=parts, wording=" ".join(sentences))
    return dict(variants=out, b0_ranges=b0_ranges)


# ----------------------------------------------------------------------------------------- the development rule
def small_precision(per_type, s, arm, root):
    """Mean precision over the 14 small types of a CITE-seq set (rule part D4)."""
    t = per_type[(per_type.set == s) & (per_type.arm == arm) & (per_type.root == root)].set_index("type")
    missing = sorted(set(SMALL14) - set(t.index))
    if missing:
        raise ValueError(f"{s} {arm} {root}: small types absent from the truth: {missing}")
    return float(t.loc[SMALL14, "precision"].mean())


def development(scores, per_type, comparator, arms, names, exp2):
    """The Stage 1 rule, each arm against ``comparator``: D1 T >= +0.020; D2 T > 0 at each root; D3 P and N >=
    -0.010; D4 small-type precision gain >= -0.020 on both CITE-seq sets; H1 to H4 as in Experiment 2 (``exp2``, the
    output of ``rules`` for the same arms). Wording fixed in advance."""
    out = {}
    for arm in arms:
        e = exp2["variants"][arm]
        groups, by_root = e["groups"], e["groups_by_root"]
        t_gain = groups["T"]
        parts = {"D1": dict(value=t_gain, limit=D1_BAR, met=bool(t_gain >= D1_BAR),
                            items=[f"T {t_gain:+.4f} (needed at least {D1_BAR:+.3f})"]),
                 "D2": dict(value=by_root["T"], met=all(x > 0 for x in by_root["T"].values()),
                            items=["T at roots A, B, C " + ", ".join(f"{by_root['T'][r]:+.4f}" for r in ROOTS)
                                   + " (each must be above 0)"])}
        d3 = [dict(key=g, value=groups[g], met=bool(groups[g] >= D3_FLOOR),
                   text=f"group gain {g} {groups[g]:+.4f} (at least {D3_FLOOR:+.3f})") for g in ("P", "N")]
        parts["D3"] = dict(value={x["key"]: x["value"] for x in d3}, limit=D3_FLOOR, met=all(x["met"] for x in d3),
                           items=[x["text"] for x in d3 if not x["met"]], detail=d3)
        d4 = []
        for s in CITE:
            a = np.array([small_precision(per_type, s, arm, r) for r in ROOTS])
            b = np.array([small_precision(per_type, s, comparator, r) for r in ROOTS])
            g = float(np.mean(a - b))
            d4.append(dict(key=s, gain=g, arm_by_root=dict(zip(ROOTS, a.tolist())),
                           b0_by_root=dict(zip(ROOTS, b.tolist())), b0_range=float(b.max() - b.min()),
                           met=bool(g >= D4_FLOOR),
                           text=f"small-type precision on {s} {g:+.4f} (at least {D4_FLOOR:+.3f})"))
        parts["D4"] = dict(limit=D4_FLOOR, met=all(x["met"] for x in d4), items=[x["text"] for x in d4 if not x["met"]],
                           detail=d4)
        for h in ("H1", "H2", "H3", "H4"):
            bad = [x for x in e["parts"][h]["items"] if not x["met"]]
            parts[h] = dict(met=e["parts"][h]["met"], detail=e["parts"][h]["items"], items=[
                (f"rare-type precision in group {x['key']} {x['gain']:+.4f} (at least {H4_FLOOR:+.3f})"
                 if h == "H4" else f"macro-F1 on {x['what']} {x['gain']:+.4f} (at least {-x['tolerance']:+.4f})")
                for x in bad])
        for k in ("D1", "D2"):
            if parts[k]["met"]:
                parts[k]["items"] = []
        passed = all(p["met"] for p in parts.values())
        name = names[arm]
        exp2_sentence = (f"Under Experiment 2's keep rule, its Delta was {e['delta']:+.4f}, so it "
                         f"{'would' if e['kept'] else 'would not'} be kept.")
        if passed:
            wording = (f"In development, on data reused from P3, {name} raised titration recall by {t_gain:+.4f} "
                       "(three seed roots) and held every guard. This includes the seven sets with 20% wrong labels, "
                       "where R1 failed H2, H3, H4 and D4. This is not a confirmation; the package default is "
                       f"unchanged. {exp2_sentence}")
        else:
            failed = "; ".join(x for k in ("D1", "D2", "D3", "D4", "H1", "H2", "H3", "H4") for x in parts[k]["items"])
            lead = (f"{name} raised titration recall by {t_gain:+.4f} but did not pass development"
                    if parts["D1"]["met"] and parts["D2"]["met"] else f"{name} did not pass development")
            wording = f"{lead}: {failed}."
        out[arm] = dict(arm=arm, passed=passed, t_gain=t_gain, groups=groups, groups_by_root=by_root,
                        parts=parts, failed_parts=[k for k, p in parts.items() if not p["met"]],
                        experiment2_kept=e["kept"], experiment2_delta=e["delta"],
                        experiment2_sentence=exp2_sentence, wording=wording)
    return out


# ------------------------------------------------------------------------------------------ rule self-test
def _made_up(changes=()):
    """Scores and per-type tables of a made-up arm X against B0s: T +0.030 at every root, P and N 0, no other
    change; ``changes`` = names of single parts to break."""
    rows, per = [], []
    for s in SETS:
        for i, root in enumerate(ROOTS):
            b = dict(macro_f1=0.80 + 0.0002 * i, rare_recall=0.70 + 0.0002 * i, rare_precision=0.90, rare_f1=0.80)
            x = dict(b)
            if s in TITR:
                x["rare_recall"] += 0.03
                if "D1" in changes:
                    x["rare_recall"] -= 0.015
                if "D2" in changes:
                    x["rare_recall"] += {"A": 0.04, "B": 0.0, "C": -0.04}[root]
            if "D3_P" in changes and s in CITE:
                x["rare_recall"] -= 0.02
            if "D3_N" in changes and s in GROUPS["N"]:
                x["rare_recall"] -= 0.02
            if "H1" in changes and s == "ifnb_clean":
                x["macro_f1"] -= 0.01
            if "H2" in changes and s == "citeseq_noise20":
                x["macro_f1"] -= 0.01
            if "H3" in changes and s in G2_NOISY:
                x["macro_f1"] -= 0.01
            if "H4" in changes and s in GROUPS["N"]:
                x["rare_precision"] -= 0.03
            rows += [dict(set=s, arm="B0s", root=root, **b), dict(set=s, arm="X", root=root, **x)]
            if s in CITE:
                for typ in SMALL14 + ["CD14 Mono"]:
                    p0 = 0.90 + 0.001 * i
                    px = p0 - (0.03 if (("D4_clean" in changes and s == "citeseq_clean")
                                        or ("D4_noise" in changes and s == "citeseq_noise20")) and typ in SMALL14
                               else 0.0)
                    per += [dict(set=s, arm="B0s", root=root, type=typ, precision=p0),
                            dict(set=s, arm="X", root=root, type=typ, precision=px)]
    return pd.DataFrame(rows), pd.DataFrame(per)


def selftest():
    cases = {"none": [], "D1": ["D1"], "D2": ["D2"], "D3_P": ["D3"], "D3_N": ["D3"], "D4_clean": ["D4"],
             "D4_noise": ["D4"], "H1": ["H1"], "H2": ["H2"], "H3": ["H3"], "H4": ["H4"]}
    results, ok = {}, True
    for case, expect in cases.items():
        scores, per = _made_up(() if case == "none" else (case,))
        exp2 = rules(scores, "B0s", {"X": "X"}, {"X": "X"}, KEPT_TAIL)
        d = development(scores, per, "B0s", ["X"], {"X": "X"}, exp2)["X"]
        good = d["failed_parts"] == expect and d["passed"] == (not expect)
        if case == "none":
            good = good and d["wording"].startswith("In development, on data reused from P3, X raised titration "
                                                    "recall by +0.0300") and not d["experiment2_kept"] \
                and "so it would not be kept." in d["wording"]
        elif case in ("D1", "D2"):
            good = good and d["wording"].startswith("X did not pass development: T")
        else:
            good = good and d["wording"].startswith("X raised titration recall by +0.0300 but did not pass "
                                                    "development: ")
        results[case] = dict(failed_parts=d["failed_parts"], passed=d["passed"], expected=expect, ok=bool(good),
                             wording=d["wording"])
        ok = ok and good
    return dict(passed=bool(ok), cases=results)


# ------------------------------------------------------------------------------------------------------ gate Q-c
def _numbers(obj, prefix=""):
    """Flatten the numbers and decisions of a rules dict into {path: value} (wording kept as text)."""
    flat = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flat.update(_numbers(v, f"{prefix}/{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            flat.update(_numbers(v, f"{prefix}[{i}]"))
    else:
        flat[prefix] = obj
    return flat


def check_scorer():
    src = P3_RES / "rare_lists.json"
    if sha256(src) != RARE_LISTS_SHA:
        print("P3's rare_lists.json changed")
        return 1
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "rare_lists.json").write_bytes(src.read_bytes())
    scores = collect(P3_OUT, P3_ARMS, RES / "gate_Q-c")
    ref = pd.read_csv(P3_RES / "scores.csv")
    num = [c for c in ref.columns if c not in ("set", "arm", "root") and pd.api.types.is_numeric_dtype(ref[c])]
    a = scores.set_index(["set", "arm", "root"]).sort_index()
    b = ref.set_index(["set", "arm", "root"]).sort_index()
    same_rows = list(a.index) == list(b.index) and list(a.columns) == list(b.columns)
    xa, xb = (a[num].to_numpy(float), b[num].to_numpy(float)) if same_rows else (None, None)
    same_nan = same_rows and bool((np.isnan(xa) == np.isnan(xb)).all())
    d_scores = float(np.nanmax(np.abs(xa - xb))) if same_nan else np.inf
    text_cols = [c for c in ref.columns if c not in num and c not in ("set", "arm", "root")]
    same_text = same_rows and all((a[c].fillna("") == b[c].fillna("")).all() for c in text_cols)
    mine = rules(scores, "B0s", P3_VARIANTS, P3_NAMES, P3_TAIL)
    mine["reported_only"] = reported_only(scores, P3_ARMS, P3_LABELS)
    theirs = json.loads((P3_RES / "rules.json").read_text())
    fm = _numbers({k: mine[k] for k in ("variants", "b0_ranges", "reported_only")})
    ft = _numbers({k: theirs[k] for k in ("variants", "b0_ranges", "reported_only")})
    bad, worst = [], 0.0
    for k in sorted(set(fm) | set(ft)):
        x, y = fm.get(k), ft.get(k)
        if isinstance(x, float) and isinstance(y, (int, float)) and not isinstance(y, bool):
            if np.isnan(x) or np.isnan(y):
                if not (np.isnan(x) and np.isnan(y)):
                    bad.append(k)
                continue
            worst = max(worst, abs(x - y))
            if abs(x - y) > Q_C_TOL:
                bad.append(k)
        elif x != y or type(x) is not type(y):
            bad.append(k)
    test = selftest()
    gate = dict(scorer_sha256=sha256(__file__), kitlib_sha256=sha256(CODE / "class_kit" / "kitlib.py"),
                rare_lists_sha256=sha256(RES / "rare_lists.json"), p3_scores_sha256=sha256(P3_RES / "scores.csv"),
                p3_rules_sha256=sha256(P3_RES / "rules.json"), scores_rows_equal=same_rows,
                scores_text_equal=same_text, max_abs_scores_difference=d_scores, rules_values_compared=len(fm),
                max_abs_rules_difference=worst, rules_mismatches=bad[:20], tolerance=Q_C_TOL,
                rule_selftest=test, passed=bool(same_rows and same_text and d_scores <= Q_C_TOL and not bad
                                                and test["passed"]))
    (RES / "gate_Q-c.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps({k: v for k, v in gate.items() if k != "rule_selftest"}))
    print("rule self-test:", "passed" if test["passed"] else "FAILED")
    return 0 if gate["passed"] else 1


# ------------------------------------------------------------------------------------------------------ gate Q-b
def gate_b():
    ref = pd.read_csv(P3_RES / "scores.csv")
    ref = ref[ref.arm == COMPARATOR].set_index(["set", "root"])
    rows = []
    for s in SETS:
        for root in ROOTS:
            t = frame(lib(s, COMPARATOR, root))
            macro = float(kitlib.score(t[t.reference_label != EXCLUDED])["macro_f1"])  # as metrics() computes it
            stored = float(ref.loc[(s, root)].macro_f1)
            rows.append(dict(set=s, root=root, retrained=macro, stored=stored, difference=macro - stored))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "gate_Q-b_table.csv", index=False)
    outside = d[d.difference.abs() > Q_B_TOL]
    gate = dict(scorer_sha256=sha256(__file__), tolerance=Q_B_TOL, max_abs_difference=float(d.difference.abs().max()),
                exactly_equal=int((d.difference == 0).sum()), compared=len(d),
                outside=outside[["set", "root", "difference"]].to_dict("records"),
                held_sets=sorted(outside.set.unique().tolist()), passed=outside.empty)
    (RES / "gate_Q-b.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps(gate))
    return 0 if gate["passed"] else 1


# ------------------------------------------------------------------------------------------------------- scoring
def p3_stored(arm="R1"):
    """P3's stored scores and per-type rows of ``arm`` (reported beside the arms, never in the rule)."""
    sc = pd.read_csv(P3_RES / "scores.csv")
    per = pd.read_csv(P3_RES / "per_type.csv")
    return sc[sc.arm == arm].assign(arm=f"{arm}_P3"), per[per.arm == arm].assign(arm=f"{arm}_P3")


def side_tables(scores, arms):
    """Reported without a rule: P3's tables for B0* and the arms; P3's stored R1 beside them; the repair readout on
    the seven sets with wrong labels; small-type measures on the CITE-seq sets; trust by fit; the arms' losses."""
    all_arms = [COMPARATOR] + arms
    ws, tr, losses = [], [], []
    for s in SETS:
        for arm in all_arms:
            for root in ROOTS:
                sel = pd.read_csv(OUT / s / "lib" / arm / f"root_{root}" / "selected_members_per_fold.csv")
                shares = []
                for m in sel.members:
                    counts = json.loads(m)
                    total = sum(counts.values())
                    shares.append({k.split(":")[-1]: v / total for k, v in counts.items()})
                for fam, v in pd.DataFrame(shares).fillna(0).mean().items():
                    ws.append(dict(set=s, arm=arm, root=root, family=fam, mean_share=float(v)))
                for p in (OUT / s / "members" / arm / f"root_{root}").glob("fold_*/*/complete/*.json"):
                    rec = json.loads(p.read_text())
                    tr.append(dict(set=s, arm=arm, root=root, outer=rec["outer"], fit=rec["fit"],
                                   family=rec["family"], best_epoch=float(np.mean(rec["best_epochs"])),
                                   seconds=rec["seconds"], trust_seconds=rec.get("trust_seconds", np.nan)))
                    if arm in TRUST_ARMS:
                        x = np.asarray(rec["epoch_losses"], float)
                        losses.append(dict(set=s, arm=arm, root=root, outer=rec["outer"], fit=rec["fit"],
                                           family=rec["family"], first_epoch_loss=float(x[:, 0].mean()),
                                           last_epoch_loss=float(x[:, -1].mean()),
                                           fallback_classes=len(rec.get("fallback_classes", []))))
    pd.DataFrame(ws).to_csv(RES / "weights.csv", index=False)
    pd.DataFrame(tr).groupby(["set", "arm", "root", "family", "fit"]).agg(
        best_epoch=("best_epoch", "mean"), seconds=("seconds", "sum"), trust_seconds=("trust_seconds", "sum")
    ).reset_index().to_csv(RES / "training.csv", index=False)
    pd.DataFrame(losses).to_csv(RES / "arm_losses.csv", index=False)
    wall = pd.read_csv(LOGS / "walltime.csv", header=None, names=["set", "arm", "root", "step", "where", "seconds",
                                                                  "rc"])
    gpu = wall[wall.step.isin(["timing", "train"])]
    gpu.groupby(["set", "arm", "root", "step"]).seconds.sum().div(3600).rename("job_hours").reset_index().to_csv(
        RES / "job_hours.csv", index=False)
    num = [c for c in scores.columns if c not in ("set", "arm", "root") and pd.api.types.is_numeric_dtype(scores[c])]
    b0 = scores[scores.arm == COMPARATOR]
    b0.groupby("set")[num].agg(lambda x: x.max() - x.min()).reset_index().to_csv(RES / "b0_ranges.csv", index=False)
    per = pd.read_csv(RES / "per_type.csv")
    per[per.arm == COMPARATOR].groupby(["set", "type"])[["recall", "precision", "f1"]].agg(
        lambda x: x.max() - x.min()).reset_index().to_csv(RES / "b0_ranges_per_type.csv", index=False)
    r1_scores, r1_per = p3_stored()
    pd.concat([scores, r1_scores]).to_csv(RES / "scores_with_p3_r1.csv", index=False)
    per_all = pd.concat([per, r1_per])
    rare_lists = json.loads((RES / "rare_lists.json").read_text())
    repair, small = [], []
    for s in NOISY7 + ["citeseq_clean"]:
        types = SMALL14 if s in CITE else (rare_lists["group"].get(s) or rare_lists["natural"][s])
        for arm in all_arms + ["R1_P3"]:
            for root in ROOTS:
                t = per_all[(per_all.set == s) & (per_all.arm == arm) & (per_all.root == root)].set_index("type")
                sel = t.loc[types]
                sc = pd.concat([scores, r1_scores])
                macro = float(sc[(sc.set == s) & (sc.arm == arm) & (sc.root == root)].macro_f1.iloc[0])
                rec = dict(set=s, arm=arm, root=root, macro_f1=macro, rare_types=";".join(types),
                           rare_recall=float(sel.recall.mean()), rare_precision=float(sel.precision.mean()),
                           calls=int(sel.n_called.sum()), truth_cells=int(sel.n_true.sum()),
                           **{f"called:{x}": int(sel.loc[x, "n_called"]) for x in types})
                (small if s in CITE else repair).append(rec)
                if s in CITE and s != "citeseq_clean":
                    repair.append(rec)
    pd.DataFrame(repair).to_csv(RES / "repair_readout.csv", index=False)
    pd.DataFrame(small).to_csv(RES / "small_types_citeseq.csv", index=False)
    changed = []
    for s in SETS:
        for root in ROOTS:
            base = frame(lib(s, COMPARATOR, root))
            for arm in arms:
                other = frame(lib(s, arm, root))
                aligned = len(other) == len(base) and all(
                    (other[c].to_numpy() == base[c].to_numpy()).all() for c in ("cell_barcode", "donor_id"))
                share = float((other.prediction.to_numpy() != base.prediction.to_numpy()).mean()) if aligned \
                    else np.nan  # cells in another order: not compared (barcodes can repeat across samples)
                changed.append(dict(set=s, arm=arm, root=root, cells_aligned=aligned, share_changed=share))
    pd.DataFrame(changed).to_csv(RES / "calls_changed.csv", index=False)
    trust_by_fit(arms)


def set_files(s):
    if s in TITR + TITR_EXTRA + CITE:
        return EXP2 / "data" / s / "dataset_contract.json", EXP2 / "runs" / s
    import sets as devsets
    sp = devsets.spec(s)
    return sp["contract"], Path(sp["run"])


def trust_by_fit(arms):
    """Per fit and class: training cells, R4's kept cells, the mean trust where the training label equals the truth
    and where it differs, and whether R4 fell back to R1 (from the arms' trust files and records)."""
    sys.path.insert(0, str(CODE / "src"))
    from nbcvae.stacked_cvae.datasets import load_benchmark

    rows = []
    src = arms[0]
    for s in SETS:
        contract, run = set_files(s)
        condition = None
        if (run / "run_contract.json").exists():
            condition = json.loads((run / "run_contract.json").read_text()).get("training_condition")
        data = load_benchmark(contract, training_condition=condition)
        classes = np.asarray(data["registry"].classes).astype(str)
        k, y = len(classes), np.asarray(data["y"])
        correct = classes[y] == np.asarray(data["truth"]).astype(str)
        for root in ROOTS:
            base = OUT / s / "members" / src / f"root_{root}"
            for f in sorted(base.glob("fold_*/*/trust/*.npz")):
                outer, fam, fit = f.parts[-4], f.parts[-3], f.stem
                z = np.load(f)
                train, q, kept = z["train"], z["trust"], z["kept"].astype(bool)
                yt, ok = y[train], correct[train]
                fallback = set()
                r4 = OUT / s / "members" / "R4" / f"root_{root}" / outer / fam / "complete" / f"{fit}.json"
                if r4.exists():
                    fallback = set(json.loads(r4.read_text())["fallback_classes"])
                n = np.bincount(yt, minlength=k)
                nk = np.bincount(yt[kept], minlength=k)
                n_ok = np.bincount(yt[ok], minlength=k)
                n_bad = np.bincount(yt[~ok], minlength=k)
                q_ok = np.bincount(yt[ok], weights=q[ok], minlength=k)
                q_bad = np.bincount(yt[~ok], weights=q[~ok], minlength=k)
                for c in np.flatnonzero(n):
                    rows.append(dict(set=s, root=root, outer=outer, family=fam, fit=fit, type=classes[c],
                                     n_train=int(n[c]), n_kept=int(nk[c]), n_label_correct=int(n_ok[c]),
                                     n_label_wrong=int(n_bad[c]),
                                     mean_trust_label_correct=q_ok[c] / n_ok[c] if n_ok[c] else np.nan,
                                     mean_trust_label_wrong=q_bad[c] / n_bad[c] if n_bad[c] else np.nan,
                                     r4_fallback=bool(c in fallback)))
    pd.DataFrame(rows).to_csv(RES / "trust_by_fit.csv", index=False)


def score():
    gate = RES / "gate_Q-b.json"
    if not gate.exists() or not json.loads(gate.read_text())["passed"]:
        print("gate Q-b not passed; nothing scored")
        return 1
    started = RES / "SCORING_STARTED"
    if (started.exists() or (RES / "rules.json").exists()) and os.environ.get("P3B_RESCORE_APPROVED") != "1":
        print("SCORING_STARTED or rules.json exists: Stage 1 is scored once")
        return 1
    arms = arms_passed()
    started.write_text(time.strftime("%F %T") + "\n")
    scores = collect(OUT, [COMPARATOR] + arms, RES)
    per = pd.read_csv(RES / "per_type.csv")
    names = {a: NAMES[a] for a in arms}
    exp2 = rules(scores, COMPARATOR, {a: a for a in arms}, names, KEPT_TAIL)
    dev = development(scores, per, COMPARATOR, arms, names, exp2)
    natural_small = {}
    for s in CITE:
        b = per[(per.set == s) & (per.arm == COMPARATOR) & (per.root == "A")]
        natural_small[s] = sorted(b[b.n_true / b.n_true.sum() < 0.03].type)
    result = dict(plan_sha256=PLAN_SHA, scorer_sha256=sha256(__file__), rare_lists_sha256=sha256(RES / "rare_lists.json"),
                  stage0_decision_sha256=sha256(RES / "stage0" / "stage0_decision.json"),
                  scores_sha256=sha256(RES / "scores.csv"), per_type_sha256=sha256(RES / "per_type.csv"), arms=arms,
                  development=dev, experiment2=exp2,
                  small_types=dict(listed=SMALL14, under_3_percent_by_truth=natural_small,
                                   same=all(v == sorted(SMALL14) for v in natural_small.values())),
                  reported_only=reported_only(scores, [COMPARATOR] + arms, LABELS))
    (RES / "rules.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    for a, r in dev.items():
        print(a, "PASSED development" if r["passed"] else "did not pass", "|", r["wording"])
        if not r["passed"]:
            print("   ", r["experiment2_sentence"])
    print(result["reported_only"]["wording"])
    try:  # reported without a rule: a failure here cannot change rules.json
        side_tables(scores, arms)
    except Exception:  # noqa: BLE001
        (RES / "side_tables_error.txt").write_text(traceback.format_exc())
        print("side tables failed; see results/side_tables_error.txt (rules.json is complete)")
    return 0


def members():
    """Macro-F1 and group rare-type recall of each member family alone (final fits, seed-averaged), per fold's test
    donors (reported, no rule)."""
    sys.path.insert(0, str(CODE / "src"))
    from nbcvae.stacked_cvae.datasets import load_benchmark

    rare_lists = json.loads((RES / "rare_lists.json").read_text())
    arms = [COMPARATOR] + arms_passed()
    rows = []
    for s in SETS:
        contract, run = set_files(s)
        data = load_benchmark(contract)
        classes = np.asarray(data["registry"].classes)
        roles = json.loads((run / "donor_roles.json").read_text())["outer_folds"]
        rare = FIXED_RARE.get(s) or rare_lists["group"].get(s) or rare_lists["natural"].get(s, [])
        for arm in arms:
            for root in ROOTS:
                base = OUT / s / "members" / arm / f"root_{root}"
                for fam in MLP:
                    truth, pred, donor = [], [], []
                    for role in roles:
                        files = sorted((base / role["outer"] / fam).glob("seed_*/final/predictions.npz"))
                        test = np.flatnonzero(np.isin(data["donors"], role["test"]))
                        p = np.mean([np.load(f)["probability"][test] for f in files], axis=0)
                        truth += list(data["truth"][test])
                        pred += list(classes[p.argmax(1)])
                        donor += list(data["donors"][test])
                    f = pd.DataFrame(dict(reference_label=truth, prediction=pred, donor_id=donor))
                    sc = kitlib.score(f)
                    f = f[f.reference_label != EXCLUDED]
                    rec = [float((f.prediction[f.reference_label == x] == x).mean()) for x in rare
                           if (f.reference_label == x).any()]
                    rows.append(dict(set=s, arm=arm, root=root, family=fam, macro_f1=float(sc["macro_f1"]),
                                     rare_recall=float(np.mean(rec)) if rec else np.nan))
        pd.DataFrame(rows).to_csv(RES / "member_scores.csv", index=False)
    return 0


def side():
    """The tables reported without a rule, again, after a failure in `score` (needs rules.json; reads the scored
    scores.csv; cannot change rules.json)."""
    if not (RES / "rules.json").exists():
        print("rules.json does not exist: score first")
        return 1
    rules_sha = sha256(RES / "rules.json")
    side_tables(pd.read_csv(RES / "scores.csv"), json.loads((RES / "rules.json").read_text())["arms"])
    assert sha256(RES / "rules.json") == rules_sha
    return 0


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "selftest":
        res = selftest()
        print(json.dumps(res, indent=1))
        sys.exit(0 if res["passed"] else 1)
    RES.mkdir(parents=True, exist_ok=True)
    sys.exit(dict(check_scorer=check_scorer, gate_b=gate_b, score=score, members=members, side=side)[step]())
