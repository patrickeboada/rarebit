#!/usr/bin/env python3
"""Experiment 4: scorer, gates Q-c and Q-b (per-fit part), Experiment 2's keep rule for
arms D6 and H6 against Experiment 2's stored B0. Hashed before use.

    score_exp4.py check_scorer   # gate Q-c: on Experiment 2's libraries (arms B0, A2, G1), reproduce Experiment 2's
                                 # scores.csv and rules.json (every value to 1e-12, every decision and sentence)
    score_exp4.py check_fits     # gate Q-b, per-fit part: every arm fit's sizes and rows equal stored B0's
    score_exp4.py score          # the single scoring: D6 and H6 against B0; rules K1-K3, H1-H4; wording; then the
                                 # tables reported without a rule (a failure there cannot change the rule)
    score_exp4.py members        # member-level macro-F1, rare-type recall and parent-level accuracy (reported)
    score_exp4.py side           # the tables reported without a rule, again, if `score` failed in them

Scored once: `score` writes results/SCORING_STARTED before it reads any arm and refuses to run when that marker exists
(a second scoring needs EXP4_RESCORE_APPROVED=1 in the environment). Measures, rare-type
lists, groups, rule and wording are Experiment 2's; the functions frame, natural_rare, metrics, rules and _numbers are
copied unchanged from score_p3b.py, which reproduced P3's and, through P3, Experiment 2's rules.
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

EXP4 = Path("<DATA_ROOT>/rarebit_exp4_20261130")
EXP2 = Path("<DATA_ROOT>/rarebit_exp2_20261124")
CODE = EXP4 / "code" / "nbcvae"
OUT, RES, LOGS = EXP4 / "out", EXP4 / "results", EXP4 / "logs"
EXP2_OUT, EXP2_RES = EXP2 / "out", EXP2 / "results"
AD = Path("<LAB_STAGING>/20261115_nbcvae_algo_dev")
sys.path.insert(0, str(CODE / "class_kit"))
sys.path.insert(0, str(AD / "scripts"))
import kitlib  # noqa: E402

EXCLUDED = kitlib.EXCLUDED
PLAN_SHA = "f3aa8b14f69462771ba30c17f7b8116c3cef56ebf9bda525948e0e82d94b78ac"
ROOTS = ["A", "B", "C"]
COMPARATOR = "B0"
ARMS = ["D6", "H6"]
VARIANTS = {"D6": "D6", "H6": "H6"}
NAMES = {"D6": "D6 (deeper and wider MLP)", "H6": "H6 (deeper MLP with a parent-then-subtype head)"}
KEPT_TAIL = "This is a result on development data reused from Experiments 1 and 2; the package default is unchanged."
EXTRA = {"D6": "D6 is deeper and wider than Experiment 2's variant D: six hidden blocks of 512 units, against four of "
               "256.",
         "H6": "H6 is D6 with an output head that predicts the parent type, then the subtype within it."}
# Experiment 2, for gate Q-c (as P3's score_p3.py)
EXP2_ARMS, EXP2_VARIANTS = ["B0", "A2", "G1"], {"D": "A2", "G": "G1"}
EXP2_NAMES = {"D": "Variant D (deeper MLP, arm A2)", "G": "Variant G (generative features, arm G1)"}
EXP2_LABELS = {"B0": "B0", "A2": "D", "G1": "G"}
EXP2_TAIL = "This is a result on development and Experiment 1 data; the package default is unchanged."
EXP2_EXTRA = {"D": "Variant D is the depth-4 residual MLP tested on 19 to 20 Nov 2026 for general accuracy (arm A2); "
                   "this experiment adds the rare-type recall rule, three seed roots and the Experiment 1 data."}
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
SIM_GROUPS = {"sims_clean": (G2_CLEAN, 0.003), "sims_noisy": (G2_NOISY, 0.005), "titration": (TITR, 0.003)}
SIM_NAMES = {"sims_clean": "the mean of the 4 clean G2 simulations",
             "sims_noisy": "the mean of the 4 G2 simulations with 20% wrong labels",
             "titration": "the mean of the 8 titration sets"}
K1_BAR, K3_FLOOR, H1_FLOOR, H2_FLOOR, H4_FLOOR = 0.020, -0.010, 0.003, 0.005, -0.020
Q_C_TOL = 1e-12
FIT_KEYS = ("n_genes", "n_train", "n_checkpoint", "n_rows")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def lib(s, arm, root, base=None):
    return (OUT if base is None else base) / s / "lib" / arm / f"root_{root}" / "library_predictions.csv.gz"


def base_of(arm):
    """Where an arm's libraries and members live: B0, A2 and G1 are Experiment 2's stored runs; D6 and H6 are new."""
    return EXP2_OUT if arm in EXP2_ARMS else OUT


def collect(arms, write_dir, base=None):
    """Score every set, arm and root; write scores.csv, per_type.csv and rare_by_donor.csv (as P3's collect, with each
    arm read from its own folder unless ``base`` is given)."""
    rare_lists = json.loads((RES / "rare_lists.json").read_text())
    rows, per_types, donors = [], [], []
    for s in SETS:
        for arm in arms:
            for root in ROOTS:
                t = frame(lib(s, arm, root, base if base is not None else base_of(arm)))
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


def reported_only_exp2(scores, arms, labels):
    """Experiment 2's reported-only block for its three arms (as P3's reported_only), for gate Q-c."""
    v = scores.set_index(["set", "arm", "root"])
    out = {"sets": TITR_EXTRA, "per_arm": {}}
    for arm in arms:
        cols = {}
        for col in ("rare_recall", "rare_precision", "rare_f1", "macro_f1"):
            per_set = {s: float(np.mean([v.loc[(s, arm, r), col] for r in ROOTS])) for s in TITR_EXTRA}
            cols[col] = dict(per_set=per_set, mean=float(np.mean(list(per_set.values()))))
        out["per_arm"][arm] = cols
    rec = {a: out["per_arm"][a]["rare_recall"]["mean"] for a in arms}
    a0, a1, a2 = arms
    out["wording"] = (f"At the 0.1% level (reported without a rule), recall of Common_A was {rec[a0]:.3f} under "
                      f"{labels[a0]}, {rec[a1]:.3f} under {labels[a1]} and {rec[a2]:.3f} under {labels[a2]} (mean of "
                      "the two simulation seeds and three seed roots).")
    return out


def reported_only(scores):
    """The 0.1% sets, with the sentence fixed in advance (B0, D6, H6, and Experiment 2's A2)."""
    v = scores.set_index(["set", "arm", "root"])
    out = {"sets": TITR_EXTRA, "per_arm": {}}
    for arm in ["B0", "D6", "H6", "A2"]:
        cols = {}
        for col in ("rare_recall", "rare_precision", "rare_f1", "macro_f1"):
            per_set = {s: float(np.mean([v.loc[(s, arm, r), col] for r in ROOTS])) for s in TITR_EXTRA}
            cols[col] = dict(per_set=per_set, mean=float(np.mean(list(per_set.values()))))
        out["per_arm"][arm] = cols
    rec = {a: out["per_arm"][a]["rare_recall"]["mean"] for a in out["per_arm"]}
    out["wording"] = (f"At the 0.1% level (reported without a rule), recall of Common_A was {rec['B0']:.3f} under B0, "
                      f"{rec['D6']:.3f} under D6 and {rec['H6']:.3f} under H6, and {rec['A2']:.3f} under Experiment "
                      "2's A2 (mean of the two simulation seeds and three seed roots).")
    return out


# ------------------------------------------------------------------------------------------------------ gate Q-c
def check_scorer():
    src = EXP2_RES / "rare_lists.json"
    if sha256(src) != RARE_LISTS_SHA:
        print("Experiment 2's rare_lists.json changed")
        return 1
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "rare_lists.json").write_bytes(src.read_bytes())
    scores = collect(EXP2_ARMS, RES / "gate_Q-c", base=EXP2_OUT)
    ref = pd.read_csv(EXP2_RES / "scores.csv")
    num = [c for c in ref.columns if c not in ("set", "arm", "root") and pd.api.types.is_numeric_dtype(ref[c])]
    a = scores.set_index(["set", "arm", "root"]).sort_index()
    b = ref.set_index(["set", "arm", "root"]).sort_index()
    same_rows = list(a.index) == list(b.index) and list(a.columns) == list(b.columns)
    xa, xb = (a[num].to_numpy(float), b[num].to_numpy(float)) if same_rows else (None, None)
    same_nan = same_rows and bool((np.isnan(xa) == np.isnan(xb)).all())
    d_scores = float(np.nanmax(np.abs(xa - xb))) if same_nan else np.inf
    text_cols = [c for c in ref.columns if c not in num and c not in ("set", "arm", "root")]
    same_text = same_rows and all((a[c].fillna("") == b[c].fillna("")).all() for c in text_cols)
    mine = rules(scores, "B0", EXP2_VARIANTS, EXP2_NAMES, EXP2_TAIL, EXP2_EXTRA)
    mine["reported_only"] = reported_only_exp2(scores, EXP2_ARMS, EXP2_LABELS)
    theirs = json.loads((EXP2_RES / "rules.json").read_text())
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
    gate = dict(scorer_sha256=sha256(__file__), kitlib_sha256=sha256(CODE / "class_kit" / "kitlib.py"),
                rare_lists_sha256=sha256(RES / "rare_lists.json"), exp2_scores_sha256=sha256(EXP2_RES / "scores.csv"),
                exp2_rules_sha256=sha256(EXP2_RES / "rules.json"), scores_rows_equal=same_rows,
                scores_text_equal=same_text, max_abs_scores_difference=d_scores, rules_values_compared=len(fm),
                max_abs_rules_difference=worst, rules_mismatches=bad[:20], tolerance=Q_C_TOL,
                passed=bool(same_rows and same_text and d_scores <= Q_C_TOL and not bad))
    (RES / "gate_Q-c.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps(gate))
    return 0 if gate["passed"] else 1


# ------------------------------------------------------------------------------------- gate Q-b, per-fit part
def check_fits():
    """Every arm fit's record sizes and every seed's rows equal stored B0's (same set, root, fold, family, fit)."""
    checked, bad, missing = 0, [], []
    for s in SETS:
        for root in ROOTS:
            b0 = EXP2_OUT / s / "members" / "B0" / f"root_{root}"
            b0_recs = sorted(b0.glob("fold_*/*/complete/*.json"))
            for arm in ARMS:
                base = OUT / s / "members" / arm / f"root_{root}"
                for rec_b0 in b0_recs:
                    rel = rec_b0.relative_to(b0)
                    mine = base / rel
                    if not mine.exists():
                        missing.append(f"{s}/{arm}/{root}/{rel}")
                        continue
                    x, y = json.loads(mine.read_text()), json.loads(rec_b0.read_text())
                    ok = all(x.get(k) == y.get(k) for k in FIT_KEYS) and x.get("seeds") == y.get("seeds")
                    outer, fam, fit = rel.parts[0], rel.parts[1], rel.stem
                    for seed in y["seeds"]:
                        f_b0 = b0 / outer / fam / f"seed_{seed}" / fit / "predictions.npz"
                        f_me = base / outer / fam / f"seed_{seed}" / fit / "predictions.npz"
                        ok = ok and f_me.exists() and np.array_equal(np.load(f_me)["rows"], np.load(f_b0)["rows"])
                    checked += 1
                    if not ok:
                        bad.append(f"{s}/{arm}/{root}/{rel}")
    held = sorted({x.split("/")[0] for x in bad + missing})
    gate = dict(scorer_sha256=sha256(__file__), fits_checked=checked, differences=len(bad), missing=len(missing),
                first_differences=bad[:20], first_missing=missing[:20], held_sets=held,
                passed=not bad and not missing and checked > 0)
    (RES / "gate_Q-b_fits.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps({k: v for k, v in gate.items() if not k.startswith("first")}))
    return 0 if gate["passed"] else 1


# ------------------------------------------------------------------------------------------------------- scoring
def titration_table(scores):
    rows = []
    v = scores.set_index(["set", "arm", "root"])
    for p in ("2.5", "1.0", "0.5", "0.25", "0.1"):
        sets = [f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42)]
        for arm in ["B0", "A2", "D6", "H6"]:
            vals = [v.loc[(s, arm, r), "rare_recall"] for s in sets for r in ROOTS]
            prec = [v.loc[(s, arm, r), "rare_precision"] for s in sets for r in ROOTS]
            by_root = [np.mean([v.loc[(s, arm, r), "rare_recall"] for s in sets]) for r in ROOTS]
            rows.append(dict(level=p, arm=arm, recall=float(np.mean(vals)), precision=float(np.mean(prec)),
                             root_range=float(max(by_root) - min(by_root))))
    return pd.DataFrame(rows)


def side_tables(scores):
    """Reported without a rule: titration recall by level; library weights; training records; job-hours; B0's
    ranges; per-type rare recall and precision with calls."""
    titration_table(scores).to_csv(RES / "titration.csv", index=False)
    ws, tr = [], []
    for s in SETS:
        for arm in ["B0", "A2", "D6", "H6"]:
            for root in ROOTS:
                sel = pd.read_csv(base_of(arm) / s / "lib" / arm / f"root_{root}" / "selected_members_per_fold.csv")
                shares = []
                for m in sel.members:
                    counts = json.loads(m)
                    total = sum(counts.values())
                    shares.append({k.split(":")[-1]: v / total for k, v in counts.items()})
                for fam, val in pd.DataFrame(shares).fillna(0).mean().items():
                    ws.append(dict(set=s, arm=arm, root=root, family=fam, mean_share=float(val)))
                for p in (base_of(arm) / s / "members" / arm / f"root_{root}").glob("fold_*/*/complete/*.json"):
                    rec = json.loads(p.read_text())
                    tr.append(dict(set=s, arm=arm, root=root, outer=rec["outer"], fit=rec["fit"],
                                   family=rec["family"], best_epoch=float(np.mean(rec["best_epochs"])),
                                   seconds=rec["seconds"]))
    pd.DataFrame(ws).to_csv(RES / "weights.csv", index=False)
    pd.DataFrame(tr).groupby(["set", "arm", "root", "family", "fit"]).agg(
        best_epoch=("best_epoch", "mean"), seconds=("seconds", "sum")).reset_index().to_csv(
        RES / "training.csv", index=False)
    wall = pd.read_csv(LOGS / "walltime.csv", header=None, names=["set", "arm", "root", "step", "where", "seconds",
                                                                  "rc"])
    gpu = wall[wall.step.isin(["timing", "train"])]
    gpu.groupby(["set", "arm", "root", "step"]).seconds.sum().div(3600).rename("job_hours").reset_index().to_csv(
        RES / "job_hours.csv", index=False)
    num = [c for c in scores.columns if c not in ("set", "arm", "root") and pd.api.types.is_numeric_dtype(scores[c])]
    b0 = scores[scores.arm == COMPARATOR]
    b0.groupby("set")[num].agg(lambda x: x.max() - x.min()).reset_index().to_csv(RES / "b0_ranges.csv", index=False)
    per = pd.read_csv(RES / "per_type.csv")
    rare_lists = json.loads((RES / "rare_lists.json").read_text())
    keep = []
    for s in SETS:
        types = FIXED_RARE.get(s) or rare_lists["group"].get(s) or []
        keep.append(per[(per.set == s) & per.type.isin(types)])
    pd.concat(keep).to_csv(RES / "rare_types.csv", index=False)


def score():
    for name in ("gate_Q-b_fits.json", "gate_Q-b_listing.json"):
        gate = RES / name
        if not gate.exists() or not json.loads(gate.read_text())["passed"]:
            print(f"{name} not passed; nothing scored")
            return 1
    started = RES / "SCORING_STARTED"
    if (started.exists() or (RES / "rules.json").exists()) and os.environ.get("EXP4_RESCORE_APPROVED") != "1":
        print("SCORING_STARTED or rules.json exists: Experiment 4 is scored once")
        return 1
    started.write_text(time.strftime("%F %T") + "\n")
    scores = collect(["B0", "D6", "H6", "A2"], RES)
    result = rules(scores, COMPARATOR, VARIANTS, NAMES, KEPT_TAIL, EXTRA)
    result.update(plan_sha256=PLAN_SHA, scorer_sha256=sha256(__file__), rare_lists_sha256=sha256(RES / "rare_lists.json"),
                  scores_sha256=sha256(RES / "scores.csv"), per_type_sha256=sha256(RES / "per_type.csv"),
                  reported_only=reported_only(scores))
    (RES / "rules.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    for key, r in result["variants"].items():
        print(key, "KEPT" if r["kept"] else "NOT KEPT", r["wording"])
    print(result["reported_only"]["wording"])
    try:  # reported without a rule: a failure here cannot change rules.json
        side_tables(scores)
    except Exception:  # noqa: BLE001
        (RES / "side_tables_error.txt").write_text(traceback.format_exc())
        print("side tables failed; see results/side_tables_error.txt (rules.json is complete)")
    return 0


def side():
    if not (RES / "rules.json").exists():
        print("rules.json does not exist: score first")
        return 1
    rules_sha = sha256(RES / "rules.json")
    side_tables(pd.read_csv(RES / "scores.csv"))
    assert sha256(RES / "rules.json") == rules_sha
    return 0


def set_files(s):
    if s in TITR + TITR_EXTRA + CITE:
        return EXP2 / "data" / s / "dataset_contract.json", EXP2 / "runs" / s
    import sets as devsets
    sp = devsets.spec(s)
    return sp["contract"], Path(sp["run"])


def members():
    """Each MLP family alone (final fits, seed-averaged probabilities), on each outer fold's test subjects: macro-F1,
    group rare-type recall, and parent-level accuracy (the share of cells whose true parent gets the highest summed
    probability), overall and for the parents of the set's rare types (reported, no rule)."""
    sys.path.insert(0, str(CODE / "src"))
    from nbcvae.stacked_cvae.datasets import load_benchmark

    rare_lists = json.loads((RES / "rare_lists.json").read_text())
    rows = []
    for s in SETS:
        contract, run = set_files(s)
        data = load_benchmark(contract)
        reg = data["registry"]
        classes = np.asarray(reg.classes)
        parent_of = dict(zip(reg.classes, reg.parent_by_class))
        parent_names = sorted(set(reg.parent_by_class))
        member = np.array([[parent_of[c] == p for c in reg.classes] for p in parent_names], dtype=float)  # P x K
        roles = json.loads((run / "donor_roles.json").read_text())["outer_folds"]
        rare = FIXED_RARE.get(s) or rare_lists["group"].get(s) or rare_lists["natural"].get(s, [])
        rare_parents = sorted({parent_of[r] for r in rare if r in parent_of})
        for arm in ["B0", "A2", "D6", "H6"]:
            for root in ROOTS:
                base = base_of(arm) / s / "members" / arm / f"root_{root}"
                for fam in MLP:
                    truth, pred, donor, ppred = [], [], [], []
                    for role in roles:
                        files = sorted((base / role["outer"] / fam).glob("seed_*/final/predictions.npz"))
                        test = np.flatnonzero(np.isin(data["donors"], role["test"]))
                        p = np.mean([np.load(f)["probability"][test] for f in files], axis=0)
                        truth += list(data["truth"][test])
                        pred += list(classes[p.argmax(1)])
                        ppred += list(np.asarray(parent_names)[(p @ member.T).argmax(1)])
                        donor += list(data["donors"][test])
                    f = pd.DataFrame(dict(reference_label=truth, prediction=pred, donor_id=donor, parent_call=ppred))
                    sc = kitlib.score(f)
                    f = f[f.reference_label != EXCLUDED]
                    tp = f.reference_label.map(parent_of)
                    known = tp.notna()
                    rec = [float((f.prediction[f.reference_label == x] == x).mean()) for x in rare
                           if (f.reference_label == x).any()]
                    in_rare = known & tp.isin(rare_parents)
                    rows.append(dict(set=s, arm=arm, root=root, family=fam, macro_f1=float(sc["macro_f1"]),
                                     rare_recall=float(np.mean(rec)) if rec else np.nan,
                                     parent_accuracy=float((f.parent_call[known] == tp[known]).mean()),
                                     parent_accuracy_rare_parents=float((f.parent_call[in_rare] == tp[in_rare]).mean())
                                     if in_rare.any() else np.nan))
        pd.DataFrame(rows).to_csv(RES / "member_scores.csv", index=False)
    return 0


if __name__ == "__main__":
    step = sys.argv[1]
    RES.mkdir(parents=True, exist_ok=True)
    sys.exit(dict(check_scorer=check_scorer, check_fits=check_fits, score=score, members=members, side=side)[step]())
