#!/usr/bin/env python3
"""Experiment 2: scorer, gates E-e and E-d, the keep rule.
Hashed before any training.

    score_exp2.py check_scorer   # gate E-e: reproduce the model tests' stored B0 macro_f1 and rare_f1 to 1e-9 on
                                 # the 13 development sets at roots A, B, C; write the rare-type lists (truth only)
    score_exp2.py gate_d         # gate E-d: retrained B0 within 0.002 macro-F1 of the stored B0, every development
                                 # set and root (reads B0 only)
    score_exp2.py score          # the single scoring: every set, arm and root; groups; rules K1-K3, H1-H4; wording;
                                 # then the tables reported without a rule (a failure there cannot change the rule)
    score_exp2.py members        # member-level macro-F1 per family (reported, no rule)

Scored once: `score` writes results/SCORING_STARTED before it reads any arm and refuses to run when that marker exists
(a second scoring needs EXP2_RESCORE_APPROVED=1 in the environment).
The two 0.1% titration sets, added later, are scored and reported without a rule; no rule reads them.

Measures: call = `prediction`, truth = `reference_label`, cells with an excluded truth dropped (as in
`kitlib.score`); recall, precision and F1 per type pooled over held-out subjects
(precision 0 when no cell is called the type); macro-F1 = kitlib.score; natural rare types = types under 3% of the
frame's cells by truth; group rare types: T `Common_A`, P HSPC, pDC, Plasmablast, N the natural rare types.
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

EXP2 = Path("<DATA_ROOT>/rarebit_exp2_20261124")
CODE = EXP2 / "code" / "nbcvae"
OUT, RES, LOGS = EXP2 / "out", EXP2 / "results", EXP2 / "logs"
MT_OUT = Path("<DATA_ROOT>/nbcvae_model_tests_20261119/out")
MT_SCORES = RES / "reference_model_tests_scores.csv"  # model tests results/<LAB_SERVER>_stage2/scores.csv
AD = Path("<LAB_STAGING>/20261115_nbcvae_algo_dev")
sys.path.insert(0, str(CODE / "class_kit"))
sys.path.insert(0, str(AD / "scripts"))
import kitlib  # noqa: E402
import sets as devsets  # noqa: E402

EXCLUDED = kitlib.EXCLUDED
ROOTS = ["A", "B", "C"]
ARMS = ["B0", "A2", "G1"]
VARIANTS = {"D": "A2", "G": "G1"}
NAMES = {"D": "Variant D (deeper MLP, arm A2)", "G": "Variant G (generative features, arm G1)"}
MLP = ["e7", "e8", "gate", "e8gate"]
G2_CLEAN = [f"g2_{g}_noise00_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
G2_NOISY = [f"g2_{g}_noise20_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
IFNB = ["ifnb_clean", "ifnb_uni20", "ifnb_nbr20"]
LAKE = ["lake_epi_devA", "lake_epi_devB"]
DEV = IFNB + LAKE + G2_CLEAN + G2_NOISY
TITR = [f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42) for p in ("2.5", "1.0", "0.5", "0.25")]
TITR_EXTRA = [f"g2_nb_noise00_s{s}_c3000__Common_A__p0.1" for s in (41, 42)]  # added later: reported only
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
E_E_TOL, E_D_TOL = 1e-9, 0.002


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


# ------------------------------------------------------------------------------------------------------ gate E-e
def check_scorer():
    ref = pd.read_csv(MT_SCORES)
    ref = ref[ref.arm == "B0"].set_index(["set", "root"])
    rows, lists = [], {}
    for s in DEV:
        per_root = {}
        for root in ROOTS:
            t = frame(lib(s, "B0", root, MT_OUT))
            m, _, _ = metrics(t)
            stored = ref.loc[(s, root)]
            rows.append(dict(set=s, root=root, macro_f1=m["macro_f1"], stored_macro_f1=float(stored.macro_f1),
                             rare_f1=m["natural_rare_f1"], stored_rare_f1=float(stored.rare_f1),
                             d_macro=abs(m["macro_f1"] - stored.macro_f1),
                             d_rare=abs(m["natural_rare_f1"] - stored.rare_f1)))
            per_root[root] = natural_rare(t)
        lists[s] = per_root["A"]
        rows[-1]["rare_list_same_at_three_roots"] = per_root["A"] == per_root["B"] == per_root["C"]
    d = pd.DataFrame(rows)
    d.to_csv(RES / "gate_E-e_table.csv", index=False)
    rare = dict(note="truth labels only (model tests' stored B0 frames); T and P fixed by PLAN.md",
                natural={s: lists[s] for s in DEV}, group={**FIXED_RARE, **{s: lists[s] for s in GROUPS["N"]}})
    (RES / "rare_lists.json").write_text(json.dumps(rare, indent=1) + "\n")
    same = bool(d.rare_list_same_at_three_roots.dropna().astype(bool).all())
    gate = dict(scorer_sha256=sha256(__file__), kitlib_sha256=sha256(CODE / "class_kit" / "kitlib.py"),
                max_d_macro=float(d.d_macro.max()), max_d_rare=float(d.d_rare.max()), tolerance=E_E_TOL,
                rare_lists_same_at_three_roots=same, rare_lists_sha256=sha256(RES / "rare_lists.json"),
                reference_scores_sha256=sha256(MT_SCORES),
                passed=bool(d.d_macro.max() <= E_E_TOL and d.d_rare.max() <= E_E_TOL and same))
    (RES / "gate_E-e.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps(gate))
    return 0 if gate["passed"] else 1


# ------------------------------------------------------------------------------------------------------ gate E-d
def gate_d():
    ref = pd.read_csv(MT_SCORES)
    ref = ref[ref.arm == "B0"].set_index(["set", "root"])
    rows = []
    for s in DEV:
        for root in ROOTS:
            m, _, _ = metrics(frame(lib(s, "B0", root)))
            stored = float(ref.loc[(s, root)].macro_f1)
            rows.append(dict(set=s, root=root, retrained=m["macro_f1"], stored=stored,
                             difference=m["macro_f1"] - stored))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "gate_E-d_table.csv", index=False)
    outside = d[d.difference.abs() > E_D_TOL]
    gate = dict(scorer_sha256=sha256(__file__), tolerance=E_D_TOL, max_abs_difference=float(d.difference.abs().max()),
                outside=outside[["set", "root", "difference"]].to_dict("records"), passed=outside.empty)
    (RES / "gate_E-d.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps(gate))
    return 0 if gate["passed"] else 1


# ------------------------------------------------------------------------------------------------------- scoring
def collect():
    rare_lists = json.loads((RES / "rare_lists.json").read_text())
    rows, per_types, donors = [], [], []
    for s in SETS:
        for arm in ARMS:
            for root in ROOTS:
                t = frame(lib(s, arm, root))
                rare = FIXED_RARE.get(s) or rare_lists["group"].get(s)
                m, per, by_donor = metrics(t, rare)
                if s in rare_lists["natural"] and m["natural_rare_types"] != ";".join(rare_lists["natural"][s]):
                    raise ValueError(f"{s} {arm} {root}: natural rare types differ from rare_lists.json")
                rows.append(dict(set=s, arm=arm, root=root, **m))
                per_types.append(per.assign(set=s, arm=arm, root=root))
                donors += [dict(set=s, arm=arm, root=root, **b) for b in by_donor]
    scores = pd.DataFrame(rows)
    scores.to_csv(RES / "scores.csv", index=False)
    pd.concat(per_types).to_csv(RES / "per_type.csv", index=False)
    pd.DataFrame(donors).to_csv(RES / "rare_by_donor.csv", index=False)
    return scores


def side_tables(scores):
    """Reported without a rule: library weights, training records, job-hours, B0's range of every quantity, and the
    root A check against the stored model-test libraries."""
    ws, tr = [], []
    for s in SETS:
        for arm in ARMS:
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
                    r = json.loads(p.read_text())
                    tr.append(dict(set=s, arm=arm, root=root, outer=r["outer"], fit=r["fit"], family=r["family"],
                                   best_epoch=float(np.mean(r["best_epochs"])), seconds=r["seconds"],
                                   generative_seconds=r.get("generative_seconds", np.nan),
                                   feature_weight_share=float(np.mean(r["feature_weight_share"]))
                                   if "feature_weight_share" in r else np.nan))
    pd.DataFrame(ws).to_csv(RES / "weights.csv", index=False)
    tr = pd.DataFrame(tr)
    tr.groupby(["set", "arm", "root", "family", "fit"]).agg(
        best_epoch=("best_epoch", "mean"), seconds=("seconds", "sum"),
        generative_seconds=("generative_seconds", "sum"),
        feature_weight_share=("feature_weight_share", "mean")).reset_index().to_csv(RES / "training.csv", index=False)
    wall = pd.read_csv(LOGS / "walltime.csv", header=None, names=["set", "arm", "root", "step", "where", "seconds",
                                                                  "rc"])
    gpu = wall[wall.step.isin(["cvae", "timing", "train"])]
    gpu.groupby(["set", "arm", "root", "step"]).seconds.sum().div(3600).rename("job_hours").reset_index().to_csv(
        RES / "job_hours.csv", index=False)
    gpu.groupby("arm").seconds.sum().div(3600).rename("job_hours").reset_index().to_csv(
        RES / "job_hours_by_arm.csv", index=False)
    num = [c for c in scores.columns if c not in ("set", "arm", "root") and pd.api.types.is_numeric_dtype(scores[c])]
    b0 = scores[scores.arm == "B0"]
    rng = b0.groupby("set")[num].agg(lambda x: x.max() - x.min()).reset_index()
    rng.to_csv(RES / "b0_ranges.csv", index=False)
    per = pd.read_csv(RES / "per_type.csv")
    per[per.arm == "B0"].groupby(["set", "type"])[["recall", "precision", "f1"]].agg(
        lambda x: x.max() - x.min()).reset_index().to_csv(RES / "b0_ranges_per_type.csv", index=False)
    check = []
    for s in DEV:
        for arm in ("B0", "A2"):
            new, _, _ = metrics(frame(lib(s, arm, "A")))
            old, _, _ = metrics(frame(lib(s, arm, "A", MT_OUT)))
            check.append(dict(set=s, arm=arm, retrained=new["macro_f1"], stored=old["macro_f1"],
                              difference=new["macro_f1"] - old["macro_f1"]))
    pd.DataFrame(check).to_csv(RES / "root_A_check_against_model_tests.csv", index=False)


def reported_only(scores):
    """The 0.1% titration sets, added later, reported without a rule (description only)."""
    v = scores.set_index(["set", "arm", "root"])
    out = {"sets": TITR_EXTRA, "per_arm": {}}
    for arm in ARMS:
        cols = {}
        for col in ("rare_recall", "rare_precision", "rare_f1", "macro_f1"):
            per_set = {s: float(np.mean([v.loc[(s, arm, r), col] for r in ROOTS])) for s in TITR_EXTRA}
            cols[col] = dict(per_set=per_set, mean=float(np.mean(list(per_set.values()))))
        out["per_arm"][arm] = cols
    rec = {a: out["per_arm"][a]["rare_recall"]["mean"] for a in ARMS}
    out["wording"] = (f"At the 0.1% level (reported without a rule), recall of Common_A was {rec['B0']:.3f} under B0, "
                      f"{rec['A2']:.3f} under D and {rec['G1']:.3f} under G (mean of the two simulation seeds and "
                      "three seed roots).")
    return out


def rules(scores):
    v = scores.set_index(["set", "arm", "root"])

    def val(s, arm, col):
        return np.array([v.loc[(s, arm, r), col] for r in ROOTS], float)

    def gain3(s, arm, col):
        return float(np.mean(val(s, arm, col) - val(s, "B0", col)))

    def b0_range(s, col):
        x = val(s, "B0", col)
        return float(x.max() - x.min())

    out = {}
    b0_ranges = {s: {c: b0_range(s, c) for c in ("macro_f1", "rare_recall", "rare_precision", "rare_f1")}
                 for s in SETS}
    for key, arm in VARIANTS.items():
        groups = {g: float(np.mean([gain3(s, arm, "rare_recall") for s in sets])) for g, sets in GROUPS.items()}
        groups_by_root = {g: {r: float(np.mean([v.loc[(s, arm, r), "rare_recall"] - v.loc[(s, "B0", r), "rare_recall"]
                                                for s in sets])) for r in ROOTS} for g, sets in GROUPS.items()}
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
            m_b0 = np.array([np.mean([v.loc[(s, "B0", r), "macro_f1"] for s in sets_]) for r in ROOTS])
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
        name = NAMES[key]
        sentences = []
        if kept:
            sentences.append(
                f"In this experiment, {name} raised rare-type recall by {delta:+.4f} (mean of three set groups and "
                f"three seed roots; titration {groups['T']:+.4f}, protein-confirmed {groups['P']:+.4f}, natural "
                f"{groups['N']:+.4f}) without lowering macro-F1 beyond the default's spread across seed roots (at "
                "least 0.003, or 0.005 with wrong labels) on the seven real sets and the three simulation groups. "
                "This is a result on development and Experiment 1 data; the package default is unchanged.")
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
        if key == "D":
            sentences.append("Variant D is the depth-4 residual MLP tested on 19 to 20 Nov 2026 for general accuracy "
                             "(arm A2); this experiment adds the rare-type recall rule, three seed roots and the "
                             "Experiment 1 data.")
        out[key] = dict(arm=arm, kept=kept, benefit_met=benefit, delta=delta, groups=groups,
                        groups_by_root=groups_by_root, parts=parts, wording=" ".join(sentences))
    return dict(variants=out, b0_ranges=b0_ranges)


def score():
    gate = json.loads((RES / "gate_E-d.json").read_text())
    if not gate["passed"]:
        print("gate E-d not passed; nothing scored")
        return 1
    started = RES / "SCORING_STARTED"
    if (started.exists() or (RES / "rules.json").exists()) and os.environ.get("EXP2_RESCORE_APPROVED") != "1":
        print("SCORING_STARTED or rules.json exists: the experiment is scored once")
        return 1
    started.write_text(time.strftime("%F %T") + "\n")
    scores = collect()
    result = rules(scores)
    result.update(plan_sha256="dba66f929604243d7c07098b2c04b8fce353345118b1e29b00367bf61a89a799",
                  amendment_1_sha256="66eae4438ea89a6728d45f7901484b68178af9c80a2af4163d18768c7df1ba73",
                  scorer_sha256=sha256(__file__), rare_lists_sha256=sha256(RES / "rare_lists.json"),
                  scores_sha256=sha256(RES / "scores.csv"), reported_only=reported_only(scores))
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


def members():
    """Macro-F1 and group rare-type recall of each member family alone (final fits, seed-averaged), per fold's test
    donors (reported, no rule)."""
    sys.path.insert(0, str(CODE / "src"))
    from nbcvae.stacked_cvae.datasets import load_benchmark

    rare_lists = json.loads((RES / "rare_lists.json").read_text())
    rows = []
    for s in SETS:
        if s in TITR + TITR_EXTRA + CITE:
            contract, run = EXP2 / "data" / s / "dataset_contract.json", EXP2 / "runs" / s
        else:
            sp = devsets.spec(s)
            contract, run = sp["contract"], Path(sp["run"])
        data = load_benchmark(contract)
        classes = np.asarray(data["registry"].classes)
        roles = json.loads((run / "donor_roles.json").read_text())["outer_folds"]
        rare = FIXED_RARE.get(s) or rare_lists["group"].get(s) or rare_lists["natural"].get(s, [])
        for arm in ARMS:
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


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    step = sys.argv[1]
    sys.exit(dict(check_scorer=check_scorer, gate_d=gate_d, score=score, members=members)[step]())
