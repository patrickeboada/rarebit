#!/usr/bin/env python3
"""P3b, Stage 0 and its stop rule (gate Q-0): a premise check on P3's stored B0* final-fit
member predictions, on the CPU, before any training. Hashed before use.

    stage0_p3b.py OUTDIR [LANES]   # PYTHONPATH = the staged package's src; CUDA hidden

For each set, seed root, outer fold and MLP family, the final fit's training cells are its `final_optimize` donors'
fit-eligible cells (as in `member_variants.train_variant`, with the run's `training_condition`). A cell's trust is
the mean over the family's five stored B0* final-fit members (`final/predictions.npz`, which cover every cell) of
the probability of its training label: the float32 probabilities summed in float64 in seed order, then divided by the
number of members (as P3b's training code does). The draw weights of R1, R3 and R4 are the staged package's own
(`rebalance_weights`, `trust_weights`, `agreement_weights`), each normalized to sum to 1 per fit.

Measures (Stage 0), float64:
- wrong share: summed weight on rare-labeled cells whose truth differs from their label, over the summed weight on
  rare-labeled cells; sums over a root's fits, then the mean over the three roots;
- retention: the arm's summed weight on correctly labeled rare-type cells over R1's, sums and mean as above; on the
  titration sets, the labeled `Common_A` cells pooled over the 8 sets;
- moved weight: half the summed absolute difference between the arm's and R1's normalized weights, mean over fits.
Rare types: Experiment 2's natural lists (`rare_lists.json`) for the IFNB and G2 sets, the 14 small types for the
CITE-seq sets, `Common_A` for the titration sets.

Stop rule, each arm: (i) wrong share at most half of R1's on at least 5 of the 7 sets with wrong labels; (ii)
retention at least 0.5 on at least 5 of those 7 sets and at least 0.5 for `Common_A` (pooled titration); a share with
a zero denominator counts as not met. Writes OUTDIR/stage0_{fits,sets,trust_by_type}.csv and stage0_decision.json.
Reads no score of any arm.
"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

P3 = Path("<DATA_ROOT>/rarebit_p3_20261125")
EXP2 = Path("<DATA_ROOT>/rarebit_exp2_20261124")
AD = Path("<LAB_STAGING>/20261115_nbcvae_algo_dev")
RARE_LISTS, RARE_LISTS_SHA = EXP2 / "results" / "rare_lists.json", \
    "f8f5fe9018183cf7d8c1199f6de199af50b8545fe619a18acbcf8d9d4df8f520"
ROOTS = {"A": (2718, 16180, 31415, 27182, 14142), "B": (10007, 20011, 30011, 40009, 50021),
         "C": (60013, 70001, 80021, 90001, 100003)}
MLP = ["e7", "e8", "gate", "e8gate"]
ARMS = ["R1", "R3", "R4"]
G2_CLEAN = [f"g2_{g}_noise00_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
G2_NOISY = [f"g2_{g}_noise20_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
NOISY = ["ifnb_uni20", "ifnb_nbr20", "citeseq_noise20"] + G2_NOISY  # the 7 sets with wrong labels
TITR = [f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42) for p in ("2.5", "1.0", "0.5", "0.25")]
REPORT_ONLY = ["ifnb_clean", "citeseq_clean"] + G2_CLEAN
SETS = NOISY + TITR + REPORT_ONLY
CITE = ["citeseq_clean", "citeseq_noise20"]
SMALL14 = ["ASDC", "CD4 CTL", "CD4 Proliferating", "CD8 Proliferating", "Doublet", "Eryth", "HSPC", "ILC",
           "NK Proliferating", "NK_CD56bright", "Plasmablast", "cDC1", "dnT", "pDC"]
PURITY, RETENTION, MIN_SETS = 0.5, 0.5, 5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spec(s):
    """Contract and CVAE run of a set, as pipeline_p3.py (Experiment 1's sets as copied and run by Experiment 2)."""
    if s in TITR or s in CITE or "__Common_A__" in s:
        return dict(contract=str(EXP2 / "data" / s / "dataset_contract.json"), run=str(EXP2 / "runs" / s))
    if str(AD / "scripts") not in sys.path:
        sys.path.insert(0, str(AD / "scripts"))
    import sets as devsets
    sp = devsets.spec(s)
    return dict(contract=sp["contract"], run=sp["run"])


def stored(s, root, outer, fam, seed):
    return P3 / "out" / s / "members" / "B0s" / f"root_{root}" / outer / fam / f"seed_{seed}" / "final" / \
        "predictions.npz"


def rare_types(s, rare_lists):
    if s in TITR or "__Common_A__" in s:
        return ["Common_A"]
    if s in CITE:
        return SMALL14
    return rare_lists["natural"][s]


def fit_trust(files, train, labels, n_rows, k):
    """Trust and R4's kept cells of one final fit from its members' stored predictions (``files``, in seed order):
    float32 probabilities of the training rows summed in float64 in seed order, divided by the number of members."""
    total = None
    for path in files:
        z = np.load(path)
        if not np.array_equal(z["rows"], np.arange(n_rows)) or z["probability"].shape[1] != k:
            raise ValueError(f"{path}: not a final fit over every cell with {k} classes")
        p = z["probability"][train].astype(np.float64)
        total = p if total is None else total + p
    mean = total / len(files)
    return mean[np.arange(len(train)), labels], mean.argmax(1) == labels


def one_set(s, contract, run, rare, roots=ROOTS, stored_file=stored):
    """Per-fit weight sums and per-type trust sums of one set (every root, outer fold and family)."""
    from nbcvae.member_variants import agreement_weights, rebalance_weights, trust_weights
    from nbcvae.stacked_cvae.datasets import load_benchmark
    from nbcvae.stacked_cvae.splits import indices

    run = Path(run)
    condition = None
    if (run / "run_contract.json").exists():
        condition = json.loads((run / "run_contract.json").read_text()).get("training_condition")
    data = load_benchmark(contract, training_condition=condition)
    classes = np.asarray(data["registry"].classes).astype(str)
    k, y, elig = len(classes), np.asarray(data["y"]), data["fit_eligible"]
    truth = np.asarray(data["truth"]).astype(str)
    codes = pd.Categorical(data["donors"].astype(str)).codes.astype(np.int64)
    missing = sorted(set(rare) - set(classes))
    if missing:
        raise ValueError(f"{s}: rare types not in the class registry: {missing}")
    rare_codes = np.flatnonzero(np.isin(classes, rare))
    correct_all = classes[y] == truth
    roles = json.loads((run / "donor_roles.json").read_text())["outer_folds"]
    fits, trust_rows = [], []
    for root, seeds in roots.items():
        for role in roles:
            train = indices(data, role["final_optimize"])
            train = train[elig[train]]
            yt = y[train]
            groups = codes[train] * k + yt
            is_rare, ok = np.isin(yt, rare_codes), correct_all[train]
            for fam in MLP:
                q, agree = fit_trust([stored_file(s, root, role["outer"], fam, seed) for seed in seeds], train, yt,
                                     len(y), k)
                w = {"R1": rebalance_weights(groups), "R3": trust_weights(groups, q)}
                w["R4"], fallback = agreement_weights(groups, yt, agree)
                rec = dict(set=s, root=root, outer=role["outer"], family=fam, n_train=int(len(train)),
                           n_rare=int(is_rare.sum()), n_rare_correct=int((is_rare & ok).sum()),
                           n_rare_wrong=int((is_rare & ~ok).sum()),
                           n_rare_correct_kept=int((is_rare & ok & agree).sum()),
                           n_rare_wrong_kept=int((is_rare & ~ok & agree).sum()),
                           n_r4_fallback_classes=int(len(fallback)), r4_fallback_classes=";".join(classes[fallback]))
                for a in ARMS:
                    wa = w[a] / w[a].sum()
                    rec[f"w_rare_{a}"] = float(wa[is_rare].sum())
                    rec[f"w_rare_wrong_{a}"] = float(wa[is_rare & ~ok].sum())
                    rec[f"w_rare_correct_{a}"] = float(wa[is_rare & ok].sum())
                    w[a] = wa
                for a in ("R3", "R4"):
                    rec[f"moved_{a}"] = float(0.5 * np.abs(w[a] - w["R1"]).sum())
                fits.append(rec)
                for good in (True, False):
                    sel = ok == good
                    n = np.bincount(yt[sel], minlength=k)
                    t = np.bincount(yt[sel], weights=q[sel], minlength=k)
                    for c in np.flatnonzero(n):
                        trust_rows.append(dict(set=s, type=classes[c], rare=bool(c in rare_codes),
                                               label_correct=good, n=int(n[c]), trust_sum=float(t[c])))
    return fits, trust_rows


def _job(s):
    rare_lists = json.loads(RARE_LISTS.read_text())
    sp = spec(s)
    t0 = time.time()
    fits, trust = one_set(s, sp["contract"], sp["run"], rare_types(s, rare_lists))
    return s, fits, trust, round(time.time() - t0, 1)


def ratio(num, den):
    return num / den if den > 0 else np.nan


def summarize(fits):
    """Per set and arm: wrong share and retention per root and their means, moved weight, R4's kept share."""
    f = pd.DataFrame(fits)
    rows = []
    for s, g in f.groupby("set", sort=False):
        by_root = g.groupby("root").sum(numeric_only=True)
        for a in ARMS:
            ws = [ratio(by_root.loc[r, f"w_rare_wrong_{a}"], by_root.loc[r, f"w_rare_{a}"]) for r in ROOTS]
            rt = [ratio(by_root.loc[r, f"w_rare_correct_{a}"], by_root.loc[r, "w_rare_correct_R1"]) for r in ROOTS]
            rows.append(dict(set=s, arm=a, wrong_share=float(np.mean(ws)), retention=float(np.mean(rt)),
                             **{f"wrong_share_{r}": x for r, x in zip(ROOTS, ws)},
                             **{f"retention_{r}": x for r, x in zip(ROOTS, rt)},
                             moved_weight=float(g[f"moved_{a}"].mean()) if a != "R1" else 0.0,
                             r4_kept_share_correct_rare=ratio(g.n_rare_correct_kept.sum(), g.n_rare_correct.sum()),
                             r4_kept_share_wrong_rare=ratio(g.n_rare_wrong_kept.sum(), g.n_rare_wrong.sum()),
                             r4_fallback_pairs=int((g.n_r4_fallback_classes > 0).sum()),
                             r4_fallback_classes_total=int(g.n_r4_fallback_classes.sum()), fits=int(len(g))))
    return pd.DataFrame(rows)


def decide(fits, sets_table):
    """The stop rule of Stage 0, each arm separately."""
    f = pd.DataFrame(fits)
    v = sets_table.set_index(["set", "arm"])
    titr = f[f.set.isin(TITR)].groupby("root").sum(numeric_only=True)
    out = {}
    for a in ("R3", "R4"):
        purity, retention = {}, {}
        for s in NOISY:
            mine, r1 = v.loc[(s, a), "wrong_share"], v.loc[(s, "R1"), "wrong_share"]
            purity[s] = dict(arm=mine, r1=r1, met=bool(np.isfinite(mine) and np.isfinite(r1) and mine <= PURITY * r1))
            rt = v.loc[(s, a), "retention"]
            retention[s] = dict(value=rt, met=bool(np.isfinite(rt) and rt >= RETENTION))
        common = [ratio(titr.loc[r, f"w_rare_correct_{a}"], titr.loc[r, "w_rare_correct_R1"]) for r in ROOTS]
        common_mean = float(np.mean(common))
        n_pure = sum(x["met"] for x in purity.values())
        n_kept = sum(x["met"] for x in retention.values())
        common_met = bool(np.isfinite(common_mean) and common_mean >= RETENTION)
        out[a] = dict(purity=purity, purity_sets_met=n_pure, purity_met=n_pure >= MIN_SETS, retention=retention,
                      retention_sets_met=n_kept, common_a_retention_by_root=dict(zip(ROOTS, common)),
                      common_a_retention=common_mean, common_a_met=common_met,
                      retention_met=n_kept >= MIN_SETS and common_met,
                      passed=n_pure >= MIN_SETS and n_kept >= MIN_SETS and common_met)
    return out


def main():
    outdir = Path(sys.argv[1])
    lanes = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    outdir.mkdir(parents=True, exist_ok=True)
    if sha256(RARE_LISTS) != RARE_LISTS_SHA:
        print("Experiment 2's rare_lists.json changed; Stage 0 not run")
        return 1
    t0 = time.time()
    fits, trust, seconds = [], [], {}
    with ProcessPoolExecutor(lanes) as pool:
        for s, f, t, sec in pool.map(_job, SETS):
            fits += f
            trust += t
            seconds[s] = sec
            print(f"[{time.strftime('%F %T')}] {s}: {len(f)} fits, {sec} s", flush=True)
    pd.DataFrame(fits).to_csv(outdir / "stage0_fits.csv", index=False)
    table = summarize(fits)
    table.to_csv(outdir / "stage0_sets.csv", index=False)
    tr = pd.DataFrame(trust).groupby(["set", "type", "rare", "label_correct"], sort=False)[["n", "trust_sum"]].sum()
    tr = tr.reset_index()
    tr["mean_trust"] = tr.trust_sum / tr.n
    tr.to_csv(outdir / "stage0_trust_by_type.csv", index=False)
    decision = decide(fits, table)
    passed = [a for a in ("R3", "R4") if decision[a]["passed"]]
    rec = dict(plan_sha256="86395fc821586673a6d0f81db638c5b011b55d9e557dc38453b8a9510a30f09a",
               script_sha256=sha256(__file__), rare_lists_sha256=sha256(RARE_LISTS), sets=SETS, noisy_sets=NOISY,
               stored_files_read=int(len(fits) * 5), seconds=round(time.time() - t0, 1), set_seconds=seconds,
               arms=decision, arms_passed=passed, time=time.strftime("%F %T"))
    (outdir / "stage0_decision.json").write_text(json.dumps(rec, indent=1, default=float) + "\n")
    for a in ("R3", "R4"):
        d = decision[a]
        print(f"{a}: purity {d['purity_sets_met']} of 7, retention {d['retention_sets_met']} of 7, Common_A "
              f"{d['common_a_retention']:.3f}: {'PASSED' if d['passed'] else 'not passed'}")
    print(f"arms to Stage 1: {passed or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
