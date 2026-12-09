"""Summarize the demo run: calls, the release step and the unseen type.

Every cell was typed by models that never saw its donor.

Run from this folder after `rarebit run config.json`:  python evaluate.py
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

RUNS = Path("demo/runs")
UNSEEN = "unseen"


def per_type_scores(truth, call, types):
    rows = {}
    for t in types:
        is_t, called_t = truth == t, call == t
        rows[t] = dict(cells=int(is_t.sum()),
                       recall=(is_t & called_t).sum() / max(is_t.sum(), 1),
                       precision=(is_t & called_t).sum() / max(called_t.sum(), 1))
    return pd.DataFrame(rows).T


def main():
    lib = pd.read_csv(RUNS / "library" / "library_predictions.csv.gz")
    known = lib[lib.reference_label != UNSEEN]
    types = sorted(known.reference_label.unique())

    print("1. Most probable type, per true type (cells of the six trained types)\n")
    scores = per_type_scores(known.reference_label, known.prediction, types)
    scores["cells"] = scores.cells.astype(int)
    print(scores.round(3).to_string(), "\n")

    print("2. The release step: where each type's cells end up (shares of the type's cells)\n")
    rows = {}
    for t, g in lib.groupby("reference_label"):
        released = g.resolution == "broad_identity"
        rows[t] = {"released as its type": (released & (g.released_label == t)).mean(),
                   "released as another type": (released & (g.released_label != t)).mean(),
                   "parent group only": (g.resolution == "parent_only").mean(),
                   "sent to review": (g.resolution == "review_required").mean()}
    print(pd.DataFrame(rows).T.round(3).to_string(), "\n")

    print(f"3. The {UNSEEN!r} type, which was never trained on\n")
    unseen = lib.reference_label == UNSEEN
    print(f"   called as a trained type (its most probable type): {lib.prediction[unseen].value_counts().to_dict()}")
    print(f"   released as one of those types: {(lib.resolution[unseen] == 'broad_identity').mean():.3f}")
    if "novelty_score" in lib:
        auroc = roc_auc_score(unseen, lib.novelty_score)
        print(f"   novelty score, unseen vs trained-type cells: AUROC {auroc:.3f}; mean "
              f"{lib.novelty_score[unseen].mean():.2f} vs {lib.novelty_score[~unseen].mean():.2f}")
        rare = lib.reference_label == "rare"
        print(f"   flagged at the 5% cut: {lib.novelty_flag_5pct[unseen].mean():.3f} of unseen cells, "
              f"{lib.novelty_flag_5pct[rare].mean():.3f} of rare cells, "
              f"{lib.novelty_flag_5pct[~unseen & ~rare].mean():.3f} of the other trained-type cells")
    if "novelty_within_type" in lib:
        within = lib.novelty_within_type
        print("   within-type score (among threshold cells the library calls the same type), share above 0.95:")
        for name, mask in (("unseen", unseen), ("rare", rare), ("other trained types", ~unseen & ~rare)):
            print(f"     {name}: {(within[mask] > 0.95).mean():.3f} (no value for {within[mask].isna().mean():.3f})")
        has = within.notna()
        if (unseen & has).any() and (~unseen & has).any():
            print(f"   within-type score, unseen vs trained-type cells with a value: AUROC "
                  f"{roc_auc_score(unseen[has], within[has]):.3f}")


if __name__ == "__main__":
    main()
