"""Stack weight for datasets that restrict readout rows (obs.readout_eligible); others use
rarebit.stacking.global_convex_fit."""

from __future__ import annotations
import numpy as np


def marker_mode_convex_fit(former, new, labels, donors, classes, cell_ids) -> dict:
    """Stack weight for datasets whose readout rows are restricted, chosen by donor-and-class-balanced accuracy (log
    loss breaks ties).

    On noisy anchor labels, log loss favors a blurrier blend over the sharper member, so accuracy is used instead.
    Returns the same fields as rarebit.stacking.global_convex_fit.
    """
    import hashlib
    import json

    a = np.asarray(former, float)
    b = np.asarray(new, float)
    a = a / np.clip(a.sum(axis=1, keepdims=True), 1e-12, None)
    b = b / np.clip(b.sum(axis=1, keepdims=True), 1e-12, None)
    y = np.asarray(labels, int)
    d = np.asarray(donors, str)
    if a.shape != b.shape or a.shape != (len(y), len(classes)):
        raise ValueError("Global stack arrays are unaligned.")
    keys = np.asarray([f"{dn}:{c}" for dn, c in zip(d, y)])
    _, codes = np.unique(keys, return_inverse=True)
    w = 1.0 / np.bincount(codes)[codes]
    w = w / w.sum()
    row = np.arange(len(y))
    grid = np.linspace(0, 1, 41)
    acc, loss = [], []
    for alpha in grid:
        p = alpha * b + (1 - alpha) * a
        acc.append(float(np.sum(w * (p.argmax(axis=1) == y))))
        loss.append(float(np.sum(w * -np.log(np.clip(p[row, y], 1e-8, 1)))))
    chosen = max(range(len(grid)), key=lambda i: (round(acc[i], 6), -loss[i], -abs(grid[i] - 0.5)))
    alpha = float(grid[chosen])
    payload = dict(grid=grid.tolist(), accuracy=acc, loss=loss)
    return dict(classes=list(classes), global_alpha_new=alpha, class_alpha_new={c: alpha for c in classes},
                class_support={c: int((y == i).sum()) for i, c in enumerate(classes)},
                calibration_donors=sorted(set(d)),
                calibration_index_hash=hashlib.sha256("\n".join(cell_ids).encode()).hexdigest(),
                config=dict(probability_floor=1e-8, criterion="donor_class_balanced_argmax_accuracy"),
                fit_hash=hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
                realized_pooling_scope="global_convex_probability_stack",
                score_contract="equal_represented_donor_class_groups_balanced_accuracy_marker_mode",
                grid=[dict(alpha=float(g), accuracy=float(v), loss=float(l)) for g, v, l in zip(grid, acc, loss)])
