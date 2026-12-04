#!/usr/bin/env python3
"""Train the Undervisited Radar forecaster.

Reads the 12 public practice snapshots shipped in the competition kit,
builds 27 features per eligible game, fits a histogram gradient-boosting
classifier, and exports the fitted ensemble as model.json (one line per
tree, plus an init line holding the baseline raw value).

The model and the feature definitions follow the design brief in
radar-analysis/DESIGN.md; nothing here is copied from the kit's scorer.
"""
import json
import math
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

KIT = os.path.expanduser(
    "~/workspace/makefun/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
    "/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
)
REPO = os.path.expanduser("~/workspace/makefun/undervisited-radar-20261204")
N_FEATURES = 27
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000


def log_slope(values):
    """Ordinary-least-squares slope of ln(v+1) on the day index 0..n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = np.arange(n, dtype=float)
    ys = np.log1p(np.asarray(values, dtype=float))
    x_mean = xs.mean()
    denom = float(((xs - x_mean) ** 2).sum())
    if denom == 0.0:
        return 0.0
    return float(((xs - x_mean) * (ys - ys.mean())).sum() / denom)


def median(values):
    if not values:
        return 0.0
    return float(np.median(np.asarray(values, dtype=float)))


def mean(values):
    if not values:
        return 0.0
    return float(np.mean(np.asarray(values, dtype=float)))


def projected_total(visits, last_k, growth, days=30):
    """Visits after `days` days if daily visits start at last_k and grow
    by a factor (1 + growth) each day."""
    total = 0.0
    level = last_k
    for _ in range(days):
        level *= 1.0 + growth
        total += level
    return visits + total


def clamp(value, low, high):
    return low if value < low else (high if value > high else value)


def game_features(game, snap_level, frac_fast, median_slope):
    """The 27 features for one game, in the order the design fixes."""
    d = [float(v) for v in game["daily_visits"]]
    visits = float(game["visits"])
    fav = float(game["favorites"]) / max(1.0, visits)
    sess = float(game["avg_session_min"])
    age = float(game["days_since_release"])

    first_nonzero = None
    for i, v in enumerate(d):
        if v > 0:
            first_nonzero = i
            break
    suffix = d[first_nonzero:] if first_nonzero is not None else []
    hist = sum(1 for v in d if v > 0)
    last3 = mean(d[-3:])
    last_k = mean(suffix[-3:]) if suffix else 0.0
    first_k = mean(suffix[:3]) if suffix else 0.0
    med = median(suffix)
    need = (BREAKOUT_VISITS - visits) / 30.0

    slope = log_slope(suffix)
    winsor_cap = max(3.0 * med, med + 50.0)
    winsorized = [min(v, winsor_cap) for v in suffix]
    slope_w = log_slope(winsorized)
    slope_last3 = log_slope(suffix[-3:]) if len(suffix) >= 3 else slope

    if len(d) >= 4:
        prev_mean = mean(d[-4:-1])
    else:
        prev_mean = d[-1] if d else 0.0
    last_day = d[-1] if d else 0.0

    if suffix:
        suffix_mean = mean(suffix)
        suffix_std = float(np.std(np.asarray(suffix, dtype=float)))  # population
        cv = suffix_std / suffix_mean if suffix_mean > 0 else 0.0
        top_share = max(suffix) / sum(suffix) if sum(suffix) > 0 else 0.0
    else:
        cv = 0.0
        top_share = 0.0

    g1 = clamp(slope_w, -0.05, 0.30)
    g2 = clamp(0.5 * slope_w, -0.05, 0.30)
    proj1 = projected_total(visits, last_k, g1)
    proj2 = projected_total(visits, last_k, g2)
    proj0 = projected_total(visits, last_k, 0.0)

    young = 1.0 if hist <= 3 else 0.0
    features = [
        1.0,                                    # f0 constant
        math.log1p(visits),                     # f1
        math.log1p(last3),                      # f2
        math.log1p(last_k),                     # f3
        slope,                                  # f4 post-launch slope
        slope_w,                                # f5 winsorized slope
        slope_last3,                            # f6 recent slope
        math.log((last_k + 1.0) / (first_k + 1.0)),  # f7 lift
        math.log((need + 1.0) / (last3 + 1.0)),      # f8 gap to target
        math.log(age) if age > 0 else 0.0,     # f9
        hist / 14.0,                            # f10
        fav * 10.0,                             # f11
        sess / 10.0,                            # f12
        cv,                                     # f13
        top_share,                              # f14
        math.log((last_day + 1.0) / (prev_mean + 1.0)),  # f15
        snap_level,                             # f16 week level
        slope * fav * 10.0,                     # f17
        slope * sess / 10.0,                    # f18
        young * fav * 10.0,                     # f19
        young * sess / 10.0,                    # f20
        math.log(max(1.0, proj1)),              # f21
        math.log(max(1.0, proj2)),              # f22
        math.log(max(1.0, proj0)),              # f23
        slope_w,                                # f24 duplicate of f5
        frac_fast,                              # f25
        median_slope,                           # f26
    ]
    assert len(features) == N_FEATURES
    return features


def snapshot_context(snapshot):
    """Week-level context shared by every game in one snapshot."""
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    ineligible = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]
    snap_level = median([log_slope(g["daily_visits"]) for g in ineligible])
    slopes = []
    for g in eligible:
        d = [float(v) for v in g["daily_visits"]]
        first = next((i for i, v in enumerate(d) if v > 0), None)
        suffix = d[first:] if first is not None else []
        slopes.append(log_slope(suffix))
    frac_fast = sum(1 for s in slopes if s > 0.1) / len(slopes) if slopes else 0.0
    median_slope = median(slopes)
    return snap_level, frac_fast, median_slope


def load_practice():
    """Return list of (snapshot, breakouts set) for p01..p12."""
    cases = []
    for i in range(1, 13):
        tag = "p%02d" % i
        snap = json.load(open(os.path.join(KIT, "examples", "input", tag + ".in")))
        ref = json.load(open(os.path.join(KIT, "examples", "reference", tag + ".out")))
        cases.append((tag, snap, set(ref["breakouts"])))
    return cases


def build_rows(cases):
    """Feature matrix and labels for every eligible game of the cases."""
    rows, labels, owners = [], [], []
    for tag, snap, breakouts in cases:
        snap_level, frac_fast, median_slope = snapshot_context(snap)
        for game in snap["games"]:
            if game["visits"] >= ELIGIBLE_MAX_VISITS:
                continue
            rows.append(game_features(game, snap_level, frac_fast, median_slope))
            labels.append(1 if game["id"] in breakouts else 0)
            owners.append(tag)
    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int), owners


def make_classifier():
    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.06,
        max_depth=3,
        min_samples_leaf=20,
        l2_regularization=1.0,
    )


def export_model(clf, path):
    """Write model.json: line 1 is {"init": <baseline>}, then one line
    per tree; each tree is a JSON array of nodes
    [feature, threshold, left, right, value, missing_goes_left, is_leaf]."""
    init = float(clf._baseline_prediction[0, 0])
    lines = [json.dumps({"init": init})]
    for tree in clf._predictors:
        nodes = tree[0].nodes
        exported = []
        for node in nodes:
            is_leaf = bool(node["is_leaf"])
            exported.append([
                -1 if is_leaf else int(node["feature_idx"]),
                0.0 if is_leaf else float(node["num_threshold"]),
                -1 if is_leaf else int(node["left"]),
                -1 if is_leaf else int(node["right"]),
                float(node["value"]),
                bool(node["missing_go_to_left"]),
                is_leaf,
            ])
        lines.append(json.dumps(exported, separators=(",", ":")))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return init, len(lines) - 1


def predict_from_export(path, rows):
    """From-scratch inference from the exported file (no sklearn)."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    init = json.loads(lines[0])["init"]
    trees = [json.loads(line) for line in lines[1:]]
    probs = []
    for row in rows:
        raw = init
        for tree in trees:
            idx = 0
            while True:
                node = tree[idx]
                if node[6]:
                    raw += node[4]
                    break
                feat, thresh, left, right = node[0], node[1], node[2], node[3]
                idx = left if row[feat] <= thresh else right
        probs.append(1.0 / (1.0 + math.exp(-raw)))
    return np.asarray(probs)


def dcg_score(picks, breakouts):
    """Official DCG score: sum of 1/log2(i+1) over correct picks, divided
    by the sum over i=1..max(len(picks), min(len(breakouts), 10))."""
    if not breakouts:
        return 1.0 if not picks else 0.0
    if not picks:
        return 0.0
    denom_n = max(len(picks), min(len(breakouts), 10))
    denom = sum(1.0 / math.log2(i + 1) for i in range(1, denom_n + 1))
    earned = sum(
        1.0 / math.log2(i + 1)
        for i, pid in enumerate(picks, start=1)
        if pid in breakouts
    )
    return earned / denom


def loso_check(cases):
    """Leave-one-snapshot-out: retrain on 11 snapshots, rank the held-out
    one by probability (top 10, with the empty-list rule), report the
    official DCG against its reference breakouts at the 0.4 bar."""
    print("leave-one-snapshot-out (top-10 by probability, bar 0.4):")
    passed = 0
    for held in range(len(cases)):
        train_cases = [c for j, c in enumerate(cases) if j != held]
        Xtr, ytr, _ = build_rows(train_cases)
        clf = make_classifier()
        clf.fit(Xtr, ytr)
        tag, snap, breakouts = cases[held]
        snap_level, frac_fast, median_slope = snapshot_context(snap)
        scored = []
        for game in snap["games"]:
            if game["visits"] >= ELIGIBLE_MAX_VISITS:
                continue
            feats = game_features(game, snap_level, frac_fast, median_slope)
            prob = float(clf.predict_proba([feats])[0, 1])
            scored.append((prob, game["id"]))
        scored.sort(key=lambda t: -t[0])
        top_prob = scored[0][0] if scored else 0.0
        if snap_level < -0.018 or top_prob < 0.25:
            picks = []
        else:
            picks = [pid for _, pid in scored[:10]]
        score = dcg_score(picks, breakouts)
        ok = score >= 0.4
        passed += 1 if ok else 0
        print("  %s: DCG=%.3f  picks=%d  breakouts=%d  %s"
              % (tag, score, len(picks), len(breakouts), "PASS" if ok else "FAIL"))
    print("LOSO: %d/12 pass at bar 0.4" % passed)
    return passed


def main():
    cases = load_practice()
    X, y, owners = build_rows(cases)
    print("training rows: %d, positives: %d" % (len(y), int(y.sum())))
    clf = make_classifier()
    clf.fit(X, y)
    model_path = os.path.join(REPO, "model.json")
    init, n_trees = export_model(clf, model_path)
    print("exported %s: init=%.6f, trees=%d" % (model_path, init, n_trees))

    # Self-check: the exported file must reproduce sklearn's probabilities.
    mine = predict_from_export(model_path, X)
    theirs = clf.predict_proba(X)[:, 1]
    max_diff = float(np.max(np.abs(mine - theirs)))
    print("export vs sklearn max abs prob diff: %.3e" % max_diff)
    assert max_diff < 1e-9, "export does not reproduce sklearn probabilities"
    print("OK: model.json reproduces the fitted classifier.")

    loso_check(cases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
