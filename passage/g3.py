#!/usr/bin/env python3
"""Accent placement test: can the feature matrix tell accents apart at n = 5-7?  Leave-one-out placement with a permutation control.

    micromamba run -n ssl python passage/g3.py [--matrix M.tsv] [--groups ga,other]

Design. Each native speaker is a row of features (passage features only by default: the word-list columns are empty for
most speakers). For the held-out speaker, each candidate group's profile is the mean and spread of its *other* members
on every feature both sides have; the speaker's distance to a group is the mean over features of |z| where z =
(value - group mean) / group spread (a robust spread with a floor, so a feature on which a group is tight does not blow
up). The speaker is placed in the nearest group. Control: the same procedure with group labels shuffled among the
natives, 2,000 times, giving the chance distribution of the accuracy. Also reported: which features carry the
placement (leave-one-feature-out drop in accuracy), and per-speaker margins.
With one group of 7 and a mixed bag of 5 'other' natives this tests GA against other native accents; telling Irish
regions apart needs more speakers per region.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; V = ROOT / "passage/v3run"
NATIVE_GROUPS = {"ga", "admin", "irish_dublin", "irish_limerick", "irish_other", "irish_ulster", "english_other"}


def load(path):
    rows = list(csv.DictReader(open(path), delimiter="\t")); names = [c for c in rows[0] if c not in ("tag", "group")]
    tags = [r["tag"] for r in rows]; groups = [("ga" if r["group"] == "admin" else r["group"]) for r in rows]
    X = np.array([[float(r[c]) if r[c] not in ("", "None") else np.nan for c in names] for r in rows])
    return tags, groups, names, X


def zscore_pool(X):
    """Standardise every feature over ALL natives (robust: median / MAD with a floor), so distances are comparable across
    features and no group's internal tightness enters the metric."""
    med = np.nanmedian(X, axis=0); mad = 1.4826 * np.nanmedian(np.abs(X - med), axis=0)
    mad = np.where(np.isnan(mad) | (mad < 1e-9), np.nanstd(X, axis=0), mad); mad = np.where(mad < 1e-9, 1.0, mad)
    return (X - med) / mad


def place(Z, groups, i, feats, min_n=2):
    """Distance from speaker i to each group's centroid over the *other* members, in pooled-z units: mean |Δ| over the
    features both sides have. Group size does not enter (a centroid, not a spread), so a big group is not favoured."""
    out = {}
    for g in sorted(set(groups)):
        idx = [j for j in range(len(groups)) if groups[j] == g and j != i]
        if len(idx) < min_n: continue
        mu = np.nanmean(Z[idx][:, feats], axis=0); d = np.abs(Z[i, feats] - mu); d = d[~np.isnan(d)]
        if len(d) >= 1: out[g] = float(d.mean())
    return out


def run(Z, groups, feats, verbose=False, tags=None):
    hits, total, margins = 0, 0, []
    for i in range(len(groups)):
        d = place(Z, groups, i, feats)
        if len(d) < 2: continue
        best = min(d, key=d.get); ok = best == groups[i]; hits += ok; total += 1
        srt = sorted(d.values()); margins.append((srt[1] - srt[0]) * (1 if ok else -1))
        if verbose: print(f"  {tags[i]:18s} {groups[i]:14s} -> {best:14s} {'ok ' if ok else 'MISS'} " + "  ".join(f"{g}:{v:.2f}" for g, v in sorted(d.items())))
    return hits, total, margins


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--matrix"); ap.add_argument("--groups", default="ga,english_other,irish")
    ap.add_argument("--features", default="passage"); ap.add_argument("--two-way", action="store_true", help="GA vs all other natives"); a = ap.parse_args()
    mpath = a.matrix or str(V / "features_matrix.tsv")
    if not a.matrix:
        sys.path.insert(0, str(ROOT / "passage")); import features as F; F.matrix(mpath)
    tags, groups, names, X = load(mpath)
    # the two Irish speakers form one 'irish' side; everyone non-native is dropped
    groups = ["irish" if g.startswith("irish") else g for g in groups]
    keep = [i for i, g in enumerate(groups) if g in ("ga", "english_other", "irish")]
    tags, groups, X = [tags[i] for i in keep], [groups[i] for i in keep], X[keep]
    sel = a.groups.split(","); keep = [i for i, g in enumerate(groups) if g in sel]; tags, groups, X = [tags[i] for i in keep], [groups[i] for i in keep], X[keep]
    if a.two_way: groups = ["ga" if g == "ga" else "other" for g in groups]
    # feature set: passage features only (word-list columns are empty for most speakers), dropping any feature missing for > 2 speakers
    feats = [k for k, n in enumerate(names) if (a.features == "all" or not n.endswith("_list")) and np.isnan(X[:, k]).sum() <= 2]
    Z = zscore_pool(X)
    from collections import Counter; print("speakers:", dict(Counter(groups)), "| features used:", len(feats), "(passage features present for all but <= 2 speakers)")
    print("\nleave-one-out placement (distance = mean |Δ| in pooled-z units to each group's centroid over its other members):")
    hits, total, margins = run(Z, groups, feats, verbose=True, tags=tags)
    acc = hits / total; print(f"\naccuracy {hits}/{total} = {acc:.2f}; mean margin {np.mean(margins):+.2f} (positive = own group clearly nearer)")
    rng = np.random.default_rng(0); null = []
    for _ in range(2000):
        g2 = list(groups); rng.shuffle(g2); h, t, _ = run(Z, g2, feats); null.append(h / t if t else np.nan)
    null = np.array(null); null = null[~np.isnan(null)]
    print(f"permutation control (labels shuffled, 2000x): chance accuracy median {np.median(null):.2f}, 95th pct {np.percentile(null, 95):.2f}; p(chance >= observed) = {(null >= acc).mean():.3f}")
    print("\nfeature importance (accuracy when the feature is left out; lower = more important), bottom 8:")
    imp = []
    for k in feats:
        f2 = [x for x in feats if x != k]; h, t, _ = run(Z, groups, f2); imp.append((h / t, names[k]))
    for v, n in sorted(imp)[:8]: print(f"  {n:20s} {v:.2f}")
    print("\nsingle-feature placement (each feature alone), top 10:")
    single = []
    for k in feats:
        h, t, m = run(Z, groups, [k]); single.append((h / t if t else 0, float(np.mean(m)) if m else 0, names[k]))
    for v, m, n in sorted(single, reverse=True)[:10]: print(f"  {n:20s} {v:.2f}  margin {m:+.2f}")


if __name__ == "__main__":
    main()
