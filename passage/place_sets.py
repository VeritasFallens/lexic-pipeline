#!/usr/bin/env python3
"""
Where do a speaker's lexical sets land relative to the native pool?

For each set: the speaker's centroid in their own Lobanov space, its Mahalanobis
distance from the LibriSpeech pool centroid (pooled within-set covariance), the
nearest native set, the direction of the shift ("toward X"), and a bootstrap
95% interval on the distance so small-n sets are not over-read.

    python passage/place_sets.py passage/v3run/tokens_es01.tsv [--sets KIT,FLEECE,...]
"""
import argparse, csv, os
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]   # the project tree, whatever it is called
PH2SET = {"ɪ":"KIT","iː":"FLEECE","ʊ":"FOOT","ʉː":"GOOSE","æ":"TRAP","ɐ":"STRUT","ɛ":"DRESS","ɑ":"LOT","ɒ":"THOUGHT"}
BAD_NEXT = {"ɹ","ɫ","ɚ","ɝ"}; BAD_PREV = {"ɹ"}
ORDER = ["FLEECE","KIT","DRESS","TRAP","STRUT","LOT","THOUGHT","FOOT","GOOSE"]


# The speaker's normalisation frame (TASKS 24, 2026-12-10). "tokens": Lobanov mean/SD over every kept token, as before.
# "setmean": each of the nine monophthong sets (ORDER) with >= 3 tokens weighted equally -- mean = mean of the set means,
# SD = the SD of that equal-weight mixture (sqrt of between-set-mean variance + mean within-set variance), so the z scale
# stays the one every z threshold was set on. "setmean_between": SD of the set means alone (the literal reading; it drops
# the within-set spread, so z comes out ~5 % larger and every z band moves with it -- kept for the comparison). The token
# frame shifts when the guards drop most of one set (one speaker: 9 of 24 FLEECE kept) and spans whatever else was kept
# (diphthongs, r-sets, happY), while the LibriSpeech pool's frame spans the nine monophthongs only. One switch for every
# caller (features.Space, report.py, separations, the native pool and the chart frame) so z values stay comparable.
# Default "setmean" from 2026-12-10 (Alex's decision on the TASKS 24 comparison: test-retest worst set 0.53 -> 0.25 z,
# a 60 % FLEECE loss moves the other sets 0.012 z instead of 0.12, contrast verdicts unchanged); AC_NORM=tokens restores
# the old frame.
NORM = os.environ.get("AC_NORM", "setmean")


def frame(pts, mode=None):
    """(mean, sd) arrays over (F1, F2) for [(set, (f1, f2)), ...] under NORM (or mode). Falls back to the token frame
    when fewer than 5 of the nine sets have >= 3 tokens (no stable set-mean frame)."""
    mode = mode or NORM; X = np.array([p for _, p in pts], float)
    if mode != "tokens":
        by = defaultdict(list)
        for st, p in pts: by[st].append(p)
        G = [np.array(by[st], float) for st in ORDER if len(by[st]) >= 3]
        if len(G) >= 5:
            M = np.array([g.mean(0) for g in G]); m = M.mean(0)
            v = M.var(0) if mode == "setmean_between" else M.var(0) + np.mean([g.var(0) for g in G], axis=0)
            return m, np.sqrt(v) + 1e-9
    return X.mean(0), X.std(0) + 1e-9


def lobanov(pts):
    m, s = frame(pts)
    by = defaultdict(list)
    for st, p in pts: by[st].append((np.array(p) - m) / s)
    return {k: np.array(v) for k, v in by.items()}


def native_pool():
    by_spk = defaultdict(list)
    for r in csv.DictReader(open(ROOT/"test3/vowels.tsv"), delimiter="\t"):
        if r["next"] in BAD_NEXT or r["prev"] in BAD_PREV or r["phone"] not in PH2SET: continue
        by_spk[r["speaker"]].append((PH2SET[r["phone"]], (float(r["f1_50"]), float(r["f2_50"]))))
    Z = defaultdict(list)
    for spk, pts in by_spk.items():
        for k, v in lobanov(pts).items(): Z[k].extend(v)
    Z = {k: np.array(v) for k, v in Z.items()}
    cent = {k: v.mean(0) for k, v in Z.items()}
    resid = np.concatenate([v - cent[k] for k, v in Z.items()])
    return cent, np.linalg.inv(np.cov(resid.T)), {k: len(v) for k, v in Z.items()}


def speaker(p):
    pts = []
    for r in csv.DictReader(open(p), delimiter="\t"):
        if r["function"] == "True" or r["bad_ctx"] == "True" or r["gated_out"] == "True" or r.get("tracker_unstable") == "True" or not r["f1"]: continue
        pts.append((r["set"], (float(r["f1"]), float(r["f2"]))))
    return lobanov(pts)


def maha(x, mu, inv): d = x - mu; return float(np.sqrt(d @ inv @ d))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tsv"); ap.add_argument("--sets", default=",".join(ORDER)); ap.add_argument("--label", default="")
    a = ap.parse_args()
    cent, inv, nn = native_pool(); S = speaker(a.tsv); rng = np.random.default_rng(0)
    print(f"{a.label or Path(a.tsv).stem}: distance of each set's centroid from the native pool centroid, in pooled within-set SDs\n")
    print(f"{'set':<8}{'n':>4}{'dist':>7}{'95% CI':>14}{'nearest native':>16}{'shifted toward':>34}  height / backness (z)")
    for s in a.sets.split(","):
        if s not in S or len(S[s]) < 4 or s not in cent: print(f"{s:<8}{len(S.get(s, [])):>4}   (too few tokens)"); continue
        X = S[s]; mu = X.mean(0)
        d = maha(mu, cent[s], inv)
        bs = [maha(X[rng.integers(0, len(X), len(X))].mean(0), cent[s], inv) for _ in range(2000)]
        lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
        nearest = min((maha(mu, cent[c], inv), c) for c in cent)
        dev = mu - cent[s]
        proj = sorted(((float(dev @ (cent[c]-cent[s]) / (np.linalg.norm(cent[c]-cent[s])**2)), c) for c in cent if c != s), reverse=True)[:2]
        toward = ", ".join(f"{c} {f:+.2f}" for f, c in proj)
        # z: F1 up = lower vowel; report as height (−F1) and backness (−F2) offsets for reading
        print(f"{s:<8}{len(X):>4}{d:>7.2f}{f'[{lo:.2f}, {hi:.2f}]':>14}{nearest[1]+(' ✓' if nearest[1]==s else ' ✗'):>16}{toward:>34}  {'higher' if dev[0]<0 else 'lower'} {abs(dev[0]):.2f}, {'backer' if dev[1]<0 else 'fronter'} {abs(dev[1]):.2f}")
    print("\n'shifted toward X +0.50' = the centroid has moved half of the way from native SET to native X. Height/backness in speaker-Lobanov z units.")


if __name__ == "__main__":
    main()
