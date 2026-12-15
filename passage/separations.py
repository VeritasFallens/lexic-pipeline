#!/usr/bin/env python3
"""
Within-speaker contrast separations from scored passage tokens, in the speaker's
own Lobanov space (F1, F2 z-scored over all their clean vowel tokens), as
Mahalanobis distance between the two set clusters under pooled covariance.
Compared with the LibriSpeech native pool computed the same way (test3/vowels.tsv).

    python passage/separations.py passage/v3run/tokens.tsv:speaker_a passage/v3run/tokens_id01.tsv:speaker_b ...
"""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]   # the project tree, whatever it is called
sys.path.insert(0, str(ROOT / "passage"))
import place_sets as P
PAIRS = [("KIT","FLEECE"), ("FOOT","GOOSE"), ("TRAP","STRUT"), ("DRESS","TRAP"), ("LOT","THOUGHT"), ("FOOT","STRUT"), ("KIT","DRESS")]
PH2SET = {"ɪ":"KIT","iː":"FLEECE","ʊ":"FOOT","ʉː":"GOOSE","æ":"TRAP","ɐ":"STRUT","ɛ":"DRESS","ɑ":"LOT","ɒ":"THOUGHT"}
BAD_NEXT = {"ɹ","ɫ","ɚ","ɝ"}; BAD_PREV = {"ɹ"}


def sep(a, b):
    a, b = np.array(a), np.array(b)
    if len(a) < 4 or len(b) < 4: return float("nan")
    pooled = ((len(a)-1)*np.cov(a.T) + (len(b)-1)*np.cov(b.T)) / (len(a)+len(b)-2)
    d = a.mean(0) - b.mean(0)
    return float(np.sqrt(d @ np.linalg.inv(pooled + 1e-9*np.eye(pooled.shape[0])) @ d))   # any dimension (2-D position, 3-D with duration)


def lobanov(points):
    m, s = P.frame(points)     # the shared frame switch (place_sets.NORM, TASKS 24); Mahalanobis separations are unchanged by it
    by = defaultdict(list)
    for (st, p) in points: by[st].append((np.array(p) - m) / s)
    return by


def speaker_from_tsv(p):
    pts = []
    for r in csv.DictReader(open(p), delimiter="\t"):
        if r["function"] == "True" or r["bad_ctx"] == "True" or r["gated_out"] == "True" or not r["f1"]: continue
        pts.append((r["set"], (float(r["f1"]), float(r["f2"]))))
    return lobanov(pts)


def native_pool():
    by_spk = defaultdict(list)
    for r in csv.DictReader(open(ROOT/"test3/vowels.tsv"), delimiter="\t"):
        if r["next"] in BAD_NEXT or r["prev"] in BAD_PREV or r["phone"] not in PH2SET: continue
        by_spk[r["speaker"]].append((PH2SET[r["phone"]], (float(r["f1_50"]), float(r["f2_50"]))))
    out = defaultdict(list)
    for spk, pts in by_spk.items():
        by = lobanov(pts)
        for a, b in PAIRS:
            v = sep(by.get(a, []), by.get(b, []))
            if not np.isnan(v): out[(a, b)].append(v)
    return out


def main():
    nat = native_pool()
    speakers = [(arg.split(":")[1] if ":" in arg else Path(arg).stem, speaker_from_tsv(arg.split(":")[0])) for arg in sys.argv[1:]]
    print(f"{'contrast':<14}{'native med':>11}{'native p10':>11}" + "".join(f"{n:>14}" for n, _ in speakers))
    for a, b in PAIRS:
        v = np.array(nat[(a, b)])
        row = f"{a+'–'+b:<14}" + (f"{np.median(v):>11.2f}{np.percentile(v,10):>11.2f}" if len(v) >= 5 else f"{'(n<5)':>11}{'':>11}")
        for name, by in speakers:
            s = sep(by.get(a, []), by.get(b, []))
            if np.isnan(s): row += f"{'n/a':>14}"; continue
            pct = (v < s).mean()*100 if len(v) >= 5 else None
            row += f"{s:>8.2f}" + (f"{'(p'+f'{pct:.0f}'+')':>6}" if pct is not None else f"{'':>6}")
        print(row)
    print("\n(p = percentile of the native speaker distribution; below p10 = collapsed contrast by the L2-audit criterion)")


if __name__ == "__main__":
    main()
