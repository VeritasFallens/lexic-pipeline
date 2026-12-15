#!/usr/bin/env python3
"""Concatenate per-utterance token TSVs from score_passage3.py into one speaker table (header once).

    python passage/merge_tokens.py out.tsv part1.tsv part2.tsv ...

Speaker-relative lost-F2 floor, applied here because only the merged table sees the whole speaker: a FLEECE or KIT
token whose F2 is below 0.58 x the speaker's median FLEECE F2 is marked tracker_unstable. The fixed 1200 Hz floor in
the scorer misses lost F2 in high-F2 voices (one speaker *jean* 1223 against a FLEECE median of ~2400). 0.58 sits below
every real FLEECE/KIT token in the pool (2026-11-09: the lowest kept were 0.58-0.6); TRAP and DRESS are left alone
because they really do reach ~0.5 (back, bag, men).
"""
import csv, statistics, sys

FLOOR, FLOOR_SETS = 0.58, {"FLEECE", "KIT"}

out, ins = sys.argv[1], sys.argv[2:]
rows, keys = [], None
for p in ins:
    for r in csv.DictReader(open(p), delimiter="\t"):
        r["utt"] = p.rsplit("/", 1)[-1].replace("tokens_", "").replace(".tsv", "")
        rows.append(r); keys = keys or list(r.keys())
clean = lambda r: r["function"] == "False" and r["bad_ctx"] == "False" and r["gated_out"] == "False" and r["tracker_unstable"] == "False" and r["f2"]
fleece = [float(r["f2"]) for r in rows if r["set"] == "FLEECE" and clean(r)]
floored = 0
if len(fleece) >= 3:
    floor = FLOOR * statistics.median(fleece)
    for r in rows:
        if r["set"] in FLOOR_SETS and r["f2"] and r["tracker_unstable"] == "False" and float(r["f2"]) < floor:
            r["tracker_unstable"] = "True"; floored += 1
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, delimiter="\t"); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} tokens from {len(ins)} files -> {out}" + (f"; {floored} FLEECE/KIT below the speaker's F2 floor marked unstable" if floored else ""))
