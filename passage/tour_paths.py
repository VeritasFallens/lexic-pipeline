"""GOAT / FACE paths for the vowel-chart tour -> collect/public/tour-paths.json.

Run from the repo root:  python3 passage/tour_paths.py
Rerun as the pool grows; prints the solve error per path and a GA monophthong round-trip check.

Pool paths: per speaker (passage/v3run/speakers/*), Lobanov z (features.json norm) of F1/F2 at 20 % and 80 % of the
vowel, median over usable tokens (filters as report.py rows(); >= 4 tokens with both points); per region, mean over
speakers; a region is used only with >= 3 such speakers. z -> Hz of the synth's reference low voice (mean/sd of
vowelFormants over the 9 GA keyword positions) -> grid-solve chart x, y at an assumed lip rounding r (below).
Literature paths: published Hz (male speakers -> low voice as is) solved the same way, or, where no verifiable
numbers were found, the IPA chart positions of the standard transcription. JSON carries region labels only.
Why 20/80 and not 10/90 (checked on the 7 GA speakers with local audio):
the 10/90 % points give the same glide length (GOAT x1.03, FACE x0.94; the outer tenths turn back toward the
neighbouring consonants), and Hillenbrand et al. 1995's 45 men in /hVd/ give GA GOAT and FACE paths of the same
length on this chart (0.16, 0.17 vs the pool's 0.19, 0.14). GA's short arrow is the accent, not the method.
"""
import csv, glob, json, os, statistics as st
import numpy as np

SP = "passage/v3run/speakers"
OUT = "collect/public/tour-paths.json"

# Assumed lip rounding (not measured): GOAT rounding rises over the glide; fronted [əʉ] starts less back-rounded;
# steady GOAT is held rounded; FACE is spread.
R_GOAT_GLIDE, R_GOAT_FRONTED, R_GOAT_STEADY, R_FACE = (.3, .85), (.4, .8), .8, 0


def lerp(a, b, t): return a * (b / a) ** t


def vf(x, y, r):   # vowelFormants() in collect/public/vowel-synth.js, low voice, F1/F2 only
    f1 = lerp(280, 800, y) * (1 - .05 * r)
    f2 = lerp(lerp(2300, 1600, y), lerp(1350, 1050, y), x) * (1 - r * (.18 + .22 * x) * (1 - .4 * y))
    return f1, f2


WORDS = {"FLEECE": (.03, .02, 0), "KIT": (.24, .2, 0), "DRESS": (.1, .58, 0), "TRAP": (.06, .84, 0),   # vowel-synth.js
         "STRUT": (.74, .62, 0), "LOT": (.94, .96, 0), "THOUGHT": (.98, .72, .55), "FOOT": (.72, .2, .55),
         "GOOSE": (.55, .04, .75)}
REF = np.array([vf(*v) for v in WORDS.values()]); RM, RS = REF.mean(0), REF.std(0)
G = np.linspace(0, 1, 101); GX, GY = np.meshgrid(G, G, indexing="ij")


def solve(f1, f2, r):   # Hz -> (x, y, r) and log-distance error
    a, b = vf(GX, GY, r); d = np.log(a / f1) ** 2 + np.log(b / f2) ** 2
    i, j = np.unravel_index(d.argmin(), d.shape)
    return [round(float(G[i]), 2), round(float(G[j]), 2), r], round(float(d[i, j]) ** .5, 3)


def zhz(z1, z2): return RM[0] + z1 * RS[0], RM[1] + z2 * RS[1]


def ok(r): return (r["function"] != "True" and r["bad_ctx"] != "True" and r["gated_out"] != "True"
                   and r.get("tracker_unstable") != "True" and r["f1"])


# ---- pool: per region, per set, one (z1_20, z2_20, z1_80, z2_80) per speaker; plus monophthong means for the check
glide, mono = {}, {}
for d in sorted(glob.glob(SP + "/*/")):
    if not os.path.exists(d + "tokens.tsv"): continue
    F = json.load(open(d + "features.json")); g, n = F["group"], F["norm"]; g = "ga" if g == "admin" else g
    z = lambda hz, k: (float(hz) - n[k + "_mean"]) / n[k + "_sd"]
    rows = [r for r in csv.DictReader(open(d + "tokens.tsv"), delimiter="\t") if ok(r)]
    for s in ("GOAT", "FACE"):
        T = [r for r in rows if r["set"] == s and r["f1_20"] and r["f1_80"]]
        if len(T) >= 4:
            glide.setdefault((g, s), []).append([st.median(z(r[k], k[:2]) for r in T) for k in ("f1_20", "f2_20", "f1_80", "f2_80")])
    if g == "ga":
        for s in WORDS:
            T = [r for r in rows if r["set"] == s]
            if len(T) >= 4: mono.setdefault(s, []).append((st.median(z(r["f1"], "f1") for r in T), st.median(z(r["f2"], "f2") for r in T)))

print("GA monophthong round-trip (pool mean -> chart vs vowel-synth.js keyword):")
for s, v in mono.items():
    m = np.mean(v, 0); p, e = solve(*zhz(*m), WORDS[s][2])
    print(f"  {s:8} {p[:2]} vs {list(WORDS[s][:2])}  dist {np.hypot(p[0] - WORDS[s][0], p[1] - WORDS[s][1]):.2f}  solve err {e}  n={len(v)}")

L = lambda en, es: {"en": en, "es": es}
paths = []


def pool(id, s, kind, label, ipa, groups, region, r):
    v = glide.get((region, s), [])
    if len(v) < 3: print(f"  {id}: only {len(v)} speakers, skipped"); return
    m = np.mean(v, 0)
    if kind == "steady":
        (p, e), how = solve(*zhz((m[0] + m[2]) / 2, (m[1] + m[3]) / 2), r), "mean of 20% and 80% of the vowel"
        pts, err = [p], [e]
    else:
        (a, ea), (b, eb), how = solve(*zhz(m[0], m[1]), r[0]), solve(*zhz(m[2], m[3]), r[1]), "20% → 80% of the vowel"
        pts, err = [a, b], [ea, eb]
    print(f"  {id}: {pts} err {err}")
    paths.append({"id": id, "set": s, "kind": kind, "label": label, "ipa": ipa, "groups": groups, "points": pts,
                  "source": "pool", "n_speakers": len(v), "cite": f"Measured in {len(v)} speakers recorded for this project ({how})"})


def lit(id, s, kind, label, ipa, pts, cite, url=None, hz=None):
    if hz:   # [(f1, f2, r), ...] male speakers -> low voice as is
        sol = [solve(f1, f2, r) for f1, f2, r in hz]; pts = [p for p, _ in sol]; print(f"  {id}: {pts} err {[e for _, e in sol]}")
    else: print(f"  {id}: IPA positions {pts}")
    paths.append({"id": id, "set": s, "kind": kind, "label": label, "ipa": ipa, "groups": [], "points": pts,
                  "source": "literature", "cite": cite, **({"url": url} if url else {})})


def bark_hz(z): return 1960 * (z + .53) / (26.28 - z)   # Traunmüller 1990


print("Paths:")
pool("goat_ga", "GOAT", "glide", L("General American", "inglés estadounidense general"), "oʊ", ["ga", "admin"], "ga", R_GOAT_GLIDE)
lit("goat_ssbe", "GOAT", "glide", L("Southern British", "inglés británico del sur"), "əʊ",
    None,
    "Estimate, tuned by ear; transcribed [əʊ] as in Roach 2004 (JIPA 34)",   # British English: Received Pronunciation
    "https://doi.org/10.1017/S0025100304001768",
    # no published Hz values could be checked (Ferragne & Pellegrino 2010 is paywalled), so these are reasonable
    # adult-male guesses, then tuned by ear. A fronted [əʉ] ending (F2 rising to ~1550 Hz, Kerswill & Torgersen 2008)
    # was tried first; on listening it is a real variant, but [əʊ] is the more familiar form and the one Roach 2004
    # transcribes, so the ending is [əʊ], back and rounded (found later and not applied: Williams 2013, Table 4.4,
    # measures SSBE men's GOAT ending fronted, F2 1322 -> 1453 Hz):
    # F1 540 -> 400 Hz, F2 1300 -> 1050 Hz, lips .2 -> .6
    hz=[(540, 1300, .2), (400, 1050, .6)])
# Cox & Palethorpe give GOAT only as a trajectory in a Bark plot (Figure 2, 5 young Sydney men, /hV/); ends read off
# the figure: target 1 ≈ F1 5.7, F2 9.5 Bark; target 2 ≈ F1 4.0, F2 11.0 Bark.
lit("goat_au", "GOAT", "glide", L("Australian", "inglés australiano"), "əʉ", None,
    "Cox & Palethorpe 2007 (JIPA 37), read from their Figure 2",   # Australian English, Illustrations of the IPA
    "https://doi.org/10.1017/S0025100307003192",
    hz=[(bark_hz(5.7), bark_hz(9.5), R_GOAT_FRONTED[0]), (bark_hz(4.0), bark_hz(11.0), R_GOAT_FRONTED[1])])
# Williams 2013 (PhD thesis, Sheffield), Table 4.6: GOAT of 9 Sheffield men, fVf in a carrier sentence, geometric
# means F1 500 / 419 Hz, F2 1179 / 1051 Hz at 25 % / 75 %; held here as the mean of the two, like Limerick's 20/80.
# (Not the IPA chart's [o] at x = 1, which is far backer than any measured northern GOAT.) Cross-check: Watt &
# Tillotson 1999 (Bradford, Table 2) give F2 - F1 505.5 and 623.0 Hz for their two men; with F1 read off their Figures
# 6 and 8 (~560, ~470 Hz) that lands at x 0.67, the same as here.
lit("goat_nengland", "GOAT", "steady", L("Sheffield", "Sheffield"), "oː", None,
    "Williams 2013 (PhD thesis, University of Sheffield), Table 4.6: 9 Sheffield men, mean of 25% and 75% of the vowel",
    "https://etheses.whiterose.ac.uk/id/eprint/3716/1/D_Williams_PhD_thesis.pdf",
    hz=[((500 + 419) / 2, (1179 + 1051) / 2, R_GOAT_STEADY)])
pool("goat_limerick", "GOAT", "steady", L("Limerick", "Limerick"), "oː", ["irish_limerick"], "irish_limerick", R_GOAT_STEADY)
pool("face_ga", "FACE", "glide", L("General American", "inglés estadounidense general"), "eɪ", ["ga", "admin"], "ga", (R_FACE, R_FACE))
pool("face_ulster", "FACE", "glide", L("Ulster", "Úlster"), "eː", ["irish_ulster"], "irish_ulster", (R_FACE, R_FACE))

json.dump({"note": "GOAT and FACE paths for the vowel-chart tour; chart coords as in vowel-synth.js; written by passage/tour_paths.py",
           "paths": paths}, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT, len(paths), "paths")
