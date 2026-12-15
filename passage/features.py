#!/usr/bin/env python3
"""
The feature registry: what is measured about a speaker's vowel system, declared once, computed the same way for everyone.

    python3 passage/features.py <tag>              # -> passage/v3run/speakers/<tag>/features.json, prints the table
    python3 passage/features.py --all              # every registered speaker
    python3 passage/features.py --matrix out.tsv   # speakers x features matrix for the pool analyses (G3)
    python3 passage/features.py --check <tag>      # compare with the numbers in the speaker's report.json

Purpose. The pipeline already measures every token; the report then computes contrasts, positions, glides and context
splits in a dozen separate places, and every accent write-up in the log repeats those computations by hand. This module
is the one place such measurements are defined. Each FEATURE is a measurement instrument -- a contrast between two
lexical sets, a set's position on an axis, a vowel's movement, an F3 drop, a context split -- with its sources, cues and
verdict rules declared. The registry says WHAT is measured and HOW (phonetics; stable); it never says which accent has
which feature (that is the pool's data, measured per accent from its speakers). Adding a feature is one line here.

Output per speaker: a table of records of one shape:
    {name, kind, value, unit, n, ci, p, verdict, cues, source, evidence}
value is a number (z, Hz, ms); verdict is derived from value/n/p by the same rules as the reports and kept separate from
the value so G3 can use the number and the page the label. evidence names the sets, contexts and token counts behind it.

Schema version: accent-coach-features/1 (2026-10-14).
"""
import argparse, csv, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; V = ROOT / "passage/v3run"
FD = Path(os.environ.get("AC_FEATURES_DIR") or V / "speakers")   # where features.json is written and read; override for scratch runs (TASKS 24)
sys.path.insert(0, str(ROOT / "passage"))
from separations import sep as mahal_sep, PAIRS as SEP_PAIRS, native_pool as nat_sep_pool
import place_sets as P

SCHEMA = "accent-coach-features/1"
SETS = ["FLEECE", "KIT", "DRESS", "TRAP", "STRUT", "LOT", "THOUGHT", "FOOT", "GOOSE"]
NASAL = {"n", "m", "ŋ", "ɲ", "mʲ", "n̩", "m̩"}
CORONAL = {"t", "d", "s", "z", "n", "tʲ", "dʲ", "t̪", "d̪", "ʃ", "ʒ", "tʃ", "dʒ", "l"}
VOICELESS = {"p", "t", "k", "f", "θ", "s", "ʃ", "tʃ", "kʰ", "tʰ", "pʰ", "tʲ", "t̪", "c", "cʰ", "ç", "kʷ"}   # = check_passage3, less /h/ (never a coda)
RSET = {"NURSE", "SQUARE", "CURE", "FORCE", "START", "NORTH", "NEAR", "MARY", "MARRY", "MERRY"}
WL = json.load(open(ROOT / "passage/wordlist.json")) if (ROOT / "passage/wordlist.json").exists() else None
WL_ROWS = ([r for pg in WL["pages"] for r in pg["rows"]] if WL and "pages" in WL else (WL or {}).get("rows", []))
WL_SET = {w["w"].lower(): w["set"] for r in WL_ROWS for w in r["words"] if w.get("w")}
_WLS = ROOT / "passage/wordlist_sets.json"      # cumulative word -> set over every list version (built from git history); a recording keeps its own words
if _WLS.exists(): WL_SET = {**json.load(open(_WLS))["map"], **WL_SET}


# ---------------------------------------------------------------- token access
def load_rows(path, keep_gated_rsets=False, wordlist=False):
    """Usable tokens. Passage/talk: function, bad context, gate and tracker all exclude. Word list: gated tokens are kept
    (a boundary dispute does not move a mid-vowel formant in a citation word), only the stressed vowel counts, and the set
    comes from the word list's own labels (Mary/marry/merry are one set in the US lexicon)."""
    out = []
    for r in csv.DictReader(open(path), delimiter="\t"):
        if not r["f1"] or r.get("tracker_unstable") == "True": continue
        if wordlist:                     # citation words: gated tokens kept, no context exclusion (the words were chosen), stressed vowel only
            if r["set"] in ("happY", "lettER", "commA"): continue
            st = WL_SET.get(r["word"].lower())
            if not st: continue
            r = dict(r, set=st)
        else:
            if r["function"] == "True" or r["bad_ctx"] == "True" or r["gated_out"] == "True": continue
        out.append(r)
    return out


class Space:
    """A speaker's own Lobanov space from their passage tokens; maps any token (passage, list, talk) into it."""
    def __init__(s, passage_rows):
        s.m, s.sd = P.frame([(r["set"], (float(r["f1"]), float(r["f2"]))) for r in passage_rows])   # place_sets.NORM: tokens or set means (TASKS 24)
        # duration frame stays token-weighted: it only enters the 3-D Mahalanobis separation, which no affine rescaling changes
        d = np.log([float(r["dur"]) for r in passage_rows if float(r["dur"]) > 0]); s.dm, s.ds = d.mean(), d.std() + 1e-9
        s.norm = dict(f1_mean=float(s.m[0]), f1_sd=float(s.sd[0]), f2_mean=float(s.m[1]), f2_sd=float(s.sd[1]), n_tokens=len(passage_rows), **({} if P.NORM == "tokens" else dict(method=P.NORM)))
    def z(s, r): return np.array([(float(r["f1"]) - s.m[0]) / s.sd[0], (float(r["f2"]) - s.m[1]) / s.sd[1]])
    def zd(s, r): return (np.log(max(float(r["dur"]), 1.0)) - s.dm) / s.ds


def shuffle_p(A, B, stat, n=2000, seed=0, rng=None):
    allp = np.vstack([A, B]); rng = rng if rng is not None else np.random.default_rng(seed); perm = []
    for _ in range(n):
        k = rng.permutation(len(allp)); perm.append(stat(allp[k[:len(A)]], allp[k[len(A):]]))
    perm = np.array(perm); return float((perm >= stat(A, B)).mean()), float(np.median(perm))


def auc(pos, neg):
    if not pos or not neg: return None
    pos, neg = np.array(pos, float), np.array(neg, float)
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return round(float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 2)


def rec(name, kind, value, unit, n, **kw):
    d = dict(name=name, kind=kind, value=None if value is None or (isinstance(value, float) and np.isnan(value)) else round(float(value), 2), unit=unit, n=n)
    d.update(kw); return d


# ---------------------------------------------------------------- feature types
class Contrast:
    """Separation of two sets (Mahalanobis, pooled covariance) in the speaker's space, with a label-shuffle p.
    cues: position (F1, F2) and optionally log duration as a third dimension; the stated verdict follows the report's
    rules (duration may promote only with >= 6 a side and positional evidence). source: 'passage' or 'wordlist'
    (word-list rules: controlled tokens, so distinct p < .05, merged p >= .3 with >= 4 a side, else borderline)."""
    def __init__(s, a, b, source="passage", context=None, duration=True, label=None):
        s.a, s.b, s.source, s.context, s.duration, s.label = a, b, source, context, duration, label
    def compute(s, name, sp, data):
        rows = data.get(s.source) or []
        pick = lambda st: [r for r in rows if r["set"] == st and (s.context is None or s.context(r))]
        ra, rb = pick(s.a), pick(s.b); na, nb = len(ra), len(rb); nmin = min(na, nb)
        cues0 = (dict(F1=auc([float(r["f1"]) for r in ra], [float(r["f1"]) for r in rb]), F2=auc([float(r["f2"]) for r in rb], [float(r["f2"]) for r in ra]),
                      duration=auc([float(r["dur"]) for r in rb], [float(r["dur"]) for r in ra])) if (ra and rb and s.source == "passage") else None)
        base = rec(name, "contrast", None, "z", [na, nb], sets=[s.a, s.b], source=s.source, verdict="insufficient", cues=cues0, p=None)
        if na < 3 or nb < 3: return base
        A = np.array([sp.z(r) for r in ra]); B = np.array([sp.z(r) for r in rb])
        stat = mahal_sep if nmin >= 4 else (lambda x, y: float(np.linalg.norm(x.mean(0) - y.mean(0))))
        # word-list contrasts have few tokens and p near the verdict cuts: 10,000 draws (SE ~0.003 at p=.1) instead of 2,000 (~.007)
        s2 = float(stat(A, B)); p2, chance = shuffle_p(A, B, stat, n=10000 if s.source == "wordlist" else 2000, rng=data.get("wl_rng") if s.source == "wordlist" else None)
        cues = dict(F1=auc([float(r["f1"]) for r in ra], [float(r["f1"]) for r in rb]), F2=auc([float(r["f2"]) for r in rb], [float(r["f2"]) for r in ra]),
                    duration=auc([float(r["dur"]) for r in rb], [float(r["dur"]) for r in ra]))
        if s.source == "wordlist":
            verdict = "distinct" if p2 < 0.05 else "merged" if (p2 >= 0.3 and nmin >= 4) else "borderline"
            return rec(name, "contrast", s2, "z", [na, nb], sets=[s.a, s.b], source=s.source, p=round(p2, 3), chance=round(chance, 2), verdict=verdict, cues=cues,
                       direction=s.direction(A, B), hz=s.hz(ra, rb), centroid_gap=round(float(np.linalg.norm(A.mean(0) - B.mean(0))), 2),
                       evidence=dict(words=[sorted({r["word"] for r in ra}), sorted({r["word"] for r in rb})]))
        # A tense/lax pair (KIT–FLEECE, FOOT–GOOSE) may be called "merged" only with >= 10 tokens a side: with fewer, one or
        # two swapped tokens in the smaller set drag it onto its neighbour (one speaker's FLEECE: 9 kept of 24, two swaps,
        # "merged" for a native New Yorker -- log 2026-10-25). Other pairs keep the >= 8 rule. Token counts, not nativeness.
        min_merge = 10 if {s.a, s.b} in ({"KIT", "FLEECE"}, {"FOOT", "GOOSE"}) else 8
        verdict2 = "distinct" if p2 < 0.05 else "borderline" if p2 < 0.15 else "merged" if nmin >= min_merge else "insufficient"
        out = rec(name, "contrast", s2, "z", [na, nb], sets=[s.a, s.b], source=s.source, p=round(p2, 3), chance=round(chance, 2), verdict=verdict2, verdict_position=verdict2, cues=cues,
                  direction=s.direction(A, B), carried_by=None, hz=s.hz(ra, rb))
        v = np.array((data.get("natsep") or {}).get((s.a, s.b), [])) if s.context is None else np.array([])
        if len(v) >= 5: out.update(native_median=round(float(np.median(v)), 2), native_p10=round(float(np.percentile(v, 10)), 2), native_percentile=round(float((v < s2).mean() * 100)))
        if s.duration and nmin >= 4:
            A3 = np.column_stack([A, [sp.zd(r) for r in ra]]); B3 = np.column_stack([B, [sp.zd(r) for r in rb]])
            s3 = float(mahal_sep(A3, B3)); p3, _ = shuffle_p(A3, B3, mahal_sep, seed=1)
            verdict3 = "distinct" if p3 < 0.05 else "borderline" if p3 < 0.15 else "merged" if nmin >= min_merge else "insufficient"
            strong = [k for k, v in cues.items() if v is not None and v >= 0.8]
            carried = ", ".join(strong) if strong else None
            # duration may promote when position had evidence, or when position was "insufficient" only because the
            # tense/lax 10-token rule withheld "merged" (p2 known and >= .15) -- the rule blocks the word, not the cue
            insufficient_by_count = p2 >= 0.15 and nmin < min_merge
            # ...and only when the length cue points the way the contrast is known to work: THOUGHT, FLEECE and GOOSE are
            # the long members of their pairs. A reversed cue (LOT longer than THOUGHT) is the passage's coda voicing, not
            # phonology (log 2026-10-03; one speaker's cot-caught 2026-11-01), and must not make a verdict.
            expected_long_b = {("LOT", "THOUGHT"), ("KIT", "FLEECE"), ("FOOT", "GOOSE")}
            dur_ok = (s.a, s.b) not in expected_long_b or (cues.get("duration") or 0) >= 0.55
            # ...and the third cue may only strengthen a verdict (merged/insufficient -> borderline -> distinct), never weaken
            # one: adding a dimension that carries no information dilutes the separation, which is not evidence against
            # the position (one speaker: position distinct p .049, 3-D borderline p .117 with duration AUC .51).
            rank = {"distinct": 2, "borderline": 1, "merged": 0, "insufficient": 0}
            if dur_ok and nmin >= 6 and (verdict2 != "insufficient" or insufficient_by_count) and rank[verdict3] > rank[verdict2]: out["verdict"] = verdict3
            elif not dur_ok and verdict3 != verdict2: out["duration_note"] = "length cue runs the wrong way (coda voicing in the passage); not used for the verdict"
            elif verdict2 == "insufficient" and verdict3 == "distinct": carried = (carried or "") + (" — duration only, too few tokens to trust" if nmin < 6 else "")
            out.update(value3=round(s3, 2), p3=round(p3, 3), carried_by=carried)
        return out
    @staticmethod
    def hz(ra, rb):
        m = lambda rows, k: round(float(np.median([float(r[k]) for r in rows])))
        return [[m(ra, "f1"), m(ra, "f2")], [m(rb, "f1"), m(rb, "f2")]]
    def direction(s, A, B):
        """How B sits relative to A: the mechanism of a split (e.g. THOUGHT backer+higher than LOT) or the sign of a merger."""
        d = B.mean(0) - A.mean(0); return dict(dF1_z=round(float(d[0]), 2), dF2_z=round(float(d[1]), 2))


class Position:
    """A set's centroid in the speaker's space (z) on one or both axes, optionally relative to the native pool."""
    def __init__(s, st, axis="both", context=None, source="passage"): s.st, s.axis, s.context, s.source = st, axis, context, source
    def compute(s, name, sp, data):
        rows = [r for r in (data.get(s.source) or []) if r["set"] == s.st and (s.context is None or s.context(r))]
        if len(rows) < 3: return rec(name, "position", None, "z", len(rows), set=s.st, source=s.source)
        Z = np.array([sp.z(r) for r in rows]); c = Z.mean(0); se = Z.std(0) / np.sqrt(len(rows))
        v = {"f1": c[0], "f2": c[1], "both": None}[s.axis]
        out = rec(name, "position", v, "z", len(rows), set=s.st, source=s.source, f1_z=round(float(c[0]), 3), f2_z=round(float(c[1]), 3), se=[round(float(x), 3) for x in se],
                  hz=[round(float(np.median([float(r["f1"]) for r in rows]))), round(float(np.median([float(r["f2"]) for r in rows])))])
        pool = data.get("pool")
        if pool and s.st in pool["cent"]:
            d = c - pool["cent"][s.st]; out["vs_pool"] = dict(dF1_z=round(float(d[0]), 3), dF2_z=round(float(d[1]), 3), dist=round(float(P.maha(c, pool["cent"][s.st], pool["inv"])), 3))
        return out


class Movement:
    """20->80% formant movement through a vowel (Hz): small = monophthong. Median over tokens with both points."""
    def __init__(s, st, source="passage"): s.st, s.source = st, source
    def compute(s, name, sp, data):
        rows = [r for r in (data.get(s.source) or []) if r["set"] == s.st and r.get("f1_20") and r.get("f1_80")]
        if len(rows) < 3: return rec(name, "movement", None, "Hz", len(rows), set=s.st, source=s.source)
        mv = [float(np.hypot(float(r["f1_80"]) - float(r["f1_20"]), float(r["f2_80"]) - float(r["f2_20"]))) for r in rows]
        return rec(name, "movement", float(np.median(mv)), "Hz", len(rows), set=s.st, source=s.source,
                   dF1=round(float(np.median([float(r["f1_80"]) - float(r["f1_20"]) for r in rows]))), dF2=round(float(np.median([float(r["f2_80"]) - float(r["f2_20"]) for r in rows]))),
                   start_hz=[round(float(np.median([float(r["f1_20"]) for r in rows]))), round(float(np.median([float(r["f2_20"]) for r in rows])))])


class F3Drop:
    """Rhoticity: median F3 of r-coloured sets minus median F3 of plain front vowels, Hz. Rhotic speakers drop F3 by
    500-1100 Hz in NURSE; non-rhotic by 0-250 (log 2026-09-18). Gated tokens are kept for the r-coloured sets."""
    def __init__(s, rsets, baseline, source="passage"): s.rsets, s.baseline, s.source = rsets, baseline, source
    def compute(s, name, sp, data):
        rows = data.get(s.source + "_all") or data.get(s.source) or []
        f3 = lambda sts, gated_ok: [float(r["f3"]) for r in rows if r["set"] in sts and r.get("f3") and r["function"] != "True" and r.get("tracker_unstable") != "True" and (gated_ok or r["gated_out"] != "True")]
        a, b = f3(s.rsets, True), f3(s.baseline, False)
        if len(a) < 3 or len(b) < 3: return rec(name, "f3drop", None, "Hz", [len(a), len(b)], sets=list(s.rsets), baseline=list(s.baseline))
        d = float(np.median(a) - np.median(b))
        return rec(name, "f3drop", d, "Hz", [len(a), len(b)], sets=list(s.rsets), baseline=list(s.baseline), verdict="rhotic" if d < -400 else "non-rhotic" if d > -250 else "intermediate")


class ContextSplit:
    """One set in two contexts (e.g. TRAP before nasals vs elsewhere): difference of medians on an axis, Hz, with AUC."""
    def __init__(s, st, ctx, axis="f1", source="passage", label=("in context", "elsewhere")): s.st, s.ctx, s.axis, s.source, s.label = st, ctx, axis, source, label
    def compute(s, name, sp, data):
        rows = [r for r in (data.get(s.source) or []) if r["set"] == s.st and r.get(s.axis)]
        tags = [(r, s.ctx(r)) for r in rows]                     # ctx may return None: context unknown, token left out
        a = [float(r[s.axis]) for r, c in tags if c is True]; b = [float(r[s.axis]) for r, c in tags if c is False]
        if len(a) < 2 or len(b) < 3: return rec(name, "split", None, "Hz", [len(a), len(b)], set=s.st, axis=s.axis, source=s.source)
        return rec(name, "split", float(np.median(a) - np.median(b)), "Hz", [len(a), len(b)], set=s.st, axis=s.axis, source=s.source, auc=auc(b, a) if s.axis.startswith("f1") else auc(a, b), contexts=list(s.label))


# ---------------------------------------------------------------- the registry
pre_nasal = lambda r: r["next"] in NASAL
after_coronal = lambda r: r["prev"] in CORONAL


_CODAS = None
def _codas_after(vowel):
    """word -> set of phones that follow `vowel` inside the word, over every pronunciation in the MFA dictionary.
    Empty set: the vowel ends the word (why, high, tie)."""
    global _CODAS
    if _CODAS is None:
        _CODAS = defaultdict(set)
        for line in open(ROOT / "passage/dict/english_us_mfa+supp.dict", encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            if len(f) < 2: continue
            ph = f[-1].split()
            if vowel in ph:
                i = ph.index(vowel); _CODAS[f[0]].add(ph[i + 1] if i + 1 < len(ph) else "")
    return _CODAS


def pre_voiceless_coda(r, vowel="aj"):
    """True when the vowel is followed by a voiceless consonant IN THE SAME WORD (night, white, liked); False when the
    word has a voiced coda or none (tide, five, why); None when the word is not in the dictionary. Read from the
    dictionary, not the aligned next phone: that phone crosses word boundaries (why she) and follows the speaker's
    realisation (a glottalled or deleted /t/ in "bite at" would make bite look open). A word counts as voiceless
    when any pronunciation has a voiceless coda, so flapped variants (side ~ s aj ɾ) stay on the side of their /d/."""
    codas = _codas_after(vowel).get(r["word"].lower())
    if codas is None: return None
    return any(c in VOICELESS for c in codas)


FEATURES = {
    # contrasts the story supplies (passage rules, duration as third cue)
    "kit_fleece":        Contrast("KIT", "FLEECE"),
    "foot_goose":        Contrast("FOOT", "GOOSE"),
    "trap_strut":        Contrast("TRAP", "STRUT"),
    "dress_trap":        Contrast("DRESS", "TRAP"),
    "cot_caught":        Contrast("LOT", "THOUGHT"),
    "foot_strut":        Contrast("FOOT", "STRUT"),
    "kit_dress":         Contrast("KIT", "DRESS"),
    "pin_pen":           Contrast("KIT", "DRESS", context=pre_nasal, duration=False),
    # the mergers from the word list (controlled tokens; word-list rules): every pair wordlist.json declares, in its order
    **{f"{a.lower()}_{b.lower()}_list": Contrast(a, b, source="wordlist", duration=False)
       for sets in (WL or {}).get("contrasts", {}).values() for i, a in enumerate(sets) for b in sets[i + 1:]},
    # positions (own space; vs the native pool when available)
    "lot_f2":            Position("LOT", "f2"),
    "thought_f2":        Position("THOUGHT", "f2"),
    "goose_f2":          Position("GOOSE", "f2", context=lambda r: not after_coronal(r)),
    "goose_f2_coronal":  Position("GOOSE", "f2", context=after_coronal),
    "foot_f2":           Position("FOOT", "f2"),
    "strut_f1":          Position("STRUT", "f1"),
    "trap_f1":           Position("TRAP", "f1", context=lambda r: not pre_nasal(r)),
    "dress_f1":          Position("DRESS", "f1"),
    # vowel movement (monophthong vs diphthong)
    "face_glide":        Movement("FACE"),
    "goat_glide":        Movement("GOAT"),
    "price_glide":       Movement("PRICE"),
    "mouth_glide":       Movement("MOUTH"),
    "goose_glide":       Movement("GOOSE"),
    # rhoticity
    "rhoticity_nurse":   F3Drop(("NURSE",), ("FLEECE", "DRESS")),
    "rhoticity_start":   F3Drop(("START", "NORTH", "FORCE"), ("DRESS", "TRAP")),
    # context splits
    "trap_nasal_split":  ContextSplit("TRAP", pre_nasal, "f1", label=("before a nasal", "elsewhere")),
    # onset F1 (20 % point): the raising is an onset effect; the mid-vowel median mixes onset and glide
    "price_voicing":     ContextSplit("PRICE", pre_voiceless_coda, "f1_20", label=("before a voiceless coda in the word", "voiced coda or open")),
}


# ---------------------------------------------------------------- building
def speaker_data(tag, entry):
    passage = ROOT / entry["passage"]; data = {}
    data["passage"] = load_rows(passage); data["passage_all"] = list(csv.DictReader(open(passage), delimiter="\t"))
    if entry.get("wordlist") and (ROOT / entry["wordlist"]).exists(): data["wordlist"] = load_rows(ROOT / entry["wordlist"], wordlist=True)
    if entry.get("mono") and (ROOT / entry["mono"]).exists(): data["talk"] = load_rows(ROOT / entry["mono"])
    cent, inv, _ = P.native_pool(); data["pool"] = dict(cent=cent, inv=inv); data["natsep"] = nat_sep_pool()
    return data


def build(tag, entry):
    data = speaker_data(tag, entry); sp = Space(data["passage"]); data["wl_rng"] = np.random.default_rng(0)
    feats = {name: f.compute(name, sp, data) for name, f in FEATURES.items()}
    return dict(schema=SCHEMA, tag=tag, group=entry.get("group"), norm=sp.norm, sources={k: len(v) for k, v in data.items() if isinstance(v, list)}, features=feats)


def check(tag, feats):
    """Compare with the report's own numbers for the same speaker (reports written by report.py)."""
    rp = V / "reports" / tag / "report.json"
    if not rp.exists(): print("  no report to check against"); return True
    r = json.load(open(rp)); ok = True
    pairs = {"kit_fleece": "KIT–FLEECE", "foot_goose": "FOOT–GOOSE", "trap_strut": "TRAP–STRUT", "dress_trap": "DRESS–TRAP", "cot_caught": "LOT–THOUGHT", "foot_strut": "FOOT–STRUT", "kit_dress": "KIT–DRESS"}
    for f, k in pairs.items():
        a, b = feats[f], r["contrasts"].get(k, {})
        same = (a["value"] is None and b.get("separation") is None) or (a["value"] is not None and b.get("separation") is not None and abs(a["value"] - b["separation"]) < 0.02)
        if not same or a.get("verdict") != b.get("verdict"): ok = False; print(f"  MISMATCH {f}: registry {a['value']} {a.get('verdict')} vs report {b.get('separation')} {b.get('verdict')}")
    wl = (r.get("wordlist") or {}).get("contrasts") or {}
    for name, a in feats.items():
        if a.get("source") != "wordlist" or a.get("kind") != "contrast": continue
        b = wl.get(f"{a['sets'][0]}–{a['sets'][1]}")
        if b and a["value"] is not None and b.get("separation") is not None and (abs(a["value"] - b["separation"]) > 0.02 or a["verdict"] != b["verdict"]): ok = False; print(f"  MISMATCH {name}: registry {a['value']} {a['verdict']} vs report {b['separation']} {b['verdict']}")
    print("  check:", "all report numbers reproduced" if ok else "differences above")
    return ok


def show(tbl):
    for name, f in tbl["features"].items():
        v = "–" if f["value"] is None else f"{f['value']:.2f}"
        extra = f.get("verdict") or ""; cb = f" ({f['carried_by']})" if f.get("carried_by") else ""
        print(f"  {name:20s} {v:>7s} {f['unit']:3s} n={f['n']} {extra}{cb}")


def matrix(out):
    reg = json.load(open(V / "speakers.json")); names = list(FEATURES); rows = []
    for tag, e in reg.items():
        fp = FD / tag / "features.json"
        if not fp.exists(): continue
        t = json.load(open(fp)); rows.append([tag, e["group"]] + [t["features"][n]["value"] if t["features"][n]["value"] is not None else "" for n in names])
    with open(out, "w") as f:
        f.write("\t".join(["tag", "group"] + names) + "\n")
        for r in rows: f.write("\t".join(map(str, r)) + "\n")
    print(f"{len(rows)} speakers x {len(names)} features -> {out}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tags", nargs="*"); ap.add_argument("--all", action="store_true"); ap.add_argument("--check", action="store_true"); ap.add_argument("--matrix")
    a = ap.parse_args(); reg = json.load(open(V / "speakers.json"))
    if a.matrix: matrix(a.matrix); return
    tags = list(reg) if a.all else a.tags
    for tag in tags:
        e = reg[tag]; tbl = build(tag, e); out = FD / tag / "features.json"; out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(tbl, open(out, "w"), indent=1); print(f"== {tag} ({e['group']}) -> {out}")
        if a.check: check(tag, tbl["features"])
        elif len(tags) == 1: show(tbl)


if __name__ == "__main__":
    main()
