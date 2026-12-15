#!/usr/bin/env python3
"""
Score a passage v3 recording: lexical-set vowel measurements, duration-model
check, accent diagnostics, alignment quality.

    micromamba run -n aligner python passage/score_passage3.py \
        --wav passage/v3run/corpus/admin/passage3_admin.wav \
        --grid passage/v3run/aligned/admin/passage3_admin.TextGrid [--gate g1-style.tsv]

Set membership comes from check_passage3.lexset (dictionary vowel + word lists),
so the measured tokens are exactly the ones the checker counted. Measurement is
the project standard: Praat Burg, F0-adaptive ceiling, F1/F2/F3 medians over
25-75% of the vowel, plus F1/F2 at 20% and 80% for trajectory.
"""
import argparse, csv, json, os, statistics as st, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import parselmouth
from praatio import textgrid

ROOT = Path(__file__).resolve().parents[1]   # the project tree, whatever it is called
sys.path.insert(0, str(ROOT/"passage"))
import check_passage3 as C

NAME_ORDER = ["KIT","DRESS","TRAP","LOT","CLOTH","THOUGHT","STRUT","FOOT","BATH","NURSE","FLEECE","FACE","GOAT",
              "GOOSE","PRICE","CHOICE","MOUTH","NEAR","SQUARE","START","NORTH","FORCE","CURE","happY","lettER"]
RSETS = {"NEAR","SQUARE","START","NORTH","FORCE","CURE","NURSE","lettER"}


OPEN_SETS = {"TRAP", "BATH", "PALM", "START", "LOT", "CLOTH", "THOUGHT", "STRUT", "DRESS", "PRICE", "MOUTH", "NURSE"}
FRONT_SETS = {"FLEECE", "KIT", "DRESS", "TRAP", "FACE", "NEAR", "SQUARE", "happY"}
BACK_SETS = {"LOT", "THOUGHT", "CLOTH", "PALM", "START", "NORTH", "FORCE"}


def stable_estimate(fmts, s, e):
    """F1/F2/F3 for the vowel [s, e] from formant objects at increasing ceilings (a 7-step grid).
    Per ceiling: median F1/F2/F3 over the 25-75% window. Ceilings whose 'F2' sits < 250 Hz above F1 are spurious
    poles and are discarded. The estimate follows the MAJORITY of the remaining ceilings: the 3-adjacent-ceiling
    window whose F2 is closest to the grid-wide median F2 (ties: smallest spread) gives F1/F2/F3 as its median.
    Unstable when the winning window itself disagrees by > 200 Hz F1 / > 400 Hz F2, when fewer than 3 ceilings are
    usable, or when the grid is bimodal with no clear majority (< 60% of usable ceilings within 300 Hz F2 of the
    estimate). A swap at 1-2 of 7 ceilings, or a smooth ceiling drift, no longer discards the token; a 3-vs-4 split
    still does, because then the data really cannot say. (Before 2026-09-18: 3 fixed ceilings, drop on any
    disagreement: ~9% of women's tokens dropped vs 2-6% of men's.) Returns (f1, f2, f3, f1_spread, f2_spread, unstable, best_index)."""
    est = []
    for fm in fmts:
        f1c, f2c, f3c = [], [], []
        for tt in np.arange(s + (e-s)*.25, e - (e-s)*.25 + 1e-9, 0.005):
            a1, a2, a3 = (fm.get_value_at_time(k, tt) for k in (1, 2, 3))
            if a1 and a2 and not (np.isnan(a1) or np.isnan(a2)):
                f1c.append(a1); f2c.append(a2); f3c.append(a3 if a3 and not np.isnan(a3) else np.nan)
        if len(f1c) >= 2:
            f3m = float(np.nanmedian(f3c)) if np.isfinite(np.nanmedian(f3c)) else None
            x = (float(np.median(f1c)), float(np.median(f2c)), f3m)
            est.append(x if x[1] - x[0] >= 250 else None)
        else: est.append(None)
    mid = len(fmts) // 2
    usable = [x for x in est if x]
    if len(usable) < 2: return None, None, None, None, None, True, mid
    grid_f2 = float(np.median([x[1] for x in usable]))
    def spread(w): return (max(x[0] for x in w) - min(x[0] for x in w), max(x[1] for x in w) - min(x[1] for x in w))
    wins = [(i, est[i:i+3]) for i in range(len(est) - 2) if all(est[i:i+3])]
    if not wins:
        return (float(np.median([x[0] for x in usable])), float(np.median([x[1] for x in usable])), None, None, None, True, mid)
    i, w = min(wins, key=lambda iw: (abs(float(np.median([x[1] for x in iw[1]])) - grid_f2), spread(iw[1])[0] / 200 + spread(iw[1])[1] / 400))
    sp1, sp2 = spread(w)
    f1 = float(np.median([x[0] for x in w])); f2 = float(np.median([x[1] for x in w]))
    f3s = [x[2] for x in w if x[2] is not None]; f3 = float(np.median(f3s)) if f3s else None
    agree = sum(abs(x[1] - f2) <= 300 for x in usable) / len(usable)
    unstable = sp2 > 400 or sp1 > 200 or len(usable) < 3 or agree < 0.6
    return f1, f2, f3, sp1, sp2, unstable, i + 1


def measure_span(fmts, pit, f0med, lset, s, e):
    """Every measurement of one vowel span [s, e]: the majority-of-ceilings estimate, the 20/80% trajectory, F0, and
    the plausibility guards. One function for the first pass and for spans re-cut from the frame model, so a rescued
    token gets exactly the same checks as any other (before 2026-11-09 rescued tokens were re-estimated by
    stable_estimate alone: no guards, and 20/80% points and F0 left over from MFA's collapsed 20 ms interval)."""
    f1_est, f2_est, f3_est, f1_spread, f2_spread, unstable, best = stable_estimate(fmts, s, e)
    fm_best = fmts[best]
    def frm(t):
        a1, a2, a3 = (fm_best.get_value_at_time(k, t) for k in (1, 2, 3))
        return None if any(x is None or np.isnan(x) for x in (a1, a2)) else (a1, a2, a3 if a3 and not np.isnan(a3) else None)
    p20, p80 = frm(s + (e-s)*.2), frm(s + (e-s)*.8)
    f0s = [pit.get_value_at_time(t) for t in np.arange(s, e, 0.005)]
    f0s = [q for q in f0s if q and not np.isnan(q)]
    # high-F0 guard: an open vowel whose F1 sits below 1.6 x F0 has lost F1 to a harmonic (a 241 Hz voice returned
    # TRAP/LOT tokens at F1 280-300, consistent across every ceiling, so the majority rule cannot see it)
    tok_f0 = float(np.median(f0s)) if f0s else f0med
    if f1_est is not None and lset in OPEN_SETS and f1_est < 1.6 * tok_f0: unstable = True
    # lost-F2 guard: a front vowel whose "F2" is below 1200 Hz (or a back vowel whose "F2" is above 1900) has had F2
    # dropped or swapped with F3 -- consistently across ceilings, so the majority rule cannot see it. Measured on a
    # 178 Hz voice: FLEECE *jean* 410/723 with F3 2448 (the real F2). Front/back sets only; FOOT/GOOSE/STRUT are left
    # alone because accents legitimately front them.
    if f2_est is not None and ((lset in FRONT_SETS and f2_est < 1200) or (lset in BACK_SETS and f2_est > 1900)): unstable = True
    # F2-jump guard: a front vowel whose midpoint F2 sits > 800 Hz below its own 20% or 80% point has had the track
    # fall onto a lower pole mid-vowel (one speaker *jean* 2556 -> 1370 -> 1455; 10 such tokens in the pool, all errors)
    if f2_est is not None and lset in FRONT_SETS and max([p[1] for p in (p20, p80) if p] or [0]) - f2_est > 800: unstable = True
    return dict(dur=(e - s) * 1000, f0=float(np.median(f0s)) if f0s else None,
                f1=f1_est, f2=f2_est, f3=f3_est, f1_spread=f1_spread, f2_spread=f2_spread, tracker_unstable=unstable,
                f1_20=p20[0] if p20 else None, f2_20=p20[1] if p20 else None,
                f1_80=p80[0] if p80 else None, f2_80=p80[1] if p80 else None,
                voiced_frac=len(f0s) / max(1, len(np.arange(s, e, 0.005))))


def measure_all(wav, phones, words):
    snd = parselmouth.Sound(str(wav))
    pit = snd.to_pitch(time_step=0.005, pitch_floor=60, pitch_ceiling=400)
    vals = [pit.get_value_at_time(t) for t in np.arange(pit.xmin+.02, pit.xmax-.02, .01)]
    vals = [v for v in vals if v and not np.isnan(v)]
    f0med = float(np.median(vals)) if vals else 120.0
    # Formant ceilings: a 7-step grid (250 Hz apart) around an F0-scaled default. Per token, the three adjacent
    # ceilings whose F1/F2 medians agree best are chosen (Escudero-style stability selection) and their median is
    # the estimate; the spread within that window is the stability check. A pole swap at some ceilings but not
    # others -- the usual failure on high-F0 voices -- no longer discards the token; a swap present at every
    # ceiling still does. (Before 2026-09-18: three fixed ceilings, median of all, drop on any disagreement;
    # that dropped ~9% of women's tokens vs 2-6% of men's.)
    base = 5000.0 if f0med <= 155 else 5500.0          # Praat's male / female defaults; the grid spans ±750 Hz around them
    CEILS = [base + k * 250.0 for k in range(-3, 4)]
    fmts = [snd.to_formant_burg(time_step=0.005, max_number_of_formants=int(os.environ.get("AC_NFORM", 0)) or 5, maximum_formant=c,
                                window_length=0.025, pre_emphasis_from=50.0) for c in CEILS]
    fmt = fmts[3]
    lex = C.load()
    toks = []
    for i, (s, e, l) in enumerate(phones):
        if l not in C.VOWELS or l == "ə": continue
        w = next((x for x in words if x[0] <= s + 1e-3 and x[1] >= e - 1e-3), None)
        if not w or not w[2]: continue
        word = w[2]
        ph = lex.get(word)
        # index of this vowel within the word's dictionary pronunciation (by order among vowels)
        vidx = sum(1 for (ss, ee, ll) in phones if w[0] <= ss < s and ll in C.VOWELS and ll != "ə")
        if ph:
            vpos = [j for j, p in enumerate(ph) if p in C.VOWELS and p != "ə"]
            j = vpos[vidx] if vidx < len(vpos) else None
            lset = C.lexset(word, ph, j) if j is not None else C.SIMPLE.get(l, l)
        else:
            lset = C.SIMPLE.get(l, l)
        prev = phones[i-1][2] if i else "#"; nxt = phones[i+1][2] if i+1 < len(phones) else "#"
        m = measure_span(fmts, pit, f0med, lset, s, e)
        ing = lset == "KIT" and word.endswith("ing") and bool(ph) and j is not None and len(vpos) > 1 and j == vpos[-1]
        toks.append(dict(word=word, phone=l, set=lset, s=s, e=e, dur=m.pop("dur"), prev=prev, next=nxt,
                         function=word in C.FUNCTION or word in C.FILLERS or ing,     # fillers (um, uh) are excluded like function words
                         bad_ctx=(prev in C.BAD or nxt in C.BAD) and lset not in RSETS, **m))   # column order unchanged
    return toks, f0med, lambda t: t.update(measure_span(fmts, pit, f0med, t["set"], t["s"], t["e"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True); ap.add_argument("--grid", required=True)
    ap.add_argument("--gate", help="framecheck TSV for this utterance; tokens with disagreement > 30 ms are dropped")
    ap.add_argument("--out", help="write per-token TSV here")
    a = ap.parse_args()
    tg = textgrid.openTextgrid(a.grid, includeEmptyIntervals=False)
    phones = [(x.start, x.end, x.label) for x in tg.getTier("phones").entries]
    words = [(x.start, x.end, x.label) for x in tg.getTier("words").entries]
    toks, f0med, remeasure = measure_all(a.wav, phones, words)

    gate = {}
    if a.gate:
        for r in csv.DictReader(open(a.gate), delimiter="\t"):
            gate[round(float(r["mfa_s"]), 3)] = (max(abs(float(r["d_start_ms"])), abs(float(r["d_end_ms"]))), float(r["ssl_s"]), float(r["ssl_e"]))
    # MFA collapses some vowels (FOOT above all) to its 20 ms minimum -- the degenerate-interval
    # signature from Test 1. Where the frame model gives the same slot a plausible span, take that
    # span and re-measure; otherwise apply the disagreement gate as usual.
    rescued = 0
    for t in toks:
        g = gate.get(round(t["s"], 3))
        t["gate_ms"] = g[0] if g else None; t["boundary"] = "mfa"
        if g and t["dur"] <= 25 and 40 <= (g[2] - g[1]) * 1000 <= 400 and abs(g[1] - t["s"]) < 0.08:
            t["s"], t["e"], t["dur"], t["boundary"] = g[1], g[2], (g[2] - g[1]) * 1000, "frame"; rescued += 1
        # disagreement threshold scales with the vowel: 30 ms floor, or 20% of the vowel's duration for long
        # tokens, so slow readers and long vowels are not gated more just for being long
        t["gated_out"] = t["boundary"] == "mfa" and t["gate_ms"] is not None and t["gate_ms"] > max(30.0, 0.2 * t["dur"])
    if rescued:
        # re-measure the rescued tokens on their new spans, with the same formant objects and the same guards
        for t in toks:
            if t["boundary"] == "frame": remeasure(t)
        print(f"  {rescued} collapsed MFA intervals (<=25 ms) re-spanned from the frame model: "
              + ", ".join(sorted({t['phone'] for t in toks if t['boundary']=='frame'})))

    # ---- alignment quality
    spoken = [w for w in words if w[2]]
    total = phones[-1][1] - phones[0][0]
    print(f"{len(spoken)} words aligned over {total:.0f} s ({len(spoken)/total:.2f} words/s); speaker F0 median {f0med:.0f} Hz")
    long_w = [w for w in spoken if w[1]-w[0] > 1.2]
    if long_w: print(f"  suspiciously long words (>1.2 s, likely misalignment/restart): {[(w[2], round(w[1]-w[0],2)) for w in long_w]}")
    if gate:
        g = [t for t in toks if t["gate_ms"] is not None]
        print(f"  segmenter gate: {sum(t['gated_out'] for t in g)}/{len(g)} vowel tokens disagree > max(30 ms, 20% of duration) "
              f"({100*sum(t['gated_out'] for t in g)/max(1,len(g)):.0f}%)")

    # ---- per set
    unstable_n = sum(1 for t in toks if t["tracker_unstable"] and not t["function"] and not t["bad_ctx"])
    print(f"  formant tracker: {unstable_n} content-word tokens unstable across ceilings (F2 spread > 400 Hz or F1 > 200 Hz) -> dropped")
    keep = lambda t: not t["function"] and not t["bad_ctx"] and t["f1"] and not t["gated_out"] and not t["tracker_unstable"]
    by = defaultdict(list)
    for t in toks:
        if keep(t): by[t["set"]].append(t)
    print(f"\n{'set':<8}{'n':>4}{'F1':>6}{'F2':>7}{'F1sd':>6}{'F2sd':>6}{'dur':>6}   words")
    for s_ in NAME_ORDER:
        g = by.get(s_, [])
        if not g: continue
        f1 = [t["f1"] for t in g]; f2 = [t["f2"] for t in g]; d = [t["dur"] for t in g]
        print(f"{s_:<8}{len(g):>4}{st.median(f1):>6.0f}{st.median(f2):>7.0f}{(st.pstdev(f1) if len(g)>1 else 0):>6.0f}"
              f"{(st.pstdev(f2) if len(g)>1 else 0):>6.0f}{st.median(d):>6.0f}   {' '.join(sorted({t['word'] for t in g}))[:60]}")

    # ---- duration model check
    print("\nDURATION MODEL vs measured (content-word vowels in clean context):")
    lex = C.load(); pred, meas = [], []
    for t in toks:
        if t["function"] or t["bad_ctx"] or t["gated_out"]: continue
        ph = lex.get(t["word"])
        if not ph: continue
        vpos = [j for j, p in enumerate(ph) if p in C.VOWELS and p != "ə"]
        vidx = sum(1 for u in toks if u["word"] == t["word"] and u["s"] < t["s"] and abs(u["s"] - t["s"]) < 1.5)
        j = vpos[vidx] if vidx < len(vpos) else (vpos[0] if vpos else None)
        if j is None: continue
        poly = len(vpos) > 1
        pred.append(C.predict(ph, j, poly, False)); meas.append(t["dur"])
    if pred:
        r = np.corrcoef(pred, meas)[0, 1]; ratio = np.median(np.array(meas) / np.array(pred))
        print(f"  n={len(pred)}  r={r:.2f}  median measured/predicted = {ratio:.2f}  (1.0 = model calibrated to this reader)")

    # ---- diagnostics
    def med(g, k): return st.median([t[k] for t in g]) if g else float("nan")
    def show(label, g1, g2, n1, n2):
        print(f"  {label:<28} {n1} n={len(g1):<3} {med(g1,'f1'):5.0f}/{med(g1,'f2'):<5.0f}  vs  {n2} n={len(g2):<3} {med(g2,'f1'):5.0f}/{med(g2,'f2'):<5.0f}"
              f"   ΔF1 {med(g1,'f1')-med(g2,'f1'):+5.0f} ΔF2 {med(g1,'f2')-med(g2,'f2'):+5.0f}")
    print("\nACCENT DIAGNOSTICS (within-speaker):")
    show("cot–caught", by["LOT"], by["THOUGHT"], "LOT", "THOUGHT")
    show("CLOTH placement", by["CLOTH"], by["LOT"], "CLOTH", "LOT")
    show("BATH–TRAP", by["BATH"], by["TRAP"], "BATH", "TRAP")
    show("FOOT–STRUT", by["FOOT"], by["STRUT"], "FOOT", "STRUT")
    pre = [t for t in by["TRAP"] if t["next"] in C.NASAL]; els = [t for t in by["TRAP"] if t["next"] not in C.NASAL]
    show("TRAP prenasal vs else", pre, els, "preN", "else")
    kitN = [t for t in by["KIT"] if t["next"] in C.NASAL]; dressN = [t for t in by["DRESS"] if t["next"] in C.NASAL]
    show("pin–pen (pre-nasal)", kitN, dressN, "KIT+N", "DRESS+N")
    gc = [t for t in by["GOOSE"] if t["prev"] in C.CORONAL]; ge = [t for t in by["GOOSE"] if t["prev"] not in C.CORONAL]
    show("GOOSE after coronal", gc, ge, "coronal", "else")
    for s_ in ("FACE", "GOAT", "PRICE", "MOUTH"):
        g = [t for t in by[s_] if t["f1_20"] and t["f1_80"]]
        if not g: continue
        d1 = st.median([t["f1_80"] - t["f1_20"] for t in g]); d2 = st.median([t["f2_80"] - t["f2_20"] for t in g])
        tag = "monophthongal?" if abs(d1) < 60 and abs(d2) < 150 else "diphthongal"
        print(f"  {s_+' trajectory 20%→80%':<28} n={len(g):<3} ΔF1 {d1:+5.0f} ΔF2 {d2:+5.0f}   {tag}")
    pv = [t for t in by["PRICE"] if t["next"] not in C.VOICELESS]; pvl = [t for t in by["PRICE"] if t["next"] in C.VOICELESS]
    if pv and pvl: show("PRICE voiced vs voiceless coda", pv, pvl, "voiced", "vcless")
    rhotic = [t for t in toks if t["set"] in ("START", "NORTH", "FORCE", "NEAR", "SQUARE") and t["f1"]]
    if rhotic:
        f3 = [t for t in rhotic if t.get("f1")]
        print(f"  rhotic sets: n={len(rhotic)} tokens carry /ɹ/ in the alignment (F3 lowering check needs the r interval; deferred)")

    if a.out:
        keys = list(toks[0].keys())
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, delimiter="\t"); w.writeheader(); w.writerows(toks)
        print(f"\nper-token -> {a.out}")


if __name__ == "__main__":
    main()
