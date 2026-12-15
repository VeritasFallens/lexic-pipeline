#!/usr/bin/env python3
"""
Speech-inspector bundles: one JSON per recorded story part, built only from outputs the pipeline
already wrote, so the inspector page depends on this schema and never on the pipeline's tables.

    python3 passage/inspect_bundle.py <tag> [--out DIR]       # process_speaker.py passes the speaker's report folder

Runs with plain `python3`: without parselmouth it re-executes itself in the aligner env, like process_speaker.py.
Inputs: the staged part WAV and its MFA TextGrid, the gate table (g1/framecheck.py), the merged token table
(score_passage3.py + merge_tokens.py, the table of record), transcript_check.json, data/collect/manifest.csv,
and the speaker's report.json (set centroids and ellipses). Legacy single-file reads (the earliest speakers) are one part,
utt "full".

Schema accent-coach-inspect/0.1, file inspect_<utt>.json (named so that no pipeline glob takes it for an upload):
  schema, tag, utt ("p1".."p5" | "full"), part (1..5 | null), built_utc
  audio      : {file (staged name), duration_s, sample_rate, source (the upload it was staged from), channel:
                {snr_db, usable_bw_hz, grade_vowel, grade_fricative, grade_amplitude} from the manifest}
  reading_check : this part's Whisper check {coverage, extras, best_part, flag} or null. Part-level only: the check
                stores no per-word result.
  scored     : false when the reading check left the part out of scoring (vowels then empty, `why` says so)
  words      : {layer: "expected", items: [{s, e, w, gate_ms, vowels, gated_vowels}]}
                MFA's alignment of the story text: where the dictionary's words were forced onto the audio, not what was
                said. gate_ms = largest boundary disagreement (ms) between MFA and the frame model over the word's phones;
                vowels / gated_vowels = how many of the word's vowel tokens are in vowels[] / were gated out.
  phones     : {layer: "expected", items: [[s, e, label], ...]}  the dictionary's phones, forced (silences omitted)
  f0         : {layer: "measured", t0, step: 0.01, floor: 60, ceiling: 400, ref_hz, hz: [...], st: [...], dropped_jumps}
                Praat autocorrelation pitch, the same object as score_passage3.measure_all (5 ms step, 60-400 Hz), every
                second frame kept, so 10 ms; frame k is at t0 + k*step. hz null = unvoiced. st = 12*log2(hz/ref_hz), ref_hz = the speaker's median voiced F0
                over all recorded parts. A frame more than 7 st away from BOTH voiced neighbours, in the same
                direction, is set to null (single-frame octave jump); gaps are never interpolated.
  vowels     : {layer: "measured", items: [...]}, one item per row of the token table for this part, in table order:
                word, phone, set (EXPECTED labels: which slot was measured), s, e, dur, prev, next, f0, f1, f2, f3,
                f1_spread, f2_spread, f1_20, f2_20, f1_80, f2_80, voiced_frac, gate_ms, boundary, and every flag
                (function, bad_ctx, gated_out, tracker_unstable) as in the table, plus
                  i          : index in this list;  word_i : index of the containing word in words.items
                  excluded   : reasons, [] when the token counts ("function", "bad_ctx", "gated_out", "tracker_unstable",
                               "no_measurement"); the same tests as features.load_rows / report.rows
                  z          : [z_F1, z_F2] in the speaker's own space (features.Space over their kept passage tokens);
                               given for every token with F1 and F2, excluded ones too, so they can be drawn greyed
                  report_i   : the token's number in report.json's per-set list (null if the set has no list there)
                  centroid_outlier : true when the report left it out of the set's centroid/ellipse (robust 3.5-SD rule)
  space      : the speaker's chart, taken from report.json: norm (Lobanov mean/sd), sets {SET: {n, f1, f2, z, spread,
                cov, outliers}} (centroid and 1-SD covariance ellipse in z), pool {SET: [z_F1, z_F2]} (native pool
                centroids, place_sets.native_pool, as the report draws them), frame (report's fixed chart frame),
                report_schema, consistent (token z here == report's token z, norm equal), note when not.
  error_margin : one dot is good to ~20 Hz F1 / ~40 Hz F2 (x1.5 for a voice above ~200 Hz), from the project's measured error budget.
  checks     : n_vowel_slots (non-schwa vowel phones inside a word in the TextGrid), n_tokens, unmatched_tokens,
                unmatched_slots; a non-zero unmatched count means the table and the alignment are out of step.
"""
import csv, json, math, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; V = ROOT / "passage/v3run"; SPK = V / "speakers"
SCHEMA = "accent-coach-inspect/0.1"
SCRATCH = V / "inspect"                       # default output when --out is not given; the pipeline always passes --out
STEP, FLOOR, CEIL, JUMP_ST = 0.01, 60, 400, 7.0

try:
    import numpy as np, parselmouth
    from praatio import textgrid
except ImportError:      # plain python3: re-run inside the aligner env (parselmouth, praatio)
    env = dict(os.environ, MAMBA_ROOT_PREFIX=str(ROOT / "tools/mamba"))
    sys.exit(subprocess.run([str(ROOT / "tools/bin/micromamba"), "run", "-n", "aligner", "python", str(Path(__file__).resolve()), *sys.argv[1:]], env=env).returncode)

sys.path.insert(0, str(ROOT / "passage"))
import features as F                     # Space and load_rows: the one normalisation code path
import place_sets as P                   # native pool centroids, as report.py draws them
import check_passage3 as C               # the vowel inventory score_passage3 measures

FLAGS = ("function", "bad_ctx", "gated_out", "tracker_unstable")
TIME_KEYS = {"s", "e"}; BOOL_KEYS = set(FLAGS)


# ---------------------------------------------------------------- inputs
def parts_for(tag, entry):
    """[(utt, part_no, wav, grid, gate_tsv, gate_utt)] for every recorded story part, plus the token table path."""
    tok = ROOT / entry["passage"]
    m = re.fullmatch(r"tokens_(\w+)\.tsv", tok.name)
    if tok.parent == V and m:                                    # legacy single read: tokens_<short>.tsv
        short = m.group(1)
        return tok, [("full", None, V / f"corpus/{tag}/passage3_{tag}.wav", V / f"aligned_{short}/{tag}/passage3_{tag}.TextGrid", V / f"gate_{short}.tsv", f"passage3_{tag}")]
    d = SPK / tag; out = []
    wavs = sorted((d / "corpus" / tag).glob("passage_p*.wav"))
    for w in wavs:                                               # passage_full is ignored when parts exist (as process_speaker)
        n = int(re.search(r"passage_p(\d)", w.name).group(1))
        out.append((f"p{n}", n, w, d / "aligned" / tag / f"{w.stem}.TextGrid", d / "gate.tsv", w.stem))
    if not wavs and (d / "corpus" / tag / "passage_full.wav").exists():
        out.append(("full", None, d / "corpus" / tag / "passage_full.wav", d / "aligned" / tag / "passage_full.TextGrid", d / "gate.tsv", "passage_full"))
    return tok, out


def source_upload(tag, wav, utt):
    """The manifest row of the upload this part was staged from: build_part_corpus copies the file byte for byte,
    so the same size identifies it (and the same content when two takes share a size)."""
    rows = [r for r in csv.DictReader(open(ROOT / "data/collect/manifest.csv")) if r["tag"] == tag]
    kind = "passage" if utt == "full" else f"passage_{utt}"
    cands = [r for r in rows if r["kind"] == kind and (ROOT / "data/collect" / r["file"]).exists()
             and (ROOT / "data/collect" / r["file"]).stat().st_size == wav.stat().st_size]
    if len(cands) > 1:
        b = wav.read_bytes(); cands = [r for r in cands if (ROOT / "data/collect" / r["file"]).read_bytes() == b]
    return cands[-1] if cands else None


def num(v, nd):
    if v in ("", None): return None
    x = float(v); return None if math.isnan(x) else round(x, nd)


def typed(r):
    """A token-table row with numbers as numbers and flags as booleans; names unchanged."""
    out = {}
    for k, v in r.items():
        if k == "utt": continue
        if k in BOOL_KEYS: out[k] = v == "True"
        elif k in ("word", "phone", "set", "prev", "next", "boundary"): out[k] = v
        elif k in TIME_KEYS: out[k] = num(v, 3)
        elif k in ("voiced_frac",): out[k] = num(v, 3)
        else: out[k] = num(v, 1)
    return out


def reasons(r):
    why = [f for f in FLAGS if r.get(f) == "True"]
    if not r.get("f1"): why.append("no_measurement")
    return why


# ---------------------------------------------------------------- F0
def pitch_track(wav):
    snd = parselmouth.Sound(str(wav))
    # the very pitch object measure_all builds (5 ms step), every second frame kept: a 10 ms-step object is a separate
    # path-finder run and picks another octave on ~1 % of tokens (7 of 519 for one speaker), so the contour would
    # then contradict the token's own f0 column
    pit = snd.to_pitch(time_step=STEP / 2, pitch_floor=FLOOR, pitch_ceiling=CEIL)
    hz = [float(v) if v > 0 else None for v in pit.selected_array["frequency"][::2]]
    return snd, float(pit.xs()[0]), hz


def drop_jumps(hz):
    """Null a voiced frame that sits > JUMP_ST semitones from both voiced neighbours, on the same side of both."""
    out = list(hz); n = 0
    for k in range(1, len(hz) - 1):
        a, b, c = hz[k - 1], hz[k], hz[k + 1]
        if a and b and c:
            d1, d2 = 12 * math.log2(b / a), 12 * math.log2(b / c)
            if abs(d1) > JUMP_ST and abs(d2) > JUMP_ST and (d1 > 0) == (d2 > 0): out[k] = None; n += 1
    return out, n


# ---------------------------------------------------------------- space (reuse: features.Space, report.json)
def space_from_report(tag, sp):
    rp = V / "reports" / tag / "report.json"
    if not rp.exists(): return None, {}
    rep = json.load(open(rp)); cent, _, _ = P.native_pool()
    sets = {s: {k: v[k] for k in ("n", "f1", "f2", "z", "spread", "cov", "outliers") if k in v} for s, v in rep["sets"].items()}
    out = dict(report_schema=rep.get("schema"), norm=rep.get("norm"), sets=sets,
               pool={s: [round(float(c[0]), 3), round(float(c[1]), 3)] for s, c in cent.items()}, frame=rep.get("frame"))
    rn = rep.get("norm") or {}; notes = []
    for k in ("f1_mean", "f1_sd", "f2_mean", "f2_sd"):
        if rn.get(k) is None or abs(rn[k] - sp.norm[k]) > 0.15: notes.append(f"norm {k}: report {rn.get(k)} vs token table {round(sp.norm[k], 1)}")
    if rn.get("n_tokens") != sp.norm["n_tokens"]: notes.append(f"kept tokens: report {rn.get('n_tokens')} vs token table {sp.norm['n_tokens']}")
    out["consistent"], out["note"] = not notes, "; ".join(notes) or None
    return out, rep


def report_tokens(rep, kept_rows):
    """Map each kept row (by id) to its entry in report.json's per-set token list. The report lists a set's kept rows
    in table order (report.build: by[s] over report.rows), so the k-th kept row of a set is token k+1 there."""
    by, out = {}, {}
    for r in kept_rows: by.setdefault(r["set"], []).append(r)
    for s, rows in by.items():
        toks = (rep.get("sets", {}).get(s) or {}).get("tokens") or []
        if len(toks) != len(rows): continue
        for r, t in zip(rows, toks):
            out[id(r)] = t
    return out


# ---------------------------------------------------------------- build
def build(tag, out_dir):
    reg = json.load(open(V / "speakers.json")); entry = reg[tag]
    tok_path, parts = parts_for(tag, entry)
    if not parts: sys.exit(f"{tag}: no staged story parts")
    all_rows = list(csv.DictReader(open(tok_path), delimiter="\t"))
    kept = F.load_rows(tok_path)                                   # the rows the speaker's space is built from
    kept_ids = {(r.get("utt", ""), r["word"], r["s"]) for r in kept}
    sp = F.Space(kept)
    space, rep = space_from_report(tag, sp)
    rtok = report_tokens(rep, [r for r in all_rows if (r.get("utt", ""), r["word"], r["s"]) in kept_ids]) if rep else {}
    zmis = 0
    tc = SPK / tag / "transcript_check.json"; rc = json.load(open(tc)) if tc.exists() else None
    flagged = set((rc or {}).get("flagged_parts", []))

    # pitch for every part first: the semitone reference is the speaker's median over all of them
    tracks = {}
    for utt, n, wav, *_ in parts:
        snd, t0, hz = pitch_track(wav); hz, dropped = drop_jumps(hz); tracks[utt] = (snd, t0, hz, dropped)
    voiced = [h for *_, hz, _ in tracks.values() for h in hz if h]
    ref = float(np.median(voiced)) if voiced else None

    out_dir.mkdir(parents=True, exist_ok=True); written = []
    for utt, n, wav, grid, gate_tsv, gate_utt in parts:
        snd, t0, hz, dropped = tracks[utt]
        tg = textgrid.openTextgrid(str(grid), includeEmptyIntervals=False)
        phones = [(x.start, x.end, x.label) for x in tg.getTier("phones").entries]
        words = [(x.start, x.end, x.label) for x in tg.getTier("words").entries]
        gate = [r for r in csv.DictReader(open(gate_tsv), delimiter="\t") if r["utt"] == gate_utt] if gate_tsv.exists() else []
        rows = [r for r in all_rows if r.get("utt", "full") == utt] if utt != "full" else all_rows
        scored = not (n in flagged)
        if not scored: rows = []

        def word_of(s, e, label):
            """The word the token was measured in: the nearest word with the token's label (a span re-cut by the frame
            model can stray into the next word, e.g. *put* 235.78-235.90 over *log* from 235.84)."""
            mid = (s + e) / 2; dist = lambda w: 0.0 if w[0] <= mid <= w[1] else min(abs(mid - w[0]), abs(mid - w[1]))
            same = [k for k, w in enumerate(words) if w[2] == label]
            return min(same, key=lambda k: dist(words[k])) if same else None

        vitems = []
        for i, r in enumerate(rows):
            v = typed(r); s, e = float(r["s"]), float(r["e"])
            v.update(i=i, word_i=word_of(s, e, r["word"]), excluded=reasons(r))
            v["z"] = [round(float(x), 3) for x in sp.z(r)] if r.get("f1") and r.get("f2") else None
            t = rtok.get(id(r))
            v["report_i"] = t["i"] if t else None; v["centroid_outlier"] = bool(t["out"]) if t else None
            if t and v["z"] and (abs(t["z"][0] - v["z"][0]) > 0.011 or abs(t["z"][1] - v["z"][1]) > 0.011): zmis += 1
            vitems.append(v)

        witems = []
        for k, (s, e, w) in enumerate(words):
            ds = [max(abs(float(g["d_start_ms"])), abs(float(g["d_end_ms"]))) for g in gate if s - 1e-3 <= float(g["mfa_s"]) < e - 1e-3]
            mine = [v for v in vitems if v["word_i"] == k]
            witems.append(dict(s=round(s, 3), e=round(e, 3), w=w, gate_ms=round(max(ds), 1) if ds else None,
                               vowels=len(mine), gated_vowels=sum(v["gated_out"] for v in mine)))

        # consistency: every measurable vowel slot of the alignment is one token row, and vice versa
        slots = [(s, e) for (s, e, l) in phones if l in C.VOWELS and l != "ə" and any(w[0] <= s + 1e-3 and w[1] >= e - 1e-3 and w[2] for w in words)]
        starts = {round(s, 3) for s, _ in slots}
        um_tok = [v["i"] for v in vitems if v["boundary"] == "mfa" and round(v["s"], 3) not in starts]
        tok_starts = {round(v["s"], 3) for v in vitems}
        um_slot = [round(s, 3) for s, e in slots if round(s, 3) not in tok_starts and not any(v["boundary"] == "frame" and abs(v["s"] - s) < 0.08 for v in vitems)]

        src = source_upload(tag, wav, utt)
        b = dict(schema=SCHEMA, tag=tag, utt=utt, part=n, built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 audio=dict(file=wav.name, duration_s=round(snd.duration, 3), sample_rate=int(snd.sampling_frequency),
                            source=Path(src["file"]).name if src else None,
                            channel=dict(snr_db=num((src or {}).get("snr_db"), 1), usable_bw_hz=num((src or {}).get("usable_bw_hz"), 0),
                                         **{k: {"True": True, "False": False}.get((src or {}).get(k)) for k in ("grade_vowel", "grade_fricative", "grade_amplitude")})),
                 reading_check={k: (rc["parts"].get(str(n)) or {}).get(k) for k in ("coverage", "extras", "best_part", "flag")} if rc and n else None,
                 scored=scored, why=None if scored else "left out of scoring: the reading check flagged this part",
                 words=dict(layer="expected", note="the story text forced onto the audio by the aligner: where the expected words and the dictionary's phones were placed, not what was said", items=witems),
                 phones=dict(layer="expected", items=[[round(s, 3), round(e, 3), l] for s, e, l in phones]),
                 f0=dict(layer="measured", t0=round(t0, 4), step=STEP, floor=FLOOR, ceiling=CEIL, ref_hz=round(ref, 1) if ref else None,
                         hz=[round(h, 1) if h else None for h in hz], st=[round(12 * math.log2(h / ref), 2) if h and ref else None for h in hz], dropped_jumps=dropped),
                 vowels=dict(layer="measured", note="word, phone and set are the expected labels of the slot that was measured; the numbers are measurements", items=vitems),
                 space=space,
                 error_margin=dict(f1_hz=20, f2_hz=40, factor=1.5 if ref and ref > 200 else 1.0, source="RESEARCH-LOG §Error budget for vowel measurements"),
                 checks=dict(n_vowel_slots=len(slots), n_tokens=len(vitems), unmatched_tokens=um_tok, unmatched_slots=um_slot if scored else []))
        p = out_dir / f"inspect_{utt}.json"
        p.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":")))
        written.append((p, b))
    if space is not None and zmis:
        space["consistent"] = False; space["note"] = ((space["note"] + "; ") if space["note"] else "") + f"{zmis} token z differ from report.json"
        for p, b in written: b["space"] = space; p.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":")))
    return written, ref


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag"); ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out) if a.out else SCRATCH / a.tag
    written, ref = build(a.tag, out)
    print(f"{a.tag}: speaker F0 median {ref:.0f} Hz; {len(written)} bundle(s) -> {out}")
    for p, b in written:
        V_ = b["vowels"]["items"]; c = b["checks"]
        print(f"  {p.name}: {b['audio']['duration_s']:.1f} s, {len(b['words']['items'])} words, {len(V_)} vowel tokens "
              f"({sum(not v['excluded'] for v in V_)} placed), {sum(h is not None for h in b['f0']['hz'])}/{len(b['f0']['hz'])} voiced frames, "
              f"{b['f0']['dropped_jumps']} jumps dropped, {p.stat().st_size / 1024:.0f} KB"
              + (f"; MISMATCH tokens {c['unmatched_tokens'][:5]} slots {c['unmatched_slots'][:5]}" if c["unmatched_tokens"] or c["unmatched_slots"] else "")
              + ("" if b["scored"] else "; not scored (reading check)"))
    sp = written[0][1]["space"]
    if sp is None: print("  NOTE: no report.json; space left empty")
    elif not sp["consistent"]: print(f"  NOTE: space inconsistent with the token table: {sp['note']}")


if __name__ == "__main__":
    main()
