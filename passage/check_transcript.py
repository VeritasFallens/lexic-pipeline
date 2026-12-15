#!/usr/bin/env python3
"""Reading check: did the speaker read the story that is on the screen?

    micromamba run -n ssl-cuda python passage/check_transcript.py <tag> [--force]

Whisper (large-v3-turbo, one model load) transcribes each passage part; the words are matched to the part's text with
a sequence alignment, and three numbers are kept per part: coverage (fraction of the story's words recognised in order),
extras (recognised words that are not in the story, as a fraction of the story's length), and best_part (which part's text
the recording matches best -- catches someone reading the wrong part). Accented speech lowers coverage a little; a wrong
text, a half-read part or silence lowers it a lot. Flags: a part with coverage < 0.75 or extras > 0.5, or a best_part that
is not the part itself. Writes passage/v3run/speakers/<tag>/transcript_check.json and prints a one-line summary.
Thresholds are provisional; see the log for the calibration on the first 13 speakers.
"""
import difflib, json, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PARTS = json.load(open(ROOT / "passage/passage3.parts.json"))
norm = lambda s: re.sub(r"[^a-z' ]", " ", s.lower()).split()
EXP = {p["part"]: norm(p["text"]) for p in PARTS}


def score(hyp, exp):
    sm = difflib.SequenceMatcher(a=exp, b=hyp, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    return dict(coverage=round(matched / max(1, len(exp)), 3), extras=round((len(hyp) - matched) / max(1, len(exp)), 3), words=len(hyp))


def main():
    tag = sys.argv[1]; force = "--force" in sys.argv
    d = ROOT / "passage/v3run/speakers" / tag; out = d / "transcript_check.json"
    wavs = sorted((d / "corpus" / tag).glob("passage_p*.wav")); wlwavs = sorted((d / "corpus" / tag).glob("wordlist*.wav")); wlwav = wlwavs[0] if wlwavs else d / "nonexistent"
    if not wavs: sys.exit(f"no passage parts staged for {tag}")
    if out.exists() and not force and out.stat().st_mtime > max(w.stat().st_mtime for w in wavs):
        res = json.load(open(out))
        if not (wlwav.exists() and "wordlist" not in res): print(summary(tag, res)); return   # a word list added since the last check -> redo
    import torch, whisper
    gpu = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 5e9   # large-v3-turbo needs ~3.2 GB: not on a 3 GB card
    model = whisper.load_model("large-v3-turbo", device="cuda" if gpu else "cpu", download_root=os.environ.get("WHISPER_CACHE") or None)
    res = {"tag": tag, "parts": {}}
    for w in wavs:
        n = int(re.search(r"passage_p(\d)", w.name).group(1))
        r = model.transcribe(str(w), language="en", fp16=gpu, condition_on_previous_text=False)
        hyp = norm(r["text"])
        s = score(hyp, EXP[n]); best = max(EXP, key=lambda k: score(hyp, EXP[k])["coverage"])
        s.update(best_part=best, flag=bool(s["coverage"] < 0.75 or s["extras"] > 0.5 or best != n), text=r["text"].strip()[:300])
        res["parts"][str(n)] = s
    if wlwavs:   # the word list(s): isolated words are harder for ASR, so the bar is lower (0.6) and it never flags a part
        hyp, exp = [], []
        for w in wlwavs:
            exp += norm(open(w.with_suffix(".lab")).read())                  # the list this recording was made with (staged by build_part_corpus)
            r = model.transcribe(str(w), language="en", fp16=gpu, condition_on_previous_text=False); hyp += norm(r["text"])
        s = score(hyp, exp); s["files"] = len(wlwavs); s["ok"] = s["coverage"] >= 0.6; res["wordlist"] = s
    P = res["parts"]; res["mean_coverage"] = round(sum(p["coverage"] for p in P.values()) / len(P), 3)
    res["flagged_parts"] = [int(k) for k, p in P.items() if p["flag"]]; res["ok"] = not res["flagged_parts"] and res["mean_coverage"] >= 0.85
    json.dump(res, open(out, "w"), indent=1); print(summary(tag, res))


def summary(tag, res):
    P = res["parts"]
    return (f"{tag}: reading check {'OK' if res['ok'] else 'FLAG'} — mean coverage {res['mean_coverage']:.2f}; per part " +
            " ".join(f"p{k}:{p['coverage']:.2f}{'*' if p['flag'] else ''}" for k, p in sorted(P.items())) +
            (f"; flagged {res['flagged_parts']}" if res["flagged_parts"] else "") + (f"; word list coverage {res['wordlist']['coverage']:.2f}{'' if res['wordlist']['ok'] else ' LOW'}" if res.get("wordlist") else ""))


if __name__ == "__main__":
    main()
