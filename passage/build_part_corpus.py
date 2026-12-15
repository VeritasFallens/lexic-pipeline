#!/usr/bin/env python3
"""
Stage a speaker's collected recordings as MFA corpora.

    python passage/build_part_corpus.py <tag> [--take latest|longest]

Writes passage/v3run/speakers/<tag>/corpus/<tag>/  with one utterance per file:
  passage_full.wav + .lab          (if they read the whole passage in one go)
  passage_p1.wav + .lab ... p5     (if they read it in parts; text from passage3.parts.json)
and stages the monologue under passage/v3run/speakers/<tag>/mono/<tag>_mono/ for transcribe.py.

Then (process_speaker.py runs these steps):
  mfa align .../corpus DICT english_mfa .../aligned --clean --beam 1000 --retry_beam 4000 -t .../tmp
  python g1/framecheck.py --corpus .../corpus --aligned .../aligned --out .../gate.tsv
  for each utterance: python passage/score_passage3.py --wav ... --grid ... --gate .../gate.tsv --out .../tokens_<utt>.tsv
  python passage/merge_tokens.py .../tokens.tsv .../tokens_p*.tsv
"""
import argparse, json, re, shutil, wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # the project tree, whatever it is called
PARTS = json.load(open(ROOT/"passage/passage3.parts.json"))
FULL = (ROOT/"passage/passage3.txt").read_text()


def _w(p, text):
    if not p.exists() or p.read_text() != text: p.write_text(text)


def lab(text): return " ".join(re.sub(r"[^a-z' ]", " ", text.lower()).split()) + "\n"


def put(src, dst):
    """Copy only if missing or changed (size), preserving mtime — so re-running never makes the corpus look newer than its alignment."""
    if dst.exists() and dst.stat().st_size == src.stat().st_size: return
    shutil.copy2(src, dst)


def secs(p):
    with wave.open(str(p)) as w: return w.getnframes() / w.getframerate()


def pick(files, how):
    if not files: return None
    return max(files, key=secs) if how == "longest" else sorted(files)[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--take", default="latest", choices=["latest", "longest"])
    a = ap.parse_args()
    src = ROOT/"data/collect"/a.tag
    out = ROOT/"passage/v3run/speakers"/a.tag; corpus = out/"corpus"/a.tag; corpus.mkdir(parents=True, exist_ok=True)
    staged = []
    full = pick([f for f in src.glob("*_passage_*.wav") if not re.search(r"_passage_p\d+_", f.name)], a.take)   # parts are not a full read
    if full:
        put(full, corpus/"passage_full.wav"); _w(corpus/"passage_full.lab", lab(FULL)); staged.append(("passage_full", secs(full)))
    for part in PARTS:
        n = part["part"]; f = pick(list(src.glob(f"*_passage_p{n}_*.wav")), a.take)
        if f:
            put(f, corpus/f"passage_p{n}.wav"); _w(corpus/f"passage_p{n}.lab", lab(part["text"])); staged.append((f"passage_p{n}", secs(f)))
    # word list: v4+ uploads one file per page (kind wordlist_a/b/c), earlier versions one file (kind wordlist). The transcript
    # is always the list the person actually read, sent by the recorder in the upload's metadata; the oldest recordings
    # (list v1, 51 words, no metadata) fall back to passage/wordlist_v1.json -- never to the current list.
    for f in sorted(src.glob("*_wordlist*_*.wav")):
        m = re.search(r"_(wordlist(?:_[a-z])?)_", f.name); kind = m.group(1)
        if f != pick(list(src.glob(f"*_{kind}_*.wav")), a.take): continue
        meta = {}
        try: meta = json.load(open(str(f)[:-4] + ".json"))
        except Exception: pass
        words = meta.get("words") or [w["w"] for r in json.load(open(ROOT/"passage/wordlist_v1.json"))["rows"] for w in r["words"]]
        put(f, corpus/f"{kind}.wav"); _w(corpus/f"{kind}.lab", " ".join(w.lower() for w in words) + "\n"); staged.append((f"{kind} ({len(words)} words)", secs(f)))
    mono = pick(list(src.glob("*_monologue_*.wav")), a.take)
    if mono:
        md = out/"mono"/f"{a.tag}_mono"; md.mkdir(parents=True, exist_ok=True); put(mono, md/f"{a.tag}_mono.wav"); staged.append(("monologue", secs(mono)))
    for f in sorted(src.glob("*_talk_*_*.wav")):                       # prompted talk: one utterance per prompt (latest take each)
        pid = re.search(r"_talk_([a-z0-9]+)_", f.name).group(1)
        if f != pick(list(src.glob(f"*_talk_{pid}_*.wav")), a.take): continue
        md = out/"mono"/f"{a.tag}_talk_{pid}"; md.mkdir(parents=True, exist_ok=True); put(f, md/f"{a.tag}_talk_{pid}.wav"); staged.append((f"talk_{pid}", secs(f)))
    have_parts = [k for k, _ in staged if k.startswith("passage_p")]
    print(f"{a.tag}: staged " + ", ".join(f"{k} ({s:.0f} s)" for k, s in staged))
    if have_parts and len(have_parts) < len(PARTS): print(f"  NOTE: only parts {have_parts} present — passage incomplete")
    print(f"  corpus -> {corpus}")


if __name__ == "__main__":
    main()
