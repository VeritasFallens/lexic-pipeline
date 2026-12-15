#!/usr/bin/env python3
"""
Transcribe a spontaneous recording (monologue) with Whisper so it can be
force-aligned like a passage. Free speech has no script, so the ASR output is the transcript.

    micromamba run -n ssl-cuda python passage/transcribe.py --wav X.wav --out-dir passage/v3run/speakers/<tag>/mono/<utt>

Writes <stem>.txt (readable), <stem>.lab (lowercase words, apostrophes kept, for
MFA), <stem>.whisper.json (segments + word timestamps + per-word probability),
and prints speaking rate and low-confidence words. Words Whisper is unsure of
(p < 0.5) are kept in the transcript but listed, so the gate can be checked
against them later.
"""
import argparse, json, re, shutil
from pathlib import Path
import whisper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="large-v3-turbo"); ap.add_argument("--language", default="en")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    stem = out.name
    dst = out / f"{stem}.wav"
    if not dst.exists(): shutil.copy(a.wav, dst)

    import torch, os
    device = "cuda" if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 5e9 else "cpu"   # large-v3-turbo needs ~3.2 GB: the server's 3 GB GTX 1060 runs it on the CPU
    model = whisper.load_model(a.model, device=device, download_root=os.environ.get("WHISPER_CACHE") or None)   # GPU if present; WHISPER_CACHE for a baked model dir
    r = model.transcribe(str(dst), language=a.language, word_timestamps=True, condition_on_previous_text=False,
                         temperature=0.0, beam_size=5, fp16=device == "cuda")
    words = [w for seg in r["segments"] for w in seg.get("words", [])]
    text = " ".join(seg["text"].strip() for seg in r["segments"])
    lab = " ".join(re.sub(r"[^a-z' ]", " ", text.lower()).split())
    (out / f"{stem}.txt").write_text(text + "\n")
    (out / f"{stem}.lab").write_text(lab + "\n")
    json.dump(dict(text=text, segments=[dict(start=s["start"], end=s["end"], text=s["text"],
                    words=[dict(w=w["word"], s=w["start"], e=w["end"], p=w.get("probability")) for w in s.get("words", [])])
                    for s in r["segments"]]), open(out / f"{stem}.whisper.json", "w"), indent=1, ensure_ascii=False)
    dur = words[-1]["end"] - words[0]["start"] if words else 0
    low = [(w["word"].strip(), round(w.get("probability", 1), 2)) for w in words if w.get("probability", 1) < 0.5]
    print(f"{len(words)} words over {dur:.0f} s of speech ({len(words)/max(dur,1):.2f} words/s); language {r.get('language')}")
    print(f"low-confidence words (p<0.5): {len(low)} -> {low[:15]}{'…' if len(low) > 15 else ''}")
    print(f"transcript -> {out/(stem+'.txt')}\n\n{text[:600]}{'…' if len(text) > 600 else ''}")


if __name__ == "__main__":
    main()
