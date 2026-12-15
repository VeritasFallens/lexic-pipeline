#!/usr/bin/env python3
"""
Alignment gate: a second segmenter -- the charsiu frame-classification aligner (wav2vec2-base,
10 ms frames, 42 CMU labels, DENSE per-frame posteriors, no CTC blank).

Unlike a CTC model this gives real segment boundaries: we Viterbi-align the
MFA phone sequence (with MFA's silences as [SIL]) over the frame posteriors,
monotone left-to-right, one state per phone, min 1 frame each.

Per MFA phone interval we record:
  * SSL boundaries and their offset from MFA's
  * GOP  = mean log p(expected) - mean max log p(competitor)  over MFA's frames
  * frac_exp = fraction of MFA's frames whose argmax IS the expected label
  * ssl_top  = the modal argmax label inside MFA's interval
and, with --hand (L2-ARCTIC annotation/), the hand boundaries + error tags.

    micromamba run -n ssl python g1/framecheck.py --corpus CORPUS --aligned MFA_OUTPUT --out gate.tsv \
        [--hand L2_ARCTIC_ROOT]      # optional: also compare both aligners with hand-labelled boundaries

score_passage3.py --gate reads the output: a vowel whose MFA and frame-model boundaries disagree by more than
max(30 ms, 20 % of the vowel) is gated out, and a vowel MFA collapsed to its 20 ms minimum is re-cut from this
model's span.
"""
import argparse, csv, json, re, sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch, torchaudio
from praatio import textgrid
from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor

MODEL = "charsiu/en_w2v2_fc_10ms"
VOCAB = {"[SIL]": 0, "NG": 1, "F": 2, "M": 3, "AE": 4, "R": 5, "UW": 6, "N": 7, "IY": 8,
         "AW": 9, "V": 10, "UH": 11, "OW": 12, "AA": 13, "ER": 14, "HH": 15, "Z": 16,
         "K": 17, "CH": 18, "W": 19, "EY": 20, "ZH": 21, "T": 22, "EH": 23, "Y": 24,
         "AH": 25, "B": 26, "P": 27, "TH": 28, "DH": 29, "AO": 30, "G": 31, "L": 32,
         "JH": 33, "OY": 34, "SH": 35, "D": 36, "AY": 37, "S": 38, "IH": 39,
         "[UNK]": 40, "[PAD]": 41}
INV = {v: k for k, v in VOCAB.items()}

VOWELS_MFA = {"ɪ","ə","æ","ɛ","ɚ","ej","ɐ","aj","i","iː","ow","ɑ","ɒ","ʉː","ɝ","aw",
              "ʊ","ʉ","ɑː","ɔj","ɒː"}

MFA2CMU = {
    "ɪ":"IH","ə":"AH","æ":"AE","ɛ":"EH","ɚ":"ER","ej":"EY","ɐ":"AH","aj":"AY","i":"IY",
    "iː":"IY","ow":"OW","ɑ":"AA","ɑː":"AA","ɒ":"AO","ɒː":"AO","ʉː":"UW","ʉ":"UW","ʊ":"UH",
    "ɝ":"ER","aw":"AW","ɔj":"OY",
    "n":"N","s":"S","t":"T","tʲ":"T","tʰ":"T","t̪":"T","tʷ":"T","ɹ":"R","d":"D","dʲ":"D",
    "d̪":"D","z":"Z","m":"M","mʲ":"M","w":"W","v":"V","vʲ":"V","f":"F","fʲ":"F","ɫ":"L",
    "l":"L","ɫ̩":"L","ʎ":"L","b":"B","bʲ":"B","k":"K","kʰ":"K","kʷ":"K","c":"K","cʰ":"K",
    "cʷ":"K","p":"P","pʰ":"P","pʲ":"P","ç":"HH","h":"HH","ŋ":"NG","ʃ":"SH","ɲ":"N",
    "tʃ":"CH","ɡ":"G","ɟ":"G","ɟʷ":"G","dʒ":"JH","ð":"DH","j":"Y","θ":"TH","ɾ":"T",
    "ɾʲ":"T","ɾ̃":"N","n̩":"N","m̩":"M","ʒ":"ZH","ʔ":"T","":"[SIL]","spn":"[UNK]",
}
ARPA2MFA = {"IY":"iː","IH":"ɪ","EH":"ɛ","AE":"æ","AA":"ɑ","AH":"ɐ","AO":"ɒ","UW":"ʉː",
            "UH":"ʊ","ER":"ɝ","EY":"ej","AY":"aj","OW":"ow","AW":"aw","OY":"ɔj"}


def read_tier(path, name, keep_empty=False):
    tg = textgrid.openTextgrid(str(path), includeEmptyIntervals=keep_empty)
    return [(e.start, e.end, e.label) for e in tg.getTier(name).entries]


def parse_hand(label):
    """L2-ARCTIC phone label -> (target_arpa, actual, type, stress) ; type in s/d/a/None."""
    parts = [p.strip() for p in label.split(",")]
    m = re.fullmatch(r"([A-Za-z]{1,2})([0-2])?", parts[0])
    if not m: return None
    base, stress = m.group(1).upper(), (int(m.group(2)) if m.group(2) else -1)
    if len(parts) == 1: return base, None, None, stress
    return base, parts[1], (parts[2] if len(parts) > 2 else "s"), stress


def hand_mfa(base, stress):
    if base == "AH": return "ə" if stress == 0 else "ɐ"
    if base == "IY": return "i" if stress == 0 else "iː"
    return ARPA2MFA.get(base)


def best_overlap(iv, cands):
    s, e = iv; best, bo = None, 0.0
    for c in cands:
        o = min(e, c[1]) - max(s, c[0])
        if o > bo: best, bo = c, o
    return best, bo


def viterbi(E, ids):
    """E: [T, V] log-probs. ids: state sequence. Monotone, self-loop or +1, >=1 frame/state.
    Returns list of (start_frame, end_frame_exclusive) per state."""
    T, N = E.shape[0], len(ids)
    if T < N: return None
    em = E[:, ids]                                   # [T, N]
    dp = np.full((T, N), -np.inf); bp = np.zeros((T, N), dtype=np.int8)
    dp[0, 0] = em[0, 0]
    for t in range(1, T):
        stay = dp[t-1]
        adv = np.concatenate(([-np.inf], dp[t-1, :-1]))
        take_adv = adv > stay
        dp[t] = np.where(take_adv, adv, stay) + em[t]
        bp[t] = take_adv
        # cannot be in state j before frame j, nor in state j after frame T-(N-j)
    # backtrack from (T-1, N-1)
    if not np.isfinite(dp[T-1, N-1]): return None
    j = N - 1; ends = [0]*N; starts = [0]*N
    ends[j] = T
    for t in range(T-1, 0, -1):
        if bp[t, j]:
            starts[j] = t; j -= 1; ends[j] = t
    starts[0] = 0
    return list(zip(starts, ends))


def run(args):
    fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")
    model, info = Wav2Vec2ForCTC.from_pretrained(MODEL, output_loading_info=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval(); print("device:", dev, file=sys.stderr)
    if info["missing_keys"] or info["unexpected_keys"]:
        print("loading info:", {k: v for k, v in info.items() if v}, file=sys.stderr)

    grids = sorted(Path(args.aligned).rglob("*.TextGrid"))
    if args.max: grids = grids[:args.max]
    rows, skipped = [], 0
    for n, tgp in enumerate(grids, 1):
        spk = tgp.parent.name
        wav = next((Path(args.corpus)/spk/(tgp.stem+ext) for ext in (".wav", ".flac")
                    if (Path(args.corpus)/spk/(tgp.stem+ext)).exists()), None)
        if wav is None: skipped += 1; continue
        phones = read_tier(tgp, "phones", keep_empty=True)
        words = read_tier(tgp, "words")
        if any(l not in MFA2CMU for _, _, l in phones):
            print(f"  [{tgp.stem}] unmapped {sorted({l for _,_,l in phones if l not in MFA2CMU})}", file=sys.stderr)
            skipped += 1; continue
        ids = [VOCAB[MFA2CMU[l]] for _, _, l in phones]

        x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        x = torch.from_numpy(x.mean(axis=1))
        if sr != 16000: x = torchaudio.functional.resample(x, sr, 16000)
        # Chunked inference: attention is quadratic in length, so a 3-minute passage would not fit
        # on the GPU in one pass. 20 s windows with 1 s of context each side, centre frames kept.
        CH, OV = 20 * 16000, 16000
        n = len(x); pieces = []
        with torch.inference_mode():
            for a in range(0, n, CH):
                lo, hi = max(0, a - OV), min(n, a + CH + OV)
                inp = fe(x[lo:hi].numpy(), sampling_rate=16000, return_tensors="pt")
                lpc = torch.log_softmax(model(**inp.to(dev)).logits[0], dim=-1).cpu().numpy()
                fr = lpc.shape[0] / (hi - lo)                       # frames per sample
                s0 = int(round((a - lo) * fr)); s1 = int(round((min(n, a + CH) - lo) * fr))
                pieces.append(lpc[s0:s1])
        lp = np.concatenate(pieces, axis=0)                          # [T, 42]
        T = lp.shape[0]
        frame = (len(x) / 16000.0) / T                                        # seconds per frame (~0.01)

        spans = viterbi(lp, ids)
        if spans is None: skipped += 1; continue

        hand = None
        if args.hand:
            hp = Path(args.hand)/spk/"annotation"/(tgp.stem+".TextGrid")
            if hp.exists():
                hand = [(s, e, hand_mfa(p[0], p[3]), p[1], p[2], p[3]) for s, e, l in read_tier(hp, "phones")
                        for p in [parse_hand(l)] if p and p[0] in ARPA2MFA]

        am = lp.argmax(-1)
        for (s, e, l), tid, (a, b) in zip(phones, ids, spans):
            if l == "" or l == "spn": continue
            ss, se = a*frame, b*frame
            f0, f1 = int(round(s/frame)), int(round(e/frame))
            f0 = min(max(f0, 0), T-1); f1 = min(max(f1, f0+1), T)
            seg = lp[f0:f1]
            exp = seg[:, tid].mean()
            comp = seg.copy(); comp[:, tid] = -1e9
            gop = float(exp - comp.max(-1).mean())
            a_m = am[f0:f1]
            top = INV[int(np.bincount(a_m).argmax())]
            word, _ = best_overlap((s, e), words)
            row = dict(utt=tgp.stem, spk=spk, phone=l, cmu=MFA2CMU[l], vowel=int(l in VOWELS_MFA),
                       word=word[2] if word else "",
                       mfa_s=round(s,4), mfa_e=round(e,4), ssl_s=round(ss,4), ssl_e=round(se,4),
                       d_start_ms=round((ss-s)*1000,1), d_end_ms=round((se-e)*1000,1),
                       gop=round(gop,3), logp_exp=round(float(exp),3),
                       frac_exp=round(float((a_m==tid).mean()),3), ssl_top=top)
            if hand is not None and l in VOWELS_MFA:
                same = [x for x in hand if x[2] == l]
                h, ov = best_overlap((s, e), same or hand)
                if h and ov > 0:
                    row.update(hand_s=round(h[0],4), hand_e=round(h[1],4), hand_tgt=h[2],
                               hand_actual=h[3] or "", hand_type=h[4] or "", hand_stress=h[5],
                               mfa_err_ms=round(max(abs(s-h[0]), abs(e-h[1]))*1000,1),
                               ssl_err_ms=round(max(abs(ss-h[0]), abs(se-h[1]))*1000,1),
                               hand_match_label=int(h[2] == l))
            rows.append(row)
        if n % 25 == 0:
            print(f"  {n}/{len(grids)} utts, {len(rows)} phones", file=sys.stderr, flush=True)

    keys = list(rows[0].keys()) + sorted({k for r in rows for k in r} - set(rows[0]))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t"); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows from {len(grids)-skipped} utterances ({skipped} skipped) -> {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True); ap.add_argument("--aligned", required=True)
    ap.add_argument("--hand"); ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=0)
    run(ap.parse_args())
