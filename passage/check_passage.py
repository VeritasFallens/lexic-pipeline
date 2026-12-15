#!/usr/bin/env python3
"""Verify a passage against the real lexicon before anyone reads it aloud.

Counts stressed target-vowel tokens per condition and flags OOV words. Contexts
that wreck formant measurement -- adjacent /ɹ ɫ ɚ ɝ/ -- are counted separately,
because the scorer marks such tokens bad_ctx (score_passage3.py, same /ɹ ɫ ɚ ɝ/
set, either side) and every later step drops them, so they do not count toward
coverage.
"""
import re, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # the project tree, whatever it is called
DICT = ROOT/"mfa/pretrained_models/dictionary/english_us_mfa.dict"
BAD = {"ɹ", "ɫ", "ɚ", "ɝ"}
NASAL = {"n", "m", "ŋ", "ɲ", "mʲ", "n̩", "m̩"}
CORONAL = {"t", "d", "s", "z", "n", "tʲ", "dʲ", "t̪", "d̪", "ʃ", "ʒ", "tʃ", "dʒ", "l"}
# Function words reduce in running speech, so their "vowels" are schwa more often
# than not. They inflate a coverage count without contributing a measurable token.
FUNCTION = set("""a an the and of to in it is was were be been am are has had have
 he she we they you i at on by for from with as that this these those but or so if
 his her him my our your their us them our not no do does did will would can could
 should shall may might must up out off then than there here what when who how all
 some any just about into over its one there's it's that's""".split())

TARGETS = {"iː": "FLEECE", "ɪ": "KIT", "ɛ": "DRESS", "æ": "TRAP",
           "ɑ": "LOT", "ɑː": "LOT(long)", "ɒ": "THOUGHT", "ɒː": "THOUGHT(long)",
           "ɐ": "STRUT", "ʉː": "GOOSE", "ʉ": "GOOSE(short)", "ʊ": "FOOT"}


def load():
    best = {}
    for line in DICT.open(encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 6: continue
        w, pr, ph = f[0], float(f[1]), f[5].split()
        if w not in best or pr > best[w][0]: best[w] = (pr, ph)
    return {w: v[1] for w, v in best.items()}


def main(path):
    lex = load()
    words = re.findall(r"[a-z']+", Path(path).read_text(encoding="utf-8").lower())
    oov = sorted({w for w in words if w not in lex})
    counts, clean, examples = defaultdict(int), defaultdict(int), defaultdict(list)
    for w in words:
        ph = lex.get(w)
        if not ph or w in FUNCTION: continue
        for i, p in enumerate(ph):
            if p not in TARGETS: continue
            prev = ph[i-1] if i else "#"
            nxt = ph[i+1] if i+1 < len(ph) else "#"
            key = TARGETS[p]
            if p == "æ":
                key = "TRAP-prenasal" if nxt in NASAL else "TRAP-elsewhere"
            if p in ("ʉː", "ʉ"):
                key = "GOOSE-coronal" if prev in CORONAL else "GOOSE-elsewhere"
            counts[key] += 1
            if prev not in BAD and nxt not in BAD:
                clean[key] += 1
                if len(examples[key]) < 6: examples[key].append(w)
    content = [w for w in words if w not in FUNCTION]
    print(f"{len(words)} words ({len(content)} content-bearing), "
          f"{len(set(words))} distinct")
    print(f"OOV (would need a dictionary entry): {oov if oov else 'none'}\n")
    print(f"  {'condition':<20}{'total':>7}{'clean':>7}   examples")
    order = ["FLEECE","KIT","DRESS","TRAP-elsewhere","TRAP-prenasal","LOT","LOT(long)",
             "THOUGHT","THOUGHT(long)","STRUT","GOOSE-coronal","GOOSE-elsewhere","FOOT"]
    for k in order:
        if not counts[k]: continue
        flag = "" if clean[k] >= 6 else "   <- THIN"
        print(f"  {k:<20}{counts[k]:>7}{clean[k]:>7}   {', '.join(examples[k])}{flag}")
    thin = [k for k in order if counts[k] and clean[k] < 6]
    print(f"\n  conditions with <6 clean tokens: {thin if thin else 'none'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT/"passage/passage.txt")
