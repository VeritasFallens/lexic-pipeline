#!/usr/bin/env python3
"""
Verify passage v3 on three axes before anyone reads it.

  1. LEXICAL-SET COVERAGE  -- every Wells set the design keys on, counting only
     tokens in clean context (no adjacent /ɹ ɫ ɚ ɝ/ except for the r-sets
     themselves) and long enough under the v2 duration model to reach target.
  2. ACCENT DIAGNOSTICS    -- the word groups that separate Irish English, GA,
     Northern England, US South: LOT vs THOUGHT, CLOTH, FACE/GOAT monophthongs,
     PRICE/MOUTH by coda voicing, TH-stopping, NURSE, FOOT-STRUT, BATH-TRAP,
     pin-pen, rhoticity, happY, lettER.
  3. LEARNER FLAGSHIPS     -- Spanish L1 contrasts: KIT/FLEECE, DRESS/TRAP,
     STRUT/LOT, GOOSE/FOOT, ship/chip, b/v, s-clusters, final clusters, VOT.

Set membership: the dictionary vowel decides for the simple sets; LOT / THOUGHT
/ CLOTH / BATH / PALM come from word lists because the lexicon's labels for
those are unreliable. R-sets are vowel + /ɹ/
in the same word.

Duration model (carried over from the v2 passage checker), stressed vowel in a content word, ms:
  intrinsic   tense/long 130 · low 110 · mid-lax 85 · high-lax 70
  coda        open x1.35 · voiced x1.00 · voiceless x0.62
  word        polysyllabic x0.72        position   phrase-final x1.30

    python passage/check_passage3.py [passage/passage3.txt]
"""
import re, sys, statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # the project tree, whatever it is called
DICT = ROOT/"mfa/pretrained_models/dictionary/english_us_mfa.dict"
SUPP = ROOT/"passage/dict/supplement.dict"          # contractions the lexicon lacks; merged copy in passage/dict/

R = {"ɹ"}; BAD = {"ɹ","ɫ","ɚ","ɝ"}
NASAL = {"n","m","ŋ","ɲ","mʲ","n̩","m̩"}
CORONAL = {"t","d","s","z","n","tʲ","dʲ","t̪","d̪","ʃ","ʒ","tʃ","dʒ","l"}
VOICELESS = {"p","t","k","f","s","ʃ","θ","tʃ","tʰ","pʰ","kʰ","tʲ","t̪","h","cʰ","c","kʷ"}
VOWELS = {"iː","i","ɪ","ɛ","æ","ɑ","ɑː","ɒ","ɒː","ɐ","ə","ʉː","ʉ","ʊ","ej","ow","aj","aw","ɔj","ɚ","ɝ"}
INTRINSIC = {"iː":130,"ʉː":130,"ʉ":130,"ɑː":130,"ɒː":130,"ej":130,"ow":130,"aj":130,"aw":130,"ɔj":130,"ɝ":130,
             "æ":110,"ɑ":110,"ɒ":110,"ɛ":85,"ɐ":85,"ɪ":70,"ʊ":70,"i":70,"ə":50,"ɚ":70}
SIMPLE = {"iː":"FLEECE","ɪ":"KIT","ɛ":"DRESS","æ":"TRAP","ɐ":"STRUT","ʊ":"FOOT","ʉː":"GOOSE","ʉ":"GOOSE",
          "ej":"FACE","ow":"GOAT","aj":"PRICE","aw":"MOUTH","ɔj":"CHOICE","ɝ":"NURSE"}
RSET = {"iː":"NEAR","ɪ":"NEAR","ɛ":"SQUARE","ej":"SQUARE","æ":"SQUARE","ɑ":"START","ɑː":"START",
        "ɒ":"NORTH","ɒː":"NORTH","ow":"FORCE","ʉː":"CURE","ʊ":"CURE","ʉ":"CURE","aj":"PRICE+r","aw":"MOUTH+r"}

# word lists override the dictionary for the open-back and BATH sets
THOUGHT = set("dawn law saw raw yawn jaw paw lawn pause cause caught taught bought thought hawk "
              "walk talk chalk fall call wall tall small all awe awed sawed cawed gnawed water".split())
CLOTH   = set("dog log fog song long strong wrong off soft cough cloth cross loss lost frost gone on".split())
LOT     = set("odd job rob nod cod pod bomb spot knot not lot hot pot top stop cot god sod shop box rock "
              "clock sock lock dock doll drop dropped rocks".split())
PALM    = set("palm calm father spa bra ma pa".split())
FORCE   = set("door floor more four before oars shore board court sport story pour hoarse wore tore bore "
              "sore core roar oar pore".split())
NORTH   = set("north corner warm for horse short storm born corn fork form nor or morning order fort "
              "sort torn horn".split())
CURE    = set("poor sure tour cure pure lure moor boor".split())
BATH    = set("path bath laugh laughed ask asked last after half glass grass class pass past dance "
              "chance can't fast staff craft aunt answer plant grant".split())
FUNCTION = set("""a an the and of to in it is was were be been am are has had have he she we they
 you i at on by for from with as that this but or so if his her him my our your their us them not
 no do does did will would can could should up out off then than what when who how all
 some any just about into over its let me such until each""".split())

# Filled pauses. Whisper transcribes them, the dictionary has them, and the aligner gives each a long central vowel that
# the scorer would otherwise file under STRUT (in one speaker's free talk, 32 of 53 STRUT tokens were *um*).
# They are flagged like function words and never enter a set.
FILLERS = set("um uh uhm umm hmm hm mm mmm mhm er erm huh ah eh".split())

# diagnostic word groups (Irish vs GA vs Northern vs US South) and learner flagships
DIAG = {
 "LOT (voiced/open)":      ["odd","job","cod","knot","spot","rob","nod"],
 "THOUGHT":                ["dawn","saw","raw","hawk","wall","all","small","caught","law"],
 "CLOTH":                  ["dog","log","song","long","off"],
 "FACE monophthong?":      ["gate","gave","day","name","bait","stayed","same","bay","lay","made","train"],
 "GOAT monophthong?":      ["slow","road","stove","boat","rowed","home","bone","rose","over","bowl","go"],
 "PRICE voiced coda":      ["tide","side","line","time","five","tie","fire","hides","high","why"],
 "PRICE voiceless coda":   ["white","night","bite","like"],
 "MOUTH voiced/open":      ["town","down","loud","now","cow"],
 "MOUTH voiceless coda":   ["out","house","about","mouth"],
 "TH-stopping (θ)":        ["thin","think","path","north","month","three","mouth","thing"],
 "TH-stopping (ð)":        ["mother","then","that","there","the","with"],
 "NURSE":                  ["turned","church","learned","her","were","first","bird","heard","turn","sister","dinner"],
 "FOOT":                   ["good","wood","took","put","hook","look","stood","would","should"],
 "STRUT":                  ["bud","hug","jug","mud","rug","sun","come","up","such","one","until"],
 "BATH":                   ["path","laughed","asked","last","after","aunt","dance","can't"],
 "TRAP":                   ["bag","jam","slab","cat","sad","back","hands","van","pan","man"],
 "TRAP prenasal":          ["man","pan","van","hands","jam","can"],
 "pin-pen (KIT/DRESS+N)":  ["tin","in","pen","ten","hens","men","then"],
 "happY":                  ["lazy","very","city","happy"],
 "lettER":                 ["after","mother","corner","over","water","under"],
 "rhotic START":           ["yard","barked","hard","car","far","farm","dark","arm"],
 "NORTH":                  ["north","corner","warm","for","horse","short"],
 "FORCE":                  ["door","floor","more","before","oars","shore","four"],
 "NEAR":                   ["here","hear","pier","near","heard"],
 "SQUARE":                 ["chairs","there","where","pair","hair"],
 "CURE":                   ["sure","poor","tour"],
 "CHOICE":                 ["noise","boy","join","coin"],
}
FLAGSHIP = {
 "KIT vs FLEECE":   (["hid","tin","fish","thin","in","big","sit","bit","kitchen","milk","dish","did"],
                     ["jean","sea","green","meal","cheese","bean","see","knee","week","sheep","tea"]),
 "DRESS vs TRAP":   (["bed","red","head","shed","hens","pen","ten","men","fed","kept"],
                     ["bad","bag","jam","cat","sad","slab","pan","van","man"]),
 "STRUT vs LOT":    (["bud","hug","jug","mud","rug","sun","come","up"], ["odd","job","cod","knot","spot"]),
 "GOOSE vs FOOT":   (["june","blue","stew","food","moon","two","ruth","you"], ["good","wood","took","put","hook","look"]),
 "ship vs chip (ʃ/tʃ)": (["sheep","fish","dish","shed","she","should"], ["church","chair","cheese","such","each"]),
 "b vs v":          (["bud","bag","bread","boat","bed","bay","bean","bone"], ["van","very","five","over","gave","stove","move","have"]),
 "initial s-clusters": (["slow","small","stove","stew","spot","stayed","swam","slab"], []),
 "final clusters":  (["asked","hands","laughed","turned","jumped","barked","kept","learned"], []),
 "VOT initial p t k": (["pen","pan","path","pier","put","tea","town","tide","took","cat","cod","come","kept"], []),
}


def load():
    best = {}
    for line in DICT.open(encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 6: continue
        w, pr, ph = f[0], float(f[1]), f[5].split()
        if w not in best or pr > best[w][0]: best[w] = (pr, ph)
    lex = {w: v[1] for w, v in best.items()}
    if SUPP.exists():
        for line in SUPP.read_text(encoding="utf-8").splitlines():
            if "\t" in line: w, ph = line.split("\t"); lex.setdefault(w, ph.split())
    return lex


def base(word):
    for suf in ("ing", "ed", "es", "s", "d"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            yield word[:-len(suf)]
            if suf in ("ed", "d", "es", "s"): yield word[:-len(suf)] + "e"
    yield word


def inlist(word, lst): return any(b in lst for b in base(word))


def lexset(word, ph, i):
    """Lexical set of the vowel ph[i] in word."""
    v = ph[i]; nxt = ph[i+1] if i+1 < len(ph) else "#"
    if nxt in R and v in RSET:
        if inlist(word, CURE): return "CURE"
        if RSET[v] in ("NORTH", "FORCE"):
            if inlist(word, FORCE): return "FORCE"
            if inlist(word, NORTH): return "NORTH"
            return "NORTH/FORCE?"
        return RSET[v]
    if v == "ɚ": return "lettER"
    if v == "i" and i == len(ph)-1: return "happY"
    if v == "ə": return "commA/weak"
    if inlist(word, THOUGHT): return "THOUGHT"
    if inlist(word, CLOTH): return "CLOTH"
    if inlist(word, PALM): return "PALM"
    if inlist(word, BATH) and v in ("æ","ɑ","ɑː"): return "BATH"
    if v in ("ɑ","ɑː","ɒ","ɒː"): return "LOT" if inlist(word, LOT) or v in ("ɑ","ɑː") else "THOUGHT?"
    return SIMPLE.get(v, v)


def predict(ph, i, poly, final):
    d = INTRINSIC.get(ph[i], 90)
    coda = ph[i+1:]
    stop = next((j for j, p in enumerate(coda) if p in VOWELS), None)
    coda = coda[:stop] if stop is not None else coda
    if not coda: d *= 1.35
    elif any(c in VOICELESS for c in coda): d *= 0.62
    if poly: d *= 0.72
    if final: d *= 1.30
    return d


def main(path):
    lex = load()
    text = Path(path).read_text(encoding="utf-8")
    toks = re.findall(r"[a-z']+|[.,;:!?]", text.lower())
    words = [t for t in toks if re.match(r"[a-z']", t)]
    oov = sorted({w for w in words if w not in lex})
    present = set(words)
    print(f"{len(words)} words, {len(present)} distinct; OOV: {oov if oov else 'none'}\n")

    # ---- 1. lexical-set coverage
    tot, clean, usable, durs, ex = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(list), defaultdict(list)
    for k, w in enumerate(toks):
        ph = lex.get(w)
        if not ph or w in FUNCTION: continue
        final = k+1 < len(toks) and toks[k+1] in ".,;:!?"
        poly = sum(1 for p in ph if p in VOWELS) > 1
        for i, p in enumerate(ph):
            if p not in VOWELS or p == "ə": continue
            s = lexset(w, ph, i)
            tot[s] += 1
            prev = ph[i-1] if i else "#"; nxt = ph[i+1] if i+1 < len(ph) else "#"
            rset = s in ("NEAR","SQUARE","START","NORTH","FORCE","CURE","NURSE","lettER","PRICE+r","MOUTH+r")
            if not rset and (prev in BAD or nxt in BAD): continue
            d = predict(ph, i, poly, final)
            clean[s] += 1; durs[s].append(d)
            floor = 45 if s in ("happY","lettER") else 65 if s in ("KIT","FOOT","BATH","NEAR","NORTH","CURE") else 80
            if d >= floor:
                usable[s] += 1
                if len(ex[s]) < 6: ex[s].append(f"{w}({d:.0f})")
    order = ["KIT","DRESS","TRAP","LOT","CLOTH","THOUGHT","THOUGHT?","STRUT","FOOT","BATH","PALM","NURSE",
             "FLEECE","FACE","GOAT","GOOSE","PRICE","CHOICE","MOUTH","NEAR","SQUARE","START","NORTH","FORCE",
             "NORTH/FORCE?","CURE","happY","lettER"]
    print("1. LEXICAL SETS  (clean = no adjacent r/dark-l; usable = clean and predicted long enough)")
    print(f"   {'set':<10}{'total':>6}{'clean':>6}{'usable':>7}{'med ms':>8}   usable examples (predicted ms)")
    weak = []
    for s in order:
        if not tot[s]:
            if s not in ("THOUGHT?", "PALM", "NORTH/FORCE?"): weak.append(s)
            continue
        m = st.median(durs[s]) if durs[s] else 0
        need = 3 if s in ("NEAR","SQUARE","START","NORTH","FORCE","CURE","CHOICE","PALM","happY") else 6
        flag = "" if usable[s] >= need else "   <- WEAK"
        if flag and s not in ("THOUGHT?", "NORTH/FORCE?"): weak.append(s)
        print(f"   {s:<10}{tot[s]:>6}{clean[s]:>6}{usable[s]:>7}{m:>8.0f}   {', '.join(ex[s])}{flag}")
    print(f"   weak or missing: {weak if weak else 'none'}")

    # ---- 2. diagnostics
    print("\n2. ACCENT DIAGNOSTICS  (words present / listed)")
    for g, ws in DIAG.items():
        have = [w for w in ws if w in present]; miss = [w for w in ws if w not in present]
        n = sum(words.count(w) for w in have)
        flag = "" if len(have) >= 3 else "   <- THIN"
        print(f"   {g:<26}{len(have):>2}/{len(ws):<2} words, {n:>2} tokens   {' '.join(have)}{flag}")

    # ---- 3. flagships
    print("\n3. LEARNER FLAGSHIPS  (side A / side B words present)")
    for g, (a, b) in FLAGSHIP.items():
        ha = [w for w in a if w in present]; hb = [w for w in b if w in present]
        na = sum(words.count(w) for w in ha); nb = sum(words.count(w) for w in hb)
        flag = "" if len(ha) >= 4 and (not b or len(hb) >= 4) else "   <- THIN"
        print(f"   {g:<22}{len(ha):>2} words/{na:>2} tok  |  {len(hb):>2} words/{nb:>2} tok{flag}")

    # ---- words in the passage not in any table, with an open-back vowel: silent misclassification risk
    risky = sorted({w for w in present if w in lex and w not in FUNCTION
                    and any(p in ("ɑ","ɑː","ɒ","ɒː") for p in lex[w])
                    and not any(inlist(w, L) for L in (THOUGHT, CLOTH, LOT, PALM, BATH))
                    and not any(lex[w][i+1] in R for i, p in enumerate(lex[w][:-1]) if p in ("ɑ","ɑː","ɒ","ɒː"))})
    print(f"\n   open-back-vowel words not in any set list (classify by hand): {risky if risky else 'none'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT/"passage/passage3.txt")
