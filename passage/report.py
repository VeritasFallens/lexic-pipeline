#!/usr/bin/env python3
"""
Per-speaker report: the JSON contract (stage 9) plus a self-contained HTML rendering.

    micromamba run -n ssl python passage/report.py --tag admin \
        --passage passage/v3run/tokens.tsv --mono passage/v3run/tokens_mono_admin.tsv \
        --out passage/v3run/reports/admin

Inputs are score_passage3.py token tables (passage: one merged table; monologue optional),
the recording sidecars in data/collect/<tag>/ for metadata and channel, and the LibriSpeech
pool for reference. Output: <out>/report.json (the contract) and <out>/report.html.
Prose is templated from the numbers -- auditable, no model in the loop yet.

Schema 0.7 (TASKS 25): reference_groups rows carry distance_ci and feature_ci, 95 % bootstrap intervals (speaker's
tokens per set and the group's members resampled, seeded, BOOT_N draws); groups whose intervals overlap are shown
without an order between them. group_pool is the speaker's own group only with >= OWN_MIN (8) other members, else the
family (scope "family"; own_n = the own group's other members). 0.6: rhoticity term in the group distance.
"""
import argparse, csv, json, glob, html, os, statistics as st, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]   # the project tree, whatever it is called
FD = Path(os.environ.get("AC_FEATURES_DIR") or ROOT / "passage/v3run/speakers")   # features.json tables (= features.FD); override for scratch runs
sys.path.insert(0, str(ROOT/"passage"))
import place_sets as P
from separations import sep as mahal_sep, PAIRS as SEP_PAIRS

SETS = ["FLEECE","KIT","DRESS","TRAP","STRUT","LOT","THOUGHT","FOOT","GOOSE"]
EXPECT_TOWARD = {"spanish_l1": {"KIT":"FLEECE","FOOT":"GOOSE","STRUT":"TRAP","TRAP":"STRUT","DRESS":"KIT","LOT":"FOOT","THOUGHT":"FOOT"}}
SPANISH_VOWEL = {"KIT":"/i/","FOOT":"/u/","STRUT":"/a/","TRAP":"/a/","DRESS":"/e/","LOT":"/o/","THOUGHT":"/o/"}   # keyed by the English set that is displaced


def rows(p):
    return [r for r in csv.DictReader(open(p), delimiter="\t")
            if r["function"] != "True" and r["bad_ctx"] != "True" and r["gated_out"] != "True" and r.get("tracker_unstable") != "True" and r["f1"]]


def allrows(p): return list(csv.DictReader(open(p), delimiter="\t"))


def med(xs): return round(float(st.median(xs)), 0) if xs else None


WL = json.load(open(ROOT / "passage/wordlist.json")) if (ROOT / "passage/wordlist.json").exists() else None
WL_ROWS = ([r for pg in WL["pages"] for r in pg["rows"]] if WL and "pages" in WL else (WL or {}).get("rows", []))
WL_SET = {w["w"].lower(): w["set"] for r in WL_ROWS for w in r["words"] if w.get("w")}


def wordlist_from_features(feats, n_tokens):
    """The word-list card, read from the registry's *_list contrasts (same rules, same numbers)."""
    out = {}
    for name, f in feats.items():
        if f.get("source") != "wordlist" or f.get("kind") != "contrast": continue
        a, b = f["sets"]; k = f"{a}–{b}"
        if f["value"] is None: out[k] = dict(n=f["n"], verdict="insufficient"); continue
        out[k] = dict(n=f["n"], separation=round(f["value"], 2), centroid_gap=f.get("centroid_gap"), perm_p=f.get("p"), verdict=f["verdict"], hz=f.get("hz"), words=(f.get("evidence") or {}).get("words"))
    return dict(n_tokens=n_tokens, contrasts=out) if out else None


def build(tag, passage_tsv, mono_tsv, wordlist_tsv=None):
    R = rows(passage_tsv); A = allrows(passage_tsv)
    by = defaultdict(list)
    for r in R: by[r["set"]].append(r)
    meta = {}
    for j in sorted(glob.glob(str(ROOT/"data/collect"/tag/"*_passage*_*.json"))): meta = json.load(open(j))
    man = {r["file"]: r for r in csv.DictReader(open(ROOT/"data/collect/manifest.csv"))} if (ROOT/"data/collect/manifest.csv").exists() else {}
    chan = next((r for f, r in man.items() if f.startswith(tag + "/") and r["kind"].startswith("passage")), {})

    # ---- speaker system in own Lobanov space, placement vs pool
    cent, inv, _ = P.native_pool(); S = P.speaker(passage_tsv); rng = np.random.default_rng(0)
    _m, _sd = P.frame([(r["set"], (float(r["f1"]), float(r["f2"]))) for r in R]); _f0s = [float(r["f0"]) for r in R if r.get("f0")]   # the same frame as S (place_sets.NORM, TASKS 24)
    norm = dict(f1_mean=round(float(_m[0]), 1), f1_sd=round(float(_sd[0]), 1), f2_mean=round(float(_m[1]), 1), f2_sd=round(float(_sd[1]), 1),
                f0_median=round(float(np.median(_f0s))) if _f0s else None, n_tokens=len(R), **({} if P.NORM == "tokens" else dict(method=P.NORM)))   # z = (Hz - mean) / sd, the same Lobanov scaling as every set's z
    sets = {}
    for s in SETS:
        g = by.get(s, [])
        if len(g) < 4 or s not in S: sets[s] = dict(n=len(g)); continue
        X0 = S[s]
        # robust cleaning: a token more than 3.5 robust SDs (median / 1.4826*MAD) from the set's median in F1 or F2 is a
        # tracker miss that slipped every guard (e.g. FLEECE with "F2" 723 Hz), not a vowel; it must not stretch the ellipse
        med_ = np.median(X0, axis=0); mad = np.maximum(1.4826 * np.median(np.abs(X0 - med_), axis=0), 0.25)   # floor: a tight set must not reject normal variation
        keep = np.all(np.abs(X0 - med_) / mad <= 3.5, axis=1) if len(X0) >= 6 else np.ones(len(X0), bool)
        X = X0[keep]; n_out = int((~keep).sum()); mu = X.mean(0); d = P.maha(mu, cent[s], inv)
        bs = [P.maha(X[rng.integers(0, len(X), len(X))].mean(0), cent[s], inv) for _ in range(1000)]
        nearest = min((P.maha(mu, cent[c], inv), c) for c in cent)[1]
        dev = mu - cent[s]
        toward = sorted(((float(dev @ (cent[c]-cent[s]) / (np.linalg.norm(cent[c]-cent[s])**2)), c) for c in cent if c != s), reverse=True)[:2]
        sets[s] = dict(n=len(g), f1=med([float(r["f1"]) for r in g]), f2=med([float(r["f2"]) for r in g]), dur_ms=med([float(r["dur"]) for r in g]),
                       z=[round(float(mu[0]), 2), round(float(mu[1]), 2)], spread=[round(float(X[:, 0].std()), 2), round(float(X[:, 1].std()), 2)],
                       cov=[[round(float(c), 4) for c in row] for row in np.cov(X.T, bias=True)] if len(X) >= 3 else None,
                       dist=round(d, 2), ci=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
                       nearest=nearest, toward=[[round(f, 2), c] for f, c in toward], words=sorted({r["word"] for r in g})[:12], outliers=n_out,
                       tokens=[dict(i=k + 1, word=r["word"], utt=r.get("utt", ""), f1=round(float(r["f1"])), f2=round(float(r["f2"])), z=[round(float(X0[k][0]), 2), round(float(X0[k][1]), 2)], out=bool(not keep[k]))
                               for k, r in enumerate(g)])
    # ---- contrasts: from the feature registry (passage/features.py), the one place these are computed
    feats = json.load(open(FT))["features"] if (FT := FD / tag / "features.json").exists() else None
    if feats is None:
        import subprocess, sys as _sys
        subprocess.run([_sys.executable, str(ROOT / "passage/features.py"), tag], check=True, capture_output=True); feats = json.load(open(FT))["features"]
    contrasts = {}
    by_sets = {tuple(f["sets"]): f for f in feats.values() if f.get("kind") == "contrast" and f.get("source") == "passage" and f.get("sets") and not f.get("context")}
    passage_pairs = {tuple(f["sets"]): n for n, f in feats.items() if f.get("kind") == "contrast" and f.get("source") == "passage"}
    for a, b in SEP_PAIRS:
        f = feats.get({("LOT", "THOUGHT"): "cot_caught", ("KIT", "DRESS"): "kit_dress"}.get((a, b), f"{a.lower()}_{b.lower()}")) or by_sets[(a, b)]
        contrasts[f"{a}–{b}"] = dict(separation=f["value"], perm_p=f.get("p"), chance_median=f.get("chance"), verdict=f.get("verdict", "insufficient"), verdict_position=f.get("verdict_position", f.get("verdict")),
                                    separation3=f.get("value3"), perm_p3=f.get("p3"), carried_by=f.get("carried_by"), duration_note=f.get("duration_note"),
                                    native_median=f.get("native_median"), native_p10=f.get("native_p10"), native_percentile=f.get("native_percentile"),
                                    n=f["n"], cue_auc=f.get("cues") or {})
    # ---- diagnostics (within-speaker, Hz)
    def m(g, k): return med([float(r[k]) for r in g]) if g else None
    NASAL = {"n","m","ŋ","ɲ","mʲ","n̩","m̩"}; CORONAL = {"t","d","s","z","n","tʲ","dʲ","t̪","d̪","ʃ","ʒ","tʃ","dʒ","l"}
    def traj(s):
        g = [r for r in by.get(s, []) if r.get("f1_20") and r.get("f1_80")]
        return dict(n=len(g), dF1=med([float(r["f1_80"])-float(r["f1_20"]) for r in g]), dF2=med([float(r["f2_80"])-float(r["f2_20"]) for r in g])) if g else None
    aunt = [r for r in A if r["word"] == "aunt" and r["f1"] and r["gated_out"] != "True"]
    diag = dict(
        cot_caught=dict(LOT=[m(by["LOT"], "f1"), m(by["LOT"], "f2"), len(by["LOT"])], THOUGHT=[m(by["THOUGHT"], "f1"), m(by["THOUGHT"], "f2"), len(by["THOUGHT"])], separation=contrasts["LOT–THOUGHT"]["separation"], verdict=contrasts["LOT–THOUGHT"]["verdict"]),
        foot_strut=dict(FOOT=[m(by["FOOT"], "f1"), m(by["FOOT"], "f2"), len(by["FOOT"])], STRUT=[m(by["STRUT"], "f1"), m(by["STRUT"], "f2"), len(by["STRUT"])], separation=contrasts["FOOT–STRUT"]["separation"], verdict=contrasts["FOOT–STRUT"]["verdict"]),
        prenasal_trap=dict(prenasal=[m([r for r in by["TRAP"] if r["next"] in NASAL], "f1"), m([r for r in by["TRAP"] if r["next"] in NASAL], "f2"), len([r for r in by["TRAP"] if r["next"] in NASAL])],
                           elsewhere=[m([r for r in by["TRAP"] if r["next"] not in NASAL], "f1"), m([r for r in by["TRAP"] if r["next"] not in NASAL], "f2"), len([r for r in by["TRAP"] if r["next"] not in NASAL])]),
        pin_pen=dict(KIT_N=[m([r for r in by["KIT"] if r["next"] in NASAL], "f1"), len([r for r in by["KIT"] if r["next"] in NASAL])], DRESS_N=[m([r for r in by["DRESS"] if r["next"] in NASAL], "f1"), len([r for r in by["DRESS"] if r["next"] in NASAL])]),
        goose_f2=m(by["GOOSE"], "f2"), goose_after_coronal=m([r for r in by["GOOSE"] if r["prev"] in CORONAL], "f2"),
        face=traj("FACE"), goat=traj("GOAT"), price=traj("PRICE"), mouth=traj("MOUTH"),
        aunt=dict(f1=m(aunt, "f1"), f2=m(aunt, "f2"), n=len(aunt), trap_f2=m(by["TRAP"], "f2"), lot_f2=m(by["LOT"], "f2")))
    # ---- recording stats
    gated = [r for r in A if r["function"] != "True" and r["bad_ctx"] != "True"]
    rec = dict(passage=dict(vowel_tokens=len(A), content_tokens=len(gated), usable=len(R),
                            gate_pct=round(100*sum(r["gated_out"] == "True" for r in gated)/max(1, len(gated))),
                            tracker_pct=round(100*sum(r.get("tracker_unstable") == "True" for r in gated)/max(1, len(gated))),
                            seconds=round(float(meta.get("seconds", 0)))))
    mono = None
    if mono_tsv and Path(mono_tsv).exists():
        M = rows(mono_tsv); MA = allrows(mono_tsv); mb = defaultdict(list)
        for r in M: mb[r["set"]].append(r)
        Sm = P.speaker(mono_tsv)
        mono = dict(usable=len(M), vowel_tokens=len(MA),
                    sets={s: dict(n=len(mb[s]), f1=m(mb[s], "f1"), f2=m(mb[s], "f2"), dur_ms=m(mb[s], "dur")) for s in SETS if len(mb[s]) >= 3},
                    contrasts={f"{a}–{b}": round(float(mahal_sep(Sm.get(a, []), Sm.get(b, []))), 2) for a, b in SEP_PAIRS
                               if a in Sm and b in Sm and len(Sm[a]) >= 4 and len(Sm[b]) >= 4})
    groups = group_distances(tag, S, feats, passage_tsv)
    _reg = json.load(open(ROOT / "passage/v3run/speakers.json")).get(tag, {}) if (ROOT / "passage/v3run/speakers.json").exists() else {}
    rc = _reg.get("reading_check")
    # the group is the registry's (a reviewer's regroup must win over the sign-up's own label in the sidecar)
    group = _reg.get("group") or meta.get("group") or chan.get("group", "")
    gp = group_pool(tag, S, group)                       # the speaker's own group as a second reference, when it has >= 3 other members
    rhot = {k: {kk: feats[k].get(kk) for kk in ("value", "n", "verdict", "sets", "baseline")} for k in ("rhoticity_nurse", "rhoticity_start") if k in feats}
    wl_n = len([r for r in csv.DictReader(open(wordlist_tsv), delimiter="\t") if r.get("tracker_unstable") != "True" and r["f1"] and r["set"] not in ("happY", "lettER", "commA") and WL_SET.get(r["word"].lower())]) if wordlist_tsv and Path(wordlist_tsv).exists() else 0
    wordlist = wordlist_from_features(feats, wl_n) if wordlist_tsv and Path(wordlist_tsv).exists() else None
    return dict(schema="accent-coach-report/0.7", tag=tag, reading_check=rc, wordlist=wordlist, group=group, group_pool=gp, rhoticity=rhot, reference_groups=groups, frame=pool_frame(), norm=norm,
                speaker={k: meta.get(k, "") for k in ("sex","age_range","grew_up","lived_elsewhere","native_language","years_english","device_reported","ui_language")},
                channel=dict(browser=chan.get("browser", ""), snr_db=chan.get("snr_db"), usable_bw_hz=chan.get("usable_bw_hz"),
                             grade_vowel=chan.get("grade_vowel"), grade_fricative=chan.get("grade_fricative"), grade_amplitude=chan.get("grade_amplitude"),
                             agc_reported=meta.get("autoGainControl"), gain_db=meta.get("gain_db"), sample_rate=meta.get("sampleRate")),
                recordings=rec, monologue=mono, sets=sets, contrasts=contrasts, diagnostics=diag)


# ---------------------------------------------------------------- reference groups (provisional pools)
GROUP_LABELS = {"ga": "General American", "irish_dublin": "Irish English (Dublin)", "irish_limerick": "Irish English (Limerick)", "irish_other": "Irish English (other regions)", "irish_ulster": "Irish English (Ulster)",
                "english_other": "Other native English (British, Australian…)", "spanish_l1": "Spanish L1 learners", "other_l1": "Other-L1 learners"}


NOT_REFERENCE = {"open", "test"}                     # unreviewed sign-ups and test links never stand for an accent


def _members(tag):
    """(group, tag, registry entry) for every other reference speaker with tables on disk; admin folds into ga."""
    regp = ROOT / "passage/v3run/speakers.json"
    if not regp.exists(): return []
    out = []
    for t, v in json.load(open(regp)).items():
        if t == tag or v.get("group") in NOT_REFERENCE or not (ROOT / v["passage"]).exists(): continue
        out.append(("ga" if v["group"] == "admin" else v["group"], t, v))
    return out


def _feat_vals(members, name, field):
    vals = []
    for t, v in members:
        fp = FD / t / "features.json"
        if not fp.exists(): continue
        x = (json.load(open(fp))["features"].get(name) or {}).get(field)
        if x is not None: vals.append(-float(x) if name == "trap_nasal_split" else abs(float(x)) if name in ("face_glide", "goat_glide") else float(x))
    return vals


PROSE_LABELS = {"english_other": "British/Australian English", "spanish_l1": "Spanish-L1", "other_l1": "other-L1"}   # "the other X speakers here" must read as a phrase

# Group-relative sentences (with/near/apart, typical/unusual, "your answers place you with") rest on the speaker's own
# group only when it has >= OWN_MIN other members (TASKS 25; README principle 10: a median and MAD from 3-4 speakers is
# close to arbitrary). Below that the family stands in, named as such; below FAMILY_MIN in the family, no group sentence
# (the American reading pool only). A display rule: it withholds sentences, it changes no verdict (TASKS 26).
OWN_MIN, FAMILY_MIN = 8, 8         # family raised 3 -> 8 (2026-12-10, Alex): the family must meet the same bar, or 4 British/Australian speakers still set 'typical/unusual'
# families: {group: (member groups, prose label, card label)}. GA (admin folds in) and british/other English are their own
# family; the four Irish groups pool as "Irish". Learner groups have no family.
_IRISH = {"irish_dublin", "irish_limerick", "irish_other", "irish_ulster"}
FAMILY = {g: (_IRISH, "Irish", "Irish English (all regions)") for g in _IRISH}   # prose: "the other Irish speakers here"
FAMILY.update(ga=({"ga"}, None, None), english_other=({"english_other"}, None, None))   # None: the group's own labels

# diagnostics compared with the speaker's own group: feature name -> (features.json field, unit shown)
GROUP_FEATURES = {"trap_nasal_split": ("value", "Hz"), "goose_f2": ("value", "z"), "face_glide": ("dF2", "Hz"), "goat_glide": ("dF2", "Hz"), "rhoticity_nurse": ("value", "Hz")}
FLOOR = {"trap_nasal_split": 25.0, "goose_f2": 0.25, "face_glide": 40.0, "goat_glide": 40.0, "rhoticity_nurse": 150.0}   # a tight group must not call ordinary variation unusual


def group_pool(tag, S, group):
    """The speaker's own group as a reference, from its other members (>= OWN_MIN with tables; below that the family,
    scope 'family', with its own label; below FAMILY_MIN in the family, None). Per set: the median and robust
    spread of the members' set centroids (each in their own Lobanov space) and the speaker's distance from that median,
    called 'with' (< 0.5), 'near' (< 1.0) or 'apart'. Per diagnostic: the members' median and range from their
    features.json, with the GA pool's median beside it. Nasal split is stored as the raise in Hz (positive = raised
    before nasals), glides as |dF2|. own_n: the speaker's own group's other members, whatever the scope."""
    g = "ga" if group == "admin" else group
    M = _members(tag); ga = [(t, v) for gg, t, v in M if gg == "ga"]
    mem = [(t, v) for gg, t, v in M if gg == g]; own_n = len(mem)
    label = PROSE_LABELS.get(g, GROUP_LABELS.get(g, g)); card = GROUP_LABELS.get(g, g); scope = "group"
    if own_n < OWN_MIN:                                   # e.g. irish_limerick with three other members: compare with every Irish speaker instead
        fam = FAMILY.get(g)
        if fam is None: return None                       # learner groups: no family to fall back to
        mem = [(t, v) for gg, t, v in M if gg in fam[0]]
        if fam[1]: label, card, scope = fam[1], fam[2], "family"
    if len(mem) < FAMILY_MIN: return None
    out = dict(group=g, scope=scope, label=label, card_label=card, n=len(mem), own_n=own_n, sets={}, features={})
    spaces = [P.speaker(str(ROOT / v["passage"])) for t, v in mem]
    for st in SETS:
        theirs = np.array([sp[st].mean(0) for sp in spaces if st in sp and len(sp[st]) >= 4])
        mine = S.get(st)
        if len(theirs) < 3 or mine is None or len(mine) < 4: continue
        med_ = np.median(theirs, axis=0); spread = float(np.maximum(1.4826 * np.median(np.abs(theirs - med_), axis=0), 0.25).mean())
        d = float(np.linalg.norm(mine.mean(0) - med_))
        out["sets"][st] = dict(n=int(len(theirs)), median=[round(float(med_[0]), 2), round(float(med_[1]), 2)], spread=round(spread, 2), dist=round(d, 2),
                               verdict="with" if d < 0.5 else "near" if d < 1.0 else "apart")
    for name, (field, unit) in GROUP_FEATURES.items():
        v = _feat_vals(mem, name, field); gv = _feat_vals(ga, name, field)
        if len(v) >= 3:
            med_v = float(np.median(v)); mad_v = max(1.4826 * float(np.median(np.abs(np.array(v) - med_v))), FLOOR[name])
            out["features"][name] = dict(n=len(v), unit=unit, median=round(med_v, 1), lo=round(min(v), 1), hi=round(max(v), 1), mad=round(mad_v, 1),
                                         ga_median=round(float(np.median(gv)), 1) if len(gv) >= 3 else None)
    return out


def feature_placement(tag):
    """Distance from this speaker to each group on the feature matrix: passage features, standardised over the native
    speakers (median/MAD), mean |delta| to each group's centroid over its other members -- the G3 placement
    (passage/g3.py), which separated GA from other English 10/10 where set-centroid distance did not. {group: distance}."""
    fs = _feature_space(tag)
    if fs is None: return {}
    import g3
    d = g3.place(fs["Z"], fs["groups_i"], fs["i"], fs["feats"], min_n=2); d.pop("__self__", None)
    return {g: round(v, 2) for g, v in d.items()}


def _feature_space(tag):
    """The pooled-z feature matrix feature_placement() places in: Z (speakers x features), the native median/MAD it was
    standardised with, the feature columns used, and the speaker's row i. None when the speaker has no feature table."""
    import features as F, g3
    reg = json.load(open(ROOT / "passage/v3run/speakers.json")); rows = []
    for t, v in reg.items():
        fp = FD / t / "features.json"
        if not fp.exists() or (v.get("group") in NOT_REFERENCE and t != tag): continue
        f = json.load(open(fp))["features"]
        rows.append((t, "ga" if v["group"] == "admin" else v["group"], [f[n]["value"] if n in f and f[n]["value"] is not None else np.nan for n in F.FEATURES]))
    tags = [r[0] for r in rows]
    if tag not in tags: return None
    names = list(F.FEATURES); groups = [r[1] for r in rows]; X = np.array([r[2] for r in rows], float)
    native = [i for i, g in enumerate(groups) if g in g3.NATIVE_GROUPS]
    feats = [k for k, n in enumerate(names) if not n.endswith("_list") and np.isnan(X[native][:, k]).sum() <= 2]
    med = np.nanmedian(X[native], axis=0); mad = 1.4826 * np.nanmedian(np.abs(X[native] - med), axis=0)
    mad = np.where(np.isnan(mad) | (mad < 1e-9), np.nanstd(X[native], axis=0), mad); mad = np.where(mad < 1e-9, 1.0, mad)
    Z = (X - med) / mad; i = tags.index(tag)
    groups_i = [g if t != tag else "__self__" for t, g in zip(tags, groups)]     # the speaker never counts toward their own group's centroid
    return dict(Z=Z, med=med, mad=mad, feats=feats, names=names, i=i, groups_i=groups_i)


# ---------------------------------------------------------------- uncertainty on the group distances (TASKS 25)
BOOT_N, BOOT_SEED = 1000, 25     # draws; fixed seed so a rebuilt report is byte-identical


def _usable(r):
    """report.rows() / place_sets.speaker() / features.load_rows() filter for passage tokens."""
    return r["function"] != "True" and r["bad_ctx"] != "True" and r["gated_out"] != "True" and r.get("tracker_unstable") != "True" and bool(r["f1"])


def _token_draws(passage_tsv, rng, n):
    """n bootstrap copies of the speaker's passage table: every (set, usable) stratum resampled with replacement to its
    own size, so each set keeps its token count and the gated r-set tokens the rhoticity measure keeps stay in it."""
    A = allrows(passage_tsv); strata = defaultdict(list)
    for k, r in enumerate(A): strata[(r["set"], _usable(r))].append(k)
    keys = sorted(strata)
    for _ in range(n):
        yield [A[j] for key in keys for j in rng.choice(strata[key], len(strata[key]))]


def _draw_features(draw, names, cent, inv):
    """The passage features feature_placement() uses, recomputed from one resampled table. Label-shuffle p values are
    skipped (only 'value' enters the placement), so the shuffle is stubbed out for the call."""
    import features as F
    data = dict(passage=[r for r in draw if _usable(r)], passage_all=draw, pool=dict(cent=cent, inv=inv), natsep={})
    sp = F.Space(data["passage"]); real = F.shuffle_p; F.shuffle_p = lambda *a, **k: (float("nan"), float("nan"))
    try: return {n: F.FEATURES[n].compute(n, sp, data) for n in names}
    finally: F.shuffle_p = real


def _interval(xs):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    return [round(float(np.percentile(xs, 2.5)), 2), round(float(np.percentile(xs, 97.5)), 2)] if len(xs) >= 0.9 * BOOT_N else None


SMALL_GROUP = 3     # a group of one or two speakers has almost no speaker variation to resample: its interval is too narrow to compare

def top_set(groups, key="distance_ci", point="distance"):
    """(top, rest): the nearest group by `point` and every group whose 95 % interval overlaps the nearest's interval --
    they cannot be told apart from it, so no order is claimed among them -- and the rest, each clearly further than the
    nearest. Groups without an interval (or a nearest without one) count as overlapping: nothing is ranked on a missing
    interval. Overlapping intervals chain across a card, so a strict order is only ever claimed against the nearest.
    Groups under SMALL_GROUP speakers take no part (their intervals are too narrow): returned third, listed apart.
    Returns (top, rest, small)."""
    small = [g for g in groups if g.get("n_speakers", 0) < SMALL_GROUP]
    gs = sorted([g for g in groups if g.get(point) is not None and g not in small], key=lambda g: g[point])
    if not gs: return [], [], small
    c0 = gs[0].get(key)
    top = [g for g in gs if g is gs[0] or not c0 or not g.get(key) or g[key][0] <= c0[1]]
    return top, [g for g in gs if g not in top], small


RHOTIC_BAND = (250.0, 500.0)  # NURSE F3 drop in Hz: <= 250 non-rhotic, >= 500 rhotic (README; pool 2026-11-09: non-rhotic -190..+130, rhotic -520..-1210)
RHOTIC_UNITS = 2.0            # the full rhotic/non-rhotic gap in chart units: about one vowel moved to its neighbour's place and halfway on.
                              # One term among ten, weighted up because it is categorical. A judgment call. Drops beyond the band count
                              # the same, so depth differences among rhotic speakers (Ulster vs GA) do not reorder the rhotic groups.


def _rhotic_score(features, min_n=4):
    """0 (non-rhotic) .. 1 (rhotic) from a features.json 'features' dict's NURSE F3 drop; None on fewer than min_n NURSE tokens."""
    f = (features or {}).get("rhoticity_nurse") or {}
    if f.get("value") is None or (f.get("n") or [0])[0] < min_n: return None
    lo, hi = RHOTIC_BAND
    return float(min(1.0, max(0.0, (-float(f["value"]) - lo) / (hi - lo))))


def group_distances(tag, S, feats=None, passage_tsv=None):
    """Per group (other speakers only): the distance from this speaker to the group, in speaker-Lobanov units (the chart's).
    It is the mean of one term per shared vowel set (this speaker's set centroid to the group's mean centroid) plus one term
    for r after vowels: RHOTIC_UNITS * |this speaker's rhoticity score - the group's mean score|, when both sides have it.
    Set positions alone put a non-rhotic Sheffield speaker nearest the Irish groups (back GOOSE, narrow FACE/GOAT are
    Irish traits too); rhoticity is what separates those accents. The set-only figure stays as vowel_distance.
    feature_distance is the feature-space placement from feature_placement(). Sorted by distance.
    distance_ci / feature_ci (schema 0.7, TASKS 25): 95 % percentile intervals from BOOT_N paired bootstrap draws that
    resample both sides at once: the speaker's passage tokens within each set (the Lobanov frame, set centroids,
    rhoticity and the placement features recomputed from the draw, except the speaker's contrast separations, which
    stay fixed: see boot_vowel_and_features) and the group's members (speakers, with replacement). The native
    median/MAD that standardises the features stays fixed. A group of one or two members has
    almost no member variation to resample, so its interval is mostly the speaker's own token noise: too narrow."""
    regp = ROOT/"passage/v3run/speakers.json"
    if not regp.exists(): return []
    groups = defaultdict(list); labels = defaultdict(list)
    rhot = defaultdict(list)
    for g, t, v in _members(tag):
        groups[g].append(P.speaker(str(ROOT/v["passage"]))); labels[g].append(v["label"])
        fp = FD / t / "features.json"
        x = _rhotic_score(json.load(open(fp))["features"]) if fp.exists() else None
        rhot[g].append(x)                                  # one slot per member (None = no score), so members resample with their score
    mine_r = _rhotic_score(feats)
    fd = feature_placement(tag)
    # members' set centroids, (members x sets x 2) with NaN where a member has < 4 tokens in the set
    C = {g: np.array([_centroids(m) for m in members]) for g, members in groups.items()}
    R = {g: np.array([np.nan if x is None else x for x in xs]) for g, xs in rhot.items()}
    mine_c = _centroids(S)
    out = []
    for g, members in groups.items():
        label = GROUP_LABELS.get(g) or max(set(labels[g]), key=labels[g].count)
        d, dv, dr, ns = dist_draw(mine_c, mine_r, C[g], R[g])
        if d is None: continue
        out.append(dict(group=g, label=label, n_speakers=len(members), distance=round(d, 2), sets=ns,
                        vowel_distance=round(dv, 2), rhotic_gap=round(dr, 2) if dr is not None else None, feature_distance=fd.get(g)))
    if passage_tsv and out:
        boot_vowel_and_features(tag, passage_tsv, out, C, R)
    return sorted(out, key=lambda d: d["distance"])     # ordered by vowel positions + r; the feature distance (G3 placement) is shown beside it and will order the card once validated below the GA-vs-rest level


def boot_vowel_and_features(tag, passage_tsv, out, C, R):
    """Fill distance_ci and feature_ci on group_distances() rows (see there). One token draw per bootstrap step serves
    every group and both distances (paired), and the member draw is made per group."""
    rng = np.random.default_rng(BOOT_SEED)
    cent, inv, _ = P.native_pool(); fs = _feature_space(tag)
    import features as F, warnings
    fnames = [fs["names"][k] for k in fs["feats"]] if fs else []
    # The speaker's contrast separations stay at their full-sample values: a Mahalanobis separation on a resampled set
    # of 4-10 tokens is degenerate (duplicated tokens collapse the pooled covariance; foot_strut on 4 + 4 tokens reached
    # 17,000 z in a draw), so only the mean/median features (positions, glides, rhoticity, splits) are redrawn.
    redraw = [k for k, n in enumerate(fnames) if not isinstance(F.FEATURES[n], F.Contrast)]
    fidx = {}
    if fs:
        for g in {r["group"] for r in out}:
            fidx[g] = [j for j, gg in enumerate(fs["groups_i"]) if gg == g]
    bd = defaultdict(list); bf = defaultdict(list)
    for draw in _token_draws(passage_tsv, rng, BOOT_N):
        pts = [(r["set"], (float(r["f1"]), float(r["f2"]))) for r in draw if _usable(r)]
        Sx = P.lobanov(pts)
        mc = _centroids(Sx)
        fx = _draw_features(draw, sorted({fnames[k] for k in redraw} | {"rhoticity_nurse"}), cent, inv)
        mr = _rhotic_score(fx)
        if fs:
            z = fs["Z"][fs["i"], fs["feats"]].copy()
            for k in redraw:
                v = fx[fnames[k]]["value"]; z[k] = np.nan if v is None else (v - fs["med"][fs["feats"][k]]) / fs["mad"][fs["feats"][k]]
        for row in out:
            g = row["group"]; n = len(C[g]); j = rng.integers(0, n, n)
            d = dist_draw(mc, mr, C[g][j], R[g][j])[0]
            bd[g].append(d)
            if fs and row.get("feature_distance") is not None:
                idx = fidx[g]; jj = [idx[k] for k in rng.integers(0, len(idx), len(idx))]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)      # a feature no drawn member has: NaN, dropped below
                    mu = np.nanmean(fs["Z"][jj][:, fs["feats"]], axis=0)
                dd = np.abs(z - mu); dd = dd[~np.isnan(dd)]
                bf[g].append(float(dd.mean()) if len(dd) else None)
    for row in out:
        row["distance_ci"] = _interval(bd[row["group"]])
        if row.get("feature_distance") is not None: row["feature_ci"] = _interval(bf[row["group"]])


def _centroids(Sx):
    """A speaker's nine set centroids (9 x 2), NaN where the set has fewer than 4 tokens."""
    return np.array([Sx[st].mean(0) if st in Sx and len(Sx[st]) >= 4 else [np.nan, np.nan] for st in SETS])


def dist_draw(mine_c, mine_r_, Cg, Rg):
    """group_distances()' distance for one draw (same terms and rules), or None when fewer than five sets are shared."""
    has = ~np.isnan(Cg[:, :, 0]); per_set = []
    for k in range(len(SETS)):
        if np.isnan(mine_c[k, 0]) or not has[:, k].any(): continue
        per_set.append(float(np.linalg.norm(mine_c[k] - Cg[has[:, k], k].mean(0))))
    if len(per_set) < 5: return None, None, None, len(per_set)
    rr = Rg[~np.isnan(Rg)]
    dr = abs(mine_r_ - float(rr.mean())) if mine_r_ is not None and len(rr) else None
    return float(np.mean(per_set + ([RHOTIC_UNITS * dr] if dr is not None else []))), float(np.mean(per_set)), dr, len(per_set)


# ---------------------------------------------------------------- prose (templated, auditable)
def notes(rep):
    out, S, C, D = [], rep["sets"], rep["contrasts"], rep["diagnostics"]
    learner = is_learner(rep); spanish = is_spanish(rep)
    def name(s): return {"FLEECE":"the vowel of <i>see</i>","KIT":"the vowel of <i>sit</i>","DRESS":"the vowel of <i>bed</i>","TRAP":"the vowel of <i>cat</i>","STRUT":"the vowel of <i>cup</i>",
                         "LOT":"the vowel of <i>odd</i>","THOUGHT":"the vowel of <i>dawn</i>","FOOT":"the vowel of <i>good</i>","GOOSE":"the vowel of <i>food</i>"}[s]
    # placements: against the speaker's own group when it has >= 3 other members, and against the American reading pool
    GP = rep.get("group_pool") or {}; gl = GP.get("label", ""); GS = GP.get("sets") or {}; GF = GP.get("features") or {}
    def gctx(name, mine, fmt="{:.0f}"):
        """' (others in your group: median M, range A–B, n = N; American median G)' for a diagnostic the group pool has."""
        f = GF.get(name)
        if not f or mine is None: return ""
        ga_ = f" American median {fmt.format(f['ga_median'])}" if f.get("ga_median") is not None else ""
        return f" <small>(the {f['n']} other {gl} speakers here: median {fmt.format(f['median'])} {f['unit']}, range {fmt.format(f['lo'])}–{fmt.format(f['hi'])};{ga_})</small>"
    def gplace(name):
        f = GF.get(name); return None if not f else f
    for s, v in S.items():
        if v.get("dist") is None: continue
        g = GS.get(s)
        gtxt = "" if not g else {"with": f" Among the {GP['n']} other {gl} speakers here it sits with the group ({g['dist']} units from their median position).",
                                 "near": f" It is near the other {gl} speakers' position ({g['dist']} units from their median).",
                                 "apart": f" It also sits apart from the other {gl} speakers here ({g['dist']} units from their median)."}[g["verdict"]]
        if v["dist"] < 0.75: out.append(f"<b>{s}</b> ({name(s)}) sits where the American reading pool puts it.{gtxt}")
        else:
            f, c = v["toward"][0]
            where = f"{min(100, round(100*f))}% of the way toward <b>{c}</b> ({name(c)})" if f > 0.25 else "away from every neighbouring vowel"
            extra = f" — the Spanish {SPANISH_VOWEL[s]} showing through" if spanish and s in SPANISH_VOWEL and f > 0.4 else ""
            out.append(f"<b>{s}</b> ({name(s)}) is displaced {v['dist']} standard deviations from the American reading pool's position, {where}{extra}. "
                       f"Confidence interval {v['ci'][0]}–{v['ci'][1]} on {v['n']} tokens.{gtxt}")
    # contrasts
    for k in ("KIT–FLEECE", "TRAP–STRUT", "FOOT–GOOSE", "DRESS–TRAP"):
        c = C.get(k, {})
        if c.get("separation") is None: continue
        if c.get("native_percentile") is not None:
            if c["native_percentile"] < 10: out.append(f"The <b>{k}</b> contrast is weaker than in 90% of the American reading pool (separation {c['separation']} vs their median {c['native_median']}): these two vowels overlap in your speech.")
            elif c["native_percentile"] > 90: out.append(f"The <b>{k}</b> contrast is larger than in 90% of the American reading pool ({c['separation']} vs {c['native_median']}).")
            else: out.append(f"The <b>{k}</b> contrast is in the American reading pool's range ({c['separation']}; their median {c['native_median']}).")
        elif k == "FOOT–GOOSE": out.append(f"<b>FOOT–GOOSE</b> separation {c['separation']} (no pool reference yet for this pair; a native speaker in this set measured 2.0–3.3).")
    # native-accent diagnostics
    cc = D["cot_caught"]
    if cc["LOT"][2] >= 4 and cc["THOUGHT"][2] >= 4 and cc["separation"] is not None:
        sep_, vd, pp = cc["separation"], cc["verdict"], C["LOT–THOUGHT"]["perm_p"]
        if vd == "merged": out.append(f"<i>cot</i> and <i>caught</i>: one vowel for you (separation {sep_}, no better than shuffled labels, p = {pp})" + (" — both on the Spanish /o/." if learner else " — the merger typical of the western US and Canada."))
        elif vd == "borderline": out.append(f"<i>cot</i> and <i>caught</i>: close in quality (separation {sep_}, p = {pp} against shuffled labels); if you keep them apart it may be by length, which this measure does not see.")
        elif vd == "distinct": out.append(f"<i>cot</i> and <i>caught</i>: two distinct vowels (separation {sep_}, p = {pp} against shuffled labels).")
        else: out.append(f"<i>cot</i> and <i>caught</i>: only {cc['LOT'][2]} / {cc['THOUGHT'][2]} clean tokens — separation {sep_} is not distinguishable from shuffled labels (p = {pp}, chance median {C['LOT–THOUGHT']['chance_median']}); undetermined.")
    if C.get("LOT–THOUGHT", {}).get("duration_note"): out.append(f"<i>cot</i> / <i>caught</i>: {C['LOT–THOUGHT']['duration_note']}.")
    # the word list is the controlled instrument for cot/caught and put/putt: where it has a verdict and disagrees with the passage, it stands
    wlc = (rep.get("wordlist") or {}).get("contrasts") or {}
    def conflict(pair, w1, w2):
        w = wlc.get(pair); pv = C.get(pair, {}).get("verdict")
        if w and w.get("verdict") not in (None, "insufficient") and pv and w["verdict"] != pv:
            out.append(f"<i>{w1}</i> / <i>{w2}</i>: the word list (controlled tokens, {w['n'][0]} + {w['n'][1]} words) says <b>{w['verdict']}</b> (separation {w.get('separation')}, p = {w.get('perm_p')}) where the passage says {pv}. The list is the better instrument for this pair; its verdict stands.")
    conflict("LOT–THOUGHT", "cot", "caught")
    fs = D["foot_strut"]
    if fs["FOOT"][2] >= 4 and fs["STRUT"][2] >= 4 and fs["separation"] is not None:
        out.append(f"<i>put</i> and <i>putt</i>: separation {fs['separation']}, p = {C['FOOT–STRUT']['perm_p']} against shuffled labels" + {"merged": " — one vowel; either a Northern-England-type merger or a rounded, raised STRUT.", "borderline": " — acoustically close.", "distinct": " — clearly distinct.", "insufficient": " — too few clean tokens to decide."}[fs["verdict"]])
    conflict("FOOT–STRUT", "put", "putt")
    ga = rep.get("group") in ("ga", "admin")        # admin folds into GA for pools, so for wording too; regional glosses name a region only for speakers placed in it (log 2026-11-01: an Irish report read "American pre-nasal tensing")
    pn = D["prenasal_trap"]
    if pn["prenasal"][2] >= 3 and pn["elsewhere"][2] >= 3 and pn["prenasal"][0] is not None:
        d = pn["elsewhere"][0] - pn["prenasal"][0]
        out.append(f"The <i>cat</i> vowel before nasals (<i>man, hand</i>) is {'raised by ' + str(round(d)) + ' Hz' + (' — the American pre-nasal tensing' if ga else ' — a pre-nasal split (best known from North America; no regional reading is made from it here)') if d > 50 else 'not raised — no pre-nasal split'}." + gctx("trap_nasal_split", d))
    pp = D["pin_pen"]
    if pp["KIT_N"][1] >= 3 and pp["DRESS_N"][1] >= 3 and pp["KIT_N"][0] is not None:
        gap = pp["DRESS_N"][0] - pp["KIT_N"][0]
        out.append(f"<i>pin</i> and <i>pen</i>: " + (("merged or nearly so (F1 gap under 30 Hz) — the Southern US pattern." if ga else "merged or nearly so (F1 gap under 30 Hz).") if gap < 30 else f"distinct (F1 gap {round(gap)} Hz)."))
    if D["goose_f2"]: out.append(f"GOOSE (<i>food, two</i>) F2 {round(D['goose_f2'])} Hz: {('fronted — the young-American / Southern-English pattern' if ga else 'fronted (GOOSE fronting; found in Ireland, Southern England and much of North America)') if D['goose_f2'] > 1350 else 'back — conservative'}." + (gctx("goose_f2", S["GOOSE"]["z"][1], "{:+.2f}") if S.get("GOOSE", {}).get("z") else ""))
    for s in ("face", "goat"):
        tr = D[s]
        if tr and tr["n"] >= 5: out.append(f"{s.upper()} (<i>{'day, name' if s=='face' else 'go, boat'}</i>) moves {abs(round(tr['dF2']))} Hz in F2 from a fifth to four-fifths of the way through the vowel — {'a clear glide' if abs(tr['dF2']) > 150 else 'little movement at the midpoints (how much glide counts as a diphthong is being calibrated against the reference pools)'}." + gctx(s + "_glide", abs(tr["dF2"])))
    rh = (rep.get("rhoticity") or {}).get("rhoticity_nurse")
    if rh and rh.get("value") is not None and rh.get("verdict"):
        out.append(f"<i>r</i> after a vowel (<i>nurse</i>): F3 at the vowel's midpoint sits {abs(round(rh['value']))} Hz {'below' if rh['value'] < 0 else 'above'} your plain-vowel F3 on {rh['n'][0]} tokens — <b>{rh['verdict']}</b> (rhotic speakers drop 500–1100 Hz; non-rhotic 0–250)." + gctx("rhoticity_nurse", rh["value"]))
    au = D["aunt"]
    if au["n"] and au["f2"] and au["trap_f2"] and au["lot_f2"]:
        out.append(f"<i>aunt</i> rhymes with " + ("<i>ant</i>" if abs(au["f2"]-au["trap_f2"]) < abs(au["f2"]-au["lot_f2"]) else "<i>want</i> (the PALM vowel — 'ahnt')") + ".")
    if rep["monologue"] and rep["monologue"]["contrasts"]:
        mc = rep["monologue"]["contrasts"]; pc = {k: v["separation"] for k, v in C.items()}
        drops = [k for k in mc if pc.get(k) and mc[k] < 0.7*pc[k]]
        if drops: out.append("In free speech your contrasts " + ", ".join(f"<b>{k}</b>" for k in drops) + " were smaller than when reading — normal: everyone's vowels move toward the centre in casual speech.")
    return out


SIMPLE = {
 "en": dict(legend_you="your vowels (centre and one standard deviation of your tokens, tilted with the cloud)", legend_pool="American reading pool, LibriSpeech (average position)", legend_frame="the space native vowel categories occupy", legend_merge="two sets that share one vowel in your speech", legend_border="two sets we cannot yet tell apart in your speech", title="Your vowels", tech="Technical details", simple="Simple view", chart_h="Your vowel space",
            chart_p="Blue: where each of your vowel sets sits, and how much it varies. Grey: where the American reading pool (LibriSpeech) puts the same sets. Left is front, right is back, top is high.",
            land_h="Where your vowels land", ontarget="right where the American reading pool puts it", toward="closer to {X} than the American reading pool has it — about {P}% of the way there",
            g_with="sits with the other {G} speakers here", g_near="near the other {G} speakers here", g_apart="apart from the other {G} speakers here", g_vs="American pool: {A}", ontarget_s="same position", toward_s="closer to {X}, {P}% of the way",
            g_typical=" As most {G} speakers here do.", g_unusual=" Unusual among the {G} speakers here.", g_r_weaker=" The r-colouring is weaker than most {G} speakers' here.", g_r_stronger=" The r-colouring is stronger than most {G} speakers' here.",
            f_rhotic="You pronounce <i>r</i> after vowels (<i>nurse, car</i>) — a rhotic accent, as in Ireland, Scotland and North America.", f_nonrhotic="You do not pronounce <i>r</i> after vowels (<i>nurse, car</i>) — a non-rhotic accent, as in most of England, Wales and Australia.", f_rhotic_mid="Your <i>r</i> after vowels is weak — between rhotic and non-rhotic.",
            f_cc_conflict="On the word list, the better test for this pair, <i>cot</i> and <i>caught</i> come out as {L}; the story reading suggested {P}. The word list stands.", f_fs_conflict="On the word list, <i>put</i> and <i>putt</i> come out as {L}; the story reading suggested {P}. The word list stands.",
            v_merged="one vowel", v_distinct="two clearly different vowels", v_borderline="two close vowels", v_insufficient="no clear answer",
            groups_feat="by features", groups_cent="by vowel positions and r",
            few="too few clear examples to say", notice_h="What we noticed", groups_h="Reference groups",
            groups_p="Distance from your vowel system to each group's; smaller is closer. The first number is by where your vowels sit on the chart, plus whether you pronounce <i>r</i> after vowels; the second places you by the measured accent features (contrasts, positions, glides, r after vowels), which is still being validated. Groups with fewer than three speakers are one or two individuals, not an accent — read those rows as hints.", provisional="provisional",
            groups_none="Reference groups are still being built. This section fills in as more people record.", groups_mine="Your answers place you with {G}: {N} other speakers so far.", groups_nomine="Too few other speakers from your background yet for a group comparison (it needs 8) — your chart is compared with the American reading pool.", groups_nearer="Only groups with three or more speakers are ranked. {N} smaller group(s) are actually nearer to you ({G}); they will appear here once they have enough speakers.",
            groups_mine_fam="Your answers place you with {G}. With only {M} other speakers from that group so far, your vowels are compared with all {N} other {F} speakers here.",
            groups_top_tie="Nearest to you, and not yet told apart from each other: their distances overlap within the measurement's uncertainty, so they are listed by name, not ranked.", groups_top_one="Nearest to you, clearly ahead of the rest:",
            groups_rest="Further from you than the nearest group above, by more than the measurement's uncertainty (listed by name, not ranked):", groups_small="Too few speakers so far to compare (one or two people, not an accent):", groups_tie_all="None of these groups can be told apart yet: the distances overlap within the measurement's uncertainty, so they are listed by name, not ranked.",
            speakers="speakers", speaker1="speaker", style_h="Reading vs talking", caveat="This is an exploratory research analysis, not an assessment. It is automatic and some of it will be wrong. Nothing here judges individual words.",
            sets={"FLEECE":"see","KIT":"sit","DRESS":"bed","TRAP":"cat","STRUT":"cup","LOT":"odd","THOUGHT":"dawn","FOOT":"good","GOOSE":"food"},
            f_cc_merged="You say <i>cot</i> and <i>caught</i> with the same vowel — common in the western US, Canada, and much of Ireland.",
            f_cc_distinct="You keep <i>cot</i> and <i>caught</i> apart.",
            f_cc_close="Your <i>cot</i> and <i>caught</i> vowels are close in quality; if you keep them apart it is probably by length, which this chart does not show.",
            f_cc_merged_l2="You say <i>cot</i> and <i>caught</i> with one vowel — both land on the Spanish /o/.", f_cc_merged_l2g="You say <i>cot</i> and <i>caught</i> with one vowel — many learners map both onto one back vowel; many native speakers do the same.",
            learner_h_g="For learners", learner_p_g="Where one of your vowels sits toward a neighbouring English vowel, that is usually a category from your first language showing through. The passage measures where each vowel lands, not how it sounds to a listener.",
            f_cc_unsure="Whether you keep <i>cot</i> and <i>caught</i> apart we cannot tell yet: the passage gave too few clean examples. A short word list would settle it.",
            f_fs_unsure="Whether <i>put</i> and <i>putt</i> share a vowel for you we cannot tell yet — too few clean examples.",
            f_fs_close="<i>Put</i> and <i>putt</i> are close in your speech — either they share a vowel (Northern England) or your <i>cup</i> vowel is high and rounded (Dublin).",
            f_fs_distinct="<i>Put</i> and <i>putt</i> are clearly different vowels for you.",
            f_pren="Your <i>cat</i> vowel rises before <i>n</i> and <i>m</i> (<i>man, hand</i>) — a widespread American pattern.",
            f_pren_no="Your <i>cat</i> vowel stays put before <i>n</i> and <i>m</i> — no American-style raising.",
            f_pren_n="Your <i>cat</i> vowel rises before <i>n</i> and <i>m</i> (<i>man, hand</i>) — a pre-nasal split, best known from North America.",
            f_pren_no_n="Your <i>cat</i> vowel stays put before <i>n</i> and <i>m</i>.",
            f_pinpen="<i>Pin</i> and <i>pen</i> sound alike for you — a Southern US pattern.",
            f_pinpen_n="<i>Pin</i> and <i>pen</i> sound alike for you — best known as a Southern US feature.",
            f_goose_front="Your <i>food</i> vowel is fronted — typical of younger Americans and Southern England.",
            f_goose_front_n="Your <i>food</i> vowel is fronted — found in Ireland, Southern England and among younger Americans.",
            f_goose_back="Your <i>food</i> vowel is fully back — the conservative pattern, common in Ireland and Scotland.",
            f_face_flat="Your <i>day</i> vowel barely glides — as in Northern England, Scotland, much of Ireland and the Upper Midwest.",
            f_goat_flat="Your <i>go</i> vowel barely glides — as in Northern England, Scotland and much of Ireland.",
            f_aunt_ant="Your <i>aunt</i> rhymes with <i>ant</i>.", f_aunt_want="Your <i>aunt</i> rhymes with <i>want</i>.",
            f_talk="When talking freely, your vowels move toward the centre and contrasts shrink — this happens to everyone.", f_leftout="Part {P} of the story was left out of the analysis: the recording did not match that part's text (often a part recorded twice). You can re-record it from your link.", f_bylength="Your <b>{K}</b> vowels sit in almost the same place but differ clearly in length — a distinction carried by duration rather than by position, which the chart cannot show.", wl_h="Word list", wl_p="Short words read as a list, five or so of each kind. These pin down the pairs the story could not. Verdicts here come from a label-shuffle test on the word list alone.", wl_distinct="two different vowels", wl_merged="one vowel", wl_borderline="close — not clearly apart", wl_insufficient="too few clear tokens",
            learner_h="For Spanish speakers", learner_p="Where a vowel sits toward a Spanish one, that is the Spanish vowel category showing through. The pairs below are the ones English keeps apart and Spanish does not."),
 "es": dict(legend_you="tus vocales (centro y una desviación típica de tus tokens, inclinada según la nube)", legend_pool="grupo americano de lectura, LibriSpeech (posición media)", legend_frame="el espacio que ocupan las categorías vocálicas nativas", legend_merge="dos grupos que comparten una sola vocal en tu habla", legend_border="dos grupos que aún no podemos distinguir en tu habla", title="Tus vocales", tech="Detalles técnicos", simple="Vista sencilla", chart_h="Tu espacio vocálico",
            chart_p="Azul: dónde se sitúa cada uno de tus grupos de vocales y cuánto varía. Gris: dónde los sitúa el grupo americano de lectura (LibriSpeech). Izquierda es anterior, derecha posterior, arriba cerrada.",
            land_h="Dónde caen tus vocales", ontarget="justo donde la sitúa el grupo americano de lectura", toward="más cerca de {X} que en el grupo americano de lectura — a un {P}% del camino",
            g_with="se sitúa con los demás hablantes {G} de aquí", g_near="cerca de los demás hablantes {G} de aquí", g_apart="lejos de los demás hablantes {G} de aquí", g_vs="grupo americano: {A}", ontarget_s="misma posición", toward_s="más cerca de {X}, un {P}% del camino",
            g_typical=" Como la mayoría de los hablantes {G} de aquí.", g_unusual=" Poco habitual entre los hablantes {G} de aquí.", g_r_weaker=" La r se nota menos que en la mayoría de los hablantes {G} de aquí.", g_r_stronger=" La r se nota más que en la mayoría de los hablantes {G} de aquí.",
            f_rhotic="Pronuncias la <i>r</i> tras vocal (<i>nurse, car</i>) — un acento rótico, como en Irlanda, Escocia y Norteamérica.", f_nonrhotic="No pronuncias la <i>r</i> tras vocal (<i>nurse, car</i>) — un acento no rótico, como en casi toda Inglaterra, Gales y Australia.", f_rhotic_mid="Tu <i>r</i> tras vocal es débil — entre rótico y no rótico.",
            f_cc_conflict="En la lista de palabras, la mejor prueba para este par, <i>cot</i> y <i>caught</i> salen como {L}; la lectura del cuento sugería {P}. Vale la lista.", f_fs_conflict="En la lista de palabras, <i>put</i> y <i>putt</i> salen como {L}; la lectura del cuento sugería {P}. Vale la lista.",
            v_merged="una sola vocal", v_distinct="dos vocales claramente distintas", v_borderline="dos vocales cercanas", v_insufficient="una respuesta poco clara",
            groups_feat="por rasgos", groups_cent="por posición de las vocales y la r",
            few="pocos ejemplos claros para decirlo", notice_h="Lo que hemos notado", groups_h="Grupos de referencia",
            groups_p="Distancia entre tu sistema vocálico y el de cada grupo; menor es más cercano. El primer número es por dónde caen tus vocales en el gráfico, más si pronuncias la <i>r</i> tras vocal; el segundo te sitúa por los rasgos medidos del acento (contrastes, posiciones, deslizamientos, la r tras vocal), que aún está en validación. Los grupos con menos de tres hablantes son una o dos personas, no un acento: lee esas filas como indicios.", provisional="provisional",
            groups_none="Los grupos de referencia aún se están formando. Esta sección se irá completando a medida que grabe más gente.", groups_mine="Tus respuestas te sitúan con {G}: {N} hablantes más hasta ahora.", groups_nomine="Todavía hay pocos hablantes de tu origen para comparar con un grupo (hacen falta 8) — tu gráfico se compara con el grupo americano de lectura.", groups_nearer="Solo se clasifican los grupos con tres o más hablantes. {N} grupo(s) más pequeño(s) están en realidad más cerca de ti ({G}); aparecerán aquí cuando tengan suficientes hablantes.",
            groups_mine_fam="Tus respuestas te sitúan con {G}. Como de ese grupo solo hay {M} hablantes más por ahora, tus vocales se comparan con los {N} hablantes {F} de aquí.",
            groups_top_tie="Los más cercanos a ti, que aún no se pueden distinguir entre sí: sus distancias se solapan dentro de la incertidumbre de la medida, así que van por orden alfabético, sin clasificar.", groups_top_one="El más cercano a ti, claramente por delante del resto:",
            groups_rest="Más lejos de ti que el grupo más cercano de arriba, por encima de la incertidumbre de la medida (por orden alfabético, sin clasificar):", groups_small="Aún hay muy pocos hablantes para comparar (una o dos personas, no un acento):", groups_tie_all="Todavía no se puede distinguir ninguno de estos grupos: las distancias se solapan dentro de la incertidumbre de la medida, así que van por orden alfabético, sin clasificar.",
            speakers="hablantes", speaker1="hablante", style_h="Leer frente a hablar", caveat="Este es un análisis exploratorio de investigación, no una evaluación. Es automático y parte de él estará mal. Nada de esto juzga palabras concretas.",
            sets={"FLEECE":"see","KIT":"sit","DRESS":"bed","TRAP":"cat","STRUT":"cup","LOT":"odd","THOUGHT":"dawn","FOOT":"good","GOOSE":"food"},
            f_cc_merged="Pronuncias <i>cot</i> y <i>caught</i> con la misma vocal — habitual en el oeste de EE. UU., Canadá y gran parte de Irlanda.",
            f_cc_distinct="Distingues <i>cot</i> y <i>caught</i>.",
            f_cc_close="Tus vocales de <i>cot</i> y <i>caught</i> están cerca en calidad; si las distingues, probablemente sea por duración, que este gráfico no muestra.",
            f_cc_merged_l2="Pronuncias <i>cot</i> y <i>caught</i> con una sola vocal — las dos caen en la /o/ del español.", f_cc_merged_l2g="Pronuncias <i>cot</i> y <i>caught</i> con una sola vocal — muchos estudiantes llevan las dos a una misma vocal posterior; muchos nativos también.",
            learner_h_g="Para estudiantes", learner_p_g="Cuando una de tus vocales se acerca a una vocal inglesa vecina, suele ser una categoría de tu primera lengua la que asoma. El texto mide dónde cae cada vocal, no cómo suena a un oyente.",
            f_cc_unsure="Todavía no podemos decir si distingues <i>cot</i> y <i>caught</i>: el texto dio pocos ejemplos limpios. Una lista corta de palabras lo resolvería.",
            f_fs_unsure="Todavía no podemos decir si <i>put</i> y <i>putt</i> comparten vocal en tu habla — pocos ejemplos limpios.",
            f_fs_close="<i>Put</i> y <i>putt</i> están cerca en tu habla — o comparten vocal (norte de Inglaterra) o tu vocal de <i>cup</i> es alta y redondeada (Dublín).",
            f_fs_distinct="<i>Put</i> y <i>putt</i> son vocales claramente distintas para ti.",
            f_pren="Tu vocal de <i>cat</i> sube ante <i>n</i> y <i>m</i> (<i>man, hand</i>) — un patrón americano muy extendido.",
            f_pren_no="Tu vocal de <i>cat</i> no cambia ante <i>n</i> y <i>m</i>.",
            f_pren_n="Tu vocal de <i>cat</i> sube ante <i>n</i> y <i>m</i> (<i>man, hand</i>) — una división prenasal, conocida sobre todo en Norteamérica.",
            f_pren_no_n="Tu vocal de <i>cat</i> no cambia ante <i>n</i> y <i>m</i>.",
            f_pinpen="<i>Pin</i> y <i>pen</i> suenan igual en tu habla — un patrón del sur de EE. UU.",
            f_pinpen_n="<i>Pin</i> y <i>pen</i> suenan igual en tu habla — un rasgo conocido sobre todo en el sur de EE. UU.",
            f_goose_front="Tu vocal de <i>food</i> es anterior — típico de los americanos jóvenes y del sur de Inglaterra.",
            f_goose_front_n="Tu vocal de <i>food</i> es anterior — se da en Irlanda, el sur de Inglaterra y entre los americanos jóvenes.",
            f_goose_back="Tu vocal de <i>food</i> es totalmente posterior — el patrón conservador, habitual en Irlanda y Escocia.",
            f_face_flat="Tu vocal de <i>day</i> apenas se desliza — como en el norte de Inglaterra, Escocia, gran parte de Irlanda y el Medio Oeste alto de EE. UU.",
            f_goat_flat="Tu vocal de <i>go</i> apenas se desliza — como en el norte de Inglaterra, Escocia y gran parte de Irlanda.",
            f_aunt_ant="Tu <i>aunt</i> rima con <i>ant</i>.", f_aunt_want="Tu <i>aunt</i> rima con <i>want</i>.",
            f_talk="Al hablar libremente, tus vocales se acercan al centro y los contrastes se reducen — le pasa a todo el mundo.", f_leftout="La parte {P} del cuento se dejó fuera del análisis: la grabación no coincidía con el texto de esa parte (a menudo una parte grabada dos veces). Puedes volver a grabarla desde tu enlace.", f_bylength="Tus vocales de <b>{K}</b> caen casi en el mismo sitio pero se distinguen claramente por duración — una distinción que lleva la longitud y no la posición, y que el gráfico no puede mostrar.", wl_h="Lista de palabras", wl_p="Palabras cortas leídas como lista, unas cinco de cada tipo. Fijan los pares que el cuento no podía. Los veredictos salen de una prueba de barajado de etiquetas sobre la lista sola.", wl_distinct="dos vocales distintas", wl_merged="una sola vocal", wl_borderline="cercanas — no claramente separadas", wl_insufficient="pocos tokens claros",
            learner_h="Para hablantes de español", learner_p="Cuando una vocal se sitúa hacia una vocal española, es la categoría del español la que asoma. Los pares de abajo son los que el inglés distingue y el español no."),
}


def simple_view(rep, L):
    T = SIMPLE[L]; S, C, D = rep["sets"], rep["contrasts"], rep["diagnostics"]
    learner = is_learner(rep); spanish = is_spanish(rep)
    GP = rep.get("group_pool") or {}; gl = GP.get("label", ""); GS = GP.get("sets") or {}; GF = GP.get("features") or {}
    if L == "es": gl = {"Irish": "irlandeses"}.get(gl, gl) if GP.get("scope") == "family" else f"de {gl}"   # "hablantes irlandeses" / "hablantes de Irish English (Limerick)"
    def gtag(name, mine):
        """' As most X speakers here do.' / ' Unusual among the X speakers here.' from the group's range, or nothing."""
        f = GF.get(name)
        if not f or mine is None: return ""
        if abs(mine - f["median"]) <= 2 * f["mad"]: return T["g_typical"].format(G=gl)
        if name == "rhoticity_nurse":   # the drop is negative; "unusual" here is how deep the r-colouring is, never whether there is one
            return (T["g_r_weaker"] if mine > f["median"] else T["g_r_stronger"]).format(G=gl)
        return T["g_unusual"].format(G=gl)
    land = []
    for st, v in S.items():
        w = T["sets"][st]
        if v.get("dist") is None: land.append(f"<li><b>{st}</b> <small>(<i>{w}</i>)</small> — {T['few']}</li>"); continue
        f, c = v["toward"][0] if v.get("toward") else (0, None)
        shifted = v["dist"] >= 0.75 and f > 0.25
        pct = min(100, round(100*max(f, 0)))
        am = T["toward"].format(X=f"<b>{c}</b> <small>(<i>{T['sets'].get(c, c)}</i>)</small>", P=pct) if shifted else T["ontarget"]
        am_s = T["toward_s"].format(X=f"{c} (<i>{T['sets'].get(c, c)}</i>)", P=pct) if shifted else T["ontarget_s"]
        g = GS.get(st)
        if g: land.append(f"<li><b>{st}</b> <small>(<i>{w}</i>)</small> — {T['g_' + g['verdict']].format(G=gl)} <small>({T['g_vs'].format(A=am_s)})</small></li>")
        else: land.append(f"<li><b>{st}</b> <small>(<i>{w}</i>)</small> — {am}</li>")
    feats = []
    wlc = (rep.get("wordlist") or {}).get("contrasts") or {}
    def listed(pair, passage_verdict):
        """The word list's verdict for a pair when it has one that differs from the passage's, else None."""
        w = wlc.get(pair); return w["verdict"] if w and w.get("verdict") not in (None, "insufficient") and w["verdict"] != passage_verdict else None
    cc = D["cot_caught"]
    if cc["LOT"][2] >= 4 and cc["THOUGHT"][2] >= 4 and cc["separation"] is not None:
        lv = listed("LOT–THOUGHT", cc["verdict"]); vd = lv or cc["verdict"]
        feats.append({"merged": T["f_cc_merged_l2"] if spanish else T["f_cc_merged_l2g"] if learner else T["f_cc_merged"], "borderline": T["f_cc_close"], "distinct": T["f_cc_distinct"], "insufficient": T["f_cc_unsure"]}[vd])
        if lv: feats.append(T["f_cc_conflict"].format(L=T["v_" + lv], P=T["v_" + cc["verdict"]]))
    fs = D["foot_strut"]
    if fs["FOOT"][2] >= 4 and fs["STRUT"][2] >= 4 and fs["separation"] is not None:
        lv = listed("FOOT–STRUT", fs["verdict"]); vd = lv or fs["verdict"]
        feats.append({"merged": T["f_fs_close"], "borderline": T["f_fs_close"], "distinct": T["f_fs_distinct"], "insufficient": T["f_fs_unsure"]}[vd])
        if lv: feats.append(T["f_fs_conflict"].format(L=T["v_" + lv], P=T["v_" + fs["verdict"]]))
    ga = rep.get("group") in ("ga", "admin"); n_ = "" if ga else "_n"      # regional wording only for speakers placed in that region (log 2026-11-01)
    pn = D["prenasal_trap"]
    if not learner and pn["prenasal"][2] >= 3 and pn["elsewhere"][2] >= 3 and pn["prenasal"][0] is not None:
        d_ = pn["elsewhere"][0]-pn["prenasal"][0]
        feats.append((T["f_pren" + n_] if d_ > 50 else T["f_pren_no" + n_]) + gtag("trap_nasal_split", d_))
    pp = D["pin_pen"]
    if not learner:
        if pp["KIT_N"][1] >= 3 and pp["DRESS_N"][1] >= 3 and pp["KIT_N"][0] is not None and pp["DRESS_N"][0]-pp["KIT_N"][0] < 30: feats.append(T["f_pinpen" + n_])
        if D["goose_f2"]: feats.append((T["f_goose_front" + n_] if D["goose_f2"] > 1350 else T["f_goose_back"]) + (gtag("goose_f2", S["GOOSE"]["z"][1]) if S.get("GOOSE", {}).get("z") else ""))
        if D["face"] and D["face"]["n"] >= 5 and abs(D["face"]["dF2"]) < 100: feats.append(T["f_face_flat"] + gtag("face_glide", abs(D["face"]["dF2"])))
        if D["goat"] and D["goat"]["n"] >= 5 and abs(D["goat"]["dF2"]) < 100: feats.append(T["f_goat_flat"] + gtag("goat_glide", abs(D["goat"]["dF2"])))
        rh = (rep.get("rhoticity") or {}).get("rhoticity_nurse")
        if rh and rh.get("verdict"): feats.append({"rhotic": T["f_rhotic"], "non-rhotic": T["f_nonrhotic"], "intermediate": T["f_rhotic_mid"]}.get(rh["verdict"], "") + gtag("rhoticity_nurse", rh.get("value")))
    au = D["aunt"]
    if au["n"] and au["f2"] and au["trap_f2"] and au["lot_f2"]: feats.append(T["f_aunt_ant"] if abs(au["f2"]-au["trap_f2"]) < abs(au["f2"]-au["lot_f2"]) else T["f_aunt_want"])
    if rep["monologue"] and rep["monologue"].get("contrasts"): feats.append(T["f_talk"])
    for k, c in C.items():
        if c.get("perm_p3") is not None and c.get("verdict_position") in ("borderline", "merged") and c.get("verdict") == "distinct":
            feats.append(T["f_bylength"].format(K=k))
    if rep.get("reading_check") and rep["reading_check"].get("flagged_parts"): feats.append(T["f_leftout"].format(P=", ".join(map(str, rep["reading_check"]["flagged_parts"]))))
    allg = rep.get("reference_groups") or []
    if GP: loop = (T["groups_mine_fam"].format(G=GROUP_LABELS.get(GP["group"], GP["group"]), M=GP["own_n"], N=GP["n"], F=gl if L == "es" else GP["label"])
                   if GP.get("scope") == "family" else T["groups_mine"].format(N=GP["n"], G=GP.get("card_label") or GROUP_LABELS.get(GP["group"], GP["group"])))
    else: loop = T["groups_nomine"]
    def grow(g): return (f"<li><b>{g['label']}</b> <small>({g['n_speakers']} {T['speakers'] if g['n_speakers'] != 1 else T['speaker1']}{'' if g['n_speakers'] >= 3 else ' — ' + T['provisional']})</small> — " +
                         (f"{g['distance']} <small>{T['groups_cent']} · {g['feature_distance']} {T['groups_feat']}</small>" if g.get('feature_distance') is not None else f"{g['distance']} <small>{T['groups_cent']}</small>") + "</li>")
    top, rest, small = top_set(allg)
    if not allg: ghtml = f"<p class=sub>{T['groups_none']}</p>"
    else:
        ghtml = "<p class=sub><b>" + loop + "</b> " + T["groups_p"] + "</p>"
        byname = lambda gs: "".join(grow(g) for g in sorted(gs, key=lambda g: g["label"]))   # unordered: no ranking is claimed inside a set
        if not rest: ghtml += (f"<p class=sub>{T['groups_tie_all']}</p><ul>" + byname(top) + "</ul>") if len(top) > 1 else "<ul>" + byname(top) + "</ul>"
        else:
            ghtml += (f"<p class=sub>{T['groups_top_tie']}</p><ul>" + byname(top) + "</ul>") if len(top) > 1 else f"<p class=sub>{T['groups_top_one']}</p><ul>" + byname(top) + "</ul>"
            ghtml += f"<p class=sub>{T['groups_rest']}</p><ul>" + byname(rest) + "</ul>"
        if small: ghtml += f"<p class=sub>{T['groups_small']}</p><ul>" + byname(small) + "</ul>"
    wl_html = ""
    if rep.get("wordlist"):
        names = {"LOT–THOUGHT": ("cot", "caught"), "FOOT–STRUT": ("put", "putt"), "KIT–DRESS": ("pin", "pen"), "FOOT–GOOSE": ("soot", "suit"), "NEAR–SQUARE": ("beer", "bear"), "MARY–MARRY": ("Mary", "marry"), "MARY–MERRY": ("Mary", "merry"), "MARRY–MERRY": ("marry", "merry"), "NURSE–SQUARE": ("fur", "fair"), "CURE–FORCE": ("poor", "pour"), "NORTH–FORCE": ("horse", "hoarse"), "BATH–TRAP": ("bath", "trap"), "TRAP_N–TRAP": ("ban", "bat"), "PRICE_V–PRICE_VL": ("ride", "write"), "MOUTH_V–MOUTH_VL": ("loud", "lout")}
        items = []
        for k, c in rep["wordlist"]["contrasts"].items():
            w1, w2 = names.get(k, k.split("–")); v = c["verdict"]
            items.append(f"<li><i>{w1}</i> / <i>{w2}</i>: <b>{T['wl_' + v]}</b>" + (f" <small>(separation {c['separation']}, p {c['perm_p']}, {c['n'][0]} + {c['n'][1]} words)</small>" if c.get("separation") is not None else f" <small>({c['n'][0]} + {c['n'][1]} words)</small>") + "</li>")
        wl_html = f"<div class=card><h2>{T['wl_h']}</h2><p class=sub>{T['wl_p']}</p><ul>" + "".join(items) + "</ul></div>"
    learner_html = ""
    if learner:
        pairs = [(k, C[k]) for k in ("KIT–FLEECE", "TRAP–STRUT", "FOOT–GOOSE") if C.get(k, {}).get("separation") is not None]
        learner_html = f"<div class=card><h2>{T['learner_h'] if spanish else T['learner_h_g']}</h2><p class=sub>{T['learner_p'] if spanish else T['learner_p_g']}</p><ul>" + "".join(
            f"<li><b>{k}</b>: {c['separation']}" + (f" <small>(native median {c['native_median']})</small>" if c.get("native_median") else "") + "</li>" for k, c in pairs) + "</ul></div>"
    return f"""<div class=card><h2 style="margin-top:0">{T['chart_h']}</h2><p class=sub>{T['chart_p']}</p>{svg_chart(rep, L)}{legend(T)}</div>
<div class=card><h2 style="margin-top:0">{T['land_h']}</h2><ul>{''.join(land)}</ul></div>
<div class=card><h2 style="margin-top:0">{T['notice_h']}</h2><ul>{''.join(f'<li>{f}</li>' for f in feats)}</ul></div>
{wl_html}
{learner_html}
<div class=card><h2 style="margin-top:0">{T['groups_h']}</h2>{ghtml}</div>
<p class=sub>{T['caveat']}</p>"""


CAVEATS = ["This is exploratory research output, not an assessment. The measurements are automatic and some will be wrong.",
           "Vowel positions are medians over 5–25 tokens per set; sets with fewer than 8 tokens carry wide intervals and are marked.",
           "The grey reference is a pool of American read speech (LibriSpeech), named as such throughout. Where your own group has eight or more other speakers, you are also compared with them; with fewer, with the wider family (all Irish speakers here, for instance) when it has three or more. A group under eight is a small sample, so its range is shown, not a verdict.",
           "Nothing here is a judgment about individual words. Tokens the two aligners disagreed on, or the formant tracker was unsure of, were dropped before any number was computed."]


_FRAME = {}
def pool_frame():
    """Fixed frame: the reach of native speakers' SET CENTROIDS in speaker-Lobanov space (1st/99th percentile
    across all pool speakers x sets, plus a 0.25 margin). Centroids, not tokens: a token frame is set by the
    tails (diphthong onsets, slips) and squeezes every category into its upper part."""
    if _FRAME: return _FRAME
    by_spk = defaultdict(list)
    for r in csv.DictReader(open(ROOT/"test3/vowels.tsv"), delimiter="\t"):
        if r["next"] in P.BAD_NEXT or r["prev"] in P.BAD_PREV or r["phone"] not in P.PH2SET: continue
        by_spk[r["speaker"]].append((P.PH2SET[r["phone"]], (float(r["f1_50"]), float(r["f2_50"]))))
    C = []
    for pts in by_spk.values():
        by = P.lobanov(pts)
        C += [v.mean(0) for k, v in by.items() if len(v) >= 5]
    C = np.array(C)
    _FRAME.update(hi=float(np.percentile(C[:, 0], 1)) - 0.25, lo=float(np.percentile(C[:, 0], 99)) + 0.25,
                  front=float(np.percentile(C[:, 1], 99)) + 0.25, back=float(np.percentile(C[:, 1], 1)) - 0.25)
    return _FRAME


def legend(T):
    return ('<div style="display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:#6b6b66;margin-top:8px">'
            f'<span><svg width="26" height="14" style="vertical-align:middle"><ellipse cx="13" cy="7" rx="12" ry="6" fill="#2557a7" fill-opacity=".08" stroke="#2557a7" stroke-opacity=".5"/></svg> {T["legend_you"]}</span>'
            f'<span><svg width="14" height="14" style="vertical-align:middle"><circle cx="7" cy="7" r="3" fill="#9a9a94"/></svg> {T["legend_pool"]}</span>'
            f'<span><svg width="26" height="14" style="vertical-align:middle"><polygon points="2,2 24,2 24,12 8,12" fill="none" stroke="#c9c9c2" stroke-width="1.5"/></svg> {T["legend_frame"]}</span>'
            f'<span><svg width="26" height="14" style="vertical-align:middle"><ellipse cx="13" cy="7" rx="12" ry="6" fill="none" stroke="#b3261e" stroke-width="1.5" stroke-dasharray="4 3"/></svg> {T["legend_merge"]}</span>'
            f'<span><svg width="26" height="14" style="vertical-align:middle"><ellipse cx="13" cy="7" rx="12" ry="6" fill="none" stroke="#c77d1a" stroke-width="1.2" stroke-dasharray="2 3"/></svg> {T["legend_border"]}</span></div>')


def is_spanish(rep):
    return rep["group"].startswith("spanish") or rep["speaker"].get("native_language", "").lower().startswith(("span", "espa"))


def is_learner(rep):
    """Learner = any non-English L1: the group ends in _l1, or the declared native language is not English (bilinguals who list English count as native)."""
    nl = rep["speaker"].get("native_language", "").lower()
    return rep["group"].endswith("_l1") or (bool(nl) and "eng" not in nl and "ingl" not in nl)


SET_COLOURS = {"FLEECE": "#1f77b4", "KIT": "#2ca02c", "DRESS": "#9467bd", "TRAP": "#d62728", "STRUT": "#8c564b", "LOT": "#e377c2", "THOUGHT": "#7f7f7f", "FOOT": "#bcbd22", "GOOSE": "#17becf"}


def tok_list(v):
    """'1: moon p2 · 2: food p3 · 3: move* p4' — * = excluded from the centroid as an outlier."""
    return " · ".join(f"{t['i']}: {t['word']}{'*' if t['out'] else ''} {t['utt']}".strip() for t in v.get("tokens", []))


def cov_ellipse(v, cx, cy, sx, sy, colour="#2557a7"):
    """1-SD covariance ellipse of the set's (cleaned) tokens, in chart pixels. Chart x = -z_F2 * sx, y = z_F1 * sy, so the
    pixel covariance is [[c11 sx^2, -c01 sx sy], [-c01 sx sy, c00 sy^2]]; its eigenvectors give the tilt. Falls back to
    the axis-aligned oval when the covariance is missing."""
    c = v.get("cov")
    if not c: return f'<ellipse cx="{cx:.0f}" cy="{cy:.0f}" rx="{v["spread"][1]*sx:.0f}" ry="{v["spread"][0]*sy:.0f}" fill="{colour}" fill-opacity=".08" stroke="{colour}" stroke-opacity=".5"/>'
    Cp = np.array([[c[1][1] * sx * sx, -c[0][1] * sx * sy], [-c[0][1] * sx * sy, c[0][0] * sy * sy]])
    w, V = np.linalg.eigh(Cp); w = np.clip(w, 1e-9, None)
    rx, ry = float(np.sqrt(w[1])), float(np.sqrt(w[0])); ang = float(np.degrees(np.arctan2(V[1, 1], V[0, 1])))
    return f'<ellipse cx="{cx:.0f}" cy="{cy:.0f}" rx="{rx:.0f}" ry="{ry:.0f}" transform="rotate({ang:.1f} {cx:.0f} {cy:.0f})" fill="{colour}" fill-opacity=".08" stroke="{colour}" stroke-opacity=".5"/>'


def svg_chart(rep, L="en", tokens=False):
    """Speaker set centroids (own Lobanov z) with 1-SD ellipses, native pool centroids in grey."""
    cent, _, _ = P.native_pool()
    W, H, pad = 560, 420, 40
    zs = [v["z"] for v in rep["sets"].values() if v.get("z")] + [list(map(float, c)) for c in cent.values()]
    fr0 = pool_frame(); zs += [[fr0["hi"], fr0["front"]], [fr0["lo"], fr0["back"]]]
    if tokens:   # the canvas must hold every dot; the frame keeps its fixed size relative to the data
        zs += [t["z"] for v in rep["sets"].values() for t in v.get("tokens", [])]
    xs = [-z[1] for z in zs]; ys = [z[0] for z in zs]
    x0, x1 = min(xs)-0.6, max(xs)+0.6; y0, y1 = min(ys)-0.6, max(ys)+0.6
    X = lambda z: pad + (-z[1]-x0)/(x1-x0)*(W-2*pad); Y = lambda z: pad + (z[0]-y0)/(y1-y0)*(H-2*pad)
    sx = (W-2*pad)/(x1-x0); sy = (H-2*pad)/(y1-y0)
    g = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px;font:12px var(--sans)" role="img" aria-label="vowel chart">',
         f'<rect width="{W}" height="{H}" fill="#fafaf7" rx="8"/>',
         f'<text x="{pad}" y="{H-8}" fill="#6b6b66">{"anterior" if L=="es" else "front"}</text><text x="{W-pad}" y="{H-8}" fill="#6b6b66" text-anchor="end">{"posterior" if L=="es" else "back"}</text>',
         f'<text x="8" y="{pad}" fill="#6b6b66">{"cerrada" if L=="es" else "high"}</text><text x="8" y="{H-pad}" fill="#6b6b66">{"abierta" if L=="es" else "low"}</text>']
    # Fixed quadrilateral: the reach of the native pool's TOKENS in normalised space (0.5th/99.5th percentiles
    # of per-speaker Lobanov z over all vowel tokens), identical on every report. Back edge vertical (u and ɑ
    # share the bottom of the F2 range), front edge slanted from i to a, a a little back of centre.
    fr = pool_frame()
    hi, lo, front, back = fr["hi"], fr["lo"], fr["front"], fr["back"]; mid_f2 = (front + back) / 2
    corners = [(hi, front), (hi, back), (lo, back), (lo, mid_f2 - (front - mid_f2) * 0.15)]   # i, u, ɑ, a
    pts = " ".join(f"{X(c):.0f},{Y(c):.0f}" for c in corners)
    g.append(f'<polygon points="{pts}" fill="none" stroke="#c9c9c2" stroke-width="1.5"/>')
    for frac in (1/3, 2/3):                                        # close-mid and open-mid lines
        yv = hi + (lo - hi) * frac
        l = corners[0][1] + (corners[3][1] - corners[0][1]) * frac; r = corners[1][1] + (corners[2][1] - corners[1][1]) * frac
        g.append(f'<line x1="{X((yv, l)):.0f}" y1="{Y((yv, l)):.0f}" x2="{X((yv, r)):.0f}" y2="{Y((yv, r)):.0f}" stroke="#dcdcd6"/>')
    cl = ((corners[0][1] + corners[1][1]) / 2, (corners[3][1] + corners[2][1]) / 2)   # central line, top to bottom
    g.append(f'<line x1="{X((hi, cl[0])):.0f}" y1="{Y((hi, cl[0])):.0f}" x2="{X((lo, cl[1])):.0f}" y2="{Y((lo, cl[1])):.0f}" stroke="#dcdcd6"/>')
    for lab, c in (("i", corners[0]), ("u", corners[1]), ("\u0251", corners[2]), ("a", corners[3])):   # upright so a and ɑ differ
        g.append(f'<text x="{X(c) + (-12 if c[1] > mid_f2 else 12):.0f}" y="{Y(c) + (-8 if c[0] < (hi+lo)/2 else 14):.0f}" fill="#b0b0aa" font-family="Charis SIL, Doulos SIL, DejaVu Serif, serif" font-size="14">{lab}</text>')
    for s, c in cent.items():
        if s in SETS: g.append(f'<text x="{X(c) + 10:.0f}" y="{Y(c) + 16:.0f}" fill="#9a9a94" font-size="11" text-anchor="start">{s}</text>'
                               f'<circle cx="{X(c):.0f}" cy="{Y(c):.0f}" r="2.5" fill="#9a9a94"/>')
    # merged pairs (verdict "merged": separation no better than shuffled labels, >= 8 tokens a side): dashed hull + shared label.
    # The individual ellipses stay -- they are the evidence; the hull is the conclusion drawn from them.
    # "borderline" (0.05 <= p < 0.15) gets a thinner dotted hull labelled A ≈ B; "insufficient" gets nothing.
    hulls = [(k.split("–"), c["verdict"]) for k, c in rep["contrasts"].items() if c.get("verdict") in ("merged", "borderline")
             and all(rep["sets"].get(x, {}).get("z") for x in k.split("–"))]
    in_merge = {x for pair, _ in hulls for x in pair}
    for (a, b), vd in hulls:
        A, B = rep["sets"][a], rep["sets"][b]
        cx, cy = (X(A["z"]) + X(B["z"])) / 2, (Y(A["z"]) + Y(B["z"])) / 2
        rx = abs(X(A["z"]) - X(B["z"])) / 2 + max(A["spread"][1], B["spread"][1]) * sx + 6
        ry = abs(Y(A["z"]) - Y(B["z"])) / 2 + max(A["spread"][0], B["spread"][0]) * sy + 6
        col, dash, w, sign = ("#b3261e", "5 4", 1.5, "=") if vd == "merged" else ("#c77d1a", "2 3", 1.2, "≈")
        g.append(f'<ellipse cx="{cx:.0f}" cy="{cy:.0f}" rx="{rx:.0f}" ry="{ry:.0f}" fill="none" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
        g.append(f'<text x="{cx:.0f}" y="{cy - ry - 6:.0f}" fill="{col}" font-weight="700" font-size="12" text-anchor="middle">{a} {sign} {b}</text>')
    for s, v in rep["sets"].items():
        if not v.get("z"): continue
        g.append(cov_ellipse(v, X(v["z"]), Y(v["z"]), sx, sy))
        g.append(f'<text x="{X(v["z"]):.0f}" y="{Y(v["z"]):.0f}" fill="#2557a7" font-weight="700" text-anchor="middle" dominant-baseline="middle" font-size="{11 if s in in_merge else 13}">{s}</text>')
    if tokens:
        # every measured token as a small dot in its set's colour; hover shows set, token number (order in the passage),
        # word, part and raw formants. Hollow = excluded from the centroid as an outlier. Hidden until toggled.
        g.append('<style>.tok text{display:none;font-size:10px;font-weight:700;paint-order:stroke;stroke:#fff;stroke-width:3px} .tok:hover text{display:block}</style>')
        g.append('<g id="tokdots" style="display:none">')
        for st, v in rep["sets"].items():
            col = SET_COLOURS.get(st, "#333")
            for t in v.get("tokens", []):
                cx, cy = X(t["z"]), Y(t["z"])
                fill = "none" if t["out"] else col
                g.append(f'<g class="tok"><circle cx="{cx:.0f}" cy="{cy:.0f}" r="3.5" fill="{fill}" stroke="{col}" stroke-width="1.5" fill-opacity=".85">'
                         f'<title>{st} #{t["i"]} — {t["word"]} · part {t["utt"]} · F1 {t["f1"]} F2 {t["f2"]} Hz{" · excluded as outlier" if t["out"] else ""}</title></circle>'
                         f'<text x="{cx+5:.0f}" y="{cy-5:.0f}" fill="{col}">{st[:2]}{t["i"]}</text></g>')
        g.append('</g>')
    g.append('</svg>')
    return "\n".join(g)


def groups_tech(rep):
    """Technical groups table: both distances with their 95 % bootstrap intervals, and which groups the card cannot tell apart from the nearest."""
    allg = rep.get("reference_groups") or []
    if not allg: return "<p class=sub>No reference groups yet.</p>"
    e = lambda x: html.escape(str(x)) if x is not None else "–"
    ci = lambda c: f" <small>[{c[0]}–{c[1]}]</small>" if c else ""
    top = {g["group"] for g in top_set(allg)[0]}; ftop = {g["group"] for g in top_set(allg, "feature_ci", "feature_distance")[0]}
    near = lambda g, s_, pt: "too few speakers" if g.get("n_speakers", 0) < SMALL_GROUP else "–" if g.get(pt) is None else "not told apart" if g["group"] in s_ else "further"
    rows = "".join(f"<tr><td>{e(g['label'])}</td><td>{g['n_speakers']}</td><td>{g['distance']}{ci(g.get('distance_ci'))}</td><td>{near(g, top, 'distance')}</td><td>{e(g.get('vowel_distance'))}</td><td>{e(g.get('rhotic_gap'))}</td>"
                   f"<td>{e(g.get('feature_distance'))}{ci(g.get('feature_ci'))}</td><td>{near(g, ftop, 'feature_distance')}</td></tr>" for g in allg)
    GP = rep.get("group_pool")
    own = (f"Own-group comparison: none (fewer than {FAMILY_MIN} other speakers in the group or its family); the American reading pool only." if not GP else
           f"Own-group comparison against <b>{e(GP.get('card_label') or GP['label'])}</b> ({GP['n']} other speakers)" + (f" (the family: the speaker's own group has {GP['own_n']} other members, under the {OWN_MIN} a group sentence needs)" if GP.get("scope") == "family" else "") + ".")
    return (f"<table><tr><th>group</th><th>speakers</th><th>vowels + r <small>[95% CI]</small></th><th>vs nearest</th><th>vowels only</th><th>r gap</th><th>features <small>[95% CI]</small></th><th>vs nearest</th></tr>{rows}</table>"
            f"<p class=sub>Distances in speaker-Lobanov units (vowels + r) and pooled-z feature units. Intervals: {BOOT_N} bootstrap draws resampling your tokens within each set and the group's speakers; "
            f"a group whose interval overlaps the nearest group's is not told apart from it (each distance against its own nearest), and the card ranks none of them. A group of one or two speakers has little speaker variation to resample, so its interval is too narrow. "
            f"Resampling inflates a distance, so the point value can sit near the bottom of its interval. Your contrast separations are held at their measured values in every draw (a separation on a resampled handful of tokens is degenerate), so the feature interval leaves out their uncertainty. {own}</p>")


def render(rep):
    sp, ch, rc = rep["speaker"], rep["channel"], rep["recordings"]["passage"]
    e = lambda x: html.escape(str(x)) if x is not None else "–"
    rows_sets = "".join(f"<tr><td>{s}</td><td>{v.get('n','')}</td><td>{e(v.get('f1'))}</td><td>{e(v.get('f2'))}</td><td>{e(v.get('dur_ms'))}</td>"
                        f"<td>{e(v.get('dist'))}{' <small>['+str(v['ci'][0])+'–'+str(v['ci'][1])+']</small>' if v.get('ci') else ''}</td><td>{e(v.get('nearest'))}</td>"
                        f"<td>{', '.join(f'{c} {round(100*f)}%' for f, c in v['toward']) if v.get('toward') else ''}</td>"
                        f"<td style=\"font-size:11px\">{tok_list(v)}</td></tr>" for s, v in rep["sets"].items())
    rows_c = "".join(f"<tr><td>{k}</td><td>{e(c['separation'])}</td><td>{e(c.get('chance_median'))} (p {e(c.get('perm_p'))})</td><td>{e(c.get('verdict'))}{(' <small>(position only: ' + c['verdict_position'] + '; with duration: sep ' + str(c['separation3']) + ', p ' + str(c['perm_p3']) + (', carried by ' + c['carried_by'] if c.get('carried_by') else '') + ')</small>') if c.get('perm_p3') is not None and c.get('verdict_position') != c.get('verdict') else ''}</td><td>{e(c['native_median'])}</td><td>{e(c['native_percentile'])}</td><td>{c['n'][0]} / {c['n'][1]}</td>"
                     f"<td>{' · '.join(f'{a} {b}' for a, b in c['cue_auc'].items() if b is not None)}</td></tr>" for k, c in rep["contrasts"].items())
    mono = rep["monologue"]
    mono_html = "" if not mono else ("<h2>Reading vs talking freely</h2><table><tr><th>set</th><th colspan=2>reading F1/F2</th><th colspan=2>talking F1/F2</th><th>n talking</th></tr>" +
        "".join(f"<tr><td>{s}</td><td>{e(rep['sets'].get(s,{}).get('f1'))}</td><td>{e(rep['sets'].get(s,{}).get('f2'))}</td><td>{e(v['f1'])}</td><td>{e(v['f2'])}</td><td>{v['n']}</td></tr>" for s, v in mono["sets"].items()) +
        "</table><p class=sub>Contrast separations while talking: " + ", ".join(f"{k} {v}" for k, v in mono["contrasts"].items()) + "</p>")
    notes_html = "".join(f"<li>{n}</li>" for n in notes(rep))
    simple_en, simple_es = simple_view(rep, "en"), simple_view(rep, "es")
    default_lang = "es" if (rep["speaker"].get("ui_language") == "es") else "en"
    return f"""<!doctype html><html lang="{default_lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Your vowels — {e(rep['tag'])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&display=swap" rel="stylesheet">
<style>:root{{ --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;--serif:"Source Serif 4",Georgia,"Times New Roman",serif;}} body{{margin:0;padding:16px;background:#f7f7f5;color:#1d1d1b;font:16px/1.5 var(--sans)}} h1,h2{{font-family:var(--serif);font-weight:600}} #simple_en p,#simple_en li,#simple_es p,#simple_es li{{font-family:var(--serif);font-size:17px}} #simple_en p.sub,#simple_es p.sub{{font-family:var(--sans);font-size:14px}} main{{max-width:760px;margin:0 auto}}
h1{{font-size:22px;margin:8px 0}} h2{{font-size:17px;margin:22px 0 8px}} .sub{{color:#6b6b66;font-size:14px}} .card{{background:#fff;border:1px solid #d9d9d4;border-radius:10px;padding:16px;margin:12px 0}}
table{{width:100%;border-collapse:collapse;font-size:14px}} td,th{{padding:5px 6px;border-bottom:1px solid #eee;text-align:left}} th{{color:#6b6b66;font-weight:600}}
li{{margin:6px 0}} .warn{{background:#fff8e6;border-color:#e9d9a8}} small{{color:#6b6b66}}
button{{font:inherit;font-weight:600;padding:8px 14px;border:1px solid #d9d9d4;border-radius:8px;background:#fff;color:#2557a7;cursor:pointer}} button.on{{background:#2557a7;color:#fff;border-color:#2557a7}}
.bar{{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 14px}} [hidden]{{display:none!important}}</style></head><body><main>
<div class=bar><button id="b_en" class="{'on' if default_lang=='en' else ''}" onclick="reportLang('en')">English</button><button id="b_es" class="{'on' if default_lang=='es' else ''}" onclick="reportLang('es')">Español</button>
<span style="flex:1"></span><button id="b_tech" onclick="reportTech(true)">Technical details</button><button id="b_simple" class=on onclick="reportTech(false)" hidden>Simple view</button></div>
<div id="simple_en" {'hidden' if default_lang!='en' else ''}><h1>{SIMPLE['en']['title']}</h1><p class=sub>{e(rep['tag'])} · {e(sp.get('grew_up'))} · {e(sp.get('native_language'))}</p>{simple_en}</div>
<div id="simple_es" {'hidden' if default_lang!='es' else ''}><h1>{SIMPLE['es']['title']}</h1><p class=sub>{e(rep['tag'])} · {e(sp.get('grew_up'))} · {e(sp.get('native_language'))}</p>{simple_es}</div>
<div id="technical" hidden>
<h1>Your vowels — technical details</h1>
<p class=sub>Speaker <b>{e(rep['tag'])}</b> · {e(sp.get('grew_up'))} · {e(sp.get('native_language'))}{(' · ' + e(sp.get('years_english')) + ' years of English') if sp.get('years_english') else ''} · recorded on {e(sp.get('device_reported') or ch.get('browser'))}</p>
<div class="card warn"><b>Please read this first.</b> {CAVEATS[0]} {CAVEATS[3]}</div>
<div class=card><h2 style="margin-top:0">Your vowel space</h2>
<p class=sub>Blue: the centre and spread of each of your vowel sets, in your own normalised space. Grey: where the native reference pool puts the same sets. Left is front, right is back, top is high.
<button type="button" id="b_tok" onclick="reportTokens()" style="margin-left:8px">Show individual tokens</button></p>
{svg_chart(rep, tokens=True)}{legend(SIMPLE['en'])}
<p class=sub id="tok_note" hidden>Each dot is one measured vowel token, coloured by set; hover for the word, its number (order of appearance in the passage), the part it came from and the raw formants. Hollow dots were excluded from the centroid as outliers. Token numbers match the per-set token list below.</p></div>
<div class=card><h2 style="margin-top:0">What stands out</h2><ul>{notes_html}</ul></div>
<div class=card><h2 style="margin-top:0">Each vowel set</h2><table><tr><th>set</th><th>n</th><th>F1 Hz</th><th>F2 Hz</th><th>ms</th><th>distance from the American pool <small>[95% CI]</small></th><th>nearest American set</th><th>shifted toward</th><th>tokens (#: word, part)</th></tr>{rows_sets}</table>
<p class=sub>Distance is in pooled within-set standard deviations; under 0.75 is "on target". "Shifted toward X 60%" means your centre has moved 60% of the way from the native position of this set to the native position of X.</p></div>
<div class=card><h2 style="margin-top:0">Contrasts</h2><table><tr><th>pair</th><th>your separation</th><th>shuffled-label separation</th><th>verdict</th><th>native median</th><th>your native percentile</th><th>tokens</th><th>cue strength (AUC)</th></tr>{rows_c}</table>
<p class=sub>Separation is the distance between two sets' clusters in your own space. Below the native 10th percentile means the pair overlaps more than 90% of native speakers' does.</p></div>
<div class=card><h2 style="margin-top:0">Reference groups</h2>{groups_tech(rep)}</div>
<div class=card>{mono_html}
<h2>The recording</h2><p class=sub>Passage {rc['seconds']} s · {rc['vowel_tokens']} vowel tokens, {rc['content_tokens']} in content words, <b>{rc['usable']}</b> used after quality control ({rc['gate_pct']}% dropped where the two aligners disagreed, {rc['tracker_pct']}% where the formant tracker was unsure).
Reading check: {('mean coverage ' + str(rep['reading_check']['mean_coverage']) + (' — parts left out: ' + ', '.join(map(str, rep['reading_check']['flagged_parts'])) + ' (' + '; '.join(rep['reading_check']['notes']) + ')' if rep['reading_check']['flagged_parts'] else ' — all parts read')) if rep.get('reading_check') else 'not run'}. Channel: {e(ch.get('browser'))}, signal-to-noise {e(ch.get('snr_db'))} dB, usable bandwidth {e(ch.get('usable_bw_hz'))} Hz — vowel-grade {'yes' if ch.get('grade_vowel')=='True' else 'no'}, fricative-grade {'yes' if ch.get('grade_fricative')=='True' else 'no'}.</p></div>
<div class=card><h2 style="margin-top:0">Caveats</h2><ul>{''.join(f'<li>{c}</li>' for c in CAVEATS)}</ul></div>
<p class=sub>Generated {json.dumps(rep['schema'])} · Accent Coach research build</p>
</div>
<script>
let L="{default_lang}";
function reportShow(l, techOn){{ L=l; const g=id=>document.getElementById(id);
  g("technical").hidden=!techOn; g("b_tech").hidden=techOn; g("b_simple").hidden=!techOn;
  g("simple_en").hidden=techOn||l!=="en"; g("simple_es").hidden=techOn||l!=="es";
  g("b_en").className=l==="en"?"on":""; g("b_es").className=l==="es"?"on":""; document.documentElement.lang=l; }}
function reportLang(l){{ reportShow(l,false); window.scrollTo(0,0); }}
function reportTech(on){{ reportShow(L,on); window.scrollTo(0,0); }}
function reportTokens(){{ const g=document.getElementById("tokdots"), on=g.style.display==="none"; g.style.display=on?"":"none"; document.getElementById("b_tok").textContent=on?"Hide individual tokens":"Show individual tokens"; document.getElementById("tok_note").hidden=!on; }}
</script></main></body></html>"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--passage", required=True); ap.add_argument("--mono"); ap.add_argument("--wordlist"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rep = build(a.tag, a.passage, a.mono, a.wordlist)
    rep["notes"] = [html.unescape(n.replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", "")) for n in notes(rep)]
    rep["caveats"] = CAVEATS
    # when this speaker's own recordings were last processed: the token tables change only then (a --refresh-reports
    # pass rewrites every report but not the tables), so the site can tell a new recording still waiting from one
    # already in the report (TASKS 31c; read by upload.php's whoami)
    import datetime as _dt
    rep["processed_at"] = _dt.datetime.fromtimestamp(max(os.path.getmtime(f) for f in (a.passage, a.mono) if f), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    (out/"report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    (out/"report.html").write_text(render(rep))
    print(f"report -> {out/'report.html'}  ({len(rep['notes'])} notes, {sum(1 for v in rep['sets'].values() if v.get('dist') is not None)} sets placed)")
    for n in rep["notes"]: print("  -", n)


if __name__ == "__main__":
    main()
