#!/usr/bin/env python3
"""
One command from a contributor's uploads to a live report.

    python passage/process_speaker.py <tag> [<tag> ...]      process these speakers
    python passage/process_speaker.py --all-new              every speaker in the manifest with a complete passage and no tokens yet,
                                                             plus any whose recordings are newer than their tokens
    options:  --pull            pull recordings + token store from the server first
              --take latest|longest   which take of a re-recorded step to use (default latest)
              --force           redo every step even if its output is up to date
              --no-push         write the report but do not upload it
              --refresh-reports regenerate and push every registered speaker's report afterwards (the pool changed)
              --jobs N          MFA jobs (default 8)
              --dry-run         print the plan, run nothing

Steps, each skipped when its output is newer than its inputs (and than the script that makes it):
  stage -> align passage (MFA) -> transcribe talks (Whisper) -> align talks (MFA) -> gate (frame model) ->
  score (per part / per talk) -> merge -> register -> report -> push
Runs with plain `python3`; each step is executed inside the right micromamba env (aligner / ssl-cuda / ssl).
Everything is written under passage/v3run/speakers/<tag>/ with the layout the rest of the tooling expects.
"""
import argparse, csv, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "passage/v3run"; SPK = V / "speakers"; REG = V / "speakers.json"
MM = ROOT / "tools/bin/micromamba"
ENV = dict(os.environ, MAMBA_ROOT_PREFIX=str(ROOT / "tools/mamba"), MFA_ROOT_DIR=str(ROOT / "mfa"))
DICT = ROOT / "passage/dict/english_us_mfa+supp.dict"
GPU_ENV = "ssl-cuda" if (ROOT / "tools/mamba/envs/ssl-cuda").exists() else "ssl"
LABELS = {"ga": "General American", "irish_dublin": "Irish English (Dublin)", "irish_limerick": "Irish English (Limerick)", "irish_other": "Irish English (other regions)", "irish_ulster": "Irish English (Ulster)",
          "spanish_l1": "Spanish L1 learners", "admin": "General American"}
KINDS_TALK = ("monologue", "talk_")


def run(env, *args, log=None, check=True):
    cmd = [str(MM), "run", "-n", env, *map(str, args)]
    r = subprocess.run(cmd, env=ENV, capture_output=True, text=True)
    if log: Path(log).write_text(r.stdout + "\n" + r.stderr)
    if check and r.returncode:
        tail = "\n".join((r.stderr or r.stdout).strip().splitlines()[-4:])
        raise RuntimeError(f"{env}: {' '.join(map(str, args[:2]))} failed:\n{tail}")
    return r


def newer(out, *ins):
    """True if `out` exists and is newer than every input path (files or dirs of files)."""
    out = Path(out)
    if not out.exists(): return False
    t = out.stat().st_mtime
    for p in ins:
        p = Path(p)
        if not p.exists(): continue
        files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
        if any(f.stat().st_mtime > t for f in files): return False
    return True


def manifest():
    m = ROOT / "data/collect/manifest.csv"
    return list(csv.DictReader(open(m))) if m.exists() else []


def speaker_meta(tag):
    rows = [r for r in manifest() if r["tag"] == tag and r["kind"] != "mictest"]
    return rows[-1] if rows else {}


def label_for(tag, meta):
    g = meta.get("group", tag.rsplit("_", 1)[0])
    if g in LABELS: return g, LABELS[g]
    if g == "english_other": return g, f"English, other ({meta.get('grew_up', '?').split(',')[0].strip()})"
    if g.endswith("_l1"): return g, f"Other-L1 learners ({meta.get('native_language', '?')})"
    if g == "open": return g, f"Signed up on the site, unreviewed ({meta.get('grew_up', '?').split(',')[0].strip()})"
    return g, g


class Speaker:
    def __init__(s, tag, a):
        s.tag, s.a = tag, a; s.d = SPK / tag; s.corpus = s.d / "corpus"; s.mono = s.d / "mono"
        s.t0 = time.time()

    def say(s, msg): print(f"  [{s.tag} {time.time()-s.t0:5.0f}s] {msg}", flush=True)

    def stage(s):
        r = subprocess.run([sys.executable, str(ROOT / "passage/build_part_corpus.py"), s.tag, "--take", s.a.take], capture_output=True, text=True)
        s.say(r.stdout.strip().splitlines()[0] if r.stdout.strip() else r.stderr.strip()[-200:])
        parts = sorted((s.corpus / s.tag).glob("passage_p*.wav")); full = (s.corpus / s.tag / "passage_full.wav").exists()
        if not full and len(parts) < 5: raise RuntimeError(f"passage incomplete: {len(parts)} parts")
        s.talks = sorted(p for p in s.mono.glob("*/") if p.is_dir()) if s.mono.exists() else []

    def align(s, corpus, out, tmp, log):
        grids = list(Path(out).rglob("*.TextGrid")); wavs = list(Path(corpus).rglob("*.wav"))
        if not s.a.force and grids and len(grids) >= len(wavs) and newer(out, corpus): return s.say(f"align {Path(corpus).name}: up to date ({len(grids)} grids)")
        if s.a.dry_run: return s.say(f"would align {Path(corpus).name} ({len(wavs)} files)")
        shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(out, ignore_errors=True)
        run("aligner", "mfa", "align", corpus, DICT, "english_mfa", out, "--clean", "-j", s.a.jobs, "--beam", "1000", "--retry_beam", "4000", "-t", tmp, log=log, check=False)
        grids = list(Path(out).rglob("*.TextGrid"))
        if len(grids) < len(wavs): raise RuntimeError(f"MFA produced {len(grids)}/{len(wavs)} grids for {Path(corpus).name} — see {log}")
        s.say(f"align {Path(corpus).name}: {len(grids)} grids")

    def reading_check(s):
        """Whisper vs the story text per part (passage/check_transcript.py). Flagged parts are excluded from scoring."""
        out = s.d / "transcript_check.json"
        if s.a.dry_run and not out.exists(): s.say("would run the reading check"); s.flagged = set(); return
        if s.a.force or not newer(out, s.corpus, ROOT / "passage/check_transcript.py"):
            r = run(GPU_ENV, "python", ROOT / "passage/check_transcript.py", s.tag, *(["--force"] if s.a.force else []))
        res = json.load(open(out)); s.flagged = set(res.get("flagged_parts", [])); s.reading = res
        s.say(f"reading check: {'OK' if res['ok'] else 'FLAG'} mean coverage {res['mean_coverage']:.2f}" + (f"; parts left out: {sorted(s.flagged)} (" + "; ".join(f"p{k} matches part {v['best_part']} at {v['coverage']:.2f}" for k, v in res["parts"].items() if v["flag"]) + ")" if s.flagged else ""))

    def transcribe(s):
        todo = [t for t in s.talks if not (t / f"{t.name}.lab").exists() or s.a.force]
        if not todo: return s.say(f"transcribe: up to date ({len(s.talks)} talks)")
        if s.a.dry_run: return s.say(f"would transcribe {len(todo)} talks")
        for t in todo:
            r = run(GPU_ENV, "python", ROOT / "passage/transcribe.py", "--wav", t / f"{t.name}.wav", "--out-dir", t)
            line = next((l for l in r.stdout.splitlines() if "words over" in l), "")
            s.say(f"transcribe {t.name}: {line.split(':', 1)[-1].strip()[:60]}")

    def gate(s, corpus, aligned, out):
        if not s.a.force and newer(out, aligned, ROOT / "g1/framecheck.py"): return s.say(f"gate {Path(out).name}: up to date")
        if s.a.dry_run: return s.say(f"would gate {Path(corpus).name}")
        run(GPU_ENV, "python", ROOT / "g1/framecheck.py", "--corpus", corpus, "--aligned", aligned, "--out", out)
        s.say(f"gate {Path(out).name}: written")

    def score(s, wav, grid, gate, out):
        if not s.a.force and newer(out, wav, grid, gate, ROOT / "passage/score_passage3.py"): return False
        if s.a.dry_run: s.say(f"would score {Path(out).name}"); return False
        run("aligner", "python", ROOT / "passage/score_passage3.py", "--wav", wav, "--grid", grid, "--gate", gate, "--out", out, log=s.d / f"score_{Path(out).stem[7:]}.log")
        return True

    def merge(s, out, parts):
        parts = [p for p in parts if Path(p).exists()]
        if not parts: return
        subprocess.run([sys.executable, str(ROOT / "passage/merge_tokens.py"), str(out), *map(str, parts)], capture_output=True)

    def register(s):
        reg = json.load(open(REG)) if REG.exists() else {}
        meta = speaker_meta(s.tag); group, label = label_for(s.tag, meta)
        entry = reg.get(s.tag, {}); entry.setdefault("label", label); entry.setdefault("group", group); entry.update(passage=str((s.d / "tokens.tsv").relative_to(ROOT)))   # a hand-written label or group wins (a reviewer regroups an open sign-up here)
        if (s.d / "tokens_spont.tsv").exists(): entry["mono"] = str((s.d / "tokens_spont.tsv").relative_to(ROOT))
        if (s.d / "tokens_wordlist.tsv").exists(): entry["wordlist"] = str((s.d / "tokens_wordlist.tsv").relative_to(ROOT))
        if getattr(s, "uploads_through", ""): entry["uploads_through"] = s.uploads_through
        if s.reading:
            entry["reading_check"] = dict(ok=s.reading["ok"], mean_coverage=s.reading["mean_coverage"], flagged_parts=sorted(s.flagged),
                                          notes=[f"part {k} not read: matches part {v['best_part']} at {v['coverage']:.2f}" if v["best_part"] != int(k) else f"part {k} coverage {v['coverage']:.2f}" for k, v in s.reading["parts"].items() if v["flag"]])
            entry["review"] = entry.get("reading_check", {}).get("notes", []) or entry.get("review", [])
        reg[s.tag] = entry; json.dump(reg, open(REG, "w"), indent=1); s.say(f"registered as {group} — {entry['label']}")

    def report(s):
        if s.a.dry_run: return s.say("would build + push report")
        report_and_push(s.tag, s.a.no_push, s.say)

    def process(s):
        # the newest upload this run will have staged: stored in the registry so all_new() can tell a later upload
        # (one that landed during a pass) from one already processed, instead of comparing against a table's mtime
        s.uploads_through = max((r["received_utc"] for r in manifest() if r["tag"] == s.tag and r["kind"] != "mictest"), default="")
        s.stage(); s.flagged = set(); s.reading = None
        s.reading_check()
        s.align(s.corpus, s.d / "aligned", s.d / "tmp", s.d / "align.log")
        if s.talks:
            s.transcribe()
            s.align(s.mono, s.d / "aligned_mono", s.d / "tmp_mono", s.d / "align_mono.log")
        s.gate(s.corpus, s.d / "aligned", s.d / "gate.tsv")
        if s.talks: s.gate(s.mono, s.d / "aligned_mono", s.d / "gate_mono.tsv")
        n = 0; parts = []; wtabs = []
        have_parts = len(list((s.corpus / s.tag).glob("passage_p*.wav"))) >= 5
        for wav in sorted((s.corpus / s.tag).glob("*.wav")):
            if wav.stem == "passage_full" and have_parts: continue        # an older single-file read; the five parts are the session of record
            if wav.stem.startswith("wordlist"):   # citation-style tokens: scored per page, merged below, kept apart from the passage tables
                out = s.d / f"tokens_{wav.stem}.tsv"; wtabs.append(out)
                n += s.score(wav, s.d / "aligned" / s.tag / f"{wav.stem}.TextGrid", s.d / "gate.tsv", out); continue
            m = re.search(r"passage_p(\d)", wav.name)
            if m and int(m.group(1)) in s.flagged:
                out = s.d / f"tokens_{wav.stem.replace('passage_', '')}.tsv"
                if out.exists(): out.unlink()          # a stale table from before the check must not be merged
                continue
            out = s.d / f"tokens_{wav.stem.replace('passage_', '')}.tsv"; parts.append(out)
            n += s.score(wav, s.d / "aligned" / s.tag / f"{wav.stem}.TextGrid", s.d / "gate.tsv", out)
        talks = []
        for t in s.talks:
            grid = next(iter((s.d / "aligned_mono").rglob(f"{t.name}.TextGrid")), None)
            if not grid: s.say(f"no grid for {t.name} — skipped"); continue
            out = s.d / f"tokens_{t.name}.tsv"; talks.append(out)
            n += s.score(t / f"{t.name}.wav", grid, s.d / "gate_mono.tsv", out)
        s.say(f"score: {n} table(s) (re)computed, {len(parts)} passage + {len(talks)} talk")
        if not s.a.dry_run:
            s.merge(s.d / "tokens.tsv", parts); s.merge(s.d / "tokens_spont.tsv", talks)
            if wtabs: s.merge(s.d / "tokens_wordlist.tsv", wtabs)
            s.register()
            run("ssl", "python", ROOT / "passage/features.py", s.tag); s.say("features: table written")
        s.report()


def mono_for(tag, entry):
    if entry.get("mono") and (ROOT / entry["mono"]).exists(): return ROOT / entry["mono"]
    for c in (SPK / tag / "tokens_spont.tsv", SPK / tag / "tokens_mono.tsv", V / f"tokens_mono_{tag}.tsv"):
        if c.exists(): return c
    return None


def ensure_features(tag, e, say=print):
    # Rebuild the feature table when anything it is computed from is newer: the code (features.py and the two modules it
    # imports) AND the speaker's own tables and the word-list maps. Before 2026-12-10 only features.py counted, so a
    # re-score (new token tables, same code) left features.json -- which the report reads its contrasts from -- stale:
    # the local tables were from 2026-11-01/09 against token tables re-scored 2026-11-30 (TASKS 24 finding).
    fp = SPK / tag / "features.json"
    f_ins = [ROOT / "passage" / n for n in ("features.py", "place_sets.py", "separations.py", "wordlist.json", "wordlist_sets.json")]
    f_ins += [ROOT / e[k] for k in ("passage", "wordlist", "mono") if e.get(k)]
    if not newer(fp, *f_ins): run("ssl", "python", ROOT / "passage/features.py", tag); say("features: table rebuilt (code or tables newer)")


def report_and_push(tag, no_push, say=print):
    reg = json.load(open(REG)); e = reg[tag]; mono = mono_for(tag, e)
    ensure_features(tag, e, say)
    args = ["python", ROOT / "passage/report.py", "--tag", tag, "--passage", ROOT / e["passage"], "--out", V / "reports" / tag]
    if mono: args += ["--mono", mono]
    if e.get("wordlist") and (ROOT / e["wordlist"]).exists(): args += ["--wordlist", ROOT / e["wordlist"]]
    run("ssl", *args)
    # speech-inspector bundles (TASKS 23), beside the report so sync.sh, the mirror and push_report carry them. Rebuilt
    # with every report (the bundle copies the report's space; a few seconds a speaker). Needs the speaker's staged parts
    # and alignments, which only the machine that aligned them has: elsewhere it fails, and the report goes out without
    # them -- never a reason to hold a report back.
    r = run("aligner", "python", ROOT / "passage/inspect_bundle.py", tag, "--out", V / "reports" / tag, check=False)
    say("inspector: " + ((r.stdout.strip().splitlines() or ["bundles built"])[0] if r.returncode == 0
                         else "no bundles (" + ((r.stderr or r.stdout).strip().splitlines() or ["failed"])[-1][:120] + ")"))
    rep = json.load(open(V / "reports" / tag / "report.json"))
    verdicts = {k: v["verdict"] for k, v in rep["contrasts"].items() if v.get("verdict") in ("merged", "borderline")}
    say(f"report: {len(rep['sets'])} sets; {', '.join(f'{k} {v}' for k, v in verdicts.items()) or 'all contrasts distinct'}")
    if no_push: return
    for attempt in range(3):
        r = subprocess.run([sys.executable, str(ROOT / "collect/push_report.py"), tag], capture_output=True, text=True)
        if r.returncode == 0 and "ok" in r.stdout: say("pushed — the speaker's link shows 'See your analysis'"); return
        time.sleep(5)
    say(f"PUSH FAILED after 3 attempts: {(r.stderr or r.stdout).strip().splitlines()[-1][:120]}")


def all_new():
    reg = json.load(open(REG)) if REG.exists() else {}
    rows = manifest(); tags = sorted({r["tag"] for r in rows if r["kind"].startswith("passage")})
    out = []
    for t in tags:
        if t == "admin": continue
        parts = {r["kind"] for r in rows if r["tag"] == t and r["kind"].startswith("passage_p")}
        full = any(r["kind"] == "passage" for r in rows if r["tag"] == t)
        if len(parts) < 5 and not full: continue
        tok = ROOT / reg[t]["passage"] if t in reg else SPK / t / "tokens.tsv"      # legacy speakers keep their tables under v3run/
        if t not in reg or not tok.exists(): out.append((t, "new")); continue
        latest = max(r["received_utc"] for r in rows if r["tag"] == t and r["kind"] != "mictest")
        through = reg[t].get("uploads_through")      # registered by process(); older entries fall back to the table's mtime
        if through: newer = latest > through
        else: newer = time.strptime(latest[:19], "%Y-%m-%dT%H:%M:%S") > time.gmtime(tok.stat().st_mtime)
        if newer: out.append((t, f"new uploads since {latest[:16]}"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags", nargs="*"); ap.add_argument("--all-new", action="store_true"); ap.add_argument("--pull", action="store_true")
    ap.add_argument("--take", default="latest", choices=["latest", "longest"]); ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-push", action="store_true"); ap.add_argument("--refresh-reports", action="store_true")
    ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.pull and not a.dry_run:
        r = subprocess.run([sys.executable, str(ROOT / "collect/pull_recordings.py")], capture_output=True, text=True); print(r.stdout.strip().splitlines()[-1])
        subprocess.run([str(MM), "run", "-n", "ssl", "python", str(ROOT / "collect/inventory.py")], env=ENV, capture_output=True)
    tags = list(a.tags)
    if a.all_new:
        found = all_new(); print("new or updated:", ", ".join(f"{t} ({why})" for t, why in found) or "nothing"); tags += [t for t, _ in found if t not in tags]
    if not tags and not a.refresh_reports: print("nothing to do"); return
    failed = []
    for t in tags:
        print(f"== {t}")
        try: Speaker(t, a).process()
        except Exception as e: failed.append(t); print(f"  [{t}] FAILED: {e}")
    if a.refresh_reports and not a.dry_run:
        reg = json.load(open(REG)); print(f"== refreshing {len(reg)} reports (pool changed)")
        # every speaker's feature table first: a report reads the OTHER speakers' features.json (group medians, feature
        # distance), so rebuilding them one report at a time left the early reports reading stale tables (found
        # 2026-12-10 by the TASKS 25 run: committed reports differed from a clean rebuild in feature_distance)
        for t in reg:
            try: ensure_features(t, reg[t], say=lambda m, t=t: print(f"  [{t}] {m}"))
            except Exception as e: print(f"  [{t}] features FAILED: {e}")
        for t in reg:
            if t in tags: continue
            try: report_and_push(t, a.no_push, say=lambda m, t=t: print(f"  [{t}] {m}"))
            except Exception as e: print(f"  [{t}] FAILED: {e}")
    if failed: sys.exit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
