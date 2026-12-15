#!/usr/bin/env python3
"""
Build the manifest of collected recordings: one row per audio file with the
sidecar metadata flattened. This is the analysis-side "database".

    python collect/inventory.py            # -> data/collect/manifest.csv, and a summary
    python collect/inventory.py --prolific # the same, then one line per Prolific participant for approving submissions

Columns: tag, group, invited_by, kind, file, received_utc, seconds, sample_rate,
peak, clipped, agc (browser-applied automatic gain control), ns, device,
bluetooth_suspected, native_language, grew_up, lived_elsewhere, age_range,
years_english, consent, user_agent, source, prolific_pid.
"""
import csv, json, sys, wave
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]   # the project tree, whatever it is called
D = ROOT / "data/collect"
COLS = ["tag", "group", "invited_by", "kind", "file", "received_utc", "seconds", "sample_rate", "peak", "clipped",
        "gain_db", "snr_db", "rolloff99_hz", "usable_bw_hz", "margin_4_8k_db", "grade_vowel", "grade_fricative", "grade_amplitude",
        "agc", "ns", "device", "device_reported", "ua_model", "ua_platform", "screen", "bluetooth_suspected", "browser", "native_language", "home_language", "grew_up", "lived_elsewhere", "lived_abroad", "abroad_years_total", "age_range", "sex",
        "years_english", "consent", "user_agent", "source", "prolific_pid"]
PUB = ROOT / "collect/public"


def channel(p):
    """Channel grade measured from the audio itself, never from what the browser claims.
    snr_db        : speech level (90th pct of 20 ms frame RMS) minus noise floor (10th pct)
    rolloff99_hz  : frequency below which 99% of speech-frame energy sits (dominated by low frequencies; crude)
    usable_bw_hz  : highest frequency where the speech spectrum stays >= 6 dB above the noise-frame spectrum
    margin_4_8k_db: median speech-over-noise margin in 4-8 kHz -- the band fricative measures need"""
    try:
        with wave.open(str(p)) as w:
            sr = w.getframerate(); raw = w.readframes(w.getnframes())
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        n = int(0.04 * sr); fr = x[:len(x)//n*n].reshape(-1, n)
        if len(fr) < 20: return dict(snr_db=None, rolloff99_hz=None, usable_bw_hz=None, margin_4_8k_db=None)
        db = 20*np.log10(np.sqrt((fr**2).mean(1)) + 1e-12); win = np.hanning(n)
        snr = float(np.percentile(db, 90) - np.percentile(db, 10))
        S = (np.abs(np.fft.rfft(fr[db > np.percentile(db, 75)] * win, axis=1))**2).mean(0)
        N = (np.abs(np.fft.rfft(fr[db < np.percentile(db, 15)] * win, axis=1))**2).mean(0)
        fq = np.fft.rfftfreq(n, 1/sr); cum = np.cumsum(S)/S.sum()
        margin = 10*np.log10(S/(N+1e-20)+1e-20); k = max(1, int(250/(fq[1]-fq[0])))
        sm = np.convolve(margin, np.ones(k)/k, mode="same"); above = np.where(sm >= 6)[0]
        return dict(snr_db=round(snr, 1), rolloff99_hz=int(fq[np.searchsorted(cum, 0.99)]),
                    usable_bw_hz=int(fq[above[-1]]) if len(above) else 0,
                    margin_4_8k_db=round(float(np.median(sm[(fq >= 4000) & (fq < 8000)])), 1))
    except Exception:
        return dict(snr_db=None, rolloff99_hz=None, usable_bw_hz=None, margin_4_8k_db=None)


def wav_seconds(p):
    try:
        with wave.open(str(p)) as w: return round(w.getnframes() / w.getframerate(), 1), w.getframerate()
    except Exception: return None, None


def main():
    rows = []
    for wav in sorted(D.rglob("*.wav")):
        js = wav.with_suffix(".json")
        m = json.load(open(js)) if js.exists() else {}
        sv = m.get("_server", {})
        secs, sr = wav_seconds(wav)
        ch = channel(wav); snr = ch["snr_db"]
        ua = m.get("userAgent", "")
        browser = ("Instagram" if "Instagram" in ua else "Facebook" if ("FBAN" in ua or "FBAV" in ua) else "WhatsApp" if "WhatsApp" in ua
                   else "Firefox-iOS" if "FxiOS" in ua else "Chrome-iOS" if "CriOS" in ua else "Edge-iOS" if "EdgiOS" in ua
                   else "Edge" if "Edg/" in ua else "Chrome" if "Chrome" in ua else "Firefox" if "Firefox" in ua else "Safari" if "Safari" in ua else "")   # every iOS browser carries the Safari token
        agc = m.get("autoGainControl")
        rows.append(dict(gain_db=m.get("gain_db"), browser=browser, **ch,
                         grade_vowel=(snr is not None and snr >= 12),
                         grade_fricative=(snr is not None and snr >= 15 and (ch["margin_4_8k_db"] or 0) >= 6 and (ch["usable_bw_hz"] or 0) >= 10000),
                         # provisional: amplitude measures need an unprocessed path; the flag is necessary but not sufficient
                         # (Android Chrome reports False while processing), so also require a real 4-8 kHz margin
                         grade_amplitude=bool(snr is not None and snr >= 15 and agc is False and (ch["margin_4_8k_db"] or 0) >= 6
                                              and not (m.get("clipped") or 0) and (m.get("raw_peak") or m.get("peak") or 0) < 0.98),
                         tag=sv.get("tag", wav.parent.name), group=sv.get("group", ""), invited_by=sv.get("invited_by", ""),
                         kind=sv.get("kind") or next((k for k in ("mictest", "passage", "monologue", "talk") if f"_{k}_" in wav.name), ""),
                         file=str(wav.relative_to(D)), received_utc=sv.get("received_utc", ""), seconds=secs,
                         sample_rate=sr or m.get("sampleRate"), peak=m.get("peak"), clipped=m.get("clipped"),
                         agc=m.get("autoGainControl"), ns=m.get("noiseSuppression"), device=m.get("device", ""),
                         device_reported=m.get("device_reported", ""), ua_model=m.get("ua_model", ""), ua_platform=m.get("ua_platform", ""), screen=m.get("screen", ""),
                         bluetooth_suspected=m.get("bluetooth_suspected"), native_language=m.get("native_language", ""),
                         grew_up=m.get("grew_up", ""), lived_elsewhere=m.get("lived_elsewhere", ""), age_range=m.get("age_range", ""), sex=m.get("sex", ""),
                         years_english=m.get("years_english", ""), consent=m.get("consent"), user_agent=m.get("userAgent", ""),
                         source=sv.get("source", ""), prolific_pid=sv.get("prolific_pid") or ""))
    with (D / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    by = defaultdict(Counter); secs = defaultdict(float); parts = defaultdict(set)
    for r in rows:
        k = r["kind"]
        if k.startswith("passage_p"): parts[(r["group"], r["tag"])].add(k[9:]); k = "part"
        if k.startswith("talk_"): k = "talk"
        if k.startswith("wordlist"): k = "wordlist"
        by[(r["group"], r["tag"])][k] += 1
        if k in ("passage", "part"): secs[(r["group"], r["tag"])] += (r["seconds"] or 0) if k == "part" else 0
        if k == "passage": secs[(r["group"], r["tag"])] = max(secs[(r["group"], r["tag"])], r["seconds"] or 0)
    print(f"{len(rows)} files -> {D/'manifest.csv'}\n")
    print(f"  {'group':<16}{'tag':<20}{'passage':>9}{'words':>6}{'talk':>6}{'free':>6}{'mictest':>8}{'passage audio':>15}")
    for (g, t), c in sorted(by.items()):
        pz = f"{c['passage']} full" if c["passage"] else (f"parts {len(parts[(g,t)])}/5" if parts[(g,t)] else "-")
        print(f"  {g:<16}{t:<20}{pz:>9}{c['wordlist']:>6}{c['talk']:>6}{c['monologue']:>6}{c['mictest']:>8}{secs[(g,t)]:>13.0f} s")
    groups = Counter(g for (g, t) in by if by[(g, t)]["passage"] or len(parts[(g, t)]) == 5)
    print("\n  speakers with a passage, by group:", dict(groups))
    print("\n  channel grades on passage files (measured from the audio, not the browser's flags):")
    for r in rows:
        if r["kind"] != "passage": continue
        print(f"    {r['file']:<44}{r['browser']:<8}SNR {r['snr_db']} dB, usable BW {r['usable_bw_hz']} Hz, 4-8k margin {r['margin_4_8k_db']} dB -> "
              f"vowels {'ok' if r['grade_vowel'] else 'NO'}, fricatives {'ok' if r['grade_fricative'] else 'no'}, amplitude {'ok' if r['grade_amplitude'] else 'no'}")
    if "--prolific" in sys.argv: prolific(rows)


def required_kinds():
    """The kinds a Prolific session must contain -- the same files upload.php reads, so the two never disagree."""
    j = lambda f: json.load(open(PUB / f))
    return (["mictest"] + [f"passage_p{i+1}" for i in range(len(j("passage3.parts.json")))]
            + [f"wordlist_{p['id']}" for p in j("wordlist.json")["pages"]] + [f"talk_{p['id']}" for p in j("prompts.json")])


def prolific(rows):
    """One line per Prolific participant: what is in, whether the session is complete, the weakest channel and the
    reading check, so a batch can be approved or rejected from one table. Rejection reasons are the ones Prolific
    accepts: incomplete, silent/unusable audio, wrong text (reading check)."""
    req = required_kinds(); reg_f = ROOT / "passage/v3run/speakers.json"
    reg = json.load(open(reg_f)) if reg_f.exists() else {}
    by = defaultdict(list)
    for r in rows:
        if r["source"] == "prolific": by[(r["prolific_pid"], r["tag"])].append(r)
    print(f"\n  Prolific participants ({len(by)}); required kinds: {len(req)}")
    print(f"  {'prolific_pid':<26}{'tag':<10}{'done':>6}{'missing':<34}{'min SNR':>8}{'BT':>4}{'read':>6}  {'first upload':<17}{'last':<17}verdict")
    for (pid, tag), rs in sorted(by.items(), key=lambda x: min(r["received_utc"] for r in x[1])):
        have = {r["kind"] for r in rs}; missing = [k for k in req if k not in have]
        snrs = [r["snr_db"] for r in rs if r["kind"] != "mictest" and r["snr_db"] is not None]
        bt = any(r["bluetooth_suspected"] for r in rs)
        rc = reg.get(tag, {}).get("reading_check", {}); read = rc.get("mean_coverage")
        when = sorted(r["received_utc"] for r in rs)
        verdict = ("incomplete" if missing else "check: reading" if rc and not rc.get("ok", True) else "check: SNR" if snrs and min(snrs) < 12
                   else "approve" if read is not None else "approve (not processed yet)")
        print(f"  {pid:<26}{tag:<10}{len(req)-len(missing):>3}/{len(req):<2}{(', '.join(missing) if missing else '-')[:33]:<34}"
              f"{(min(snrs) if snrs else float('nan')):>8.1f}{('yes' if bt else '-'):>4}{(f'{read:.2f}' if read is not None else '-'):>6}  {when[0][:16]:<17}{when[-1][:16]:<17}{verdict}")


if __name__ == "__main__":
    main()
