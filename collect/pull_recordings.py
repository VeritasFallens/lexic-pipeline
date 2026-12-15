#!/usr/bin/env python3
"""
Pull recordings (and the live token store) from the server using the admin token.

    python collect/pull_recordings.py                  # -> data/collect/<tag>/...  and collect/private/collect-tokens.json
    python collect/pull_recordings.py --tokens-only    # just refresh the local token store from the server

Only downloads files that are missing or whose size differs. Also refreshes the
local collect-tokens.json from the server's copy, so a local tool that later
uploads the store never overwrites sign-up links minted on the site.

refresh_tokens() is importable: the site's build and deploy tools (not in this
repo) call it before they read or ship the local store, so the local copy is
brought up to date at every point of use. The direction is always server ->
local; nothing here ever writes the server's store.
"""
import json, os, sys, urllib.request, urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # the project tree, whatever it is called
PRIV = ROOT / "collect/private"
DEST = ROOT / "data/collect"
BASE = "https://lexic.live/collect/upload.php"
STORE = PRIV / "collect-tokens.json"


def admin_token(store=None):
    store = store or json.load(open(STORE))
    return next(k for k, v in store["tokens"].items() if v["group"] == "admin")


def fetch(admin, timeout=60, **params):
    """GET upload.php as the admin. The token goes in the X-Lexic-Key header, never in the URL (URLs end up in logs)."""
    req = urllib.request.Request(BASE + "?" + urllib.parse.urlencode(params), headers={"X-Lexic-Key": admin})
    return urllib.request.urlopen(req, timeout=timeout)


def refresh_tokens(quiet=False, timeout=30):
    """Replace the local token store with the server's copy. Returns (ok, message).
    Downloads to a temp file, checks it parses and still carries an admin token, then renames it over the
    local file, so a failed or truncated download never leaves a broken store behind. Network failure is
    reported, not raised: callers fall back to the local copy and say so."""
    try:
        local = json.load(open(STORE)); admin = admin_token(local)
    except Exception as e:
        return False, f"local token store unreadable ({e}); nothing refreshed"
    tmp = STORE.with_suffix(".json.tmp")
    try:
        with fetch(admin, timeout, get="collect-tokens.json") as r: data = r.read()
        new = json.loads(data)
        if "tokens" not in new or admin not in new["tokens"]:
            return False, "server reply is not a token store with the admin token; local copy kept"
        tmp.write_bytes(data); os.replace(tmp, STORE)
    except Exception as e:
        if tmp.exists(): tmp.unlink()
        return False, f"could not fetch the server's token store ({e}); local copy kept ({len(local['tokens'])} tokens)"
    added = sorted(set(new["tokens"]) - set(local["tokens"]), key=lambda k: new["tokens"][k].get("created", ""))
    msg = f"token store refreshed from the server ({len(new['tokens'])} tokens"
    if added: msg += f"; {len(added)} new: " + ", ".join(new["tokens"][k]["tag"] for k in added)
    msg += ")"
    if not quiet: print(msg)
    return True, msg


def main():
    if "--tokens-only" in sys.argv:
        ok, msg = refresh_tokens(); print(msg) if not ok else None; sys.exit(0 if ok else 1)
    store = json.load(open(STORE))
    admin = admin_token(store)
    with fetch(admin, list=1) as r: lst = json.load(r)
    if not lst.get("ok"): sys.exit(lst)
    # deletions requested by contributors: remove every local trace (recordings, corpus/alignments, tables, report, registry entry)
    import shutil
    for d in lst.get("deleted", []):
        tag = d["tag"]
        for p in (DEST / tag, ROOT / "passage/v3run/speakers" / tag, ROOT / "passage/v3run/reports" / tag):
            if p.exists(): shutil.rmtree(p); print(f"  deleted locally on request: {p.relative_to(ROOT)}")
        regp = ROOT / "passage/v3run/speakers.json"
        if regp.exists():
            reg = json.load(open(regp))
            if tag in reg: del reg[tag]; json.dump(reg, open(regp, "w"), indent=1); print(f"  unregistered {tag}")
    got = 0
    stray = [f["path"] for f in lst["files"] if not f["path"].endswith((".wav", ".json"))]
    if stray: print(f"  NOTE: {len(stray)} non-recording file(s) sitting in the server's recordings folder (delete them there): {stray[:5]}{'…' if len(stray)>5 else ''}")
    for f in lst["files"]:
        if not f["path"].endswith((".wav", ".json")): continue
        dst = DEST / f["path"]
        if dst.exists() and dst.stat().st_size == f["bytes"]: continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            with fetch(admin, 300, get=f["path"]) as r, open(dst, "wb") as out: shutil.copyfileobj(r, out)
            got += 1
            print(f"  {f['path']}  {f['bytes']/1048576:.1f} MB")
        except Exception as e:
            print(f"  FAILED {f['path']}: {e}")
    # live token store -> local, so a later upload of the local store never clobbers server-minted links
    ok, msg = refresh_tokens(quiet=True)
    print(f"{got} new file(s) -> {DEST}; {msg}")


if __name__ == "__main__":
    main()
