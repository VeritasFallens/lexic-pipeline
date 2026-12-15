#!/usr/bin/env python3
"""Push a speaker's generated report to the server so their link shows "See your analysis".

    python collect/push_report.py <tag> [--dir passage/v3run/reports/<tag>]
"""
import argparse, json, sys, urllib.request, uuid
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # the project tree, whatever it is called
BASE = "https://lexic.live/collect/upload.php"

def multipart(fields, files):
    b = uuid.uuid4().hex.encode(); body = b""
    for k, v in fields.items(): body += b"--" + b + f'\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    for k, (name, data, ctype) in files.items():
        body += b"--" + b + f'\r\nContent-Disposition: form-data; name="{k}"; filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'.encode() + data + b"\r\n"
    return body + b"--" + b + b"--\r\n", b.decode()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--dir")
    a = ap.parse_args(); d = Path(a.dir) if a.dir else ROOT/"passage/v3run/reports"/a.tag
    store = json.load(open(ROOT/"collect/private/collect-tokens.json")); admin = next(k for k, v in store["tokens"].items() if v["group"] == "admin")
    files = {"report_html": ("report.html", (d/"report.html").read_bytes(), "text/html"), "report_json": ("report.json", (d/"report.json").read_bytes(), "application/json")}
    for f in sorted(d.glob("inspect_p[1-5].json")):          # speech-inspector bundles (TASKS 23); legacy inspect_full.json is not sent
        files[f.stem] = (f.name, f.read_bytes(), "application/json")
    body, bnd = multipart({"k": admin, "report_for": a.tag}, files)
    req = urllib.request.Request(BASE, data=body, headers={"Content-Type": f"multipart/form-data; boundary={bnd}"})
    print(json.load(urllib.request.urlopen(req)))
    tok = next((k for k, v in store["tokens"].items() if v["tag"] == a.tag), None)
    if tok: print(f"view: {BASE}?k={tok}&report=1")

if __name__ == "__main__": main()
