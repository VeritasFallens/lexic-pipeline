#!/usr/bin/env bash
# One-time setup of a processing host (Fedora Server or Ubuntu). Run as root:   ssh root@HOST 'bash -s' < ops/bootstrap.sh
# Then put the code tree in /opt/accent/tree and build the image there (podman build -t accent-analyzer .).
# Processing: a systemd timer runs /opt/accent/run.sh every minute as user `accent`; it polls the site's file list and runs
# a full pass only when something new has arrived and the uploader has been quiet for 3 min (or every 4 h regardless).
set -euo pipefail
if command -v dnf >/dev/null; then dnf install -y -q podman rsync git >/dev/null 2>&1 || true
else apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq podman rsync git ca-certificates >/dev/null; fi
id -u accent >/dev/null 2>&1 || useradd -m -s /bin/bash accent
mkdir -p /opt/accent && chown accent:accent /opt/accent
grep -q '^accent:' /etc/subuid || echo 'accent:100000:65536' >> /etc/subuid
grep -q '^accent:' /etc/subgid || echo 'accent:100000:65536' >> /etc/subgid
loginctl enable-linger accent
mkdir -p /home/accent/.ssh && cp /root/.ssh/authorized_keys /home/accent/.ssh/ && chown -R accent:accent /home/accent/.ssh && chmod 700 /home/accent/.ssh && chmod 600 /home/accent/.ssh/authorized_keys
cat > /opt/accent/run.sh <<'RUN'
#!/usr/bin/env bash
# Called every minute by the timer. Cheap check first: list the site's recordings (a few KB) and compare with the last
# list seen. A full pass (pull -> process new speakers -> refresh reports) runs only when the list changed AND the newest
# upload is at least QUIET seconds old (a contributor still uploading is left alone), or when FORCE_EVERY seconds have
# passed since the last full pass (safety net). Then a heartbeat to the site and an optional HEARTBEAT_URL ping.
cd /opt/accent/tree || exit 1
[ -f /opt/accent/env ] && . /opt/accent/env
QUIET=${QUIET:-180}; FORCE_EVERY=${FORCE_EVERY:-14400}; STARVE=${STARVE:-900}   # STARVE: run anyway if the list changed and the last pass is older than this, even while uploads keep coming
STATE=/opt/accent/state; mkdir -p $STATE
decide=$(python3 - "$QUIET" "$FORCE_EVERY" "$STATE" "$STARVE" <<'PY'
import calendar, json, sys, time, urllib.request, urllib.parse, hashlib, os
quiet, force_every, state = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; starve = int(sys.argv[4]) if len(sys.argv) > 4 else 900
store = json.load(open("/opt/accent/tree/collect/private/collect-tokens.json"))
admin = next(k for k, v in store["tokens"].items() if v["group"] == "admin")
try:
    lst = json.load(urllib.request.urlopen(urllib.request.Request("https://lexic.live/collect/upload.php?list=1", headers={"X-Lexic-Key": admin}), timeout=30))
except Exception as e:
    print("skip network"); sys.exit()
files = sorted(f["path"] + ":" + str(f["bytes"]) for f in lst.get("files", []) if f["path"].endswith(".wav"))
digest = hashlib.sha1("\n".join(files).encode()).hexdigest()
newest = max((f["mtime"] for f in lst.get("files", []) if f["path"].endswith(".wav")), default="")
last = open(f"{state}/digest").read().strip() if os.path.exists(f"{state}/digest") else ""
last_pass = float(open(f"{state}/last_pass").read()) if os.path.exists(f"{state}/last_pass") else 0
age = time.time() - calendar.timegm(time.strptime(newest[:19], "%Y-%m-%dT%H:%M:%S")) if newest else 1e9   # mtime is UTC: timegm, never mktime (which reads it as local time; on a host in daylight saving time a mktime+timezone form overstates the age by an hour, so the quiet period never holds)
deleted = lst.get("deleted", [])
if time.time() - last_pass > force_every: print("run periodic")
elif digest != last and age >= quiet: print("run new")
elif digest != last and time.time() - last_pass > starve: print("run starved")   # a crowd uploading back to back never leaves a 3-min gap; a speaker still mid-session is re-processed on the next pass anyway
elif digest != last: print(f"skip quiet {int(age)}s")
else: print("skip nochange")
PY
)
case "$decide" in
  run*) ;;
  *) exit 0 ;;
esac
start=$(date -u +%FT%TZ)
podman rm -f accent-pass >/dev/null 2>&1 || true
podman run --rm --name accent-pass --device nvidia.com/gpu=all \
  -v /opt/accent/tree/data:/app/data:z -v /opt/accent/tree/passage/v3run:/app/passage/v3run:z -v /opt/accent/tree/collect/private:/app/collect/private:z \
  accent-analyzer --pull --all-new --refresh-reports --jobs "$(nproc)"; rc=$?
end=$(date -u +%FT%TZ)
# remember what we processed (the list as it was when we started; anything uploaded during the pass triggers the next one)
python3 - "$STATE" <<'PY' || true
import json, sys, urllib.request, urllib.parse, hashlib, time
state = sys.argv[1]
store = json.load(open("/opt/accent/tree/collect/private/collect-tokens.json")); admin = next(k for k, v in store["tokens"].items() if v["group"] == "admin")
lst = json.load(urllib.request.urlopen(urllib.request.Request("https://lexic.live/collect/upload.php?list=1", headers={"X-Lexic-Key": admin}), timeout=30))
files = sorted(f["path"] + ":" + str(f["bytes"]) for f in lst.get("files", []) if f["path"].endswith(".wav"))
open(f"{state}/digest", "w").write(hashlib.sha1("\n".join(files).encode()).hexdigest()); open(f"{state}/last_pass", "w").write(str(time.time()))
PY
python3 - "$start" "$end" "$rc" "$decide" <<'PY' || true
import json, sys, urllib.request, urllib.parse
start, end, rc, why = sys.argv[1:5]
store = json.load(open("/opt/accent/tree/collect/private/collect-tokens.json")); admin = next(k for k, v in store["tokens"].items() if v["group"] == "admin")
body = urllib.parse.urlencode({"heartbeat": json.dumps({"started": start, "finished": end, "rc": int(rc), "host": "analyzer-server", "why": why})}).encode()
urllib.request.urlopen(urllib.request.Request("https://lexic.live/collect/upload.php", data=body, headers={"X-Lexic-Key": admin}), timeout=30).read()
PY
[ -n "${HEARTBEAT_URL:-}" ] && [ "$rc" = 0 ] && curl -fsS -m 10 "$HEARTBEAT_URL" >/dev/null 2>&1
exit $rc
RUN
chmod +x /opt/accent/run.sh && chown accent:accent /opt/accent/run.sh
# systemd timer (system-level, runs as accent; flock keeps passes from overlapping)
cat > /etc/systemd/system/accent-pass.service <<'SVC'
[Unit]
Description=Accent Coach processing pass
After=network-online.target
Wants=network-online.target
[Service]
Type=oneshot
User=accent
WorkingDirectory=/opt/accent
ExecStart=/usr/bin/flock -n /opt/accent/run.lock /opt/accent/run.sh
StandardOutput=journal
StandardError=journal
SyslogIdentifier=accent-pass
SVC
cat > /etc/systemd/system/accent-pass.timer <<'TMR'
[Unit]
Description=Check for new recordings every minute; full pass when there is work
[Timer]
OnBootSec=2min
OnUnitActiveSec=1min
Persistent=true
[Install]
WantedBy=timers.target
TMR
# (logs go to the journal: journalctl -t accent-pass -n 50; a file under /opt is refused by SELinux on Fedora)
systemctl daemon-reload && systemctl enable --now accent-pass.timer
echo "bootstrap done: $(podman --version), timer: $(systemctl is-active accent-pass.timer)"
