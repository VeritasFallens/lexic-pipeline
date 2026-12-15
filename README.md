# lexic-pipeline

The processing side of [lexic.live](https://lexic.live), a pronunciation-research site. People read a short story and a word list and talk for a minute. A self-hosted server then measures their vowels and publishes a report back to them on the site.

It runs unattended on a self-hosted Fedora server: rootless podman on systemd timers, NVIDIA GPU passthrough and a heartbeat to the site's admin page. The [architecture](#architecture) section explains the operations choices.

This repo is a curated part of a private research project. It holds the processing pipeline, how it is deployed and scheduled, and the vowel synthesiser page. Participant recordings and measurements, the site's server-side upload API and the research log are not included, so the pipeline can't run end to end from this repo alone.

## Architecture

```mermaid
flowchart LR
  subgraph web["lexic.live (shared hosting)"]
    R[Browser recorder] -->|WAV uploads| U[upload API]
    U --> P[Speaker's report page]
  end
  subgraph srv["Processing server (Fedora, rootless podman)"]
    T[systemd timer, every minute] --> S[run.sh: anything new?]
    S -->|new uploads, quiet for 3 min| C[podman container: process_speaker.py]
  end
  S -.->|list files| U
  C -.->|pull recordings| U
  C -.->|push report + heartbeat| U
```

- **Polling, not webhooks.** The site is on shared hosting and can't call out to the server, so the server polls. The timer fires every minute, but the cheap check (`run.sh`, which `ops/bootstrap.sh` installs on the host) only fingerprints the site's file list. A full pass runs when the list has changed and the newest upload is at least 3 minutes old, so a speaker who is still recording isn't processed halfway. Two fallbacks: a pass runs anyway if uploads have kept arriving for 15 minutes, and every 4 hours regardless.
- **Rootless and unprivileged.** Passes run as a dedicated `accent` user with lingering enabled, inside rootless podman, with `flock` so passes never overlap. Logs go to the journal (`journalctl -t accent-pass`), because SELinux on Fedora refuses log files under `/opt`.
- **State outside the image.** Recordings, per-speaker tables and reports live in bind-mounted volumes. Rebuilding or replacing the image loses nothing.
- **GPU optional.** The image ships the CUDA 12.6 build of PyTorch, the last one that supports the server's Pascal-generation GTX 1060. It also runs on CPU. The GPU is passed in through CDI (`--device nvidia.com/gpu=all`).
- **Heartbeat.** Every pass reports its start, end, exit code and reason to the site, so the admin page shows when the server last ran. An optional `HEARTBEAT_URL` can ping an uptime monitor.

## Pipeline

`passage/process_speaker.py` is the driver: one command from a speaker's uploads to a live report. Like `make`, it skips each step when that step's output is newer than its inputs and the script that produces it. Each step runs in one of two conda environments inside the image.

| Step | Script | What it does |
|---|---|---|
| Stage | `build_part_corpus.py` | Pick the take of each recording to use, and lay out a corpus per story part |
| Transcript check | `check_transcript.py` | Transcribe each part with Whisper (large-v3-turbo) and compare it with the story text; parts read off-script are left out of scoring |
| Transcribe | `transcribe.py` | Whisper transcribes the free-talk recordings, which have no script, so they can be aligned like the story |
| Align | MFA 3.4.2 | Montreal Forced Aligner places every word and phone in time |
| Gate | `g1/framecheck.py` | A wav2vec2 frame classifier (charsiu) segments the audio a second time; vowels whose boundaries disagree with MFA's are dropped, and vowels MFA collapsed to 20 ms are re-cut from its spans |
| Score | `score_passage3.py` | Praat (through parselmouth) measures F1–F3 over the middle of each vowel and F1/F2 at 20 and 80 %, plus duration and pitch; tokens whose formant tracks are unstable or implausible are flagged |
| Merge | `merge_tokens.py` | One table per speaker; flags FLEECE and KIT tokens whose F2 is too low for this speaker's voice (a lost formant) |
| Features | `features.py`, `place_sets.py`, `separations.py` | Normalise for vocal tract size (Lobanov), group vowels by lexical set (KIT, FOOT, GOAT…), measure how far apart contrasting sets are |
| Report | `report.py`, `inspect_bundle.py` | Build the speaker's report against reference groups, and the data for the per-token inspector |
| Push | `collect/push_report.py` | Upload the report to the site |

The scorer measures each vowel by its lexical set (the word it is in), not by the phone label the aligner gives it. A word belongs to the same set in every accent; which sound realises it is what differs between accents.

## Vowel synthesiser

`collect/public/vowels.html` and `vowel-synth.js`: press anywhere on a vowel chart to hear the vowel made at that spot. It is a cascade formant synthesiser running in an AudioWorklet, with lip rounding, three voice sizes and r-colouring. A guided tour plays the GOAT and FACE glides of different accents. `passage/tour_paths.py` computes those paths from regional averages of the measured speakers, using only regions with at least 3 speakers, and writes `tour-paths.json`.

To run it locally:

```
cd collect/public && python3 -m http.server 8000
# then open http://localhost:8000/vowels.html
```

Sign-in and navigation (`session.js`, `site.js`) are the live site's. Without a sign-in the page works as a plain demo.

## Build

```
podman build -t accent-analyzer .
podman run --rm -v $PWD/data:/app/data -v $PWD/passage/v3run:/app/passage/v3run \
  -v $PWD/collect/private:/app/collect/private accent-analyzer --all-new --dry-run
```

The build downloads its own models (the MFA acoustic model and dictionary, charsiu, Whisper), so it needs nothing from a workstation. Setting up a processing host from scratch: `ops/bootstrap.sh`.

## History

Published in December 2026 from a private research project. The processing server has run this pipeline for lexic.live since 2026-10-04; this copy leaves out the participant data and research notes.

## Credits

- [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) and its `english_mfa` / `english_us_mfa` models
- [Praat](https://www.fon.hum.uva.nl/praat/) through [parselmouth](https://github.com/YannickJadoul/Parselmouth)
- [charsiu](https://github.com/lingjzhu/charsiu) frame-classification model
- [Whisper](https://github.com/openai/whisper)
- `test3/vowels.tsv`: vowel measurements from [LibriSpeech](https://www.openslr.org/12) speakers (CC BY 4.0), used as the native reference pool

## License

The code is MIT (see `LICENSE`). `test3/vowels.tsv` is derived from LibriSpeech and stays under its CC BY 4.0 licence.
