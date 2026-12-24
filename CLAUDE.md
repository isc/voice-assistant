# Voice Assistant Server

Custom voice assistant replacing Home Assistant's voice pipeline. Runs on ESPHome hardware (ESP32-S3 with wake word), fully local STT/TTS, with cloud or local LLM.

It runs on a Linux server with an NVIDIA GPU, charras ([Deployment](#deployment-and-service-management)).

## Architecture

```
ESP (wake word) ─┐
Phone (web app) ─┴→ audio stream → voice_server.py / web_ui.py
                                   ├─ stt.py (Parakeet: onnx-asr on CUDA) → transcript
                                   ├─ voiceprint.py (CAM++, CPU) → whether a follow-up is in the voice that asked
                                   ├─ llm.py (OpenAI-compatible: Ollama, or cloud) → tool calls or text
                                   │    ├─ ha_client.py → Home Assistant REST API
                                   │    ├─ weather.py → Open-Meteo API (free, no key)
                                   │    ├─ places.py → Photon + Nominatim (OpenStreetMap, free, no key): shops, opening hours
                                   │    ├─ calendar_client.py → Google Calendar API (OAuth2)
                                   │    ├─ spotify.py → go-librespot (playback) + Spotify Web API (search)
                                   │    ├─ images.py → Wikipedia / Openverse (free, no key) → the web app, or cast to a Nest Hub
                                   │    ├─ drawings.py → Z-Image (sd-cli, the bottom card): a picture made up → the web app, or cast to a Nest Hub
                                   │    └─ photos.py → Immich (the family's photos) → the web app, or a slideshow on a Nest Hub
                                   ├─ tts.py (Phonon 40M, CPU) → FLAC file
                                   ├─ web_ui.py → the web app on :8888 (static/index.html)
                                   └─ push.py → Web Push: a timer set from a phone rings there
```

## Where the detail is

This file holds what every session needs. The rest is in `.claude/rules/`, loaded when Claude reads the files it is
about with the Read tool; **`cat` or `grep` does not load it: read it yourself before changing that part.**

| Part | Files | Rule file |
|---|---|---|
| A request: pipeline, sites, tool loop, history, prompt, follow-ups | `voice_server.py`, `llm.py`, `sites.py`, `vad.py`, `language.py`, `recordings.py` | `conversation.md` |
| The home's devices: names and rooms, heating, locks, doors, alarm, vacuum | `ha_client.py`, `vacuum_schedules.py` | `devices.md` |
| The web app, its access, push, timers | `web_ui.py`, `static/`, `push.py`, `timer.py` | `web-app.md` |
| STT, TTS, voices, the GPU shared with Ollama | `stt.py`, `tts.py`, `voiceprint.py`, `onnx_gpu.py`, `requirements.txt` | `speech-gpu.md` |
| Spotify, pictures, the family's photos | `spotify.py`, `images.py`, `drawings.py`, `photos.py` | `music-pictures.md` |
| Weather, places, the calendar | `weather.py`, `places.py`, `calendar_client.py`, `setup_calendar.py` | `services.md` |

- `DECISIONS.md`: why, by number (AD-…): what was tried, measured, ruled out. Long: search it for the number.
- `INSTALL.md`: the host's setup and every environment variable. `ROADMAP.md`: what comes next.
- `review/README.md`: the nightly review (AD-074), in which Claude Code reads the day's interactions, fixes the obvious
  bugs (pushed and deployed) and puts its proposals in Ivan's list « À traiter », each opening a Desktop session.
- `firmware/README.md`: how the Voice PE firmware is built and flashed (our build of 26.9.0 with ESPHome 2026.9.1,
  AD-054). `hardware/echo-dot-5/`: teardown notes towards a replacement board, nothing designed yet.

**Adding to these files**: the rule and its reason in a sentence, in the part's rule file; the story and the
measurements in `DECISIONS.md`. Here, only what holds whatever the part.

## What holds everywhere

- **The model never unlocks nor disarms.** `unlock` and `disarm_alarm` only propose a button in the web app, and
  `HAClient.unlock` / `HAClient.disarm` are called by `confirm` alone (AD-068, AD-083). `call_service` refuses
  `lock.unlock`, `lock.open`, `alarm_disarm`, `alarm_trigger` and the `button` domain. The one door opened by voice is
  Paris's street door, and its button the one ever pressed: Ivan's choice (AD-111).
- **One server, several homes** (`sites.py`): `ha_client`, `conversation`… are read from the active site; a call that
  names another home runs serving that home (`_at`).
- **Households never mix** (AD-128): Paris and Charras are one, another family's homes another. A request reaches
  `server.sites`, never `server.every_site`; a new state, file or account goes on `Site` or `Household`, never on the server
  or a module; a name of the family never goes into code or prompts shared by all.
- **A development request is told apart by where it comes from**: from this machine itself (loopback), it acts for real
  but keeps a conversation of its own, which the nightly review leaves out (AD-047, AD-100).
- **The system prompt is static**: what changes (time, timers, music, a ring at the door) goes in a context message just
  before the request, so that Ollama reuses its prompt cache (~1.9 s otherwise).
- **The top GPU is full**: this server (~3.1 GB) shares its 16 GB with Ollama. Any other GPU job goes to the bottom
  card (home-infra `charras/SETUP.md` §23).
- **The internet reaches the web UI** through Tailscale Funnel, behind the `WEB_UI_KEY` cookie (AD-048): a new route
  stays under `web_ui.access_control` and `cross_site_guard`, and URLs in `static/` are relative (`/` and `/assistant/`).
- **Secrets**: the server only reads env vars, from `/etc/voice-assistant.env`. Its Web Push key it makes itself, in
  `push.json` (AD-070). The family's names and rooms are in `config.local.json`, gitignored.

## Deployment and service management

The live server is charras-server: `/opt/voice-assistant`, a root-owned checkout of `main` with
its own `venv`, run by `voice-assistant.service` (systemd, `/etc/systemd/system/`) with config and
secrets in `/etc/voice-assistant.env`. Beside it: Ollama in Docker (container `ollama`, port
11434) and `go-librespot.service` for Spotify. Host setup (CUDA libraries, locale, Ollama model):
home-infra `charras/SETUP.md` §7–8b.

```bash
sudo git -C /opt/voice-assistant pull     # deploy main
cd /opt/voice-assistant && sudo venv/bin/pip install -r requirements.txt -c constraints.txt   # after a change to either
sudo systemctl restart voice-assistant    # after code or env changes
sudo systemctl reload voice-assistant     # SIGHUP → hot-reload HA entities
sudo systemctl stop voice-assistant       # SIGTERM → graceful shutdown
systemctl status voice-assistant
journalctl -u voice-assistant -f          # logs
```

`systemctl restart` returns before the models are loaded: the server is up once the journal says
`Server running` (`Fatal error` otherwise), or `curl -s localhost:8888/health` answers 200. There, `status: degraded` with `device: cpu` under `stt`: Parakeet runs on the CPU: the card was full (AD-055), or this onnxruntime has no CUDA, an ERROR in the journal (AD-122). The TTS is always on the CPU (AD-103).

## Tests

Run them with the server's venv, on the server (`/opt/voice-assistant/venv/bin/python`).

- `test_unit.py`: about 3 s, no network, no model. Before every commit: `.githooks/pre-commit` runs it, once
  a clone has `git config core.hooksPath .githooks` (set on charras).
- A request to try on the house itself, a light really switched: `curl localhost:8888/api/send` from charras, a
  test by where it comes from (AD-100). `/api/dry-run` when the call alone matters: nothing runs.
- A change to what the model reads (system prompt, tool descriptions, tool results) or to how a call finds its
  device: `test_scenarios.py` (fake homes, every call run) and `test_hard_cases.py` (dry runs on the live server),
  10 runs of the cases concerned, before and after. « Before » is a worktree at `main` running this checkout's
  `test_scenarios.py`; the counts go into the decision in `DECISIONS.md`. A case DECISIONS.md records a model
  getting wrong becomes a scenario, or a hard case when a dry run's « OK » cannot mislead it.
- Each night, after its review, `review/nightly.py` runs both, 3 times, against the code deployed, and puts in
  Ivan's list a turn that lost 2 passes or its last one, until it is back up (AD-085, AD-124). Not on each
  commit: they take the GPU the family talks to by day, and a turn's count moves by about 2 of 10 from run to
  run. A turn that moves so is listed in `UNSTABLE` (`review/nightly.py`), flagged only when its fall holds two
  nights.

| File | Purpose |
|---|---|
| `test_e2e.py` / `test_hard_cases.py` | Dry runs (AD-047) judged on their tool calls, a device tool's with the devices it would reach (`devices`, AD-125): 23 everyday requests; the requests DECISIONS.md records a model getting wrong, several runs each (AD-081). `VOICE_SERVER` points them at a test server |
| `test_scenarios.py` | Conversations replayed with the real LLM against fake homes whose device states each scenario sets, the server's own code running every call (AD-084): what a dry run's « OK » cannot show, a speaker offline, a state read. The homes' devices come from the live server's `/api/snapshot` (this machine only) |

## Conventions

- All code and comments in English. French only in user-facing LLM prompts and TTS output.
- No long `sleep` delays — use polling or signal-based waiting.
- Architectural decisions documented in `DECISIONS.md`.
- Never `git commit --amend` — always new commits.

## Commit straight to `main`

No pull request: single maintainer, no reviewer, so a PR is a branch, a push and a merge to reach
the commit that could have been made directly. Commit to `main` and push (from a worktree:
`git push origin HEAD:main`). The commit message then carries the reasoning — what was tried,
measured, ruled out — since there is no PR description to hold it.

Then deploy it to the live server: see [Deployment](#deployment-and-service-management).
