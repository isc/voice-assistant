# Installation

A Linux server with an NVIDIA GPU (Ubuntu 24.04, the LLM served by Ollama, the server run by
systemd).

## Prerequisites

- Python 3.11+
- Linux with an NVIDIA GPU and its driver, for CUDA 13 (the STT, through onnx-asr, and Ollama's LLM)
- A Hugging Face account that accepted the conditions of [gradium/phonon-40m-fr](https://huggingface.co/gradium/phonon-40m-fr), the TTS model (gated, CC BY-NC 4.0)
- Home Assistant instance (optional, for device control; also gives the home's location and time zone)
- ESPHome device with wake word support (ESP32-S3, e.g. Home Assistant Voice PE)
- An OpenAI-compatible LLM endpoint: Ollama or llama.cpp locally, or a cloud API

All configuration goes through environment variables, listed in
[Environment variables](#environment-variables); [.env.example](.env.example) is the sample.

## Linux server

### Install

```bash
sudo apt install python3-venv ffmpeg
sudo locale-gen fr_FR.UTF-8                           # dates are spoken in French
sudo git clone https://github.com/isc/voice-assistant /opt/voice-assistant
cd /opt/voice-assistant
sudo python3 -m venv venv
sudo venv/bin/pip install -r requirements.txt -c constraints.txt
# The venv's CUDA 13 libraries, found by onnxruntime-gpu without LD_LIBRARY_PATH
NV=/opt/voice-assistant/venv/lib/python3.12/site-packages/nvidia
printf '%s\n' "$NV/cu13/lib" "$NV/cudnn/lib" | sudo tee /etc/ld.so.conf.d/voice-assistant-cuda.conf
sudo ldconfig
```

`constraints.txt` pins the versions charras runs (`pip freeze`, 2026-10-11): requirements are
unpinned, and a fresh install would otherwise pull versions this code never ran with
(aioesphomeapi 46 on that date). Refresh it with `venv/bin/pip freeze` after an upgrade.

`onnxruntime-gpu` alone: the CPU build, `onnxruntime`, installs the same module over it, and the STT
then runs on the CPU (AD-122). The journal says it at startup: `Parakeet STT model loaded (cuda)`.

The LLM, Ollama in Docker. With several cards, replace `--gpus all` by the voice server's card,
`--gpus device=<UUID>` from `nvidia-smi -L`, or the model spreads over all of them (charras: home-infra
`charras/SETUP.md` §7 and §23):

```bash
# The full SWA cache (~125 ms less a request, +1.9 GB); the projector, for audio and images the
# assistant does not send, on the CPU (-0.4 GB). AD-098, home-infra SETUP §7
docker run -d --name ollama --gpus all --restart unless-stopped \
  -e LLAMA_ARG_SWA_FULL=1 -e LLAMA_ARG_NO_MMPROJ_OFFLOAD=1 \
  -p 11434:11434 -v /opt/ollama:/root/.ollama ollama/ollama
docker exec ollama ollama pull gemma4:12b   # with its MTP draft, which Ollama runs: a turn in half the time
# Ollama gives it a 4096-token context on a 16 GB card; the prompt of a house with ~70 devices
# outgrows it. A derived model with 8192 shares the weights (+0.3 GB of VRAM):
docker exec ollama sh -c 'printf "FROM gemma4:12b\nPARAMETER num_ctx 8192\n" > /tmp/Modelfile-8k && ollama create gemma4:12b-8k -f /tmp/Modelfile-8k'
```

The TTS model, Phonon 40M French, downloads at the first start (~75 MB, into Hugging Face's cache)
with the token of an account that accepted its conditions; log it in once, as the service's user.
Later starts read the cache, network or not. The voices' model, CAM++ (28 MB, public), downloads there too;
without it a follow-up is answered whoever speaks (AD-134).

```bash
sudo venv/bin/hf auth login
```

### Configure

Config and secrets go in `/etc/voice-assistant.env`, readable by root only: fill in the ESP and
Home Assistant settings and uncomment the Ollama lines.

```bash
sudo install -m 600 .env.example /etc/voice-assistant.env
sudoedit /etc/voice-assistant.env
```

And the unit, `/etc/systemd/system/voice-assistant.service`:

```ini
[Unit]
Description=Voice Assistant orchestrator (STT/LLM/TTS + Home Assistant)
After=network-online.target docker.service
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/voice-assistant
EnvironmentFile=/etc/voice-assistant.env
ExecStart=/opt/voice-assistant/venv/bin/python voice_server.py
ExecReload=/bin/kill -HUP $MAINPID
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now voice-assistant
```

Deploying, reloading and logs: see [CLAUDE.md](CLAUDE.md#deployment-and-service-management).

## Google Calendar (optional)

Run the setup script (requires a browser):

```bash
python setup_calendar.py
```

It guides you through creating a Google Cloud project, enabling the Calendar API, and authorizing access. On completion, it saves the token to `token.json`. The server will automatically detect it on next start.

## Spotify (optional)

Needs Spotify Premium, `ffmpeg`, and two pieces:

1. **[go-librespot](https://github.com/devgianlu/go-librespot)**, a headless Spotify Connect
   player, on the same host as the server. It plays into a FIFO that the server streams to the
   speakers as MP3. Minimal `config.yml`:

   ```yaml
   device_name: Assistant vocal
   audio_backend: pipe
   audio_output_pipe: /run/go-librespot/pcm   # create it with mkfifo before starting (see below)
   audio_output_pipe_format: s16le
   external_volume: true                       # the speakers own the volume
   credentials:
     type: device_auth                         # pair once with the code it logs, at spotify.com/pair
   server:
     enabled: true
     address: 127.0.0.1
     port: 3678
   ```

   Start it with the FIFO's read end held open, e.g. `sh -c 'exec 3<>/run/go-librespot/pcm; exec go-librespot …'`:
   otherwise a restart of the voice server breaks the pipe, and go-librespot closes its output
   for good (it then reports playing while writing nothing).

2. **A Spotify developer app** (developer.spotify.com/dashboard, Web API) for search: set
   `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`. The session token go-librespot hands out
   is rate-limited on the Web API, so search needs an app of its own.

Music is enabled when go-librespot answers at startup. Speakers fetch the stream at
`/spotify/stream.mp3`, next to `/tts/`: a relay set up for `TTS_BASE_URL` must serve it too.

## Web UI

Open `http://localhost:8888/` for the debug interface (exchange log, timings, text input).
From a phone, without Tailscale: Tailscale Funnel publishes it at a path of its own, behind a key
given once per device (AD-048).

```bash
# once: the key, in the service's environment
echo "WEB_UI_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" | sudo tee -a /etc/voice-assistant.env >/dev/null
sudo systemctl restart voice-assistant
# funnel, never serve: on charras `serve` turns Funnel off for the whole node (home-infra SETUP §10)
sudo tailscale funnel --bg --set-path=/assistant http://127.0.0.1:8888
# the link to open on the phone, then « Installer l'application »
echo "https://charras-server.tailcef78d.ts.net/assistant/?k=$(sudo sed -n 's/^WEB_UI_KEY=//p' /etc/voice-assistant.env)"
```

A new key (edit the line, restart) locks out every device until it opens the new link.

## Another household

One server may serve a second family, which neither sees nor reaches the first (AD-128). It has its own homes, web app
link, history, timers and names; no music, photos or calendar, which are the first household's accounts. To add
`parents`, with one home, `strasbourg`:

1. Its folder, which the server otherwise makes at first start:

   ```bash
   sudo install -d -m 700 /opt/voice-assistant/households/parents
   ```

   In it, `config.local.json` (see `config.local.example.json`): its `family`, its `room_groups`, the devices never turned
   on by a request for a room (`"only_by_name": ["switch.prise_cuisine_prise"]`), those left to HA's own pages (`ignored`, AD-129). Its voice requests are not recorded, nor
   read by the nightly review, unless it agrees and the file says `"recordings_days": 90` and `"nightly_review": true`.
   A calendar of its own: its `token.json` and `client_secret.json` there.
2. In `/etc/voice-assistant.env`, backed up first; `SITES` and the rest stay as they are:

   ```bash
   HOUSEHOLDS=parents
   PARENTS_SITES=strasbourg
   PARENTS_WEB_UI_KEY=…        # generated as above, never WEB_UI_KEY's
   STRASBOURG_HA_URL=http://homeassistant-strasbourg.tailcef78d.ts.net
   STRASBOURG_HA_TOKEN=…
   # with a satellite:
   STRASBOURG_ESP_HOST=…
   STRASBOURG_ESP_NOISE_PSK=…
   STRASBOURG_TTS_BASE_URL=…   # where it fetches the replies, ending in /tts/
   STRASBOURG_PUBLIC_HOST=…    # only to tell a phone at home from one away
   ```

3. Restart. The server does not start if a site or a key is given twice. `curl -s localhost:8888/health` lists every home;
   the new link (`…/assistant/?k=<its key>`) shows its own alone.
4. On the tailnet, its Home Assistant (the address of its `HA_URL`) gets `/tts/` and nothing else from this server. The
   tailnet's policy has to let it reach port 8888, when a satellite or a speaker there is to play the replies.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `SITES` | (empty) | Comma-separated homes served by this server (`paris,charras`). Each then reads the satellite and Home Assistant settings below with its name as prefix (`PARIS_HA_URL`, `CHARRAS_ESP_HOST`…); `ESP_PORT`, `ESP_PASSWORD`, `ESP_NOISE_PSK`, `WAKE_WORDS` may stay unprefixed, shared. Empty: one site, unprefixed settings |
| `HOUSEHOLDS` | (empty) | Comma-separated other households (`parents`), kept apart from `SITES`'s (AD-128, « Another household » below). Each reads `<NAME>_SITES` and `<NAME>_WEB_UI_KEY`; its sites, their own prefixed variables, the satellite's password, key and wake words included |
| `ESP_HOST` | (empty) | ESPHome device IP or `name.local` (resolved by mDNS); empty for a site without satellite |
| `ESP_PORT` | `6053` | ESPHome native API port |
| `ESP_PASSWORD` | (empty) | Legacy password auth |
| `ESP_NOISE_PSK` | (empty) | Noise encryption key (preferred) |
| `WAKE_WORDS` | (empty) | Satellite wake words to keep active, by id (`okay_nabu,hey_jarvis`). Only this server can set them (AD-051); it does at each connection, which keeps them past a reflash or a new satellite. Empty leaves the satellite's own |
| `LLM_URL` | `http://localhost:11434/v1/chat/completions` (Ollama) | OpenAI-compatible endpoint |
| `LLM_API_KEY` | (empty) | If set, enables cloud mode (bearer auth, provider's default reasoning). Empty on the server |
| `LLM_MODEL` | (required) | Model name: `gemma4:12b-8k` on the server's Ollama (gemma4:12b with an 8192-token context, see INSTALL.md), e.g. `gpt-5.4-nano` in the cloud |
| `LLM_REASONING_EFFORT` | `none` local, unset cloud | Reasoning budget for thinking models. Keep `none` locally — thinking costs ~10s/round and empties `content` |
| `HA_URL` | (required) | Home Assistant URL |
| `HA_TOKEN` | (empty) | HA long-lived access token |
| `HTTP_PORT` | `8888` | HTTP server port (TTS files + web UI) |
| `TTS_BASE_URL` | `http://<LAN IP>:<HTTP_PORT>/tts/` | URL the ESP fetches TTS files from, ending in `/`. Set it when the ESP reaches `/tts/` through a relay on another network |
| `PUBLIC_HOST` | (empty) | Per site: a name resolving to the home's internet address (its Freebox's `….fbxos.fr`). Through Funnel, a phone on that home's Wi-Fi gets it without choosing (its IPv4, or its IPv6 /64) |
| `CALENDAR_CREDENTIALS` | `client_secret.json` | Google OAuth credentials file path |
| `CALENDAR_TOKEN` | `token.json` | Google OAuth token file path |
| `SPOTIFY_CLIENT_ID` / `SPOTIFY_CLIENT_SECRET` | (empty) | Spotify developer app, for search (client credentials). Music is enabled when go-librespot answers |
| `SPOTIFY_LIBRESPOT_URL` | `http://127.0.0.1:3678` | go-librespot API |
| `SPOTIFY_PCM_FIFO` | `/run/go-librespot/pcm` | FIFO go-librespot writes its PCM into |
| `WEB_UI_KEY` | (empty) | Key of the web UI's link through Tailscale Funnel (`/assistant/?k=<key>`); empty, Funnel gets 401 everywhere |
| `IMMICH_URL` | `http://localhost:2283` | Immich, for the family's photos (AD-112) |
| `IMMICH_API_KEY` | (empty) | A key of Immich's with `asset.read`, `asset.view`, `map.read`, `person.read`; empty, no photo tools |
| `DRAWING_GPU` | (empty) | The UUID of the card that draws the pictures made up on request (AD-145, `nvidia-smi -L`), with 7.5 GB free: not the LLM's. Empty, no drawing tool |
| `SD_DIR` | `/opt/sd` | stable-diffusion.cpp's `bin/sd-cli`, `lib/` and `models/` (Z-Image-Turbo, its text encoder and VAE) |
| `RECORDINGS_DAYS` | `90` | Days voice requests are kept in `recordings/` (one folder per day, mode 700); `0` turns recording off |
