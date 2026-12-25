#!/usr/bin/env python3
"""A day of the assistant's interactions, gathered for the nightly review (review/README.md).

Run as root: the recordings and the exchange log are root-only. Writes into OUT_DIR, chowned to OWNER:
  interactions.json  each request of the day: the exchange log's entry, merged with its recording's details
  journal.log        the server's journal for the day, without the HTTP and Spotify streaming noise, nor dry runs
  audio/             the day's WAVs, for a second transcription by Whisper (deleted after the review)

The first household's alone: another's are read only if its own config.local.json says so (`nightly_review`, AD-128).

  sudo review/collect.py 2026-10-21 /path/to/out ivan
"""
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

LIVE = Path("/opt/voice-assistant")
# Lines that say nothing of the family's requests: each speaker's fetch, the stream's listeners, the dry runs of
# the tests and of development sessions (AD-085), the requests a development session sends for real (AD-100)
NOISE = ("GET /", "POST /", "Spotify: listener", "Spotify: stream", "TTS stream ", "[dry run] ",
         "[test] ")


def reviewed() -> dict[str, Path]:
    """The folder of each household whose requests are read, by its name: "" is the first. Another is in only when its
    config.local.json has `"nightly_review": true`: without it, nothing of it leaves its folder (AD-128)."""
    folders = {"": LIVE}
    for config in sorted((LIVE / "households").glob("*/config.local.json")):
        try:
            agreed = json.loads(config.read_text()).get("nightly_review") is True
        except (OSError, ValueError, AttributeError):
            agreed = False
        if agreed:
            folders[config.parent.name] = config.parent
    return folders


def interactions(day: str, folder: Path) -> list:
    recordings = {}
    for details in sorted((folder / "recordings" / day).glob("*.json")):
        try:
            recordings[f"{day}/{details.stem}.wav"] = json.loads(details.read_text())
        except ValueError:
            pass
    try:
        log = json.loads((folder / "exchanges.json").read_text())
    except (OSError, ValueError):
        log = []
    merged = []
    for entry in log:
        if not str(entry.get("timestamp", "")).startswith(day):
            continue
        # The recording has VAD and wake word details the log lacks
        merged.append({**recordings.pop(entry.get("audio"), {}), **entry})
    # The log keeps only its last 50 exchanges: older voice requests of the day are in the recordings alone
    for audio, details in recordings.items():
        merged.append({"source": "voice", "audio": audio, **details})
    # A development session's requests, sent from this machine, are not the family's (AD-100)
    merged = [entry for entry in merged if entry.get("source") != "test"]
    return sorted(merged, key=_said_at)


def _said_at(entry: dict) -> str:
    """When a request was made, to sort by: the log's « 2026-10-21T08:00:00+02:00 », else its recording's name,
    « 2026-10-21/080000_000.wav », written alike."""
    if timestamp := entry.get("timestamp"):
        return timestamp[:19]
    return re.sub(r"/(\d\d)(\d\d)(\d\d)_.*", r"T\1:\2:\3", entry.get("audio") or "")


def of_reviewed(line: str, households) -> bool:
    """Whether a line of the journal may be read: the first household's, which says none, or a reviewed one's."""
    tag = re.search(r"\[household (\w+)\] ", line)
    return not tag or tag[1] in households


def journal(day: str, households) -> str:
    until = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    lines = subprocess.run(
        ["journalctl", "-u", "voice-assistant", "--since", day, "--until", until, "--no-pager", "-o", "cat"],
        capture_output=True, text=True, check=True,
        env={**os.environ, "TZ": "Europe/Paris"},  # the family's days, as the recordings': charras is on UTC
    ).stdout.splitlines()
    kept = (line for line in lines if not any(noise in line for noise in NOISE) and of_reviewed(line, households))
    return "\n".join(kept) + "\n"


def main():
    day, out, owner = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    (out / "audio").mkdir(parents=True, exist_ok=True)
    folders = reviewed()
    kept = []
    for folder in folders.values():
        entries = interactions(day, folder)
        kept += entries
        # Those of the requests kept: not a test's (AD-100)
        for wav in {folder / "recordings" / entry["audio"] for entry in entries if entry.get("audio")}:
            if wav.exists():
                shutil.copy(wav, out / "audio" / wav.name)
    (out / "interactions.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1, default=str))
    (out / "journal.log").write_text(journal(day, folders))
    for path in [out, *out.rglob("*")]:
        shutil.chown(path, owner, owner)
        path.chmod(0o700 if path.is_dir() else 0o600)


if __name__ == "__main__":
    main()
