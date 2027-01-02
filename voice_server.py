#!/usr/bin/env python3
"""
Custom Voice Assistant Server for ESPHome
Replaces Home Assistant for the voice pipeline
"""

import asyncio
import contextlib
import datetime
import json
import locale
import logging
import os
import re
import secrets
import signal
import socket
import sys
import tempfile
import time
from collections import defaultdict
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable, Coroutine, Dict, Optional
from urllib.parse import urljoin

import aiohttp
from aioesphomeapi import (
    APIClient,
    APIConnectionError,
    ButtonInfo,
    MediaPlayerCommand,
    MediaPlayerEntityState,
    MediaPlayerInfo,
    MediaPlayerState,
    VoiceAssistantEventType,
    VoiceAssistantTimerEventType,
)
from aioesphomeapi.core import TimeoutAPIError
from aioesphomeapi.reconnect_logic import ReconnectLogic
from aiohttp import web

import onnx_gpu
import vacuum_schedules
import voiceprint
from ha_client import (
    ALARM_MODES,
    CLIMATE_MODES,
    HOME_DEVICES,
    VACUUM_ACTIONS,
    ToolResult,
    about_a_door,
    about_the_climate,
    alarm_mode,
    asks_every_room,
    asks_heating_on,
    asks_several_climates,
    asks_whole_house,
    climate_alone,
    cover_all_the_way,
    fold,
    is_whole_house,
    mode_named,
    names_the_climate,
    normalize,
    quieted,
    turns_by_name,
    words,
)
from drawings import Drawings, Painter, asks_a_drawing
from images import find_image
from photos import UNSEEN, Immich, Slideshow, summary
from calendar_client import EVENT_WRITES, asks_event, days_ahead, names_a_day, week_end_said, with_a_reminder
from places import address_of, day_said, find_place
from push import Push
from recordings import RECORDINGS_DAYS, Recordings
from sites import Conversation, Household, Site, Voice, load_households, site_at_address
from spotify import CONTROLS, Spotify, SpotifyError, SpotifyNotConnected, SpotifySearchError
from timer import Timer, due_at, saved, seconds_until
from vad import (
    APP_QUIET_LEVEL,
    FOLLOW_UP_SKIP,
    MAX_SECONDS,
    WAIT_FOR_FOLLOW_UP,
    WAIT_FOR_SPEECH,
    SpeechEnd,
    Transcribed,
    quiet_speech,
)
from web_ui import write_private

logger = logging.getLogger(__name__)

try:
    locale.setlocale(locale.LC_TIME, "fr_FR.UTF-8")
except locale.Error:
    pass  # Fall back to system locale

# Configuration via environment variables; satellite and Home Assistant are per site (sites.py)
LLM_URL = os.environ.get("LLM_URL", "http://localhost:11434/v1/chat/completions")  # Ollama
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "")
# The family's photos (AD-112): a read-only key of Immich's; without one, no photos
IMMICH_URL = os.environ.get("IMMICH_URL", "http://localhost:2283")
IMMICH_API_KEY = os.environ.get("IMMICH_API_KEY", "")
HTTP_PORT = int(os.environ.get("HTTP_PORT", "8888"))
# Devices re-read from Home Assistant this often (and a Home Assistant that was down, retried)
_HA_REFRESH_SECONDS = 300
# STT or TTS on the CPU, CUDA having failed at load: how often to try it again (AD-055)
_GPU_RETRY_SECONDS = 60
# How often Ollama is asked whether it still has the model: gone after a restart of charras or of Ollama (AD-101)
_LLM_CHECK_SECONDS = 60
# A satellite whose microphone stuck low restarted at most this often, once idle, as checked this often (AD-113)
_SATELLITE_RESTART_EVERY = 3600
_SATELLITE_IDLE_POLL = 5
# A RUN_END sooner than this after STT_VAD_END the ESP ignores, and stays thinking (AD-036)
_THINKING_SETTLES = 0.1
# A tool result kept in history this long at most (a weather or calendar answer runs to 1 kB)
_HISTORY_RESULT_CHARS = 300
# Where a picture asked from the web app shows, and that the screen shows it only when named: the model said the
# photos were on « l'écran », that only « l'écran principal de la maison » could show them, and never cast them to
# the Google Home asked (AD-114). That last part is the model's alone (AD-120)
_ONLY_NAMED = " (celui de la maison seulement si on le nomme)"
IN_APP = f"sur l'écran de ce téléphone, dans l'application{_ONLY_NAMED}"


def _pictures_shown(text: str) -> ToolResult:
    """The result of pictures shown, its reminders the model's alone (AD-120)."""
    return ToolResult(text, text.replace(_ONLY_NAMED, "").replace(UNSEEN, ""))


# What these read changes: in a conversation that holds one's result, the model is told to read again. Asked again, the
# attic's temperature, the weather, an air conditioner turned off since were said from the history, 30 times out of 30.
# In the system prompt, it cost a request that reads nothing: « ouvre à la personne qui sonne » went to the other home (AD-132)
_READINGS = {"get_state", "get_sensor", "get_weather"}
# Calls that change nothing: a reply after them alone has nothing done to announce (AD-133)
_READS = _READINGS | {"query_calendar", "find_place"}
# What a reply says that no call of its turn backs, each challenged once: what the log calls it, what the model is told.
# A turn ends with its reply: nothing keeps a promise made in it
_CHALLENGES = {
    # « c'est fait, j'ai ouvert les volets », nothing called: false by construction (AD-078)
    "no call": (
        "Action claimed with no function call",
        "Tu viens d'annoncer une action, faite ou à faire, alors que tu n'as appelé AUCUNE fonction : rien n'a été "
        "fait. Appelle maintenant les fonctions nécessaires. Si la demande n'exige aucune action, réponds sans "
        "prétendre agir.",
    ),
    # The calendar read, two lessons found, « c'est fait, j'ai annulé les deux cours », none deleted (AD-133)
    "read": (
        "Change claimed after calls that only read",
        "Tu annonces un changement alors que tu n'as fait que lire : rien n'a été changé. Appelle maintenant la "
        "fonction qui le fait ; s'il faut d'abord une précision, demande-la sans prétendre avoir agi.",
    ),
    # update_event had nothing to change: « je vais essayer de le retirer de votre agenda tout de suite » (AD-133)
    "promise": (
        "Action promised after a call that failed",
        "Tu annonces que tu vas agir, mais ta réponse termine ce tour : rien de plus ne sera fait après elle. "
        "Appelle maintenant la fonction qu'il faut, ou dis ce qui n'a pas pu être fait, sans rien promettre.",
    ),
}
_NOT_DONE = "Désolé, je n'ai pas réussi à faire ça."  # the reply in place of a claim the challenge did not undo
_READ_AGAIN = (
    "Un état, une mesure et la météo changent : relis-les à chaque fois qu'on te les demande, même si tu viens de les "
    "donner dans la conversation."
)


# While a request is heard, the HA speakers playing are turned down to this share of their volume
_DUCKED_SHARE = 0.2
# A spoken request the LLM still answers after this long hears « Un petit instant. » (AD-079): 6 % of the
# 157 recorded by 2026-10-24, the slowest up to 15 s (the model loaded again)
_WAIT_PHRASE_AFTER = 5
_WAIT_PHRASE = "Un petit instant."  # « Un instant. » alone, Kokoro's came out « Un estompe » to Whisper
# Said when speech after the wake word came out of Parakeet as nothing, then listened for again (AD-094)
_ASK_AGAIN = "Je n'ai pas compris, tu peux répéter ?"
# In the context message while someone has just rung at the building door: plain « ouvre la porte » is that door, not
# the flat's (AD-111). There, not in the system prompt, which stays the same for Ollama's cache
_RANG = "On vient de sonner à l'interphone de l'immeuble : « ouvre la porte » seul, c'est open_building_door."
# Before a satellite's follow-up in another voice than its conversation's request (AD-134)
_ANOTHER_VOICE = (
    "ATTENTION : la phrase qui suit a été dite par une AUTRE personne que celle qui te parlait, sans doute à quelqu'un "
    "d'autre dans la pièce. Ne réponds et n'agis que si c'est clairement une demande pour toi (un ordre, une question) "
    "ou la réponse à ta dernière question. Sinon (remarque, commentaire, simple information qui ne te demande rien, "
    "phrase incompréhensible, conversation entre personnes), ne dis rien et ne fais rien : appelle seulement "
    "end_conversation."
)


# French web radio streams. All MP3: the Voice PE does not decode AAC.
# URLs checked 2026-10-10 (audio/mpeg, MP3 frame sync), the web radios' and Musiq3's 2026-12-13; NRJ group and
# RMC move theirs.
_STATIONS = [
    # (display name, stream URL, other names it answers to)
    ("France Inter", "https://icecast.radiofrance.fr/franceinter-midfi.mp3", ()),
    ("France Info", "https://icecast.radiofrance.fr/franceinfo-midfi.mp3", ("info",)),
    ("France Culture", "https://icecast.radiofrance.fr/franceculture-midfi.mp3", ("culture",)),
    ("France Musique", "https://icecast.radiofrance.fr/francemusique-midfi.mp3", ("musique",)),
    # France Bleu became "ici" in 2025; fb1071 is ici Paris (ex-France Bleu Paris 107.1)
    ("ici Paris", "https://icecast.radiofrance.fr/fb1071-midfi.mp3", ("ici", "France Bleu", "France Bleu Paris", "bleu")),
    ("FIP", "https://icecast.radiofrance.fr/fip-midfi.mp3", ()),
    ("Mouv'", "https://icecast.radiofrance.fr/mouv-midfi.mp3", ()),
    ("RTL", "https://streamer.radio.rtl.fr/rtl-1-48-192", ()),
    ("Europe 1", "https://europe1.lmn.fm/europe1.mp3", ()),
    ("RMC", "https://audio.bfmtv.com/rmcradio_128.mp3", ()),
    ("NRJ", "https://scdn.nrjaudio.fm/audio1/fr/30001/mp3_128.mp3", ()),
    ("Skyrock", "http://icecast.skyrock.net/s/natio_mp3_128k", ()),
    ("Nostalgie", "https://streaming.nrjaudio.fm/oug7girb92oc?origine=fluxradios", ()),
    ("Chérie FM", "https://streaming.nrjaudio.fm/oubqggj25zuw?origine=fluxradios", ("Chérie",)),
    ("Rire et Chansons", "https://streaming.nrjaudio.fm/ou8o8xgk7oiu?origine=fluxradios", ("Rire & Chansons",)),
    ("TSF Jazz", "https://tsfjazz.ice.infomaniak.ch/tsfjazz-high.mp3", ("jazz",)),
    ("Radio Classique", "https://radioclassique.ice.infomaniak.ch/radioclassique-high.mp3", ("classique",)),
    ("RFI", "https://live02.rfi.fr/rfimonde-64.mp3", ()),
    ("Musiq3", "https://radios.rtbf.be/musiq3-128.mp3", ("Musique 3", "Musique trois")),
]


# The web radios of one station, (its name, its other names, their URL, [(name, stream, *other names)]): each by its
# name, with its station's or alone. Alone, a name that is already another's stays it: « jazz » is TSF's
_WEB_RADIOS = [
    ("France Musique", (), "https://icecast.radiofrance.fr/francemusique{}-midfi.mp3", [
        ("Classique Easy", "easyclassique"),
        ("Classique Plus", "classiqueplus"),
        ("Classique Love", "classiquelove"),
        ("Concerts", "concertsradiofrance"),
        ("La Baroque", "baroque"),
        ("Opéra", "opera"),
        ("La Jazz", "lajazz"),
        ("La Contemporaine", "lacontemporaine"),
        ("Piano Zen", "pianozen"),
        ("Ocora", "ocoramonde", "Ocora Musiques du monde", "Musiques du monde"),
        ("Musiques de Films", "labo", "Films", "La B.O."),
    ]),
    ("Musiq3", ("Musique 3", "Musique trois", "RTBF"), "https://radios.rtbf.be/wr-m3-{}-128.mp3", [
        ("Baroque", "baroque"),
        ("Jazz", "jazz"),
        # « Musiq3 Romantique » until it was renamed: its stream kept the name
        ("Top du Classique", "romantique", "Romantique"),
    ]),
]  # fmt: skip
_STATIONS += [
    (
        f"{owner} {name}",
        url.format(stream),
        (*(f"{prefix} {one}" for prefix in (owner, *owner_also) for one in (name, *also)), name, *also),
    )
    for owner, owner_also, url, radios in _WEB_RADIOS
    for name, stream, *also in radios
]

# Words around a station's name that name none
_NOT_A_STATION = {"radio", "webradio", "web", "station", "direct", "streaming", "fm", "sur", "depuis", "par", "en"}
# As Parakeet and the model write French names said with English words: « Classic Izzy » (Strasbourg, 2026-12-13)
_STATION_SPELLINGS = {"classic": "classique", "izzy": "easy", "izi": "easy", "isy": "easy"}


def _station_words(name: str) -> tuple[str, ...]:
    said = [word for word in re.findall(r"\w+", normalize(name)) if word not in _NOT_A_STATION]
    return tuple(_STATION_SPELLINGS.get(word, word).rstrip("s") for word in said)


# By their words in any order, « Classique Plus de France Musique », then in one word, « Europe1 », « N.R.J. »: the
# first station to claim a name keeps it
_STATION_NAMES: Dict[frozenset, tuple[str, str]] = {}
for _in_one_word in (False, True):
    for _display, _url, _aliases in _STATIONS:
        for _words in map(_station_words, (_display, *_aliases)):
            _key = frozenset({"".join(_words)} if _in_one_word else _words)
            _STATION_NAMES.setdefault(_key, (_display, _url))
_STATION_URLS = {url for _, url, _ in _STATIONS}


def _ollama_endpoint(path: str) -> Optional[str]:
    """An endpoint of Ollama's own API, when the LLM is a local Ollama's model (llama-server answers it 404)."""
    if LLM_API_KEY or not LLM_MODEL or not LLM_URL.endswith("/v1/chat/completions"):
        return None
    return LLM_URL.removesuffix("/v1/chat/completions") + path


def _resolve_station(name: str) -> Optional[tuple[str, str]]:
    """A station's (display_name, url) by its name, or by a part of it that is no other's (« inter »); None if
    unknown or ambiguous. A name that says more than a station's is another's: « Classique Plus » played Radio
    Classique, « Classic Izzy » ici Paris, whose « ici » it holds (Strasbourg, 2026-12-13)."""
    said = _station_words(name or "")
    if not said:
        return None
    if found := _STATION_NAMES.get(frozenset(said)) or _STATION_NAMES.get(frozenset({"".join(said)})):
        return found
    matches = {station for station_words, station in _STATION_NAMES.items() if station_words.issuperset(said)}
    return matches.pop() if len(matches) == 1 else None


def _speaker_left_on(entities: dict, urls: set[str]) -> Optional[tuple[str, str]]:
    """The HA media player left playing one of urls, with that URL; None if none is."""
    return next(
        (
            (entity_id, info["attributes"]["media_content_id"])
            for entity_id, info in entities.items()
            if info["state"] in ("playing", "paused") and info["attributes"].get("media_content_id") in urls
        ),
        None,
    )


# A home that is none of this household's, named or not: the others' are never said (AD-128)
_NO_SUCH_HOME = "Rien n'a été fait : cette maison est inconnue ici"
# The result of an action on several rooms that the request did not say (AD-058)
_WHICH_ROOM = "Rien n'a été fait : la demande ne dit pas dans quelle pièce. Demande laquelle."
# A door is unlocked, an alarm disarmed, from the web app alone, by a tap on the button its request shows, this
# long (AD-068, AD-083)
CONFIRM_SECONDS = 120


@dataclass(frozen=True)
class _Confirmable:
    verb: str  # what the button says
    stays: str  # what stays as it is until the tap, for the model to say
    refusal: str  # the satellite's answer, from which nothing is confirmed
    method: str  # the HAClient method that does it, called by confirm() alone


_CONFIRMABLE = {
    "unlock": _Confirmable(
        "Déverrouiller",
        "{name} reste fermée",
        "Rien n'a été fait : l'enceinte n'ouvre aucune porte, il faut le demander dans l'application du téléphone",
        "unlock",
    ),
    "disarm_alarm": _Confirmable(
        "Désarmer",
        "l'alarme reste armée",
        "Rien n'a été fait : l'enceinte ne désarme pas l'alarme, il faut le demander dans l'application du téléphone",
        "disarm",
    ),
}
# The second button of a lock that pulls its latch (AD-136)
_OPEN = "Ouvrir"
# Tool results saying nothing was done (« Appareil volet non trouvé », « Sonos ne répond pas (hors ligne) »):
# flagged in the log, so that the web app shows them beside a reply that may claim otherwise
_NOTHING_DONE = re.compile(
    r"^(erreur|\{\"error\"|rien n'a été fait|rien trouvé|aucun|impossible|précise|pas de confirmation)"
    r"|non (trouvée?s?|disponibles?)"
    r"|ne répond(ent)? pas|hors ligne|inconnue?\b|n'est pas connecté|manquante?",
    re.IGNORECASE,
)

# What a shortcut of the web app runs again (AD-065): actions. Not the reads, whose results the model puts into
# words, nor an event at a date gone by (create_event)
_REDOABLE = {
    "turn_on", "turn_off", "open_cover", "close_cover", "set_cover_position", "set_temperature", "lock",
    "arm_alarm", "set_heating", "play_radio", "play_music", "move_media", "stop_media", "set_volume",
    "set_timer", "set_alarm", "cancel_timer", "change_volume", "music_control", "show_image", "show_photos", "vacuum",
    "open_building_door",
}  # fmt: skip


# What may be done later (AD-135): actions a shortcut runs, as each verb names it; never an unlock nor a disarm
_DEFERRABLE = {
    "turn_on": "allumer", "turn_off": "éteindre", "open_cover": "ouvrir", "close_cover": "fermer",
    "set_temperature": "régler", "set_heating": "régler", "stop_media": "arrêter le son",
}  # fmt: skip
# What a deferred action keeps of its request: run when due, its call finds the devices it found then (AD-135)
_KEPT = ("said", "whole_house", "every_room", "climate_before", "heating_on", "cover_all_the_way", "test")


# create_event for a remark (« on est marries à 15h15 »): refused, and the question left to the model (AD-133)
_NO_EVENT_ASKED = (
    "Rien n'a été fait : la demande ne dit pas d'ajouter un événement à l'agenda. Réponds à ce qui est dit ; "
    "s'il y a un rendez-vous à noter, demande s'il faut l'ajouter à l'agenda."
)

# A timer due more than this long ago is not rung, its satellite away or the server down then (AD-127)
_TOO_LATE = 15 * 60

# Calls each of which acts again, never given an earlier one's result this turn: a cancel cancels another timer, and
# « supprime les rappels », one call a round, cancelled one alarm of six (2026-12-11, AD-126)
_EACH_CALL_ACTS = {"cancel_timer"}


def _redoable(function_name, arguments) -> bool:
    asks_current = function_name == "music_control" and arguments.get("action") == "current"
    # « qu'est-ce qui passe ? » is a read; an action for later, a button would set again for another hour (AD-135)
    return function_name in _REDOABLE and not asks_current and "later" not in arguments


def _near(value, wanted, tolerance: float = 1, scale: float = 1) -> bool:
    """Whether a device's value is the one asked, `scale` times: a brightness asked in % is out of 255 in HA."""
    try:
        return abs(float(value) - float(wanted) * scale) <= tolerance
    except (TypeError, ValueError):
        return False


def _device_in_effect(function_name: str, arguments: dict, state: dict) -> bool:
    """Whether a device, by its state in HA, is already what the call would make it (AD-066)."""
    value, attributes = state.get("state"), state.get("attributes", {})
    if function_name == "open_cover":
        # Half open, « ouvre » still has something to do
        return value == "opening" or (value == "open" and attributes.get("current_position", 100) == 100)
    if function_name == "close_cover":
        return value in ("closed", "closing")
    if function_name == "set_cover_position":
        return _near(attributes.get("current_position"), arguments.get("position"))
    if function_name == "turn_on":
        brightness = arguments.get("brightness")
        lit = brightness is None or _near(attributes.get("brightness"), brightness, 3, scale=255 / 100)
        return value not in ("off", "standby", "unavailable", "unknown", None) and lit
    if function_name == "turn_off":
        return value in ("off", "standby")
    if function_name == "set_temperature":
        # An air conditioner off keeps its setpoint; a mode alone has none (AD-130)
        mode = CLIMATE_MODES.get(mode_named(arguments.get("mode"), CLIMATE_MODES), (value,))[0]
        wanted = arguments.get("temperature")
        set_so = wanted is None or _near(attributes.get("temperature"), wanted, 0.1)
        return value not in ("off", "unavailable", "unknown", None) and value == mode and set_so
    if function_name == "lock":
        return value in ("locked", "locking")
    if function_name == "arm_alarm":
        mode = alarm_mode(arguments.get("mode", ""))
        return bool(mode) and value in (ALARM_MODES[mode][1], "arming")
    if function_name == "set_heating":
        return fold(str(value)) == fold(str(arguments.get("mode", "")))
    if function_name == "vacuum":
        return value in VACUUM_ACTIONS.get(arguments.get("action"), ())
    return False


def _shortcut_calls(calls, offered: set) -> bool:
    """Whether a shortcut of the web app is calls a shortcut runs: a list of {"function", "args"}, offered here."""
    return (
        isinstance(calls, list)
        and bool(calls)
        and all(
            isinstance(call, dict)
            and call.get("function") in offered
            and isinstance(args := call.get("args"), dict)
            and _redoable(call["function"], args)
            for call in calls
        )
    )


def _results_said(results) -> str:
    """Calls' results as the reply where no model put them into words (a shortcut, a tap, the model silent): without
    the words that were the model's alone (AD-120)."""
    return ". ".join(getattr(result, "shown", result) for result in results if result)


def _said_in(arguments: dict, *keys: str) -> dict[str, str]:
    """The words a call has under these arguments."""
    return {key: value for key in keys if isinstance(value := arguments.get(key), str)}


def _failure(result: Optional[str]) -> Optional[str]:
    """A media command's result when it says nothing was done; None once Home Assistant took it, or for the
    satellite, which says nothing back."""
    return result if result and _NOTHING_DONE.search(result) else None


def _changed_something(history: list[dict]) -> bool:
    """Whether a call of these turns did something: no read, no call refused or failed."""
    results = {m["tool_call_id"]: m["content"] for m in history if m["role"] == "tool"}
    return any(
        tc["function"]["name"] not in _READS | {"end_conversation"}
        and tc["id"] in results
        and not _NOTHING_DONE.search(results[tc["id"]])
        for m in history
        for tc in m.get("tool_calls") or ()
    )


def _mark_outcome(tc_entry: dict, result: str) -> None:
    """What the web app reads of a call in the log: that it did nothing, by its error or its result, else
    whether a shortcut may run it again."""
    if "error" in tc_entry or _NOTHING_DONE.search(result):
        tc_entry["failed"] = True
    elif _redoable(tc_entry["function"], tc_entry["args"]):
        tc_entry["redo"] = True


def _only(message: dict, *functions: str) -> bool:
    """Whether the model's answer calls these functions and nothing else."""
    calls = message.get("tool_calls") or ()
    return bool(calls) and all(call["function"]["name"] in functions for call in calls)


# The exchange log's replies to requests that got none
NOTHING_HEARD = "[Rien compris]"
NOT_FOR_US = "[Autre langue]"  # a follow-up in another language than its conversation's (AD-093)
OTHER_VOICE = "[Autre voix]"  # a follow-up in another voice, which the model found was not for it (AD-134)
LLM_FAILED = "[Erreur LLM: pas de réponse]"


def _format_duration(total_seconds: int) -> str:
    """Format seconds into a French human-readable duration."""
    if total_seconds >= 3600:
        h = total_seconds // 3600
        m = (total_seconds % 3600) // 60
        if m:
            return f"{h}h{m:02d}"
        return f"{h} heure{'s' if h > 1 else ''}"
    if total_seconds >= 60:
        m = total_seconds // 60
        s = total_seconds % 60
        if s:
            return f"{m} minute{'s' if m > 1 else ''} {s}s"
        return f"{m} minute{'s' if m > 1 else ''}"
    return f"{total_seconds} seconde{'s' if total_seconds > 1 else ''}"


def _timer_finished_text(timer) -> str:
    """What the satellite says, and the phone's notification, when a timer rings."""
    if timer.is_alarm:
        return f"Il est {timer.target_time}, c'est l'heure{f' : {timer.name}' if timer.name else ''} !"
    if timer.name:
        return f"Le timer {timer.name} est terminé !"
    return f"Le timer de {_format_duration(timer.total_seconds)} est terminé !"


def _alarm_day(timer) -> str:
    """The day an alarm rings, never past tomorrow, as the weather says it: « demain (samedi 12 décembre) »."""
    return day_said(datetime.date.fromtimestamp(timer.fire_at), datetime.date.today())


def _describe_timers(timers) -> str:
    return ", ".join(map(_describe_timer, timers))


def _describe_timer(timer) -> str:
    if timer.action:
        return f"l'action « {timer.name} » de {due_at(timer)}"
    if timer.is_alarm and timer.target_time:
        named = f' "{timer.name}"' if timer.name else ""
        return f"l'alarme{named} de {_alarm_day(timer)} à {timer.target_time}"
    if timer.name:
        return f'le timer "{timer.name}"'
    return f"le timer de {_format_duration(timer.total_seconds)}"


def _format_family_for_prompt(family: list) -> str:
    """Format family member list with ages for injection into system prompt."""
    today = datetime.date.today()
    parts = []
    role_fr = {"parent": "parent", "child": "enfant"}
    for m in family:
        role = role_fr.get(m["role"], m["role"])
        birth_date = m.get("birth_date")
        if birth_date:
            bday = datetime.date.fromisoformat(birth_date)
            age = today.year - bday.year - ((today.month, today.day) < (bday.month, bday.day))
            parts.append(f"{m['name']} ({role}, {age} ans)")
        else:
            parts.append(f"{m['name']} ({role})")
    return "Membres de la famille: " + ", ".join(parts)


# The site the running task serves: set where a satellite's request or a web request comes in.
# asyncio copies it into every task created from there (service calls, TTS generation, timers).
_current_site: ContextVar[Site] = ContextVar("current_site")


@dataclass
class _Request:
    """What one request gathers while it runs. Shared by reference with the tasks it starts (tool
    calls run under asyncio.gather), unlike a ContextVar set in them; a concurrent request has its own."""

    tool_calls: list = field(default_factory=list)
    end_conversation: bool = False  # the end_conversation tool: no follow-up, history cleared
    no_followup: bool = False  # a media command: no follow-up, history kept (AD-035)
    whole_house: bool = False  # the request says tout, tous, partout…: an action may sweep every room (AD-058)
    every_room: bool = False  # the request names the home itself: its lights named one by one are all (AD-102)
    climate_before: bool = False  # the exchange before named an air conditioner, « éteins-la » is of it (AD-130)
    which_climate: bool = False  # the request wants one air conditioner on and does not say which (AD-130)
    heating_on: bool = False  # the request turns on and names no mode: the heating goes to Auto (AD-082)
    cover_all_the_way: Optional[str] = None  # open_cover or close_cover: the request says not how far (AD-099)
    event_asked: bool = True  # the request asks for an event, or follows one; a shortcut has its calls alone (AD-133)
    client: Optional[str] = None  # the web app's browser that asks, whose conversation it is (AD-061)
    address: Optional[str] = None  # through Funnel, the internet address it came from (AD-050, AD-070)
    dry_run: bool = False  # a test's (AD-047): its log lines say so, and the nightly review leaves them out (AD-085)
    # From this machine itself, not through Funnel: a development session's curl or a script, never the family's. It
    # acts, but it is a test's all the same: the tests' conversation, its log lines and its exchange say so (AD-100)
    test: bool = False
    said: Optional[str] = None  # the request's words; None for a shortcut, which has its calls alone
    other_voice: bool = False  # a satellite's follow-up in another voice than its conversation's request (AD-134)

    @property
    def tag(self) -> Optional[str]:
        """A test's, dry run or from this machine, what its log lines start with; None for the family's."""
        return "[dry run]" if self.dry_run else "[test]" if self.test else None


@dataclass
class _WaitPhrase:
    """« Un petit instant. » sent to a satellite's player (AD-079): over once the player has announced it, then
    stopped, as ESPHome's voice assistant itself tells an announcement's end."""

    until: float  # at the latest, should the player never say: its length, fetched through a relay first
    announced: bool = False
    over: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class _Offer:
    """What the model proposed and a tap on the web app's button alone does: a door to unlock (AD-068), an
    alarm to disarm (AD-083)."""

    site: Site
    entity_id: str
    client: str  # the browser that asked: its tap alone confirms
    expires: float
    call: dict  # the call in the exchange log, whose button it is


_current_request: ContextVar[_Request] = ContextVar("current_request")


# A web app key in its link (`?k=…`), which the access log wrote with each first opening
_KEY_IN_LINK = re.compile(r"([?&]k=)[^&\s\"]+")


class _LogFormat(logging.Formatter):
    """Each line a dry run logs, a traceback's too, starts with « [dry run] », a request from this machine's with
    « [test] »: the nightly review leaves them out (AD-085, AD-100). Before it, a line logged for another household
    than the first says which, « [household parents] »: left out too, unless that household agrees (AD-128). A
    household's key is never written."""

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        request, site = _current_request.get(None), _current_site.get(None)
        household = site.household.name if site else ""
        tags = (household and f"[household {household}]", request and request.tag)
        if prefix := "".join(f"{tag} " for tag in tags if tag):
            text = "\n".join(prefix + line for line in text.split("\n"))
        return _KEY_IN_LINK.sub(r"\1…", text)


_log = logging.StreamHandler()
_log.setFormatter(_LogFormat("%(asctime)s - %(levelname)s - %(message)s"))
logging.basicConfig(level=logging.INFO, handlers=[_log])


def _request_attribute(name: str) -> property:
    def request() -> _Request:
        if (current := _current_request.get(None)) is None:
            current = _Request()
            _current_request.set(current)
        return current

    return property(lambda self: getattr(request(), name), lambda self, value: setattr(request(), name, value))


def _attribute_of(owner: str, name: str) -> property:
    """An attribute of what this task serves: its `site`, that one's `household`, or the `voice` its satellite hears."""
    return property(
        lambda self: getattr(getattr(self, owner), name),
        lambda self, value: setattr(getattr(self, owner), name, value),
    )


_site_attribute = partial(_attribute_of, "site")
_voice_attribute = partial(_attribute_of, "voice")
_household_attribute = partial(_attribute_of, "household")  # None for an account it has not (AD-128)


class VoiceAssistantServer:
    """
    Custom voice assistant server for ESPHome
    Handles the STT -> LLM -> TTS pipeline
    """

    # Conversation history (per site) is forgotten after this much silence. Long enough that a typed
    # follow-up ("et dans la salle de jeux ?") still resolves, short enough that a wake word much
    # later starts clean. Voice conversations usually end sooner anyway, via the end_conversation tool.
    CONVERSATION_TIMEOUT = 600  # seconds

    # What Spotify was last asked to play (normalized), for the web app's shortcuts (AD-066)
    _spotify_query: Optional[str] = None
    # The track that search found, as the model was told (AD-087)
    _spotify_asked: Optional[str] = None

    # Per home, read from the active site (sites.py)
    ha_client = _site_attribute("ha_client")
    timer_manager = _site_attribute("timer_manager")
    _last_media_target = _site_attribute("last_media_target")
    _tool_semaphore = _site_attribute("tool_semaphore")
    # Per household, read from the active site's: the accounts and the files (sites.Household, AD-128)
    spotify = _household_attribute("spotify")
    immich = _household_attribute("immich")
    calendar_client = _household_attribute("calendar_client")
    exchange_log = _household_attribute("exchange_log")
    push = _household_attribute("push")
    recordings = _household_attribute("recordings")
    drawings = _household_attribute("drawings")
    # Per satellite, the active site's (sites.Voice)
    audio_buffer = _voice_attribute("audio_buffer")
    audio_channel_1 = _voice_attribute("audio_channel_1")
    quiet_mic = _voice_attribute("quiet_mic")
    speech = _voice_attribute("speech")
    is_recording = _voice_attribute("is_recording")
    is_followup = _voice_attribute("is_followup")
    recording_task = _voice_attribute("recording_task")
    _pipeline_running = _voice_attribute("pipeline_running")
    _thinking_since = _voice_attribute("thinking_since")
    # Per request (_Request)
    _last_tool_calls = _request_attribute("tool_calls")
    _end_conversation = _request_attribute("end_conversation")
    _no_followup = _request_attribute("no_followup")
    _whole_house = _request_attribute("whole_house")
    _every_room = _request_attribute("every_room")
    _climate_before = _request_attribute("climate_before")
    _which_climate = _request_attribute("which_climate")
    _heating_on = _request_attribute("heating_on")
    _cover_all_the_way = _request_attribute("cover_all_the_way")
    _event_asked = _request_attribute("event_asked")
    _client = _request_attribute("client")
    _address = _request_attribute("address")
    _dry_run = _request_attribute("dry_run")
    _test = _request_attribute("test")
    _other_voice = _request_attribute("other_voice")
    _test_tag = _request_attribute("tag")
    _said = _request_attribute("said")

    def __init__(self):
        self.llm_config = (LLM_API_KEY, LLM_MODEL, LLM_URL)  # for /health
        self.painter = Painter()
        self.households: list[Household] = load_households()
        for household in self.households:
            self._open_files(household)
        # Site name -> set while its satellite is connected: a timer that rings meanwhile waits for it (AD-127)
        self._satellite_up: Dict[str, asyncio.Event] = defaultdict(asyncio.Event)
        # Site name -> its satellite, once connected
        self.devices: Dict[str, APIClient] = {}
        self._reconnect_logics: list[ReconnectLogic] = []

        # Sub-engines (initialized in start())
        self.tts = None  # tts.PhononTTS
        self.stt = None  # stt.ParakeetSTT
        self.voiceprints = voiceprint.Voiceprints()  # without its model until start()

        # The server's one account, the first household's (AD-128)
        self.households[0].immich = Immich(IMMICH_URL, IMMICH_API_KEY) if IMMICH_API_KEY else None

        # Satellite client -> until when its next START is the follow-up a reply asked for
        self._followup_by: dict[APIClient, float] = {}

        # Media playback state. Media targets are ("esp", site name) or ("ha", entity_id),
        # the last one per site for follow-ups (_last_media_target).
        # Site name -> its satellite's media_player entity key (discovered at connect time)
        self.device_media_keys: Dict[str, int] = {}
        # Site name -> what its satellite's own player does (announcements left out)
        self.device_media_states: Dict[str, MediaPlayerState] = {}
        # Site name -> « Un petit instant. » on its satellite, until its reply (AD-079)
        self._wait_phrases: Dict[str, _WaitPhrase] = {}
        # Site name -> when its satellite last began to play, and the sites whose satellite plays now: the
        # moment a reply is heard (the Voice PE says PLAYING for a voice assistant's announcement, AD-104)
        self._played_at: Dict[str, float] = {}
        self._playing: set[str] = set()
        # Site name -> its satellite's Restart button, and when the server last pressed it (AD-113)
        self.device_restart_keys: Dict[str, int] = {}
        self._satellite_restarted: Dict[str, float] = {}
        self._spotify_task: Optional[asyncio.Task] = None
        self._spotify_events: Optional[asyncio.Task] = None
        # The speaker playing the Spotify stream, with its site: one stream, one speaker at a time
        self._spotify_at: Optional[tuple[Site, tuple[str, str]]] = None

        # Actuation service calls are fired here and drain in the background — held
        # so the tasks aren't garbage-collected mid-flight, discarded on completion.
        self._pending_service_calls: set = set()
        self._background_tasks: set = set()  # held until done, not awaited at shutdown
        self._offers: dict[str, _Offer] = {}  # by id, the button's

        # HTTP server for serving TTS audio files
        self.http_server = None
        self.tts_dir = Path(tempfile.gettempdir()) / "voice_assistant_tts"
        self.tts_dir.mkdir(exist_ok=True)
        logger.info(f"TTS directory: {self.tts_dir}")

    def _open_files(self, household: Household) -> None:
        """A household's exchanges, push subscriptions, timers and recordings, all in its own folder (AD-128). The
        voices of another than the first are kept only if its config.local.json says how long (`recordings_days`)."""
        from web_ui import ExchangeLog

        if household.name:
            household.directory.mkdir(parents=True, exist_ok=True)
            household.directory.chmod(0o700)  # made by hand for its config.local.json, it may be open
        household.exchange_log = ExchangeLog(household.directory / "exchanges.json")
        household.push = Push(household.directory / "push.json")
        days = household.config.get("recordings_days", 0) if household.name else RECORDINGS_DAYS
        household.recordings = Recordings(household.directory / "recordings", days)
        household.drawings = Drawings(household.directory / "drawings", self.painter)
        self._keep_timers(household)

    @property
    def every_site(self) -> list[Site]:
        """Every household's: for what the server does for each (`_each_site`), never for a request, which reaches
        `sites`."""
        return [site for household in self.households for site in household.sites]

    def _each_site(self):
        """Every household's sites, each served while its turn lasts: what is logged and started then is its own."""
        for site in self.every_site:
            with self._serving(site):
                yield site

    @property
    def site(self) -> Site:
        """The site this task serves; for a task that names none, where the first household last spoke."""
        return _current_site.get(None) or self.households[0].voice_site

    @site.setter
    def site(self, site: Site) -> None:
        _current_site.set(site)

    @contextlib.contextmanager
    def _serving(self, site: Site):
        """What runs meanwhile, and the tasks it starts, serve this site."""
        token = _current_site.set(site)
        try:
            yield
        finally:
            _current_site.reset(token)

    @property
    def household(self) -> Household:
        """The household of the site this task serves."""
        return self.site.household

    @property
    def sites(self) -> list[Site]:
        """The homes a request may reach: its household's (AD-128)."""
        return self.household.sites

    @property
    def voice(self) -> Voice:
        """What this site's satellite hears."""
        return self.site.voice

    @property
    def device(self) -> Optional[APIClient]:
        """This site's satellite, when connected."""
        return self.devices.get(self.site.name)

    @property
    def _voice_busy(self) -> bool:
        """Some satellite's request being heard or answered."""
        return any(site.voice.busy for site in self.every_site)

    @staticmethod
    def new_request(client: Optional[str] = None, address: Optional[str] = None, test: bool = False) -> None:
        """A request starts in this task: its own tool calls and follow-up flags; from a browser of the web app,
        its own conversation, through Funnel, where it comes from (AD-070), and from this machine, a test (AD-100)."""
        _current_request.set(_Request(client=client, address=address, test=test))

    @property
    def conversation(self) -> Conversation:
        """The conversation of whoever asks: the site's satellite, a browser of the web app (AD-061), or a test,
        which neither reads nor extends the family's (AD-047, AD-100)."""
        if self._test_tag:
            return self.site.tests
        return self.site.conversation_of(self._client)

    def site_named(self, name: str, among: Optional[list[Site]] = None) -> Optional[Site]:
        """The home so named, of this household unless `among` says where to look: another's is as unknown as one that
        does not exist (AD-128)."""
        return next((site for site in among or self.sites if site.name == name.strip().lower()), None)

    # === INIT ===

    async def start(self):
        """Start the server and connect to devices"""
        logger.info("Voice Assistant Server started")
        for site in self._each_site():
            logger.info(
                f"Site {site.label}: ESP {site.esp_host or '(none)'}:{site.esp_port} | HA {site.ha_url or '(none)'}"
            )
        logger.info(f"LLM: {LLM_MODEL or '(server default)'} at {LLM_URL} | HTTP: {HTTP_PORT}")

        from stt import ParakeetSTT
        from tts import PhononTTS

        # Parakeet on the card, Phonon and CAM++ on the CPU, each on its own thread: loaded side by side
        self.stt, self.tts = ParakeetSTT(), PhononTTS()
        await asyncio.gather(self.stt.init(), self.tts.init(), asyncio.to_thread(self.voiceprints.load))
        self._gpu_retry_task = asyncio.create_task(self._back_to_gpu())

        await self.init_ha_clients()
        self._ha_refresh_task = asyncio.create_task(self._keep_ha_fresh())
        self._calendar_tasks = []
        for household in self.households:
            with self._serving(household.voice_site):
                self._calendar_tasks.append(asyncio.create_task(self._connect_calendar()))
        await self.init_spotify()
        self._llm_check_task = asyncio.create_task(self._keep_llm_resident())
        await self.start_http_server()
        for site in self.sites:
            self._recover_media_target(site)
        self._restore_timers()
        for site in self._each_site():  # its handlers serve it too
            if site.esp_host:
                await self.connect_to_device(site)
            else:
                logger.info(f"Site {site.label}: no satellite configured")

    async def init_ha_clients(self):
        """Connect to every site's Home Assistant, all at once, and discover entities. The first household's are waited
        for; another's, down or far, must not hold back the satellites and the web app here (AD-128)."""
        for household in self.households[1:]:
            for site in household.sites:
                self._in_background(self._connect_ha_late(site), drained=False)
        await asyncio.gather(*(self._connect_ha(site) for site in self.sites))
        # Local time is the home's: the server may run elsewhere, or in UTC (charras). Homes in
        # several time zones would need it per site; both are in Europe/Paris.
        time_zone = next((site.ha_client.home.get("time_zone") for site in self.sites if site.ha_client), None)
        if time_zone and not os.environ.get("TZ"):
            os.environ["TZ"] = time_zone
            time.tzset()
            logger.info(f"Time zone: {time_zone} (from Home Assistant)")

    async def _connect_ha_late(self, site: Site) -> None:
        with self._serving(site):
            await self._connect_ha(site)
            self._recover_media_target(site)

    async def _connect_ha(self, site: Site):
        from ha_client import HAClient

        if not site.ha_token:
            logger.info(f"Site {site.label}: no HA token configured, device control disabled")
            return
        client = HAClient(site.ha_url, site.ha_token, site.name, site.household.config)
        if not await client.connect():
            await client.close()
            # A reload during an HA blip keeps the client that worked
            state = "keeping the previous connection" if site.ha_client else "device control disabled"
            logger.warning(f"Site {site.label}: Home Assistant not reachable, {state}")
            return
        logger.info(f"Site {site.label}: Home Assistant, {len(client.entities)} entities discovered")
        # Swapped in once ready, so that a reload (SIGHUP) leaves no gap
        previous, site.ha_client = site.ha_client, client
        if previous:
            await previous.close()

    async def _keep_ha_fresh(self):
        """Every few minutes, re-read each site's devices, or connect a Home Assistant that was down.

        Without it, devices added in HA would stay unknown until a restart, and a Home Assistant
        down at startup (booting slower after a power cut) would never be used.
        """
        while True:
            await asyncio.sleep(_HA_REFRESH_SECONDS)
            for site in self._each_site():
                try:
                    if site.ha_client:
                        await site.ha_client.refresh_entities()
                    elif site.ha_token:
                        await self._connect_ha(site)
                except Exception:
                    logger.exception(f"Site {site.label}: Home Assistant refresh failed")

    async def _back_to_gpu(self):
        """The STT loaded on the CPU, CUDA failing (the card full): try CUDA again every minute,
        between requests, until it is back on it (AD-055)."""
        while onnx_gpu.lost_cuda(self.stt):
            await asyncio.sleep(_GPU_RETRY_SECONDS)
            if not self._voice_busy:
                await self.stt.retry_gpu()

    async def init_calendar_client(self) -> bool:
        """Connect this household's Google Calendar. False when it has a token and Google did not answer."""
        from calendar_client import CalendarClient

        directory, env = self.household.directory, {} if self.household.name else os.environ
        credentials_path = directory / env.get("CALENDAR_CREDENTIALS", "client_secret.json")
        token_path = directory / env.get("CALENDAR_TOKEN", "token.json")  # in its folder alone for another household

        if not token_path.exists():
            logger.info("No calendar token found (run setup_calendar.py), calendar disabled")
            return True

        client = CalendarClient(credentials_path, token_path)
        if not await client.connect():
            logger.warning(f"Google Calendar not available, tried again in {_HA_REFRESH_SECONDS // 60} min")
            return False
        self.calendar_client = client
        logger.info("Google Calendar connected")
        return True

    async def _connect_calendar(self):
        """Google Calendar connected in the background, and tried again every few minutes until it answers, apart
        from Home Assistant's refresh, which a call to Google with no timeout of its own would hold. On 2026-10-20,
        two restarts in a row found its token endpoint cutting one connection in two, and the calendar stayed off
        until the next restart; awaited at startup, it held the satellite and the web app for up to 2 min 21 s."""
        while not await self.init_calendar_client():
            await asyncio.sleep(_HA_REFRESH_SECONDS)

    async def init_spotify(self):
        """Enable music, the first household's, when a go-librespot player answers on this host."""
        spotify = Spotify()
        if not await spotify.reachable():
            logger.info("No go-librespot player reachable, Spotify disabled")
            await spotify.close()
            return
        self.households[0].spotify = spotify
        spotify.stream.on_silence = self._stop_silent_spotify
        self._spotify_task = asyncio.create_task(spotify.stream.run())
        self._spotify_events = asyncio.create_task(spotify.watch())
        logger.info("Spotify enabled (go-librespot)")

    @staticmethod
    def _spotify_url(site: Site) -> str:
        # Beside /tts/, so that a relay serving the site's TTS_BASE_URL serves it too
        return urljoin(site.http_base_url, "../spotify/stream.mp3")

    @property
    def _spotify_here(self) -> Optional[tuple[str, str]]:
        """The speaker playing the Spotify stream, if it is at this site."""
        return self._spotify_at[1] if self._spotify_at and self._spotify_at[0] is self.site else None

    @property
    def _spotify_heard_here(self) -> Optional[tuple[str, str]]:
        """That speaker, while it listens to the stream."""
        return self._spotify_here if self.spotify and self.spotify.stream.listeners else None

    def _recover_media_target(self, site: Site) -> None:
        """Pick up the HA speaker of a site that a previous run left on a radio or on the Spotify stream.

        A restart forgot it, so media commands without a room went to the voice device
        while the music went on, on the Sonos.
        """
        if not site.ha_client:
            return
        stream = self._spotify_url(site) if site.household.spotify else None
        if not (found := _speaker_left_on(site.ha_client.entities, _STATION_URLS | {stream} - {None})):
            return
        speaker, url = found
        site.last_media_target = ("ha", speaker)
        if url == stream:
            self._spotify_at = (site, ("ha", speaker))
        logger.info(f"Site {site.label}: {speaker} left on {url}, media commands without a room go there")

    async def start_http_server(self):
        """Start HTTP server to host TTS audio files and web UI"""
        from web_ui import setup_routes

        app = web.Application()
        setup_routes(app, self)
        app.router.add_get("/tts/stream/{name}", self.tts.handle_stream)
        app.router.add_get(r"/tts/photos/{token:[\w-]+}.jpg", self._serve_photo)
        app.router.add_get(r"/tts/drawings/{name:[0-9a-f]{32}\.jpg}", self._serve_drawing)
        # No listing: the LAN may fetch a reply by its URL, not browse every one
        app.router.add_static("/tts/", self.tts_dir)
        app.router.add_get("/spotify/stream.mp3", self._serve_spotify)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", HTTP_PORT)
        await site.start()

        # Get local IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
        finally:
            s.close()

        logger.info(f"HTTP TTS server started on http://{local_ip}:{HTTP_PORT}/tts/")
        # From this machine: the LAN gets only the speaker paths (AD-042)
        logger.info(f'Test endpoint: curl --json \'{{"text": "allume la lumière"}}\' http://localhost:{HTTP_PORT}/test')
        for home in self._each_site():
            # A site whose satellite cannot reach this host's LAN address names a relay
            home.http_base_url = home.tts_base_url or f"http://{local_ip}:{HTTP_PORT}/tts/"
            logger.info(f"Site {home.label}: TTS URL announced to the ESP: {home.http_base_url}")

    # === ESP CONNECTION ===

    async def connect_to_device(self, site: Site):
        """Connect to a site's satellite with automatic reconnection."""
        host = site.esp_host
        logger.info(f"Site {site.label}: connecting to {host}...")

        if site.esp_noise_psk:
            logger.info("Auth: Noise encryption")
            api = APIClient(
                host,
                site.esp_port,
                None,
                noise_psk=site.esp_noise_psk,
                client_info="voice-assistant",
            )
        else:
            api = APIClient(
                host,
                site.esp_port,
                site.esp_password,
                client_info="voice-assistant",
            )

        async def on_connect() -> None:
            device_info = await api.device_info()
            logger.info(f"Site {site.label}: connected to {host}: {device_info.name} (v{device_info.esphome_version})")

            if device_info.voice_assistant_feature_flags:
                logger.info(f"Voice assistant supported (flags: {device_info.voice_assistant_feature_flags})")
            else:
                logger.warning("Voice assistant may not be supported")

            self.devices[site.name] = api
            await self._discover_device_entities(api, site)
            api.subscribe_states(partial(self._on_satellite_state, site))
            await self.setup_voice_assistant(api, site)
            # Its timers' countdowns on the ring, which a restart of the satellite or of the server lost (AD-127)
            for timer in site.timer_manager.get_timers():
                await self._handle_timer_event(site, VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_STARTED, timer)
            self._satellite_up[site.name].set()

        async def on_disconnect(expected_disconnect: bool) -> None:
            reason = "expected" if expected_disconnect else "unexpected"
            logger.warning(f"Site {site.label}: ESP {host} disconnected ({reason}), will reconnect automatically")
            self.devices.pop(site.name, None)
            self._satellite_up[site.name].clear()
            if site.voice.is_recording:
                with self._serving(site):
                    self._end_recording()

        # No name: ReconnectLogic derives it from the host, and matches mDNS announcements with it
        # (an x.local satellite reconnects as soon as it appears; an IP gets no listener)
        reconnect_logic = ReconnectLogic(client=api, on_connect=on_connect, on_disconnect=on_disconnect)
        self._reconnect_logics.append(reconnect_logic)
        await reconnect_logic.start()

    def _on_satellite_state(self, site: Site, state) -> None:
        if isinstance(state, MediaPlayerEntityState) and state.key == self.device_media_keys.get(site.name):
            announcing = state.state == MediaPlayerState.ANNOUNCING
            playing = announcing or state.state == MediaPlayerState.PLAYING
            if playing and site.name not in self._playing:
                self._played_at[site.name] = time.time()
            (self._playing.add if playing else self._playing.discard)(site.name)
            # An announcement plays over the media, which resumes after it
            if not announcing:
                self.device_media_states[site.name] = state.state
            if phrase := self._wait_phrases.get(site.name):
                phrase.announced |= announcing
                if phrase.announced and not announcing:
                    phrase.over.set()

    def _satellite_plays(self, site: Optional[Site] = None) -> bool:
        """Whether this site's (or `site`'s) satellite plays music or a radio itself."""
        return self.device_media_states.get((site or self.site).name) == MediaPlayerState.PLAYING

    async def _discover_device_entities(self, api: APIClient, site: Site):
        """List the satellite's entities and remember its media_player key (for direct radio playback)."""
        try:
            entities, _ = await api.list_entities_services()
        except Exception as e:
            logger.warning(f"Site {site.label}: could not list ESP entities: {e}")
            return
        if restart := next((e for e in entities if isinstance(e, ButtonInfo) and e.object_id == "restart"), None):
            self.device_restart_keys[site.name] = restart.key
        media_players = [e for e in entities if isinstance(e, MediaPlayerInfo)]
        if not media_players:
            logger.info(f"Site {site.label}: ESP has no media_player entity — radio playback via HA only")
            return
        mp = media_players[0]
        self.device_media_keys[site.name] = mp.key
        logger.info(f"Site {site.label}: ESP media_player key={mp.key} name={mp.name!r}")

    async def setup_voice_assistant(self, api: APIClient, site: Site):
        """Set up the voice assistant subscription; the handlers know which site they serve."""
        logger.info(f"Setting up voice assistant for {site.label}")

        try:
            api.subscribe_voice_assistant(
                handle_start=partial(self.handle_voice_assistant_start, site),
                handle_stop=partial(self.handle_voice_assistant_stop, site),
                handle_audio=partial(self.handle_voice_assistant_audio, site),
            )
            logger.info("Voice assistant subscription successful")
            await self._set_wake_words(api, site)

        except Exception as e:
            logger.error(f"Voice assistant setup error: {e}")

    async def _set_wake_words(self, api: APIClient, site: Site):
        """Activate the site's WAKE_WORDS: the satellite takes them only from its voice assistant client,
        so Home Assistant's selector cannot while this server holds it. ESPHome reports at most one
        active, a fixed value: it enables every word it is sent, as Home Assistant's two do."""
        if not site.wake_words:
            return
        try:
            config = await api.get_voice_assistant_configuration(5)
        except Exception as e:
            logger.warning(f"Site {site.label}: could not read the wake words: {e}")
            return
        available = {ww.id: ww.wake_word for ww in config.available_wake_words}
        if unknown := [w for w in site.wake_words if w not in available]:
            logger.warning(f"Site {site.label}: unknown wake words {unknown}, the satellite has {list(available)}")
        wanted = [w for w in site.wake_words if w in available]
        if wanted and set(wanted) != set(config.active_wake_words):
            await api.set_voice_assistant_configuration(wanted)
        active = wanted or config.active_wake_words
        logger.info(f"Site {site.label}: wake words {[available.get(w, w) for w in active]}")

    # === VOICE ASSISTANT EVENT HANDLERS ===

    async def handle_voice_assistant_start(
        self,
        site: Site,
        conversation_id: str,
        flags: int,
        audio_settings: Any,
        wake_word_phrase: str | None,
    ) -> int | None:
        """Called when a site's voice assistant starts"""
        logger.info(f"Voice Assistant START ({site.label})")
        logger.info(f"   Conversation ID: {conversation_id}")
        logger.info(f"   Flags: {flags}")
        logger.info(f"   Wake word: {wake_word_phrase}")
        logger.info(f"   Audio settings: {audio_settings}")

        self.site = site.household.voice_site = site

        # The Voice PE lowers only its own speaker: next to the radio on the Google Home, the request
        # came out as « Est-ce que je peux mettre la boutique? »
        if site.ha_client:
            self._in_background(self._lower_speakers())

        # ESPHome 2026.6 sends the last wake word again on a follow-up's START (2025.6 cleared it), and none on
        # a press of the Voice PE's button: a follow-up is the START right after a reply that asked for one
        followup_by = self._followup_by.pop(self.devices.get(site.name), 0)
        self.is_followup = time.time() < followup_by
        # Only overwrite conversation_id for new conversations (wake word detected).
        # Follow-ups keep the server-assigned ID so exchanges group correctly.
        if not self.is_followup:
            self.conversation.id = None
            self.warm_llm()  # while the request is spoken

        # Cancel any previous recording timeout
        if self.recording_task and not self.recording_task.done():
            self.recording_task.cancel()

        self.audio_buffer, self.audio_channel_1, self.quiet_mic = bytearray(), bytearray(), None
        self.is_recording = True
        # A fresh VAD for each recording; a follow-up's first half-second, the reply's echo, not read (AD-141)
        self.speech = SpeechEnd(FOLLOW_UP_SKIP if self.is_followup else 0)

        if api := self.device:
            try:
                api.send_voice_assistant_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_START, {})
                logger.info(f"STT_START sent - {'follow-up' if self.is_followup else 'wake word'} mode")
                self.recording_task = asyncio.create_task(self.monitor_recording_timeout(api))
            except Exception as e:
                logger.error(f"Error sending STT_START: {e}")

        return 0

    async def _lower_speakers(self) -> None:
        voice, ha_client = self.site.voice, self.ha_client
        async with voice.volume_lock:
            if voice.ducked:  # still down: the volumes read now would be the lowered ones, kept for good
                return
            volumes = voice.ducked = await ha_client.playing_volumes()
            await ha_client.set_volumes({eid: round(level * _DUCKED_SHARE, 2) for eid, level in volumes.items()})

    async def _restore_speakers(self) -> None:
        voice = self.site.voice
        async with voice.volume_lock:
            if volumes := voice.ducked:
                voice.ducked = None
                await self.ha_client.set_volumes(volumes)

    def _end_recording(self) -> None:
        """The request is heard: the speakers turned down for it go back up."""
        self.is_recording = False
        self._in_background(self._restore_speakers())

    def _in_background(self, coro, drained: bool = True) -> None:
        """Run an HA call, or a push, without waiting for it; shutdown does, so that it still gets through.
        Not a request to the LLM (`drained=False`): it must not hold a restart for up to a minute."""
        tasks = self._pending_service_calls if drained else self._background_tasks
        task = asyncio.ensure_future(coro)
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def monitor_recording_timeout(self, api: APIClient):
        """Safety timeout: the recording ends if nobody speaks soon enough, and at MAX_SECONDS in all."""
        wait = WAIT_FOR_FOLLOW_UP if self.is_followup else WAIT_FOR_SPEECH
        await asyncio.sleep(wait)
        if not self.is_recording:
            return
        if not self.speech.heard:
            logger.info("No speech - stopping")
            await self.stop_recording(api, "no speech")
            return
        # Speech detected: the normal limit for the rest
        await asyncio.sleep(MAX_SECONDS - wait)

        if self.is_recording:
            logger.warning("SAFETY TIMEOUT reached (30s)")
            await self.stop_recording(api, "timeout")

    async def stop_recording(self, api: APIClient, reason: str):
        """Stop recording and process the audio"""
        if not self.is_recording:
            return

        self._end_recording()
        audio_data = self.speech.request(self.audio_buffer)
        logger.info(f"Recording stopped ({reason}): {len(audio_data)} bytes")

        try:
            # Speech too quiet for the VAD after a wake word: the satellite's microphone stuck low, which its
            # restart gives back (AD-113)
            if not (self.is_followup or self.speech.heard):
                self.quiet_mic = await asyncio.to_thread(quiet_speech, audio_data)
                if self.quiet_mic is not None:
                    logger.warning(f"Speech heard only amplified, the satellite's microphone at {self.quiet_mic}")
                    self._in_background(self._restart_satellite(self.site), drained=False)

            if audio_data:
                await self.process_voice_pipeline(api, audio_data)
            else:
                # Nothing to process: without RUN_END the ESP would stay listening
                api.send_voice_assistant_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})

        except Exception:
            logger.exception("Error stopping recording")

    async def handle_voice_assistant_stop(self, site: Site, abort: bool):
        """Called when a site's voice assistant stops"""
        self.site = site
        logger.info(f"Voice Assistant STOP ({site.label}, abort={abort})")

        # The device stopped the run itself (start=False): the user closed the mic, so no reply
        if abort:
            if self.is_recording:
                self._end_recording()
                if self.recording_task and self.recording_task is not asyncio.current_task():
                    self.recording_task.cancel()
                logger.info("Run stopped by the device - request dropped")
            return

        if self.is_recording and (audio := self.speech.request(self.audio_buffer)):
            logger.info(f"Complete audio received: {len(audio)} bytes")
            self._end_recording()

            if api := self.device:
                await self.process_voice_pipeline(api, audio)
        else:
            logger.info("No audio to process")

    async def _announce(self, api: APIClient, audio_url: str, text: str, follow_up: bool) -> None:
        """Play a reply, `text`, on the satellite; with follow_up, it then listens again without wake word.

        AnnounceFinished comes at the end of playback, the follow-up START 30-50 ms later
        (journal, 2026-10-10), so the wait is the audio's length plus a margin.
        """
        timeout = self._audio_seconds(text) + 5
        try:
            logger.info(f"Playing TTS (follow-up: {follow_up}): {audio_url}")
            await api.send_voice_assistant_announcement_await_response(
                media_id=audio_url, timeout=timeout, text="", start_conversation=follow_up
            )
        except TimeoutAPIError:  # aioesphomeapi's own: not a TimeoutError
            logger.warning(f"Announcement not confirmed within {timeout:.0f} s: {audio_url}")
        except APIConnectionError as e:
            logger.warning(f"Announcement failed: {e}")
        if follow_up:
            self._followup_by[api] = time.time() + 3

    async def _say_wait_phrase(self, api: APIClient, audio_url: str) -> None:
        """« Un petit instant. » on the satellite, through its player: an announcement would end the request's run
        there (ESPHome's `on_announce`), the satellite then idle, a wake word heard, until the reply."""
        if (key := self.device_media_keys.get(self.site.name)) is not None:
            self._wait_phrases[self.site.name] = _WaitPhrase(time.time() + self._audio_seconds(_WAIT_PHRASE) + 3)
            api.media_player_command(key, media_url=audio_url, announcement=True)

    @staticmethod
    def _audio_seconds(text: str) -> float:
        """How long the satellite takes to say `text`, on the long side (Noémie reads ~18 characters a second):
        it bounds waits the satellite ends itself, a stream's length unknown when it starts (AD-104)."""
        return len(text) / 10

    def _clear_announcements(self, api: APIClient) -> None:
        """Empty the satellite's announcement queue. Since ESPHome 2026.6 an announcement that fails
        to play stays first in it, and every later one queues behind it, never played."""
        if (key := self.device_media_keys.get(self.site.name)) is not None:
            api.media_player_command(key, command=MediaPlayerCommand.STOP, announcement=True)

    async def handle_voice_assistant_audio(self, site: Site, audio_bytes: bytes, data2: bytes | None = None):
        """Handle audio received from a site's ESP with VAD detection.

        The Voice PE sends a second channel (data2), the one its wake word hears, which the VAD and Parakeet
        do not: it is kept beside the recording, to tell how it fares when the first one sticks low (AD-113)."""
        self.site = site  # the pipeline may run from this task, once the VAD hears the end
        if self.is_recording:
            self.audio_buffer.extend(audio_bytes)
            self.audio_channel_1.extend(data2 or b"")

            await self.analyze_audio_vad()

            if len(self.audio_buffer) % 10240 == 0 or len(self.audio_buffer) < 10240:
                logger.debug(f"Audio: {len(self.audio_buffer)} bytes")
        else:
            logger.debug("Audio received after recording stopped (normal)")

    async def analyze_audio_vad(self):
        """Run the VAD over the recording's new frames; once speech has ended, the request is heard, unless what was
        said so far stops mid-sentence: then listened to on (AD-116)."""
        speech = self.speech  # this recording's, should another start meanwhile
        if speech.ended or not speech.read(self.audio_buffer):
            return  # still speaking, or its end being heard out from an earlier chunk
        finished = await speech.finished(self.audio_buffer, self.transcribe_heard)
        if finished and speech is self.speech and self.is_recording and (api := self.device):
            await self.stop_recording(api, "VAD silence")

    async def timed_stt(self, recording: bytes) -> Transcribed:
        t0 = time.time()
        return await self.stt.transcribe(recording), round(time.time() - t0, 2)

    async def transcribe_heard(self, recording: bytes) -> Optional[Transcribed]:
        """A recording whose end of speech the VAD heard, transcribed: is the request finished? (AD-116). None if
        Parakeet failed: the pipeline tries again, and logs it with the recording."""
        try:
            return await self.timed_stt(recording)
        except Exception:
            logger.exception("STT failed at the end of speech")
            return None

    # === MAIN PIPELINE ===

    async def process_voice_pipeline(self, api: APIClient, audio_bytes: bytes):
        """Main pipeline: Audio -> STT -> LLM -> TTS"""
        logger.info(f"Starting full voice pipeline ({self.site.label})")
        self.new_request()
        self._pipeline_running = True
        heard = self.speech.heard or self.quiet_mic is not None
        timings = {}
        # What became of the request, for the exchange log and beside its recording
        entry = {
            "site": self.site.name,
            "transcript": "",
            "response": None,
            "timings": timings,
            "audio": self.recordings.save(audio_bytes, self.audio_channel_1),
            "wake_word": not self.is_followup,
            "vad_speech": self.speech.heard,
        }
        if self.quiet_mic is not None:
            entry["quiet_mic"] = self.quiet_mic

        try:
            # 1. STT, done when the VAD heard the end (AD-116), skipped if it heard no speech (AD-036)
            if not (transcribed := self.speech.transcribed or (await self.timed_stt(audio_bytes) if heard else None)):
                logger.info("STT skipped: the VAD heard no speech")
            transcript, timings["stt"] = transcribed or ("", 0.0)
            entry["transcript"] = transcript
            if unanswered := self._unanswered(transcript, self.is_followup):
                entry["response"] = unanswered
                if self.is_followup:
                    # Normal: nothing asked during follow-up, end conversation quietly
                    logger.info(f"No {'request' if transcript else 'speech'} during follow-up - ending conversation")
                    api.send_voice_assistant_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
                elif heard:
                    # Speech, written as nothing: a red light alone left « Verrouille la porte d'entrée. » undone
                    # (AD-094). The request said again is the conversation's, its language too (AD-093), and its
                    # voice (AD-134)
                    self.conversation.language = self.conversation.voiceprint = None
                    await self.text_to_speech(api, _ASK_AGAIN)
                else:
                    await self.send_error_to_device(api, "STT failed")
                return

            # "Thinking" for a request alone: the ESP ignores a RUN_END that follows STT_VAD_END within a few ms and
            # stays thinking, LEDs blinking (AD-036). Speech that gets no answer ends while it still listens.
            api.send_voice_assistant_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_VAD_END, {})
            self._thinking_since = time.monotonic()
            logger.info("STT_VAD_END sent - LEDs orange (thinking)")
            api.send_voice_assistant_event(
                VoiceAssistantEventType.VOICE_ASSISTANT_STT_END,
                {"text": transcript},
            )
            logger.info(f'STT_END sent: "{transcript}"')

            # 2. LLM, « Un petit instant. » if it takes long. A follow-up's voice is heard first, ~35 ms, for the
            # model to be told of another; a wake word's, the conversation's, while it answers (AD-134)
            t0 = time.time()
            heard = asyncio.create_task(self._hear_voice(audio_bytes, self.speech.spoken, self.is_followup))
            if self.is_followup and (alike := await heard) is not None:
                entry["voice"] = alike
                self._other_voice = alike < voiceprint.SAME
            async with self._wait_phrase(partial(self._say_wait_phrase, api)):
                response_text = await self.process_with_llm(api, transcript)
            await heard
            timings["llm"] = round(time.time() - t0, 2)
            # Capture conversation_id now — TTS triggers ESP follow-up which overwrites it
            entry.update(
                response=response_text or LLM_FAILED,
                tool_calls=self._last_tool_calls,
                conversation_id=self.conversation.id,
            )
            if not response_text:
                await self.send_error_to_device(api, "LLM processing failed")
                return
            if response_text == OTHER_VOICE:
                # The room talking: no reply, and the satellite, « thinking », goes idle
                await self._thinking_settled()
                api.send_voice_assistant_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
                return

            # 3. TTS
            t0 = time.time()
            try:
                tts_timings = await self.text_to_speech(api, response_text)
                if tts_timings["heard"] is not None:
                    timings["tts_gen"] = tts_timings["heard"]  # the app's « TTS »: until the satellite is heard
                timings["tts_play"] = tts_timings["play"]
                timings["tts"] = round(time.time() - t0, 2)
            except Exception as e:
                logger.error(f"TTS failed, but exchange will still be logged: {e}")
                await self.send_error_to_device(api, f"TTS error: {e}")
            timings["total"] = round(timings["stt"] + timings["llm"] + timings.get("tts_gen", 0), 2)
            logger.info(
                f"Pipeline: STT={timings['stt']}s LLM={timings['llm']}s "
                f"TTS={timings.get('tts_gen', '?')}s+{timings.get('tts_play', '?')}s "
                f"total={timings['total']}s"
            )

        except Exception as e:
            logger.exception("Pipeline error")
            entry["error"] = str(e)
            await self.send_error_to_device(api, f"Pipeline error: {e}")
        finally:
            self._pipeline_running = False
            self.recordings.describe(entry["audio"], entry)
            # Failures too, with their audio: they are the ones worth hearing. Not a
            # follow-up nobody spoke in, which is how every conversation ends.
            if entry["wake_word"] or entry["vad_speech"] or "error" in entry:
                self.exchange_log.add(
                    "voice",
                    entry["transcript"],
                    entry["transcript"],
                    entry["response"] or f"[Erreur: {entry.get('error', 'inconnue')}]",
                    timings=timings,
                    tool_calls=entry.get("tool_calls"),
                    conversation_id=entry.get("conversation_id"),
                    audio=entry["audio"],
                    site=entry["site"],
                )

    async def _restart_satellite(self, site: Site) -> None:
        """Restart the satellite whose microphone stuck low, once it is idle: its reboot resets its audio chip, which
        gave the microphone back on 2026-11-20 (AD-113). At most once an hour: what holds a microphone low may be
        no state of the chip (a cover over it). A timer it showed still rings, its countdown no longer lit."""
        if (key := self.device_restart_keys.get(site.name)) is None:
            return
        if time.time() < self._satellite_restarted.get(site.name, 0) + _SATELLITE_RESTART_EVERY:
            logger.warning(f"Site {site.label}: satellite restarted less than an hour ago, not again")
            return
        self._satellite_restarted[site.name] = time.time()
        while (api := self.devices.get(site.name)) and self._satellite_busy(site, api):
            await asyncio.sleep(_SATELLITE_IDLE_POLL)
        if api:
            logger.warning(f"Site {site.label}: restarting the satellite, its microphone too quiet")
            api.button_command(key)

    def _satellite_busy(self, site: Site, api: APIClient) -> bool:
        """The satellite plays a reply or music, listens for the follow-up a reply asked for, or has a request."""
        return (
            site.name in self._playing
            or time.time() < self._followup_by.get(api, 0)
            or site.voice.busy
        )

    async def _hear_voice(self, audio: bytes, spoken: float, follow_up: bool) -> Optional[float]:
        """A satellite's request heard as a voice, for its conversation (`Conversation.heard`, AD-134): how alike a
        follow-up's and the request's are, None when unknown. A word, under `voiceprint.LEAST_SPEECH` seconds `spoken`,
        tells no voice: the same person's came out another 7 times in 10 (AD-141). Never fails a request: an error
        leaves it unknown."""
        conversation = self.conversation
        try:
            voice = None
            if spoken >= voiceprint.LEAST_SPEECH:
                voice = await asyncio.to_thread(self.voiceprints.embed, audio)
        except Exception:
            logger.exception("Voice not told")
            return None
        if (alike := conversation.heard(voice, follow_up)) is not None:
            logger.info(f"Follow-up's voice: {alike} like the request's")
        return alike

    def _unanswered(self, transcript: str, follow_up: bool) -> Optional[str]:
        """What the log says of a transcript that gets no answer, or None for a request: nothing heard, or a
        follow-up in another language than its conversation's, which ends it quietly (AD-093)."""
        if not transcript:
            return NOTHING_HEARD
        return None if self.conversation.is_request(transcript, follow_up) else NOT_FOR_US

    # === FUNCTION CALLING ===

    # The device tools, each named after its HA service but set_heating, and the domains they act on
    _DEVICE_DOMAINS = {
        "turn_on": ["light", "switch", "media_player", "climate"],
        "turn_off": ["light", "switch", "media_player", "climate"],
        "open_cover": ["cover"],
        "close_cover": ["cover"],
        "set_cover_position": ["cover"],
        "set_temperature": ["climate"],
        "set_heating": ["select"],
        "lock": ["lock"],
        "unlock": ["lock"],
        "arm_alarm": ["alarm_control_panel"],
        "disarm_alarm": ["alarm_control_panel"],
        "vacuum": ["vacuum"],
        "vacuum_schedule": ["vacuum"],
        "get_state": None,
    }
    # The alarm tools name no device: the home's alarm (AD-083); nor do the vacuum's, the home's vacuum (AD-106,
    # AD-108)
    _ALARM_TOOLS = {"arm_alarm", "disarm_alarm"}
    _HOME_DEVICE_TOOLS = _ALARM_TOOLS | {"vacuum", "vacuum_schedule"}
    # The calls that may name another home: its door from this one, its heating, its alarm, its vacuum, its states,
    # its building's door (AD-068, AD-071, AD-083, AD-106, AD-108, AD-111)
    _ANY_HOME = {"lock", "unlock", "arm_alarm", "disarm_alarm", "set_heating", "vacuum", "vacuum_schedule", "get_state",
                 "get_sensor", "open_building_door"}  # fmt: skip

    def _home_named(self, arguments: dict) -> Optional[tuple[Site, dict]]:
        """The home a call names, and its arguments as read there: its `home`, else a home's name said in
        its entity, room or query (« la porte de Charras »), which is left out of them (AD-068)."""
        named = arguments.get("home")
        said = _said_in(arguments, "entity", "room", "query")
        home = (self.site_named(named) if isinstance(named, str) else None) or next(
            (site for site in self.sites if site.name and site.name in words(" ".join(said.values()))), None
        )
        if not home:
            return None
        there = {key: value for key, value in arguments.items() if key != "home"}
        for key, value in said.items():
            kept = " ".join(word for word in value.split() if words(word) != {home.name})
            there[key] = kept if normalize(kept) else ""
        return home, there

    def _home_out_of_reach(self, function_name: str, arguments: dict) -> bool:
        """Whether a call names a home that is none of this household's: the `home` a model made up, or another
        household's, said in its entity, its room or a sensor's keywords (AD-128). Run here instead, « ferme la porte de
        Charras » would close this home's."""
        home = arguments.get("home")
        if isinstance(home, str) and home.strip() and not self.site_named(home):
            return True
        # A picture, a song or a place to search may well be named as a town is
        said = _said_in(arguments, "entity", "room", *(["query"] if function_name == "get_sensor" else []))
        elsewhere = {site.name for site in self.every_site if site.household is not self.household}
        return bool(elsewhere & words(" ".join(said.values())))

    async def _at(self, site: Site, work: Coroutine) -> Any:
        """`work` done at another home, which it serves meanwhile; this request's home after. Never at another
        household's, whatever resolved it (AD-128)."""
        if site.household is not self.household:
            work.close()
            raise PermissionError("another household's home")
        with self._serving(site):
            return await work

    def _only_home_with(self, entity: str, room: Optional[str], domains: list[str]) -> Optional[Site]:
        """The one other home where a device this one lacks is found, as Charras's heating from Paris; in the
        room said, if one is: « parcourt » (partout, misheard) is no room, and would read every shutter there."""
        with quieted():  # each failed read asks the other homes: their misses stay out of the log
            homes = [
                site
                for site in self.sites
                if site is not self.site
                and site.ha_client
                and (not room or site.ha_client.knows_room(room))
                and site.ha_client.resolve_all_entities(entity, room=room, domain_hints=domains)
            ]
        return homes[0] if len(homes) == 1 else None

    def _unasked_sweep(self, function_name: str, arguments: dict) -> Optional[str]:
        """The result of an action on every room that the request did not ask for, else None (AD-058)."""
        # The home's alarm or vacuum: the whole home is theirs anyway (AD-107)
        if function_name in ("get_state", *self._HOME_DEVICE_TOOLS) or function_name not in self._DEVICE_DOMAINS:
            return None
        if not is_whole_house(arguments.get("room")) or self._whole_house:
            return None
        logger.warning(f"Whole house not asked for: {function_name}({arguments}) not run")
        return _WHICH_ROOM

    def _as_asked(self, function_name: str, arguments: dict) -> tuple[str, dict]:
        """A call as the request said it, dry runs too. A heating set to Confort or Réduit that the request did not
        say is Auto: « allume le chauffage » is its program (AD-071), and gemma drifted to Confort, 10 of 10, as the
        prompt grew (AD-082). A shutter's position that the request, which opens or closes it and says not how far,
        did not ask is all the way: « au niveau de la table à manger » was 50 %, 10 of 10 (AD-099). An appointment
        « avec un rappel » is no reminder, which gemma made it 10 of 10 (AD-139)."""
        if function_name == "create_event" and arguments.get("reminder") and with_a_reminder(self._said or ""):
            logger.warning(f"An appointment with a reminder, not a reminder: {arguments}")
            return function_name, {**arguments, "reminder": False}
        if function_name == "create_event" and week_end_said(self._said or "", start := str(arguments.get("start_datetime"))):
            return function_name, {**arguments, "start_datetime": f"{start} week-end"}
        if function_name == "set_cover_position" and (whole := self._cover_all_the_way):
            logger.warning(f"Cover position not asked for: {arguments.get('position')}%, {whole} instead")
            return whole, {key: value for key, value in arguments.items() if key != "position"}
        if function_name == "set_heating" and self._heating_on:
            if fold(str(arguments.get("mode", ""))) in ("confort", "reduit"):
                logger.warning(f"Heating mode not asked for: {arguments.get('mode')}, set to Auto")
                return function_name, {**arguments, "mode": "Auto"}
        return function_name, arguments

    def _one_sweep(self, tool_calls: list[dict]) -> list[dict]:
        """A round's calls, where a request naming the home itself is answered light by light over three rooms or
        more: one call for every light instead. gemma named 14 of Paris's 29, cut at 200 tokens, then said « toutes »
        (2026-11-13). The switches named with them go too, as a sweep takes none: the bedside lamps' plugs, which their
        own switch turns off (Ivan, 2026-11-14), and Zoé's LED (AD-102)."""
        if not self._every_room or not self.ha_client:
            return tool_calls
        named: dict[str, tuple[list[dict], set[str]]] = {}  # turn_on or turn_off: its calls, their lights' rooms
        with quieted():
            for tool_call in tool_calls:
                function_name = tool_call["function"]["name"]
                if function_name not in ("turn_on", "turn_off"):
                    continue
                try:
                    args = json.loads(tool_call["function"]["arguments"])
                    found = self.ha_client.resolve_all_entities(
                        args.get("entity", ""), room=args.get("room"), domain_hints=["light", "switch"]
                    )
                except (TypeError, ValueError, AttributeError):
                    continue
                if found:
                    calls, rooms = named.setdefault(function_name, ([], set()))
                    calls.append(tool_call)
                    rooms.update(self.ha_client.entities[eid]["area_name"] for eid in found)
        for function_name, (calls, rooms) in named.items():
            if len(calls) < 2 or len(rooms) < 3:
                continue
            logger.warning(f"Whole home asked, {len(calls)} {function_name} light by light: one for every light")
            first, *rest = calls
            sweep = {"entity": "lumières", "room": "toute la maison"}
            first["function"]["arguments"] = json.dumps(sweep, ensure_ascii=False)
            dropped = {id(tool_call) for tool_call in rest}
            tool_calls = [tool_call for tool_call in tool_calls if id(tool_call) not in dropped]
        return tool_calls

    _CLIMATE_ON_TOOLS = {"turn_on", "set_temperature"}

    def _climate_unsaid(self, tool_calls: list[dict]) -> bool:
        """Whether a round turns on or sets an air conditioner where the request says one, not which, of several:
        « allume la clim » started all three, 10 of 10, « mets la clim à 22 » set the living room's (AD-130). Unless the
        exchange before was about one. Turned off, every one is what it means."""
        said = self._said or ""
        if not self.ha_client or len(self.ha_client.climates) < 2 or asks_several_climates(said):
            return False
        reached = set()
        with quieted():
            for tool_call in tool_calls:
                if (name := tool_call["function"]["name"]) in self._CLIMATE_ON_TOOLS:
                    with contextlib.suppress(TypeError, ValueError, AttributeError):  # run_tool says what is wrong
                        reached.update(self._devices_reached(name, json.loads(tool_call["function"]["arguments"])))
        reached &= self.ha_client.climates.keys()
        return len(reached) > 1 or (bool(reached) and climate_alone(said) and not self._climate_before)

    # The radio and volume tools; and all those whose `room` picks the speaker, music_control's only to resume
    _MEDIA_TOOLS = {"play_radio", "stop_media", "set_volume", "change_volume"}
    _SPEAKER_TOOLS = _MEDIA_TOOLS | {"play_music", "move_media"}

    def _unknown_speaker(self, function_name: str, arguments: dict) -> Optional[str]:
        """The result of a call naming a speaker this home does not have, else None; dry runs get it too."""
        room = arguments.get("room")
        resume = function_name == "music_control" and arguments.get("action") == "resume"
        if not room or is_whole_house(room) or not (function_name in self._SPEAKER_TOOLS or resume):
            return None
        if function_name == "move_media":
            return None if self._move_target(room)[0] else self._no_speaker(room, self._media_source)
        return None if self._resolve_media_target(room) else self._no_speaker(room)

    async def execute_function(self, function_name: str, arguments: dict, call: Optional[dict] = None) -> str:
        """Execute a function call from the LLM. `call`: its entry in the exchange log, where an unlock or a
        disarm writes its button (AD-068, AD-083), a picture its URL (AD-069)."""
        if function_name == "end_conversation":
            self._end_conversation = True
            # Over: the next request starts a new one, as after a silence; this one keeps its id for the log
            self.conversation.last_time = 0
            return "Conversation terminée"

        if function_name in _DEFERRABLE and arguments.get("later"):
            return await self._defer(function_name, arguments)

        # Timers — standalone, doesn't need HA
        if function_name == "set_timer":
            # A string ("5" * 60 is a 60-digit number), or nothing at all
            try:
                total_seconds = int(float(arguments.get("duration_minutes") or 0) * 60)
            except (TypeError, ValueError):
                total_seconds = 0
            if total_seconds <= 0:
                return "Durée du timer manquante ou invalide"
            label = arguments.get("label")
            self.timer_manager.start_timer(total_seconds, label, **await self._timer_owners())
            if label:
                return f"Timer {label} de {_format_duration(total_seconds)} lancé"
            return f"Timer de {_format_duration(total_seconds)} lancé"

        if function_name == "set_alarm":
            time_str = arguments.get("time", "")
            label = arguments.get("label")
            alarm = self.timer_manager.start_alarm(time_str, label, **await self._timer_owners())
            # The day, which the model checks against the one asked: « dimanche à 10h » was an alarm for
            # tomorrow, told « programmée pour 10:00 » (2026-12-11, AD-126)
            return f"Alarme programmée pour {_alarm_day(alarm)} à {alarm.target_time}"

        if function_name == "cancel_timer":
            every = arguments.get("all") in (True, "true")
            chosen = self.timer_manager.matching(arguments.get("label"), arguments.get("time"), self._client, every)
            for timer in chosen:
                await self.cancel_timer(timer.id)
            running = self.timer_manager.get_timers(self._client)
            # What is left, so that « j'ai annulé toutes les alarmes » is no longer said with three still set
            # (2026-12-11, AD-126)
            if chosen:
                left = "Plus aucun minuteur ni alarme."
                if running:
                    left = f"Encore en cours : {_describe_timers(running)}."
                return f"Annulé : {_describe_timers(chosen)}. {left}"
            if len(running) > 1:
                return f"Plusieurs timers en cours ({_describe_timers(running)}) : lequel annuler ?"
            if running:
                return f"Aucun ne correspond. En cours : {_describe_timers(running)}."
            return "Aucun timer actif"

        # Weather — standalone, doesn't need HA
        if function_name == "get_weather":
            from weather import get_weather

            return await get_weather(arguments.get("location", ""), self.ha_client and self.ha_client.home)

        if function_name == "find_place":
            return await find_place(arguments.get("query", ""), self.ha_client and self.ha_client.home)

        # Calendar — standalone, no HA dependency
        if function_name == "query_calendar":
            if not self.calendar_client:
                return "Agenda non disponible"
            return await self.calendar_client.query_events(
                start_date=arguments.get("start_date", ""),
                end_date=arguments.get("end_date"),
                search=arguments.get("search"),
                said=self._said,
            )

        if refused := self._refused(function_name, arguments):
            return refused
        if function_name in EVENT_WRITES:
            if not self.calendar_client:
                return "Agenda non disponible"
            if function_name == "delete_event":
                return await self.calendar_client.delete_event(
                    event=arguments.get("event", ""), date=arguments.get("date", ""), made=self.conversation.events
                )
            # A place's name said (« au bistrot Le Récepteur ») is kept as its address when one nearby bears it (AD-072)
            if location := arguments.get("location"):
                location = await address_of(location, self.ha_client and self.ha_client.home) or location
            if function_name == "update_event":
                return await self.calendar_client.update_event(
                    event=arguments.get("event", ""),
                    date=arguments.get("date", ""),
                    title=arguments.get("title"),
                    start_datetime=arguments.get("start_datetime"),
                    duration_minutes=arguments.get("duration_minutes"),
                    location=location,
                    made=self.conversation.events,
                )
            return await self.calendar_client.create_event(
                title=arguments.get("title", ""),
                start_datetime=arguments.get("start_datetime", ""),
                duration_minutes=arguments.get("duration_minutes", 60),
                location=location,
                reminder=bool(arguments.get("reminder")),
                made=self.conversation.events,
            )

        # Media player tools (radio + volume) — default to the current ESP speaker,
        # fall back to HA media_player entities when a room is named.
        if function_name in ("play_music", "music_control"):
            return await self._execute_music_function(function_name, arguments)
        if function_name in self._MEDIA_TOOLS:
            return await self._execute_media_function(function_name, arguments)
        if function_name == "move_media":
            return await self._move_media(arguments.get("room"))
        if function_name == "show_image":
            return await self._show_image(arguments.get("query", ""), arguments.get("room"), call)
        if function_name == "draw_image":
            return await self._draw_image(arguments, call)
        if function_name == "show_photos":
            return await self._show_photos(arguments, call)
        if function_name == "slideshow":
            return await self._slideshow(arguments.get("action", ""))

        # Sent to the home named with its own arguments, where it names that home: it is not read elsewhere
        named = self._home_named(arguments) if function_name in self._ANY_HOME else None
        if named:
            home, there = named
            if home is not self.site:
                result = await self._at(home, self.execute_function(function_name, arguments, call))
                return result + f" ({home.name.capitalize()})"  # a ToolResult's `+` keeps what the app shows
            arguments = there

        if not self.ha_client:
            return "Home Assistant non disponible"

        if function_name == "open_building_door":
            return await self._open_building_door()

        # Sensors are searched by keyword, not resolved like actionable entities
        if function_name == "get_sensor":
            return await self.ha_client.search_sensors(arguments.get("query", ""))

        entity_name = self._entity_said(function_name, arguments)
        room = arguments.get("room")

        if function_name not in self._DEVICE_DOMAINS:
            logger.warning(f"Unknown function: {function_name}")
            return f"Fonction {function_name} inconnue"
        domains = self._DEVICE_DOMAINS[function_name]

        entity_ids = self._devices_reached(function_name, arguments)
        if not entity_ids:
            # « ferme les volets » with no room HA knows (none said, or « parcourt »): not one of them at random
            asks_room = self.ha_client.needs_room(entity_name) and not self.ha_client.knows_room(room)
            # A read, with no home said, of a device that only the other home has: there, the result saying
            # so. gemma left out the home of « il est déjà allumé hein » about Charras's heating, from Paris;
            # « la fenêtre de la cuisine », a room Paris has not, got which room (AD-077). Not « les volets »
            # with no room, which both have; never an action: « allume le chauffage » at Paris must not heat
            # Charras (AD-071)
            if (
                function_name == "get_state"
                and not named
                and (room or not asks_room)
                and (home := self._only_home_with(entity_name, room, domains))
            ):
                result = await self._at(
                    home, self.execute_function(function_name, {**arguments, "home": home.name}, call)
                )
                return f"Pas de {entity_name} ici, mais à {home.name.capitalize()} : {result}"
            if asks_room:
                return _WHICH_ROOM
            if function_name in self._HOME_DEVICE_TOOLS:
                # Another home's is never armed or started unasked, as the heating is not (AD-077): the model asks
                _, article, pronoun = HOME_DEVICES[domains[0]]
                there = self._only_home_with(entity_name, None, domains)
                ask = f". Il y en a {article} à {there.name.capitalize()} : demande si c'est {pronoun}" if there else ""
                return f"Rien n'a été fait : pas d'{entity_name} ici{ask}"
            if function_name == "turn_on" and self.ha_client.only_by_name.intersection(
                self.ha_client.resolve_all_entities(entity_name, room, domains)
            ):
                # « non trouvé » ended there, 3 times of 3, « allume la cuisine » lighting nothing (AD-130)
                where = f" de {room}" if room else ""
                return (
                    f"Rien n'a été fait : {entity_name} ne s'allume que si la demande le nomme. Allume plutôt les "
                    f"lumières{where}"
                )
            return f"Appareil {entity_name} non trouvé"

        if function_name == "get_state":
            # Every device resolved: « les volets sont fermés ? » names several, and only the first was read
            answers = [a for a in await asyncio.gather(*map(self.ha_client.spoken_state, entity_ids)) if a]
            return ". ".join(answers) if answers else f"Impossible de lire l'état de {entity_name}"

        if not (reachable := await self.ha_client.reachable(entity_ids)):
            return self.ha_client.offline_reply(entity_ids)
        entity_ids = reachable

        if function_name == "unlock":
            return self._offer("unlock", entity_ids, call)
        if function_name in self._ALARM_TOOLS:
            return await self._alarm(function_name, arguments, entity_ids, call)
        if function_name == "vacuum":
            return await self._vacuum(arguments, entity_ids)
        if function_name == "vacuum_schedule":
            return await self._vacuum_schedule(arguments, entity_ids)

        if any(eid.startswith("climate.") for eid in entity_ids):
            return ". ".join(await asyncio.gather(*(self._climate(function_name, eid, arguments) for eid in entity_ids)))

        extra = {}
        if function_name == "turn_on" and "brightness" in arguments:
            extra["brightness"] = round(arguments["brightness"] * 255 / 100)
        if function_name == "set_cover_position" and "position" in arguments:
            extra["position"] = arguments["position"]
        if function_name == "set_heating":
            modes = {fold(mode): mode for mode in self.ha_client.heating_modes}
            if not (mode := modes.get(fold(str(arguments.get("mode", ""))))):
                return f"Mode {arguments.get('mode')} inconnu : {', '.join(modes.values())}"
            extra["option"] = mode

        # A device HA says is already so: « je viens de l'éteindre » was said of a light off for 27 s while another
        # shone, twice, and the model never asked which (2026-11-13). Sent again all the same: HA may be wrong
        already = (
            len(entity_ids) == 1
            and function_name in ("turn_on", "turn_off")
            and (state := await self.ha_client.get_entity_state(entity_ids[0], timeout=2)) is not None
            and _device_in_effect(function_name, arguments, state)
        )

        service = "select_option" if function_name == "set_heating" else function_name
        calls = [self.ha_client.call_service(eid.split(".")[0], service, eid, **extra) for eid in entity_ids]
        if function_name in ("lock", "set_heating"):
            # Awaited, unlike the rest: whoever leaves on « porte verrouillée », or is told from afar that
            # the heating is on, must not be when HA could not reach the lock or the boiler
            return ". ".join(await asyncio.gather(*calls))

        # Fire and forget. An HA service call blocks until the HomeKit bridge
        # acknowledges (~0.5-1.8s/Velux, serialised by the bridge → ~10s for eight),
        # but a 200 only means HA dispatched the command, not that the shutter
        # finished moving — the spoken reply ("en cours d'ouverture") is optimistic
        # either way. So don't make the user wait for acks: schedule the calls and
        # let them drain while the pipeline moves on to the reply. call_service
        # swallows and logs its own errors, so a failed background call never raises.
        for call in calls:
            self._in_background(call)

        if len(entity_ids) > 1:
            if is_whole_house(room):
                action_map = {
                    "close_cover": "Tous les volets en cours de fermeture",
                    "open_cover": "Tous les volets en cours d'ouverture",
                    "set_cover_position": f"Tous les volets réglés à {arguments.get('position', '?')}%",
                    "turn_on": "Toutes les lumières allumées",
                    "turn_off": "Toutes les lumières éteintes",
                }
            else:
                room_label = room or "la maison"
                action_map = {
                    "close_cover": f"Volets {room_label} en cours de fermeture",
                    "open_cover": f"Volets {room_label} en cours d'ouverture",
                    "set_cover_position": f"Volets {room_label} réglés à {arguments.get('position', '?')}%",
                    "turn_on": f"Lumières {room_label} allumées",
                    "turn_off": f"Lumières {room_label} éteintes",
                }
            return action_map.get(function_name, "C'est fait")

        if already:
            state_said = "allumé" if function_name == "turn_on" else "éteint"
            return f"{self.ha_client.display_name(entity_ids[0])} était déjà {state_said} selon Home Assistant"
        return self.ha_client._build_response(
            entity_ids[0].split(".")[0],
            function_name,
            self.ha_client.entities.get(entity_ids[0], {}).get("friendly_name", entity_ids[0]),
            extra,
        )

    def _refused(self, function_name: str, arguments: dict) -> Optional[str]:
        """What a call gets without running, by what it says alone, else None; dry runs get it too (AD-047): another
        household's home (AD-128), a speaker this home does not have, every room unasked (AD-058), an event nobody
        asked for (AD-133), and from the satellite, what only a tap in the web app does (AD-068, AD-083)."""
        if self._home_out_of_reach(function_name, arguments):
            logger.warning(f"Not a home of this household: {function_name}({arguments}) refused")
            return _NO_SUCH_HOME
        if refused := self._unknown_speaker(function_name, arguments) or self._unasked_sweep(function_name, arguments):
            return refused
        if self._which_climate and function_name in self._CLIMATE_ON_TOOLS:
            if self.ha_client.climates.keys() & self._devices_reached(function_name, arguments):
                return _WHICH_ROOM
        if function_name == "create_event" and not self._event_asked:
            logger.warning(f"No event asked for: create_event({arguments}) refused")
            return _NO_EVENT_ASKED
        if function_name in _CONFIRMABLE and not self._client:  # a browser of the web app, where the button shows
            logger.warning(f"{function_name} refused, not from the web app: {arguments}")
            return _CONFIRMABLE[function_name].refusal
        return None

    def _entity_said(self, function_name: str, arguments: dict) -> str:
        """The device a call names; the alarm and vacuum tools name none, the home's own (AD-083, AD-106)."""
        if function_name in self._HOME_DEVICE_TOOLS:
            return HOME_DEVICES[self._DEVICE_DOMAINS[function_name][0]][0]
        return arguments.get("entity", "")

    def _devices_reached(self, function_name: str, arguments: dict) -> list[str]:
        """The devices a device tool's call acts on, at the home it names, as execute_function finds them."""
        client = self.ha_client
        if function_name in self._ANY_HOME and (named := self._home_named(arguments)):
            client, arguments = named[0].ha_client, named[1]
        if not client:
            return []
        entity, room = self._entity_said(function_name, arguments), arguments.get("room")
        said = f"{entity} {room or ''}" if self._said is None else self._said
        if function_name == "turn_on":
            client = client.without_unnamed(said)
        if function_name in ("turn_on", "turn_off") and not self._climate_asked(said):
            client = client.without_climates(said)
        return client.resolve_all_entities(entity, room, self._DEVICE_DOMAINS[function_name])

    def _climate_asked(self, said: str) -> bool:
        """Whether a request turns an air conditioner on or off: it speaks of it, or the exchange before did
        (« finalement, éteins-la », « celle des combles ») and it is no « éteins tout », « éteins le salon » (AD-130)."""
        if about_the_climate(said):
            return True
        if asks_whole_house(said) or (self.ha_client.knows_room(said) and turns_by_name(said)):
            return False
        return self._climate_before

    async def _open_building_door(self) -> str:
        """This home's building door released, at any time, from the satellite as from the web app, no tap to confirm:
        Ivan's choice, unlike the flat's door (AD-111). Another home's only when the call names it: the model asks."""
        if self.ha_client.building_door:
            return await self.ha_client.open_building_door()
        there = next((site for site in self.sites if site.ha_client and site.ha_client.building_door), None)
        if not there:
            return "Rien n'a été fait : pas de porte d'immeuble ici"
        # « pas de porte d'immeuble ici. Il y en a une à Paris : demande si c'est celle-là », the vacuum's words
        # (AD-106), got « C'est fait, j'ai ouvert la porte de l'immeuble à Paris » 2 times of 2
        return (
            f"Rien n'a été fait, aucune porte ouverte : {self.site.name.capitalize()} n'a pas de porte d'immeuble. "
            f"Celle de {there.name.capitalize()} reste fermée : demande si c'est celle-là"
        )

    async def _vacuum(self, arguments: dict, entity_ids: list[str]) -> str:
        """The home's robot vacuum started, in the rooms said (AD-107), paused or sent back to its dock, awaited as a
        lock is: whoever leaves on « aspirateur lancé » must be told when it did not start (AD-106)."""
        if len(entity_ids) > 1:
            names = ", ".join(map(self.ha_client.display_name, entity_ids))
            return f"Rien n'a été fait : plusieurs aspirateurs ici ({names}), un seul est pris en charge"
        if (action := str(arguments.get("action") or "")) not in VACUUM_ACTIONS:
            return f"Rien n'a été fait : précise l'action ({', '.join(VACUUM_ACTIONS)})"
        return await self.ha_client.vacuum(entity_ids[0], action, str(arguments.get("room") or ""))

    async def _vacuum_schedule(self, arguments: dict, entity_ids: list[str]) -> str:
        """The home's robot vacuum's weekly schedules, its own, read or changed (AD-108)."""
        if len(entity_ids) > 1 or not self.ha_client.robot_schedules:
            return "Rien n'a été fait : les programmations de cet aspirateur ne se changent que dans son application"
        return await vacuum_schedules.run(self.ha_client, entity_ids[0], arguments)

    async def _climate(self, function_name: str, entity_id: str, arguments: dict) -> str:
        """An air conditioner turned on or off, or set, awaited (AD-130); a light named with it too."""
        if not entity_id.startswith("climate."):
            return await self.ha_client.call_service(entity_id.split(".")[0], function_name, entity_id)
        if function_name != "set_temperature":
            return await self.ha_client.climate(entity_id, on=function_name == "turn_on")
        temperature = arguments.get("temperature")
        try:
            temperature = None if temperature is None else float(temperature)
        except (TypeError, ValueError):
            return f"Rien n'a été fait : précise la température, pas {temperature}"
        mode = str(arguments.get("mode") or "")
        mode = mode_named(mode, CLIMATE_MODES) or mode
        if temperature is None and not mode:
            return "Précise la température ou le mode"
        return await self.ha_client.climate(entity_id, mode=mode, temperature=temperature)

    async def _alarm(self, function_name: str, arguments: dict, entity_ids: list[str], call: dict) -> str:
        """The home's alarm armed in the mode asked, or proposed for disarming from the web app (AD-083)."""
        if len(entity_ids) > 1:
            return f"Rien n'a été fait : plusieurs alarmes ici ({', '.join(entity_ids)}), une seule est prise en charge"
        alarm = entity_ids[0]
        if function_name == "arm_alarm":
            # No mode guessed: absence while the family sleeps sounds the siren at the first step
            if not (said := str(arguments.get("mode") or "")):
                return f"Rien n'a été fait : précise le mode ({', '.join(self.ha_client.alarm_modes(alarm))})"
            return await self.ha_client.arm(alarm, alarm_mode(said) or said)
        if ((await self.ha_client.get_entity_state(alarm)) or {}).get("state") == "disarmed":
            return self.ha_client.alarm_words(alarm, "disarmed", "déjà")
        return self._offer(function_name, entity_ids, call)

    def _offer(self, function_name: str, entity_ids: list[str], call: dict) -> str:
        """A door proposed for unlocking, an alarm for disarming: the web app shows a button on this call, and a
        tap on it alone does it (confirm). The model unlocks and disarms nothing (AD-068, AD-083)."""
        if len(entity_ids) > 1:
            return f"Précise quelle porte : {', '.join(map(self.ha_client.display_name, entity_ids))}"
        now = time.time()
        self._offers = {key: offer for key, offer in self._offers.items() if offer.expires > now}
        offer_id = secrets.token_urlsafe(12)
        expires = now + CONFIRM_SECONDS
        self._offers[offer_id] = _Offer(self.site, entity_ids[0], self._client, expires, call)
        name = self.ha_client.display_name(entity_ids[0])
        confirmable = _CONFIRMABLE[function_name]
        # What the button says, what under it, and how long the page shows it
        where = f"{name} · {self.site.name.capitalize()}" if len(self.sites) > 1 else name
        call["confirm"] = {"id": offer_id, "action": confirmable.verb, "target": where, "seconds": CONFIRM_SECONDS}
        buttons = f"le bouton « {confirmable.verb} »"
        if function_name == "unlock" and self.ha_client.can_open(entity_ids[0]):
            # A lock that pulls its latch: a second button beside, the door opened, unlocked or not (AD-136)
            call["confirm"]["open"] = _OPEN
            buttons = f"le bouton « {confirmable.verb} » ou « {_OPEN} » (qui tire le pêne et ouvre la porte)"
        logger.info(f"{confirmable.verb} offered: {entity_ids[0]} ({self.site.label})")
        return (
            f"Rien n'est fait : {confirmable.stays.format(name=name)} tant que l'utilisateur n'a pas touché {buttons} "
            "affiché sous ta réponse. Dis-lui de le toucher pour confirmer (aucune notification n'est envoyée)"
        )

    async def confirm(self, offer_id: str, open_door: bool = False) -> Optional[dict]:
        """A tap on the web app's « Déverrouiller » or « Désarmer », or « Ouvrir » (`open_door`) beside the first
        when the lock can (AD-136): what its request proposed, done if the tap comes from the browser that asked,
        in time, once (AD-068, AD-083). Logged as that browser's request, at the home its page is on, which may
        not be the device's. None if no such offer waits."""
        offer = self._offers.get(offer_id)
        if not offer or offer.site not in self.sites or offer.client != self._client or offer.expires < time.time():
            return None
        confirm = offer.call["confirm"]
        if open_door and "open" not in confirm:
            return None
        del self._offers[offer_id]
        function_name = offer.call["function"]
        logger.info(f"{function_name} confirmed{' (open)' if open_door else ''}: {offer.entity_id} ({offer.site.label})")
        self._continue(self.conversation)
        method = getattr(offer.site.ha_client, _CONFIRMABLE[function_name].method, None)
        if not method:
            result = "Home Assistant non disponible"
        else:
            result = await (method(offer.entity_id, open_door=True) if open_door else method(offer.entity_id))
        confirm["done"] = True
        tool_calls = [{"function": function_name, "args": offer.call["args"], "result": result}]
        label = f"{confirm['open'] if open_door else confirm['action']} · {confirm['target']}"  # as the button said it
        return self._log_app_action("confirm", label, tool_calls, [result])

    # === MEDIA PLAYER ===

    def _resolve_media_target(self, room: Optional[str]) -> Optional[tuple[str, str]]:
        """Resolve a media target to ("esp", host) or ("ha", entity_id).

        Strategy:
        - If room is provided and matches an HA media_player → use HA.
        - Otherwise default to the current ESP (direct playback, no HA needed).
        - With no room, follow-ups fall back to the last-used target.
        """
        # Explicit room → prefer HA (covers naming another room / a non-ESP speaker)
        if room and self.ha_client:
            ids = self.ha_client.resolve_all_entities(room, room=room, domain_hints=["media_player"])
            if not ids:
                # Maybe user named the speaker itself (e.g. "sonos salon")
                ids = self.ha_client.resolve_all_entities(room, room=None, domain_hints=["media_player"])
            if ids:
                return ("ha", ids[0])
            # A room named, no speaker there: not the satellite either, which played anyway while
            # the reply said where. « ici » (and « là », a stopword) mean the satellite.
            if normalize(room) not in ("", "ici"):
                return None

        # Follow-up without room: reuse the last target
        if not room and self._last_media_target:
            kind, ident = self._last_media_target
            if kind == "esp" and ident in self.devices:
                return self._last_media_target
            if kind == "ha" and self.ha_client and ident in self.ha_client.entities:
                return self._last_media_target

        # Default: the current ESP, if it has a media_player
        return self._satellite_speaker()

    def _satellite_speaker(self) -> Optional[tuple[str, str]]:
        """This site's satellite as a media target, when connected with its media_player."""
        if self.device and self.site.name in self.device_media_keys:
            return ("esp", self.site.name)
        return None

    def _no_speaker(self, room: Optional[str], *but: Optional[tuple[str, str]]) -> str:
        """The result when no speaker answers to `room`, naming this home's that answer, but those `but`: the Sonos
        heard « sous-douce », the model offered « une autre enceinte », naming none, and France Inter took three
        requests more (2026-10-21). Not those offline, which the model offered though said so (2026-11-07, AD-095)."""
        # No room said: no satellite, and nothing played here yet, from the parents' phones (2026-12-13)
        said = f"Aucune enceinte trouvée pour {room}" if room else "Rien n'a été fait : aucune enceinte dite"
        if not (speakers := self._speakers_said(self._speakers_answering(*but))):
            return said
        ask = "Le nom a pu être mal entendu : demande si c'est l'une d'elles." if room else "Demande sur laquelle."
        return f"{said}. Enceintes qui répondent : {', '.join(speakers)}. {ask}"

    def _speakers_answering(self, *but: Optional[tuple[str, str]]) -> list[tuple[str, str]]:
        """This home's speakers, but those `but` and those HA found offline at its last read; the satellite last."""
        ha_client = self.ha_client
        targets = [("ha", eid) for eid in (ha_client.speakers if ha_client else []) if not ha_client.unavailable(eid)]
        if satellite := self._satellite_speaker():
            targets.append(satellite)
        return [target for target in targets if target not in but]

    def _speakers_said(self, targets: list[tuple[str, str]]) -> list[str]:
        """These speakers as a result names them: an HA one with its room, the satellite as « ici », as a call
        names it."""
        said = []
        for target in targets:
            name = self._speaker_name(target)
            if target[0] == "esp":
                said.append(f"ici ({name})")
            else:
                area = self.ha_client.entities[target[1]]["area_name"]
                said.append(f"{name} ({area})" if area else name)
        return said

    async def _offline_reply(self, target: tuple[str, str], others: bool = False) -> Optional[str]:
        """The result when the target is an HA speaker HA cannot reach (the satellite, being the one listening,
        always answers). others: name the speakers that answer, for what was to play there. Told only « Sonos Move
        ne répond pas », the model asked for that Sonos again, the other one back online: the music reached it
        five requests later (2026-10-26). For a move, the one it plays on is named too: left out, « basculer sur
        la sonos » got two speakers offered, and « Oui, vas-y » a question (AD-095)."""
        kind, ident = target
        if kind != "ha" or not self.ha_client.unavailable(ident):
            return None
        # One read of HA for the target and, to name them, the others the last refresh found offline: their
        # states, refreshed, are those _speakers_answering reads
        speakers = [eid for eid in self.ha_client.speakers if eid != ident] if others else []
        if ident in await self.ha_client.reachable([ident, *speakers]):
            return None
        refusal = self.ha_client.offline_reply([ident])
        names = self._speakers_said(self._speakers_answering(target)) if others else []
        if not names:
            return refusal
        # Else the music went to the living room's speaker, 2 of 10 replays, the request saying « la Sonos »; and
        # without « propose-en une par son nom », « sur une autre enceinte ? » named none, 7 of 10 (AD-086). The
        # model's alone: a shortcut shows which answer (AD-120)
        said = f"{refusal}. Enceintes qui répondent : {', '.join(names)}"
        return ToolResult(f"{said}. Ne lance rien sur une autre sans demander : propose-en une par son nom", said)

    def _after_media_change(self, target: Optional[tuple[str, str]]) -> None:
        """Remember the speaker for volume follow-ups; no follow-up listening (an open mic would
        transcribe the radio)."""
        if target:
            self._last_media_target = target
        self._no_followup = True

    async def _execute_media_function(self, function_name: str, arguments: dict) -> str:
        """Handle play_radio / stop_media / set_volume / change_volume tool calls.

        Dispatches to the ESP's media_player directly when possible (no HA round-trip),
        or to a HA media_player entity when the user names a specific room.
        """
        await self._restore_speakers()  # « monte le son » starts from the speaker's own volume
        room = arguments.get("room")
        if function_name == "stop_media" and is_whole_house(room):
            # « Stop. » sent as « partout »: what plays here, not the first speaker placed in a room (the
            # Google Home, France Inter going on on the Sonos, 2026-10-21)
            target = self._spotify_here or (self.site.radio and self.site.radio[0]) or self._resolve_media_target(None)
        else:
            target = self._resolve_media_target(room)
        if not target:
            return self._no_speaker(room)
        if refusal := await self._offline_reply(target, others=function_name == "play_radio"):
            return refusal

        if function_name == "play_radio":
            station_name = arguments.get("station", "")
            station = _resolve_station(station_name)
            if not station:
                return f"Station {station_name} inconnue"
            display_name, url = station
            # The same station asked on another speaker is a move: France Inter went on on the Google Home
            # under the Sonos's (2026-10-14)
            previous = self.site.radio
            moved = previous and previous[1:] == (display_name, url) and previous[0] != target
            if failed := await self._radio_failed(target, display_name, url):
                return failed
            self.site.radio = (target, display_name, url)
            self._after_media_change(target)
            if moved and await self._still_plays(*previous):
                self._in_background(self._media_command(previous[0], MediaPlayerCommand.STOP, ha_service="media_stop"))
                return f"{display_name} passée de {self._speaker_name(previous[0])} à {self._speaker_name(target)}"
            return f"{display_name} en cours de lecture"

        if function_name == "stop_media":
            result = await self._media_command(target, MediaPlayerCommand.STOP, ha_service="media_stop")
            if failed := _failure(result):
                return failed  # HA refused: not « Lecture arrêtée », the music going on
            if self.site.radio and self.site.radio[0] == target:
                self.site.radio = None
            if target[0] == "ha":
                self.site.end_slideshow(target[1])  # « arrête » on the screen
            return "Lecture arrêtée"

        if function_name == "set_volume":
            level = arguments.get("level")
            if level is None:
                return "Niveau de volume manquant"
            level = max(0, min(100, int(level)))
            if failed := await self._media_set_volume(target, level):
                return failed
            self._after_media_change(target)
            return f"Volume à {level} pour cent"

        if function_name == "change_volume":
            direction = arguments.get("direction", "up")
            if direction == "up":
                result = await self._media_command(target, MediaPlayerCommand.VOLUME_UP, ha_service="volume_up")
                label = "Plus fort"
            else:
                result = await self._media_command(target, MediaPlayerCommand.VOLUME_DOWN, ha_service="volume_down")
                label = "Moins fort"
            if failed := _failure(result):
                return failed
            self._after_media_change(target)
            return label

        return "C'est fait"

    async def _execute_music_function(self, function_name: str, arguments: dict) -> str:
        """Handle play_music / music_control: Spotify through go-librespot.

        Controls act on go-librespot's single queue, and on the speaker that plays it (_spotify_control);
        play_music and resume point a speaker at the stream."""
        if not self.spotify:
            return "Spotify non disponible"
        await self._restore_speakers()
        action = arguments.get("action")
        try:
            if function_name == "music_control" and action != "resume":
                if action == "current":
                    result = await self.spotify.now_playing()
                elif action in CONTROLS:
                    result = await self._spotify_control(action)
                else:
                    return f"Action {action} inconnue"
                self._after_media_change(self._spotify_here)
                return result

            room = arguments.get("room")
            # "reprends la musique": back where it played, if that is at this site
            target = self._spotify_here if action == "resume" and not room else None
            target = target or self._resolve_media_target(room)
            if not target:
                return self._no_speaker(room)
            if refusal := await self._offline_reply(target, others=True):
                return refusal
            found = None
            if function_name == "play_music":
                query = arguments.get("query", "")
                if not (found := await self.spotify.find(query, arguments.get("kind"))):
                    return f"Rien trouvé sur Spotify pour {query}"
            # go-librespot first, the speaker loaded after: it would play the head start it holds of the old music
            # (AD-091)
            if found:
                await self.spotify.play(found.uri, shuffle=bool(arguments.get("shuffle")), start_at=found.start_at)
            if bool(found) or await self.spotify.resume():
                joined = await self._reload_spotify(target, found.metadata if found else None)
            else:
                joined = await self._point_at_spotify(target)
            if not joined:
                return f"{self._speaker_name(target)} ne répond pas"
            if found:
                self._spotify_query = normalize(arguments.get("query", ""))
                track = (found.start_at or found.uri).startswith("spotify:track:")
                self._spotify_asked = found.description if track else None
                result = f"Lecture sur Spotify : {found.description}" + (f", {found.note}" if found.note else "")
            else:
                result = CONTROLS["resume"]
            self._after_media_change(target)
            return result
        except SpotifyNotConnected:
            return "Spotify n'est pas connecté au compte"
        except SpotifySearchError as e:
            # « Spotify ne répond pas » had the model say the Sonos could not play (2026-10-20)
            logger.error(f"Spotify search error: {e}")
            return "La recherche Spotify ne répond pas"
        except SpotifyError as e:
            logger.error(f"Spotify error: {e}")
            return "Le lecteur Spotify du serveur ne répond pas"

    async def _music_for_prompt(self) -> Optional[str]:
        """What Spotify plays and where, and the radio last started here, so that « passe le son sur la Sonos »
        moves it rather than replace it."""
        playing = []
        if self.spotify and self.spotify.stream.listeners and self._spotify_at:
            try:
                track = await self.spotify.playing()
            except SpotifyError:
                track = None
            if track:
                site, target = self._spotify_at
                where = self._speaker_name(target, site)
                if site is not self.site and site.name:
                    where += f", à {site.name.capitalize()}"
                playing.append(f"Musique Spotify en cours sur {where} : {track}.")
                # The track asked over, Spotify goes on to one it chooses: « remets le prélude », the turn that
                # asked for it gone from the history, found another pianist's (2026-10-26). Without « titre et
                # artistes », the model searched the title alone, which another recording may share (AD-087)
                if (asked := self._spotify_asked) and asked != track:
                    again = "pour la remettre : son titre et ses artistes"
                    playing.append(f"Dernière musique demandée : {asked} ({again}).")
        if radio := self.site.radio:
            target, station, _ = radio
            playing.append(f"Radio lancée sur {self._speaker_name(target)} : {station}.")
        if not playing:
            return None
        return " ".join(playing) + " Pour passer le son sur une autre enceinte : move_media avec room."

    async def music_now(self) -> Optional[dict]:
        """What Spotify plays and where, for the web app; None when no speaker listens to it."""
        if not self.spotify or not self.spotify.stream.listeners or not self._spotify_at:
            return None
        try:
            if not (track := await self.spotify.now_for_app()):
                return None
        except SpotifyError:
            return None
        site, target = self._spotify_at
        return {**track, "speaker": self._speaker_name(target, site), "site": site.name}

    async def _move_media(self, room: Optional[str]) -> str:
        """« Passe le son sur la Sonos »: Spotify, or the radio, moved from its speaker to another, which stops.

        music_control resume did it for Spotify alone: asked to move France Inter from the Google Home to
        the Sonos, it started Spotify's last queue on the Sonos, France Inter going on (2026-10-14)."""
        await self._restore_speakers()
        if not room:
            return "Rien n'a été fait : la demande ne dit pas vers quelle enceinte"
        target, guessed = self._move_target(room)
        if not target:
            return self._no_speaker(room, self._media_source)
        if refusal := await self._offline_reply(target, others=True):
            return refusal
        name = self._speaker_name(target)
        # The name matched none: the speaker taken said, once the music is there
        said = f"Aucune enceinte ne s'appelle {room} : {name}, la seule autre qui répond. " if guessed else ""
        if source := self._spotify_heard_here:
            if source == target:
                return f"La musique est déjà sur {name}"
            if not await self._point_at_spotify(target):
                return f"{name} ne répond pas"
            self._after_media_change(target)
            return f"{said}Musique Spotify passée de {self._speaker_name(source)} à {name}"
        if (radio := self.site.radio) and await self._still_plays(*radio):
            source, station, url = radio
            if source == target:
                return f"{station} est déjà sur {name}"
            if failed := await self._radio_failed(target, station, url):
                return failed
            self.site.radio = (target, station, url)
            self._in_background(self._media_command(source, MediaPlayerCommand.STOP, ha_service="media_stop"))
            self._after_media_change(target)
            return f"{said}{station} passée de {self._speaker_name(source)} à {name}"
        return "Rien n'a été fait : ni radio ni musique en cours ici"

    @property
    def _media_source(self) -> Optional[tuple[str, str]]:
        """The speaker the music or the radio plays on here, as last started."""
        return self._spotify_heard_here or (self.site.radio and self.site.radio[0])

    def _move_target(self, room: str) -> tuple[Optional[tuple[str, str]], bool]:
        """Where move_media sends what plays here, and whether the speaker was guessed: the one named, else the one
        other that answers, if there is but one. « la Google Home », heard « la boule de l'homme », became a
        question naming the Sonos, offline, that the satellite, playing, could not listen for the answer to
        (2026-11-07, AD-095)."""
        if target := self._resolve_media_target(room):
            return target, False
        others = self._speakers_answering(source) if (source := self._media_source) else []
        return (others[0], True) if len(others) == 1 else (None, False)

    async def _still_plays(self, target: tuple[str, str], station: str, url: str, read=None) -> bool:
        """Whether the speaker still plays that radio: not stopped, nor given something else, from its app.
        read: how to read an HA device's state, get_entity_state by default."""
        kind, ident = target
        if kind == "esp":
            return self._satellite_plays()
        state = await (read or self.ha_client.get_entity_state)(ident) or {}
        return state.get("state") == "playing" and state.get("attributes", {}).get("media_content_id", url) == url

    def _speaker_name(self, target: tuple[str, str], site: Optional[Site] = None) -> str:
        kind, ident = target
        ha_client = (site or self.site).ha_client
        if kind == "ha" and ha_client:
            return ha_client.entities.get(ident, {}).get("friendly_name", ident)
        return "l'enceinte de l'appareil vocal"

    async def _stop_silent_spotify(self) -> None:
        """Paused music kept sending silence to its speaker: stop the speaker after a while."""
        if self._spotify_at:
            site, target = self._spotify_at
            await self._media_command(target, MediaPlayerCommand.STOP, ha_service="media_stop", site=site)

    async def _spotify_control(self, action: str) -> str:
        """Pause, next, previous: go-librespot's, then its speaker's, which holds a head start of what it played
        (AD-091): paused at once, or loaded again."""
        if not (at := self._spotify_at if self.spotify.stream.listeners else None):
            return await self.spotify.control(action)
        site, target = at
        if action == "pause":
            pause = self._media_command(target, MediaPlayerCommand.PAUSE, ha_service="media_pause", site=site)
            return (await asyncio.gather(self.spotify.control(action), pause))[0]
        result = await self.spotify.control(action)
        if not await self._at(site, self._reload_spotify(target)):
            return f"{self._speaker_name(target, site)} ne répond pas"
        return result

    async def _reload_spotify(self, target: tuple[str, str], metadata: Optional[dict] = None) -> bool:
        """The speaker loaded again, go-librespot having changed what it plays: it holds a head start of the old
        music (AD-091). If it never joins, go-librespot is paused, rather than play to nobody."""
        if await self._point_at_spotify(target, metadata, reload=True):
            return True
        await self.spotify.pause()
        return False

    async def _point_at_spotify(
        self, target: tuple[str, str], metadata: Optional[dict] = None, reload: bool = False
    ) -> bool:
        """Make the target speaker play the Spotify stream, and move it off the previous one.
        False if it never connected: the music must not be said playing, nor go on to nobody.

        metadata: what a screen shows of new music. A screen already on the stream loads it
        again to show it; music moved to a screen shows the track playing.

        reload: the target loads the stream again even if it plays it, as go-librespot changed what it plays.

        A speaker since given a radio or a picture is no longer _spotify_at, so that it is not
        stopped here; once the music plays to nobody, the stream pauses go-librespot."""
        stream = self.spotify.stream
        previous, new = self._spotify_at, (self.site, target)
        screen = target[0] == "ha" and target[1] in self.ha_client.screens
        metadata = metadata if screen else None
        if previous == new and stream.listeners and not metadata and not reload:
            return True
        if screen and not metadata:
            metadata = await self.spotify.now_metadata()
        url = self._spotify_url(self.site)
        joins = stream.joins
        await stream.head_start()  # given at once, or the Google Home stalls (AD-091)
        await self._media_play_url(target, url, metadata=metadata)
        # New music waits for it at its start (AD-091)
        if not await stream.wait_for_join(joins, timeout=8):
            logger.warning(f"Spotify: {target} did not connect to {url}")
            return False
        # Stopped after the new one joined, so the encoder never runs dry. Not on a count of
        # listeners: the Sonos opens the stream, closes it and opens it again, and caught in
        # between, the satellite went on playing next to it (and froze at the next wake word)
        self._spotify_at = new
        if previous and previous != new:
            previous_site, previous_target = previous
            stop = MediaPlayerCommand.STOP
            self._in_background(self._media_command(previous_target, stop, ha_service="media_stop", site=previous_site))
        return True

    def _take_over(self, target: tuple[str, str]) -> None:
        """A speaker or screen of this site given something new: off the Spotify stream (the stream, once it joins,
        back), its radio and its slideshow done (play_radio sets the radio again)."""
        if self._spotify_here == target:
            self._spotify_at = None
        if self.site.radio and self.site.radio[0] == target:
            self.site.radio = None
        if target[0] == "ha":
            self.site.end_slideshow(target[1])

    async def _media_play_url(
        self, target: tuple[str, str], url: str, content_type: str = "music", metadata: Optional[dict] = None
    ) -> Optional[str]:
        """Start playback of an arbitrary media URL on the target speaker (or show it, for a picture): HA's result
        when it says nothing was done, else None.

        metadata: Cast's media metadata, what a screen shows (HA's cast integration passes it on)."""
        self._take_over(target)
        kind, ident = target
        if kind == "esp":
            api = self.devices.get(ident)
            key = self.device_media_keys.get(ident)
            if api and key is not None:
                logger.info(f"ESP media_player_command: play {url} on {ident} (key={key})")
                api.media_player_command(key, media_url=url, announcement=False)
            return None
        extra = {"extra": {"metadata": metadata}} if metadata else {}
        result = await self.ha_client.call_service(
            "media_player",
            "play_media",
            ident,
            media_content_id=url,
            media_content_type=content_type,
            **extra,
        )
        return _failure(result)

    async def _radio_failed(self, target: tuple[str, str], station: str, url: str) -> Optional[str]:
        """A radio started on a speaker, None once it plays; else what to say. Strasbourg, 2026-12-16: HA did not
        answer play_media on its Cast group within 10 s, three times, and each reply said « en cours de lecture »
        (AD-137). A late answer may still have started it: the speaker's state says."""
        if not await self._media_play_url(target, url) or await self._still_plays(target, station, url):
            return None
        return f"Rien n'a été fait : {self._speaker_name(target)} n'a pas lancé la lecture"

    async def _media_command(
        self, target: tuple[str, str], command: MediaPlayerCommand, ha_service: str, site: Optional[Site] = None
    ) -> Optional[str]:
        """Send a media control command (STOP, VOLUME_UP...) to a target of the active site, or of `site`.
        HA's result for an HA speaker, None for the satellite."""
        kind, ident = target
        if kind == "esp":
            api = self.devices.get(ident)
            key = self.device_media_keys.get(ident)
            if api and key is not None:
                logger.info(f"ESP media_player_command: {command.name} on {ident} (key={key})")
                api.media_player_command(key, command=command)
            return None
        ha_client = (site or self.site).ha_client
        if ha_client:
            return await ha_client.call_service("media_player", ha_service, ident)
        return None

    async def _media_set_volume(self, target: tuple[str, str], level: int) -> Optional[str]:
        """Set absolute volume (0-100) on the target speaker: HA's result when it says nothing was done, else None."""
        kind, ident = target
        if kind == "esp":
            api = self.devices.get(ident)
            key = self.device_media_keys.get(ident)
            if api and key is not None:
                logger.info(f"ESP media_player_command: volume={level}% on {ident} (key={key})")
                api.media_player_command(key, volume=level / 100.0)
            return None
        result = await self.ha_client.call_service(
            "media_player",
            "volume_set",
            ident,
            volume_level=level / 100.0,
        )
        return _failure(result)

    # === SCREEN ===

    async def _screen(self, room: Optional[str]) -> tuple[Optional[str], Optional[str]]:
        """Where a picture shows: the web app that asks (None), the home's screen when the request names one or
        comes from the satellite (AD-069); or why it cannot, the screen and that reason."""
        if not room and self._client:
            return None, None
        # One screen per home (AD-038): whatever room the request names it by (« l'écran du salon » is Paris's,
        # in its « Living Room »; Charras's is in none), the home's
        if not self.ha_client or not self.ha_client.screens:
            return None, "Aucun écran ici"
        if not (screens := await self.ha_client.reachable(self.ha_client.screens)):
            return None, self.ha_client.offline_reply(self.ha_client.screens)
        return screens[0], None

    async def _show_image(self, query: str, room: Optional[str], call: dict) -> str:
        """Find a picture on the web: shown in the web app that asks, cast to a screen when the request
        names one or comes from the satellite (AD-069). The picture goes in the call's log entry either way."""
        screen, refusal = await self._screen(room)
        if refusal:
            return refusal
        picture = await find_image(query, exclude=self.conversation.shown_images)
        if not picture:
            return f"Aucune image trouvée pour {query}"
        self.conversation.shown_images.add(picture.url)
        call["image"] = {"url": picture.url, "caption": picture.caption}
        if picture.from_article:
            shown = f"l'image de l'article Wikipédia « {picture.caption} »"
        else:
            # Matched on words, maybe not what was asked: the reply said « le plus grand arbre du
            # monde » over a photo titled « Nepal (11) - 26Sep10, Bardia (Nepal) », a field
            shown = f"une photo trouvée par mots-clés, titrée « {picture.caption} »"
        if not screen:
            return _pictures_shown(f"Image affichée {IN_APP} : {shown}")
        if await self._media_play_url(("ha", screen), picture.url, picture.content_type):
            return f"Rien n'a été fait : {self._speaker_name(('ha', screen))} n'a pas affiché l'image"
        return f"Image affichée sur {self.ha_client.entities[screen]['friendly_name']} : {shown}"

    async def _draw_image(self, arguments: dict, call: dict) -> str:
        """A picture made up (AD-145): begun here, shown once drawn where show_image's would be. ~10 s: the reply does
        not wait for it."""
        screen, refusal = await self._screen(arguments.get("room"))
        if refusal:
            return refusal
        asked, last = str(arguments.get("english_prompt") or "").strip(), self.conversation.drawing
        if screen and last and last.in_app and asked in ("", last.asked):
            drawing = last  # « mets-le sur l'écran »: the one the app shows, not another
        elif isinstance(drawing := await self.drawings.begin(asked, self._said or "", last), str):
            return drawing
        self.conversation.drawing = drawing._replace(in_app=not screen)
        call["drawing"] = f"api/drawings/{drawing.name}"  # the page asks for it at once, and gets it once drawn
        self._in_background(self._show_drawing(drawing.name, screen, call), drained=False)
        where = f"sur {self._speaker_name(('ha', screen))}" if screen else IN_APP
        return _pictures_shown(f"Dessin commencé : il s'affichera tout seul {where} dans une quinzaine de secondes")

    async def _show_drawing(self, name: str, screen: Optional[str], call: dict) -> None:
        """A drawing cast to its screen once made."""
        if not await self.drawings.finished(name):
            await self._drawing_failed(name, screen, call)
        elif screen:
            url = urljoin(self.site.http_base_url, f"drawings/{name}")
            if failure := await self._media_play_url(("ha", screen), url, "image/jpeg"):
                logger.warning(f"Drawing {name} not shown on {screen}: {failure}")

    async def _drawing_failed(self, name: str, screen: Optional[str], call: dict) -> None:
        """Its reply said it was coming: the app's page says it is not, and the satellite that asked, once idle."""
        del call["drawing"]
        call["result"] = "Rien n'a été fait : le dessin a échoué"
        _mark_outcome(call, call["result"])
        self.exchange_log.changed()
        if (last := self.conversation.drawing) and last.name == name:
            self.conversation.drawing = None
        if self._client or not screen:
            return
        for _ in range(60 // _SATELLITE_IDLE_POLL):  # not after an hour of music
            if (api := self.device) and not self._satellite_busy(self.site, api):
                text = "Désolé, je n'ai pas réussi à faire le dessin."
                return await self._announce(api, self.text_to_speech_stream(text), text, follow_up=False)
            await asyncio.sleep(_SATELLITE_IDLE_POLL)

    async def _serve_drawing(self, request: web.Request) -> web.StreamResponse:
        """A drawing for its screen, whichever household's: the LAN has no key, and its name is not to be guessed."""
        name = request.match_info["name"]
        for household in self.households:
            if path := household.drawings.path(name):
                return web.FileResponse(path)
        raise web.HTTPNotFound()

    async def _show_photos(self, arguments: dict, call: dict) -> str:
        """The family's photos from Immich, in the web app that asks, else on the home's screen as a slideshow, as a
        picture of show_image's (AD-112). The photos go in the call's log entry either way; « d'autres » finds
        others."""
        screen, refusal = await self._screen(arguments.get("room"))
        if refusal:
            return refusal
        conversation = self.conversation
        search = {key: arguments[key] for key in ("query", "people", "place", "when") if arguments.get(key)}
        if isinstance(search.get("people"), str):
            search["people"] = [search["people"]]
        if screen and (shown := conversation.app_photos) and search in ({}, shown[0]):
            # « Affiche-les sur le Google Home »: those the app shows, not others (AD-114)
            search, photos = shown
        else:
            photos = await self.immich.find(
                **{"query": "", "people": [], "place": "", "when": "", **search}, exclude=conversation.shown_images
            )
            if isinstance(photos, str):
                return photos
            conversation.shown_images.update(photo.id for photo in photos)
        conversation.app_photos = None if screen else (search, photos)
        said = summary(photos, search.get("query", ""))
        # The app asks api/photos/<id>?size=thumbnail for the strip
        call["photos"] = [{"url": f"api/photos/{photo.id}", "caption": photo.caption} for photo in photos]
        if not screen:
            # That they are shown comes first: told after how many, the model said it had found none 16 times of 50 (AD-140)
            return _pictures_shown(f"Photos affichées {IN_APP} : {len(photos)}, {said}")
        self._take_over(("ha", screen))
        site = self.site
        stop = partial(self._media_command, ("ha", screen), MediaPlayerCommand.STOP, "media_stop", site)
        site.slideshow = Slideshow(screen, photos, partial(self._cast_photo, site, screen), stop)
        return _pictures_shown(f"Diaporama de {len(photos)} photos sur {self._speaker_name(('ha', screen))}, {said}")

    async def _cast_photo(self, site: Site, screen: str, photo, shown: Optional[str]) -> Optional[str]:
        """A photo of a slideshow on its screen, by a URL its LAN may fetch for an hour, with its date and place; the
        URL. None, and nothing cast, when the screen no longer shows the slideshow's last (`shown`): it was given
        something else, by « Hey Google » or a phone, which HA's state tells."""
        if shown and (state := await site.ha_client.get_entity_state(screen, timeout=2)):
            if state.get("attributes", {}).get("media_content_id") not in (shown, None):
                logger.info(f"Slideshow: {screen} shows something else, left to it")
                return None
        url = urljoin(site.http_base_url, f"photos/{self.immich.token(photo.id)}.jpg")
        metadata = {"metadataType": 4, "title": photo.caption}  # Cast's PhotoMediaMetadata
        await site.ha_client.call_service(
            "media_player", "play_media", screen,
            media_content_id=url, media_content_type="image/jpeg", extra={"metadata": metadata},
        )  # fmt: skip
        return url

    async def _slideshow(self, action: str) -> str:
        """The slideshow on this home's screen: the next photo, the previous one, a pause, or its end."""
        show = self.site.slideshow
        if not show or not show.running:
            return "Aucun diaporama en cours"
        if action == "stop":
            self.site.end_slideshow(show.screen)
            await self._media_command(("ha", show.screen), MediaPlayerCommand.STOP, ha_service="media_stop")
            return "Diaporama arrêté"
        if action in ("pause", "resume"):
            show.pause(action == "pause")
            return "Diaporama en pause" if show.paused else "Diaporama repris"
        step = -1 if action == "previous" else 1
        if not show.move(step):
            return f"Aucune photo {'avant' if step < 0 else 'après'} celle-ci"
        return f"Photo {show.index + 1} sur {len(show.photos)} : {show.photos[show.index].caption}"

    async def _serve_photo(self, request: web.Request) -> web.Response:
        """A photo a slideshow gave its screen, by its token."""
        if not self.immich or not (asset_id := self.immich.asset_of(request.match_info["token"])):
            raise web.HTTPNotFound()
        return await self.immich.response(asset_id)

    async def _serve_spotify(self, request: web.Request) -> web.StreamResponse:
        """The Spotify stream, the household's whose account it is (AD-128)."""
        if not self.spotify:
            raise web.HTTPNotFound()
        return await self.spotify.stream.handle(request)

    # === TIMER EVENTS ===

    async def _timer_owners(self) -> dict:
        """Who a new timer rings for: its site's satellite, and the browser that asks, if any; that browser
        alone when it asks through Funnel from another internet connection than the home's (AD-070)."""
        away = bool(
            self._address
            and self.site.public_host
            and await site_at_address([self.site], self._address) is None
        )
        return {"on_event": partial(self._handle_timer_event, self.site), "client": self._client, "satellite": not away}

    async def _defer(self, function_name: str, arguments: dict) -> str:
        """An action for later (AD-135): what it acts on found now, its call kept in a timer, which runs it when due
        instead of ringing. « Éteins la clim dans 10 minutes » was a timer that only rang, the model saying it would
        turn the air conditioner off (2026-12-14)."""
        try:
            seconds = seconds_until(arguments["later"])
        except ValueError:
            return "Rien n'a été fait : quand, plus tard ? Dans combien de minutes, ou à quelle heure ?"
        call = {"function": function_name, "args": {key: value for key, value in arguments.items() if key != "later"}}
        if refused := self._refused(function_name, call["args"]):
            return refused
        if not (what := self._deferred_name(function_name, call["args"])):
            return f"Rien n'a été fait : « {arguments.get('entity')} » non trouvé"
        request = _current_request.get()
        action = {"call": call, "request": {name: getattr(request, name) for name in _KEPT}}
        timer = self.timer_manager.start_timer(seconds, what, **await self._timer_owners(), action=action)
        when = f"{_alarm_day(timer)} à {due_at(timer)}, dans {_format_duration(seconds)}"
        return f"Prévu pour {when} : {what}. Rien n'est fait d'ici là."

    def _deferred_name(self, function_name: str, arguments: dict) -> Optional[str]:
        """What a deferred action does, as the app and the context message show it: « éteindre Clim combles ». None
        for a device tool that reaches no device."""
        if function_name in self._DEVICE_DOMAINS:
            if not (devices := self._devices_reached(function_name, arguments)):
                return None
            names = [self.ha_client.display_name(device) for device in devices]
            target = ", ".join(names[:3]) + (f" et {len(names) - 3} autres" if len(names) > 3 else "")
        else:
            target = _said_in(arguments, "room").get("room", "")
        setting = ", ".join(str(arguments[key]) for key in ("temperature", "mode") if key in arguments)
        return f"{_DEFERRABLE[function_name]} {target}{f' ({setting})' if setting else ''}".strip()

    async def _run_deferred(self, site: Site, timer: Timer) -> None:
        """A deferred action due: its call run at its home, as its request found its devices, logged as the browser's
        request that set it, its result pushed there (AD-135)."""
        with self._serving(site):
            _current_request.set(_Request(client=timer.client, **timer.action["request"]))
            tc_entry = dict(timer.action["call"])
            logger.info(f"Deferred action due: {timer.name}")
            result = await self._run_call(tc_entry)
            reply = self._log_app_action("later", f"Prévu à {due_at(timer)} : {timer.name}", [tc_entry], [result])
            if timer.client:
                message = {"title": f"Prévu à {due_at(timer)}", "body": reply["response"] or timer.name, "tag": timer.id}
                await site.household.push.send(timer.client, message)

    def _keep_timers(self, household: Household) -> None:
        """Timers survive a restart: saved at each change, armed again at start (AD-127), each household's in its own
        `timers.json`."""
        for site in household.sites:
            site.timer_manager.on_change = partial(self._save_timers, household)

    def _save_timers(self, household: Household) -> None:
        """The timers of a household's sites, armed again at the next start (AD-127)."""
        timers = {site.name: list(map(saved, site.timer_manager.timers.values())) for site in household.sites}
        try:
            write_private(household.directory / "timers.json", json.dumps(timers, ensure_ascii=False, indent=1))
        except OSError as e:
            logger.warning(f"Failed to save timers: {e}")

    def _restore_timers(self) -> None:
        """The timers saved before a restart, armed again: one due while the server was down rings at once, unless
        it is more than a quarter of an hour late (AD-127)."""
        for household in self.households:
            try:
                sites = json.loads((household.directory / "timers.json").read_text())
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as e:
                logger.warning(f"Timers unreadable, none restored: {e}")
                continue
            for site in household.sites:
                with self._serving(site):
                    self._restore_site_timers(site, sites.get(site.name, []))
            self._save_timers(household)  # without those dropped

    def _restore_site_timers(self, site: Site, timers: list[dict]) -> None:
        for data in timers:
            try:
                timer = Timer(**data)
            except TypeError as e:
                logger.warning(f"Saved timer unreadable, dropped: {data}: {e}")
                continue
            late = time.time() - timer.fire_at
            if late > _TOO_LATE:
                logger.warning(f"Site {site.label}: {_describe_timer(timer)}, due {late / 60:.0f} min ago: dropped")
                continue
            site.timer_manager.arm(timer, partial(self._handle_timer_event, site))
            logger.info(f"Site {site.label}: restored {_describe_timer(timer)}, {timer.seconds_left}s left")

    async def _satellite_back(self, site: Site, timer: Timer) -> Optional[APIClient]:
        """The site's satellite, waited for while it connects, as long as `timer` may still ring: one due during
        a restart rings at start, before it has (AD-127). None at once for a site without one."""
        if site.esp_host:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._satellite_up[site.name].wait(), timer.fire_at + _TOO_LATE - time.time())
        return self.devices.get(site.name)

    async def _handle_timer_event(self, site: Site, event_type, timer):
        """Forward timer events to the satellite of the site the timer was set at, unless it is a phone's
        alone. On FINISHED, announce it there, and push it to the browser that set it (AD-070). A deferred action
        neither shows nor rings: when due, it runs (AD-135)."""
        if timer.action:
            if event_type == VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_FINISHED:
                await self._run_deferred(site, timer)
            return
        api = self.devices.get(site.name) if timer.satellite else None
        finished = event_type == VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_FINISHED
        if finished:
            text = _timer_finished_text(timer)
            if timer.client:
                message = {"title": "Alarme" if timer.is_alarm else "Minuteur", "body": text, "tag": timer.id}
                self._in_background(site.household.push.send(timer.client, message))
            if timer.satellite and not api:
                api = await self._satellite_back(site, timer)
        if api:
            try:
                api.send_voice_assistant_timer_event(
                    event_type,
                    timer.id,
                    timer.name,
                    timer.total_seconds,
                    timer.seconds_left,
                    timer.is_active,
                )
            except Exception as e:
                logger.warning(f"Failed to send timer event to ESP: {e}")
        if finished and api:
            await self._announce_timer_finished(api, text, site)

    async def cancel_timer(self, timer_id: str) -> Optional[Timer]:
        """Cancel a timer of this site by id, and its satellite's countdown."""
        timer = self.timer_manager.cancel_timer(timer_id)
        if timer:
            cancelled = VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_CANCELLED
            await self._handle_timer_event(self.site, cancelled, timer)
        return timer

    def _heard_after(self, since: float) -> Optional[float]:
        """Seconds from `since` to the moment the active site's satellite began to play."""
        at = self._played_at.get(self.site.name, 0)
        return round(at - since, 3) if at > since else None

    async def say(self, text: str, stream: bool) -> dict:
        """The active site's satellite says `text` as a reply, from a whole file or from a stream, and how long it
        took to begin: AD-104's trial, from this machine only."""
        if not (api := self.device):
            raise RuntimeError(f"no satellite at {self.site.label}")
        t0 = time.time()
        url = self.text_to_speech_stream(text) if stream else await self.text_to_speech_file(text)
        ready = time.time() - t0
        self._clear_announcements(api)
        await self._announce(api, url, text, follow_up=False)
        return {"stream": stream, "ready": round(ready, 3), "heard": self._heard_after(t0), "end": round(time.time() - t0, 2)}

    async def _announce_timer_finished(self, api, text: str, site: Site):
        """Generate TTS and play announcement when a timer finishes."""
        try:
            audio_url = self.text_to_speech_stream(text, site)
            logger.info(f"Timer finished announcement: {text}")
            await self._announce(api, audio_url, text, follow_up=not self._satellite_plays(site))
        except Exception:
            logger.exception("Timer announcement error")

    # === LLM ===

    async def process_with_llm(self, api: Optional[APIClient], text: str, dry_run: bool = False) -> Optional[str]:
        """LLM via OpenAI-compatible API (local Ollama or cloud provider): the reply, None when it gave none; and
        `OTHER_VOICE`, nothing to say, only to the satellite's pipeline, which alone sets `_other_voice` (AD-134)."""
        from llm import chat_completion, claims_change, claims_completed_action
        from llm import promises_action, tells_what_was_done, without_promises

        self._dry_run = dry_run
        logger.info(f'LLM input: "{text}"')
        self._keep_llm_loaded()
        self._said = text
        self._whole_house = asks_whole_house(text)
        self._every_room = asks_every_room(text)
        self._which_climate = False
        self._heating_on = asks_heating_on(text)
        self._cover_all_the_way = cover_all_the_way(text)

        from timer import format_timers_for_prompt

        context = [f"Date et heure actuelles: {time.strftime('%A %d %B %Y, %H:%M')}."]
        if timers_info := format_timers_for_prompt(self.timer_manager.get_timers(self._client)):
            context.append(timers_info)
        music_info, rang = await asyncio.gather(self._music_for_prompt(), self._rang(text))
        if music_info:
            context.append(music_info)
        if rang:
            logger.info("A ring at the building door: « ouvre la porte » is that one")
            context.append(_RANG)
        if (show := self.site.slideshow) and show.running:
            where = self._speaker_name(("ha", show.screen))
            paused = " (en pause)" if show.paused else ""
            context.append(
                f"Diaporama de photos en cours sur {where} : photo {show.index + 1} sur {len(show.photos)}{paused}. "
                "Suivante, précédente, pause, reprendre ou arrêter : slideshow."
            )

        conversation = self.conversation
        self._continue(conversation)
        # « Ajoute-lui un chapeau », « mets-le sur l'écran »: after a drawing too
        tools = self._tools(drawing=asks_a_drawing(text) or conversation.drawing is not None)
        # Only these run: a name the model made up (« unlock ») or a tool this house lacks does not
        offered = {tool["name"] for tool in tools}
        if self.calendar_client and (names_a_day(text) or conversation.called(EVENT_WRITES | {"query_calendar"})):
            context.insert(1, days_ahead(datetime.date.today()))
        self._climate_before = names_the_climate(conversation.last_exchange)
        self._event_asked = asks_event(text, conversation.last_messages)
        if conversation.called(_READINGS):
            context.append(_READ_AGAIN)
        if self._other_voice:
            context.append(_ANOTHER_VOICE)

        # Build messages
        messages = self._prompt_head(conversation)
        messages.append({"role": "system", "content": "\n".join(context)})
        messages.append({"role": "user", "content": text})

        message = await chat_completion(
            LLM_URL,
            LLM_API_KEY,
            LLM_MODEL,
            messages,
            tools,
        )
        if not message:
            return None
        # Told of another voice, the model found the words were not for it, or made of them an event nobody asked
        # for (AD-133), a remark's doing: nothing said, nothing kept of the turn, the conversation as it was for
        # whoever asked, the wake word again (AD-134)
        if self._other_voice and _only(message, "end_conversation", *(() if self._event_asked else ["create_event"])):
            logger.info("Another voice, not for the assistant: left unanswered")
            return OTHER_VOICE

        # The turn as history keeps it: the calls and their results too. With only « ferme les volets
        # → C'est fait », the model answered the same request again from history, calling nothing
        # (7 repeats out of 10, dry runs).
        turn = [{"role": "user", "content": text}]

        def save_to_history(response_text):
            history = conversation.history + turn + [{"role": "assistant", "content": response_text}]
            # The last 5 exchanges, cut at a request
            starts = [i for i, m in enumerate(history) if m["role"] == "user"]
            conversation.history = history[starts[-5] :] if len(starts) > 5 else history

        # A reply already given in this conversation passed this check then: said again (« tu peux me
        # redonner ta réponse ? »), it claims nothing new. Challenged, the light gemma had really turned
        # on became « Désolé, je n'ai pas réussi à faire ça » (2026-11-15)
        said_before = {m["content"].strip() for m in conversation.history if m["role"] == "assistant" and m.get("content")}

        # Asked about an earlier turn that changed something, it tells the truth: « j'ai modifié ton rendez-vous » (AD-147)
        asked, changed_before = text, _changed_something(conversation.history)

        def unbacked(text) -> Optional[str]:
            """What a reply says that no call of this turn backs, as _CHALLENGES names it, else None."""
            calls = self._last_tool_calls
            if any(tc.get("failed") for tc in calls) and promises_action(text):
                return "promise"
            if text in said_before or (changed_before and tells_what_was_done(asked, text)):
                return None
            if not calls:
                return "no call" if claims_completed_action(text) else None
            return "read" if all(tc["function"] in _READS for tc in calls) and claims_change(text) else None

        # Tool call loop: keep calling LLM until it returns text (max 3 rounds of calls). A challenge is no round
        # of calls, but is made only while one is left: the calls it gets must run
        self._last_tool_calls = []
        done: dict[tuple, str] = {}  # (function, arguments) -> result, this turn
        rounds_left = 3
        challenged = False
        while True:
            if "tool_calls" not in message or not message["tool_calls"]:
                # The model sometimes answers "c'est fait, j'ai ouvert les volets" having called nothing at all,
                # or what its calls do not back (_CHALLENGES). Give it one chance to actually act before the
                # answer reaches the user.
                claim = (message.get("content") or "").strip()
                if rounds_left and not challenged and (kind := unbacked(claim)):
                    challenged = True
                    what, challenge = _CHALLENGES[kind]
                    logger.warning(f"{what}: {claim!r} — challenging")
                    messages.append(message)
                    messages.append({"role": "system", "content": challenge})
                    message = await chat_completion(LLM_URL, LLM_API_KEY, LLM_MODEL, messages, tools=tools)
                    if not message:
                        break
                    continue
                break
            if not rounds_left:
                break
            rounds_left -= 1

            # Run this round's calls concurrently. An HA service call blocks until
            # the device acknowledges — ~0.5-1.8s for a Velux over HomeKit, vs 14ms
            # for a state read — so "ferme tous les volets" spent 11 of its 19
            # seconds waiting on eight of them one after another. The LLM emits the
            # batch in one go, so the calls are independent by construction.
            async def run_tool(tool_call):
                function_name = tool_call["function"]["name"]
                try:
                    function_args = json.loads(tool_call["function"]["arguments"])
                except (TypeError, ValueError):
                    # One malformed call must not fail the whole request and the calls beside it
                    logger.warning(f"Malformed arguments for {function_name}: {tool_call['function']['arguments']!r}")
                    return {"function": function_name, "args": {}, "error": "arguments"}, "Erreur: arguments illisibles", None
                logger.info(f"Function call: {function_name}({function_args})")
                if (asked := self._as_asked(function_name, function_args)) != (function_name, function_args):
                    # The call as run, in the history too: the next turn reads what was done
                    function_name, function_args = asked
                    as_run = json.dumps(function_args, ensure_ascii=False)
                    tool_call["function"].update(name=function_name, arguments=as_run)  # fmt: skip
                tc_entry = {"function": function_name, "args": function_args}
                # The same call again in a later round (show_image ran 3 times, 2026-10-11): its result
                key = (function_name, json.dumps(function_args, sort_keys=True))
                if key in done:
                    logger.info(f"Already run this turn: {function_name}")
                    tc_entry["result"] = done[key]
                    return tc_entry, done[key], None
                if function_name not in offered:
                    logger.warning(f"Function not offered: {function_name}")
                    tc_entry["result"] = f"Fonction {function_name} non disponible"
                    return tc_entry, tc_entry["result"], None
                if dry_run:
                    tc_entry["result"] = (refused := self._refused(function_name, function_args)) or "OK"
                    if function_name in self._DEVICE_DOMAINS and not refused:  # what « OK » does not say (AD-125)
                        with contextlib.suppress(TypeError, AttributeError):  # an entity not a string: none
                            tc_entry["devices"] = self._devices_reached(function_name, function_args)
                    return tc_entry, tc_entry["result"], None
                result = await self._run_call(tc_entry)
                remembered = "error" not in tc_entry and function_name not in _EACH_CALL_ACTS
                return tc_entry, result, key if remembered else None

            message["tool_calls"] = self._one_sweep(message["tool_calls"])  # the history too reads what ran
            self._which_climate = self._which_climate or self._climate_unsaid(message["tool_calls"])
            outcomes = await asyncio.gather(*(run_tool(tc) for tc in message["tool_calls"]))
            # Known once the round is over: within it, the model asked for each call, and a twin call ran or got
            # the first's result as that one had finished or not (2026-12-11, AD-126)
            done.update((key, result) for _, result, key in outcomes if key)

            tool_messages = []
            for (tc_entry, result, _), tool_call in zip(outcomes, message["tool_calls"]):
                _mark_outcome(tc_entry, result)
                self._last_tool_calls.append(tc_entry)
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": result,
                    }
                )

            # Follow-up LLM call with tools still available for additional calls
            messages.append(message)  # assistant message with tool_calls
            messages.extend(tool_messages)
            turn.append(message)
            turn.extend({**m, "content": m["content"][:_HISTORY_RESULT_CHARS]} for m in tool_messages)
            # A goodbye needs no second round: with nothing left to do, gemma answered it in English
            # (« No problem, have a good night! ») or spent 500 tokens thinking, content empty
            if _only(message, "end_conversation"):
                response = (message.get("content") or "").strip() or "Avec plaisir, à bientôt !"
                save_to_history(response)
                return response
            # No « Fonctions déjà appelées… » reminder any more: written for GPT-5.4 Nano, it made no
            # extra call in ~45 gemma4 dry runs, and gemma answered it in English (« No other actions
            # needed. ») instead of speaking to the user
            message = await chat_completion(
                LLM_URL,
                LLM_API_KEY,
                LLM_MODEL,
                messages,
                tools=tools,
            )
            if not message:
                # Fallback: the results said if the follow-up call fails
                response = _results_said(tc.get("result") for tc in self._last_tool_calls)
                save_to_history(response)
                return response

        message = message or {}  # a challenge the model did not answer
        if message.get("tool_calls"):
            names = [tc["function"]["name"] for tc in message["tool_calls"]]
            logger.warning(f"Round limit reached, calls not run: {names}")

        if self._last_tool_calls:
            # LLM returned text after tool execution
            response = (message.get("content") or "").strip()
            if kind := unbacked(response):
                logger.error(f"{_CHALLENGES[kind][0]}, the challenge past: {response!r}")
                response = (without_promises(response) if kind == "promise" else "") or _NOT_DONE
            if not response:
                response = _results_said(tc.get("result") for tc in self._last_tool_calls)
            save_to_history(response)
            return response

        # Direct response
        content = message.get("content", "")
        if not LLM_API_KEY and "</think>" in content:
            content = content.split("</think>")[-1]
        content = content.strip()

        # Last resort: never hand back a claim of an action that never ran. Safe
        # because we only get here with zero tool calls executed this turn.
        if unbacked(content):
            logger.error(f"Unbacked action claim survived the challenge: {content!r}")
            save_to_history(_NOT_DONE)
            return _NOT_DONE

        logger.info(f'LLM response: "{content}"')
        if content:
            save_to_history(content)
        return content if content else None

    async def _rang(self, text: str) -> bool:
        """Whether someone has just rung this home's flat at its building door's panel, for a request about a door
        (AD-111)."""
        return bool(self.ha_client) and about_a_door(text) and await self.ha_client.rang()

    def _expired(self, conversation) -> bool:
        return time.time() - conversation.last_time > self.CONVERSATION_TIMEOUT

    def _prompt_head(self, conversation) -> list:
        """What a request's prompt begins with, the same for every request so that the model's cache serves it:
        the system prompt, then the conversation's history unless it has expired."""
        history = [] if self._expired(conversation) else conversation.history
        return [{"role": "system", "content": self._system_prompt()}, *history]

    def _system_prompt(self) -> str:
        """The prompt's first message: the instructions, the family, the active site's devices."""
        # The system prompt stays the same from one request to the next: Ollama reuses the prompt
        # it has already read, tools included, up to the first change. With the time in it, every
        # new minute re-read all ~3.6K tokens (~1.9 s, measured). What changes goes just before
        # the request instead.
        system_prompt = (
            "Tu es un assistant vocal pour la maison connectée. "
            "Réponds en français, en 1-2 phrases courtes maximum. "
            "Pas de markdown. Parle naturellement comme à l'oral. "
            "Quand on te demande de contrôler un appareil "
            "(même avec un pronom comme 'la' ou 'les'), "
            "utilise TOUJOURS les fonctions disponibles. "
            # Without it, after « il fait quelle température dans la maison à Charras ? », « il est déjà allumé
            # hein » got « en mode confort » unread, or « quel appareil ? », 3 times out of 3; and « la porte
            # d'entrée de Charras est fermée ? » read Paris's lock, « verrouillée », 3 out of 3 (AD-076)
            "Ne dis jamais l'état d'un appareil sans l'avoir lu avec get_state ou get_sensor. "
            "Une question qui ne nomme pas l'appareil (« il est déjà allumé ? », « réglé sur combien ? ») "
            "parle de celui de la conversation, dans la même maison : après une température de la maison, "
            "c'est le chauffage. "
            "Passe le paramètre room quand la pièce est mentionnée. "
            "Utilise les noms de groupes tels quels "
            "(ex: room='enfants'), ne les décompose pas. "
            "Si la demande couvre plusieurs actions ou sujets "
            "(ex: contrôler un appareil ET demander la météo), "
            "appelle TOUTES les fonctions nécessaires "
            "en parallèle dans ta réponse. "
            # Without it, « merci bonne nuit » got a goodbye and no call 5 times out of 5 (dry runs,
            # 2026-10-11), once with « (end_conversation) » written in the text
            "Quand l'utilisateur prend congé (merci, au revoir, bonne nuit, c'est tout), "
            "appelle end_conversation en plus de ta réponse."
        )
        family = self.household.config.get("family", [])
        if family:
            system_prompt += "\n" + _format_family_for_prompt(family)
        if not LLM_API_KEY:
            # Not only a Qwen 3 habit: without it, gemma4 sometimes spent a round's 500 tokens
            # thinking, reasoning_effort none notwithstanding (content empty, finish_reason length)
            system_prompt = "/no_think " + system_prompt
        if self.ha_client:
            entity_list = self.ha_client.get_entity_list_for_prompt()
            if entity_list:
                system_prompt += f"\nAppareils disponibles: {entity_list}"
        return system_prompt

    def _tools(self, drawing: bool = False) -> list:
        """The tools this home offers, of its household's homes and accounts alone (AD-128): the model is given these,
        and only these run. `drawing`: whether the request may ask for a picture made up (`asks_a_drawing`)."""
        from llm import get_tool_definitions

        homes = [site.name for site in self.sites if site.name]
        clients = [site.ha_client for site in self.sites if site.ha_client]
        locks = any(info["domain"] == "lock" for client in clients for info in client.entities.values())
        heating = list(dict.fromkeys(mode for client in clients for mode in client.heating_modes))
        alarm = list(dict.fromkeys(mode for client in clients for mode in client.alarm_modes()))
        maps = [client.vacuum_map(robot) for client in clients for robot in client.vacuums]
        schedules = any(client.robot_schedules and client.vacuums for client in clients)
        vacuum_rooms = list(dict.fromkeys(room for each in maps for room in each.get("rooms", ())))
        return get_tool_definitions(
            self.ha_client,
            self.calendar_client,
            music=self.spotify is not None,
            homes=homes,
            locks=locks,
            heating=heating,
            climate_modes=self.ha_client.climate_modes() if self.ha_client else (),
            alarm=alarm,
            vacuum=bool(maps),
            vacuum_rooms=vacuum_rooms,
            vacuum_schedules=schedules,
            building_door=any(client.building_door for client in clients),
            photos=self.immich is not None,
            drawings=drawing and self.drawings.painter.ready,
        )

    def _continue(self, conversation) -> None:
        """A request goes on with its conversation, or starts a new one after a silence."""
        now = time.time()
        if self._expired(conversation):
            if conversation.history:
                logger.info("Conversation ended or expired, starting fresh")
            conversation.history = []
            conversation.id = None
            conversation.drawing = None  # with the history: « ajoute-lui un chapeau » comes after a new wake word
        conversation.last_time = now
        if not conversation.id:
            conversation.id = int(now)
            conversation.shown_images.clear()
            conversation.app_photos = None
            conversation.events.clear()

    async def _run_call(self, tc_entry: dict) -> str:
        """Run one call, its result or its error written in its log entry; the result, as the model reads it."""
        async with self._tool_semaphore:
            try:
                result = await self.execute_function(tc_entry["function"], tc_entry["args"], tc_entry)
                logger.info(f"Function result: {result}")
                tc_entry["result"] = result
            except Exception as e:
                logger.error(f"Function execution error: {e}")
                result = f"Erreur: {e}"
                tc_entry["error"] = str(e)
        return result

    def _keep_llm_loaded(self) -> None:
        """Ask Ollama to keep the model loaded: it unloads after 5 idle minutes, and the next request
        then waited ~7 s (median of 10 cold requests, against 2.3 s warm). Sent with each request; a wake
        word loads it back sooner (`warm_llm`), and `_keep_llm_resident` once Ollama has lost it, this pins it."""
        if not (url := _ollama_endpoint("/api/generate")):
            return

        async def ping():
            try:
                async with aiohttp.ClientSession() as session:
                    await session.post(
                        url, json={"model": LLM_MODEL, "keep_alive": -1}, timeout=aiohttp.ClientTimeout(total=30)
                    )
            except Exception as e:
                logger.debug(f"Ollama keep-alive failed: {e}")

        self._in_background(ping(), drained=False)

    def warm_llm(self) -> None:
        """A request starts to be spoken: meanwhile, the local model reads the prompt it will begin with, loaded
        first if it had been unloaded (AD-073). ddmr's OCR had, before charras's second card, on the morning of 2026-10-20: 11.9 s
        before the first call returned, 1 s otherwise."""
        if LLM_API_KEY:
            return
        self._in_background(self._warm_up(), drained=False)

    def _warm_up(self) -> Awaitable[None]:
        from llm import warm_up

        messages = [*self._prompt_head(self.conversation), {"role": "user", "content": "…"}]
        return warm_up(LLM_URL, LLM_MODEL, messages, self._tools())

    async def _keep_llm_resident(self):
        """Every minute, between requests, the local model loaded again, and its prompt read, when Ollama no longer
        has it. After charras restarted, nothing loaded it before the first request, which waited for it with
        « Un petit instant. »: 2026-11-11 at 12:39, 9.5 s, and 2026-11-12 at 20:21, 14.5 s (AD-101)."""
        if not (url := _ollama_endpoint("/api/ps")):
            return
        from llm import ollama_has

        while True:
            # First after a minute: Ollama starting beside this server at boot, the calendar's tools connected
            await asyncio.sleep(_LLM_CHECK_SECONDS)
            if not self._voice_busy and await ollama_has(url, LLM_MODEL) is False:
                logger.info("LLM no longer loaded in Ollama: loading it")
                await self._warm_up()
                self._keep_llm_loaded()

    @contextlib.asynccontextmanager
    async def _wait_phrase(self, play: Optional[Callable[[str], Awaitable]]):
        """A spoken request's LLM stage: still running after _WAIT_PHRASE_AFTER s, `play` gets the URL of
        « Un petit instant. » (AD-079). The thinking light, or the phone's orb, says nothing to someone who looks
        away."""

        async def later():
            await asyncio.sleep(_WAIT_PHRASE_AFTER)
            logger.info(f"LLM still busy after {_WAIT_PHRASE_AFTER} s: {_WAIT_PHRASE!r}")
            try:
                await play(await self.text_to_speech_file(_WAIT_PHRASE))
            except Exception as e:
                logger.warning(f"Waiting phrase failed: {e}")

        task = asyncio.create_task(later()) if play else None
        try:
            yield
        finally:
            if task:
                task.cancel()

    # === WEB APP ===

    async def answer(
        self,
        text: str,
        source: str,
        timings: dict,
        speak: bool,
        audio: Optional[str] = None,
        on_wait: Optional[Callable[[str], Awaitable]] = None,
    ) -> dict:
        """Answer a request of the web app, typed or heard by the phone (AD-059): the LLM, then, if it is to be
        spoken, the reply's audio; logged with the browser it came from, whose page shows it (AD-060). Returns
        the reply, whose `response` is None when the LLM gave none. `on_wait` gets « Un petit instant. » if the LLM
        takes long (AD-079)."""
        t0 = time.time()
        async with self._wait_phrase(on_wait):
            response_text = await self.process_with_llm(None, text)
        timings["llm"] = round(time.time() - t0, 2)
        tts_url = None
        if response_text and speak:
            t0 = time.time()
            tts_url = await self.text_to_speech_file(response_text)
            timings["tts"] = round(time.time() - t0, 2)
        timings["total"] = round(sum(timings.values()), 2)
        self.exchange_log.add(
            self._source(source),
            text,
            text,
            response_text or LLM_FAILED,
            tts_url,
            timings=timings,
            tool_calls=self._last_tool_calls,
            conversation_id=self.conversation.id,
            audio=audio,
            site=self.site.name,
            client=self._client,
        )
        return {
            "input": text,
            "response": response_text,
            "tts_url": tts_url,
            "timings": timings,
            "tool_calls": self._last_tool_calls,
            # The phone listens again after the reply, unless it said goodbye or started music
            "follow_up": not (self._end_conversation or self._no_followup),
        }

    async def redo(self, calls: list, label: str) -> Optional[dict]:
        """A shortcut of the web app: what a request did, its calls run again as they were, without the model
        (AD-065). Logged as the browser's request, worded as its button. None if a call is not one a
        shortcut runs."""
        if not _shortcut_calls(calls, {tool["name"] for tool in self._tools()}):
            return None
        logger.info(f'Shortcut: "{label}"')
        self._continue(self.conversation)
        # The user's button, not the model's reading: « tout » is what it says
        self._whole_house = True
        t0 = time.time()
        tool_calls = [{"function": call["function"], "args": call["args"]} for call in calls]
        results = await asyncio.gather(*(self._run_call(tc_entry) for tc_entry in tool_calls))
        return self._log_app_action("shortcut", label, tool_calls, results, {"total": round(time.time() - t0, 2)})

    def _source(self, source: str) -> str:
        """Where a request of the web app came from, for the exchange log; from this machine, a test (AD-100)."""
        return "test" if self._test else source

    def _log_app_action(
        self, source: str, label: str, tool_calls: list, results: list[str], timings: Optional[dict] = None
    ) -> dict:
        """A request of the web app that ran without the model (a shortcut, a tap on « Déverrouiller »…): logged
        as the browser's request, worded as its button, its calls' results as the reply, without the words that
        were the model's alone (AD-120). Returns that reply."""
        for tc_entry, result in zip(tool_calls, results):
            _mark_outcome(tc_entry, result)
        response = _results_said(results)
        self.exchange_log.add(
            self._source(source),
            label,
            label,
            response,
            timings=timings,
            tool_calls=tool_calls,
            conversation_id=self.conversation.id,
            site=self.site.name,
            client=self._client,
        )
        return {"input": label, "response": response, "timings": timings or {}, "tool_calls": tool_calls}

    async def in_effect(self, shortcuts: list) -> list[bool]:
        """For each shortcut of the web app (its calls), whether what it does is already the case, by the
        devices' state: shutters open are not offered to open, whoever opened them (AD-066). An event (a
        timer, « plus fort ») never is, nor what nothing says."""
        offered = {tool["name"] for tool in self._tools()}
        states: dict[str, asyncio.Future] = {}  # by home and device

        async def read(entity_id: str) -> Optional[dict]:
            try:
                return await asyncio.wait_for(self.ha_client.get_entity_state(entity_id), 2)
            except asyncio.TimeoutError:
                return None

        def state(entity_id: str) -> asyncio.Future:
            """Each device read once, however many shortcuts name it; at its home, which a call may name."""
            key = f"{self.site.name}/{entity_id}"
            if key not in states:
                states[key] = asyncio.ensure_future(read(entity_id))
            return states[key]

        async def done(calls) -> bool:
            if not _shortcut_calls(calls, offered):
                return False
            return all(await asyncio.gather(*(self._call_in_effect(c["function"], c["args"], state) for c in calls)))

        return list(await asyncio.gather(*map(done, shortcuts)))

    async def _call_in_effect(self, function_name: str, arguments: dict, state) -> bool:
        if self._home_out_of_reach(function_name, arguments):
            return False
        if function_name in self._ANY_HOME and (named := self._home_named(arguments)):
            home, arguments = named
            if home is not self.site:
                return await self._at(home, self._call_in_effect(function_name, arguments, state))
        if function_name in self._DEVICE_DOMAINS:
            ids = self._devices_reached(function_name, arguments)
            found = await asyncio.gather(*map(state, ids))
            return bool(ids) and all(st and _device_in_effect(function_name, arguments, st) for st in found)
        if not (target := self._resolve_media_target(arguments.get("room"))):
            return False
        kind, ident = target
        radio = self.site.radio
        if function_name == "play_radio":
            station = _resolve_station(arguments.get("station", ""))
            playing = radio and station and radio[0] == target and radio[2] == station[1]
            return bool(playing and await self._still_plays(*radio, read=state))
        if function_name in ("stop_media", "set_volume"):
            if kind == "esp":  # its volume unknown here
                return function_name == "stop_media" and not self._satellite_plays()
            speaker = await state(ident) or {}
            if function_name == "stop_media":
                return speaker.get("state") not in (None, "unavailable", "unknown", "playing")
            return _near(speaker.get("attributes", {}).get("volume_level"), arguments.get("level"), 0.02, scale=0.01)
        if function_name == "move_media":
            # Already there, or nothing to move: what _move_media moves, Spotify first, else the radio
            source = self._spotify_heard_here
            if not source and radio and await self._still_plays(*radio, read=state):
                source = radio[0]
            return source in (None, target)
        if function_name == "play_music":
            # That music, playing there
            if self._spotify_heard_here != target or self._spotify_query != normalize(arguments.get("query", "")):
                return False
            try:
                return bool(await self.spotify.playing())
            except SpotifyError:
                return False
        return False

    async def answer_recording(
        self,
        audio: bytes,
        heard: bool,
        transcribed: Optional[Transcribed],
        follow_up: bool,
        on_transcript: Callable[[str], Awaitable],
        on_wait: Callable[[str], Awaitable],
    ) -> Optional[dict]:
        """Answer a request the phone heard (AD-059): recorded, transcribed unless the VAD heard no speech
        (AD-036) or it was at the end of speech (`transcribed`, AD-116), told to `on_transcript`, answered, « Un petit
        instant. » given to `on_wait` if that takes long (AD-079). No audio file: the page plays the reply's speech as
        it is made (AD-105). None when nothing was said; errors are logged and raised."""
        timings = {}
        # What became of the request, beside its recording, as for the satellite's
        entry = {"site": self.site.name, "source": self._source("app"), "follow_up": follow_up, "vad_speech": heard}
        entry.update(audio=self.recordings.save(audio), transcript="", timings=timings)
        transcript = ""
        try:
            # Speech too quiet for the VAD, as the satellite's after a wake word (AD-113): heard amplified (AD-138), up
            # to a higher level, a tap saying someone speaks (AD-143)
            quiet = None if heard or follow_up else await asyncio.to_thread(quiet_speech, audio, APP_QUIET_LEVEL)
            if quiet is not None:
                logger.warning(f"App speech heard only amplified, at level {quiet}")
                heard = entry["vad_speech"] = True
            transcript, timings["stt"] = transcribed or (await self.timed_stt(audio) if heard else (None, 0.0))
            transcript = entry["transcript"] = transcript or ""
            unanswered = self._unanswered(transcript, follow_up)
            await on_transcript("" if unanswered else transcript)  # the page ends a follow-up that got nothing
            if not unanswered:
                reply = await self.answer(transcript, "app", timings, False, audio=entry["audio"], on_wait=on_wait)
                entry.update(response=reply["response"], tool_calls=reply["tool_calls"])
                return reply
            if heard or not follow_up:  # a follow-up nobody spoke in is how conversations end
                entry["response"] = unanswered
                self.exchange_log.add(
                    self._source("app"),
                    transcript,
                    transcript,
                    entry["response"],
                    timings=timings,
                    audio=entry["audio"],
                    site=self.site.name,
                    client=self._client,
                )
            return None
        except Exception as e:
            entry["error"] = str(e)
            self.exchange_log.add(
                self._source("app"),
                transcript,
                transcript,
                f"[Erreur: {e}]",
                timings=timings,
                audio=entry["audio"],
                site=self.site.name,
                client=self._client,
            )
            raise
        finally:
            self.recordings.describe(entry["audio"], entry)

    # === TTS ===

    async def text_to_speech_file(self, text: str, site: Optional[Site] = None) -> str:
        """Generate a TTS WAV file and return its URL, as the active site's (or `site`'s) speakers reach it."""
        return await self.tts.synthesize_to_file(text, self.tts_dir, (site or self.site).http_base_url)

    def text_to_speech_stream(self, text: str, site: Optional[Site] = None) -> str:
        """A reply's URL at once, its audio served as Phonon makes it (AD-104), as the active site's (or
        `site`'s) satellite reaches it."""
        return self.tts.stream(text, (site or self.site).http_base_url)

    async def text_to_speech(self, api: APIClient, text: str) -> dict:
        """Speak a reply on the satellite, in one announcement, streamed (AD-104).
        Returns timings: 'heard', from the text to the satellite's first sound (None if its player did not say),
        and 'play', the announcement's.

        One announcement for the whole reply: the Voice PE (ESPHome 2026.6) stops its mixer 0.4-0.8 s after
        an announcement ends, under the next one if it starts by then: a second sentence after a short
        first hung, unheard (AD-054).
        """
        logger.info(f'TTS: generating audio for "{text}"')

        api.send_voice_assistant_event(VoiceAssistantEventType.VOICE_ASSISTANT_TTS_START, {"text": text})

        try:
            # No follow-up after a goodbye or a media command, nor while the satellite plays music
            # itself: a reply with follow-up over its own player went unconfirmed and the Voice PE
            # rebooted (2026-10-10, 23:13).
            follow_up = not (self._end_conversation or self._no_followup or self._satellite_plays())

            t0 = time.time()
            url = self.text_to_speech_stream(text)

            # « Un petit instant. » heard to its end: the queue's STOP below would cut it
            if phrase := self._wait_phrases.get(self.site.name):
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(phrase.over.wait(), phrase.until - time.time())
                self._wait_phrases.pop(self.site.name, None)

            # End pipeline before playing announcements
            api.send_voice_assistant_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
            self._clear_announcements(api)

            t1 = time.time()
            await self._announce(api, url, text, follow_up=follow_up)
            timings = {"heard": self._heard_after(t0), "play": round(time.time() - t1, 2)}
            logger.info(f"TTS done: heard after {timings['heard']}s, play={timings['play']}s")
            return timings

        except Exception:
            logger.exception("TTS error")
            raise

    async def _thinking_settled(self) -> None:
        """Until the satellite, sent STT_VAD_END, can take a RUN_END: one within a few ms it ignores, and stays
        thinking (AD-036)."""
        await asyncio.sleep(self._thinking_since + _THINKING_SETTLES - time.monotonic())

    async def send_error_to_device(self, api: APIClient, error_message: str):
        """Send an error event and end the pipeline."""
        logger.error(f"Sending error to ESP: {error_message}")
        await self._thinking_settled()  # an LLM down fails within ms of the "thinking"
        try:
            api.send_voice_assistant_event(
                VoiceAssistantEventType.VOICE_ASSISTANT_ERROR,
                {"code": "server_error", "message": error_message},
            )
            api.send_voice_assistant_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
            logger.info("ERROR + RUN_END sent to ESP")
        except Exception as e:
            logger.error(f"Error sending error: {e}")


async def main():
    """Main entry point"""
    server = VoiceAssistantServer()
    reload_event = asyncio.Event()
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def handle_sighup():
        logger.info("SIGHUP received — scheduling reload")
        reload_event.set()

    def handle_sigterm():
        logger.info("SIGTERM received — shutting down")
        stop_event.set()

    loop.add_signal_handler(signal.SIGHUP, handle_sighup)
    loop.add_signal_handler(signal.SIGTERM, handle_sigterm)

    try:
        await server.start()
        logger.info("Server running — send SIGHUP to reload, SIGTERM to stop")

        while not stop_event.is_set():
            reload_task = asyncio.create_task(reload_event.wait())
            stop_task = asyncio.create_task(stop_event.wait())
            done, _ = await asyncio.wait({reload_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
            for t in {reload_task, stop_task} - done:
                t.cancel()

            if reload_event.is_set():
                reload_event.clear()
                logger.info("Reloading...")
                await server.init_ha_clients()
                logger.info("Reload complete")

    except KeyboardInterrupt:
        logger.info("\nShutting down...")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)
    finally:
        # Let any fire-and-forget service calls reach HA before we tear down the
        # session — otherwise a restart right after "ferme tout" drops commands —
        # and speakers turned down for a request being heard go back up.
        for _ in server._each_site():
            server._end_recording()
        if server._pending_service_calls:
            logger.info(f"Draining {len(server._pending_service_calls)} pending service calls...")
            await asyncio.gather(*server._pending_service_calls, return_exceptions=True)
        for reconnect_logic in server._reconnect_logics:
            await reconnect_logic.stop()
        for household in server.households:
            if household.calendar_client:
                await household.calendar_client.close()

    logger.info("Server stopped")


if __name__ == "__main__":
    asyncio.run(main())
