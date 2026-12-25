"""
Home Assistant REST API client for voice assistant integration.
Handles entity discovery with area grouping, fuzzy matching, and service calls.
"""

import asyncio
import contextlib
import copy
import difflib
import fnmatch
import json
import logging
import re
import time
import unicodedata
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)
# Set by a request that only reads, every few seconds (the web app's shortcuts, AD-066): the resolutions it
# runs stay out of the log, but for errors
quiet: ContextVar[bool] = ContextVar("quiet", default=False)
logger.addFilter(lambda record: record.levelno >= logging.ERROR or not quiet.get())


@contextlib.contextmanager
def quieted():
    """This task's log lines below ERROR left out meanwhile (quiet)."""
    token = quiet.set(True)
    try:
        yield
    finally:
        quiet.reset(token)

# Domains we expose as LLM tools
SUPPORTED_DOMAINS = {
    "light", "switch", "cover", "climate", "media_player", "lock", "select", "alarm_control_panel", "vacuum",
}  # fmt: skip

# French stopwords to strip for fuzzy matching
STOPWORDS = {"le", "la", "les", "l", "du", "de", "des", "un", "une", "d"}



def read_config(path: Path) -> dict:
    """A household's config.local.json (gitignored): its family, its groups of rooms, its robot's map… Empty when there
    is none, or it is root's, the nightly tests running as ivan (AD-085)."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, PermissionError):
        return {}


# The first household's; another has its own, which its homes' clients are given (AD-128)
LOCAL_CONFIG = read_config(Path(__file__).parent / "config.local.json")


class ToolResult(str):
    """A tool's result some words of which are for the model alone (how to word it, what not to say): the model
    reads it whole; where no model speaks (a shortcut, a tap on « Déverrouiller », the model silent), the reply is
    `shown`, those words left out (AD-120). A str, it goes wherever a result goes; `+` keeps both, an f-string not."""

    shown: str

    def __new__(cls, text: str, shown: str):
        result = super().__new__(cls, text)
        result.shown = shown
        return result

    def __add__(self, other: str) -> "ToolResult":
        return ToolResult(str(self) + other, self.shown + other)

    def __getnewargs__(self) -> tuple[str, str]:  # copy and pickle make one again, not a plain str
        return str(self), self.shown


def fold(text: str) -> str:
    """Lowercase, accents stripped."""
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")


def normalize(text: str) -> str:
    """Normalize text for fuzzy matching: lowercase, strip accents and stopwords."""
    return " ".join(w for w in fold(text).split() if w not in STOPWORDS)


def words(text: str) -> set[str]:
    """normalize()'s words, punctuation left out: « Paris, Texas » kept « paris, » and missed « Paris (Texas) »."""
    return set(re.findall(r"\w+", normalize(text)))


def without_home(name: str, home: str) -> str:
    """A device's name without its home's (« Sonos Paris » at Paris → « Sonos »): a request is already that
    home's, by the satellite it reaches or the phone's Wi-Fi or choice. A name that is only the home's stays."""
    kept = [word for word in name.split() if fold(word) != fold(home)] if home else []
    return " ".join(kept) if kept else name


def compact(text: str) -> str:
    """normalize() without spaces or punctuation, for names said many ways ("Rire & Chansons")."""
    return "".join(c for c in normalize(text) if c.isalnum())


# Rooms that mean the whole house: every room, so no list of rooms to keep in config
_WHOLE_HOUSE = {normalize(room) for room in ("tout", "toute la maison", "partout")}


def is_whole_house(room: Optional[str]) -> bool:
    return bool(room) and normalize(room) in _WHOLE_HOUSE


# The home itself, said: « partout », « la maison », « l'appart »
_HOME_WORDS = r"partout|maison|appart|appartement|logement"
# A request asks for every room only in so many words, those of _WHOLE_HOUSE and more; « tout de
# suite » or « c'est tout » do not
_WHOLE_HOUSE_WORDS = re.compile(rf"\b(?:tout|tous|toute|toutes|{_HOME_WORDS})\b")
_NOT_WHOLE_HOUSE = re.compile(r"\btout (?:de suite|a l'heure|a fait|le monde)\b|\bc'est tout\b")


def asks_whole_house(text: str) -> bool:
    """Whether a request says the whole house: tout, tous, partout, la maison, l'appart…"""
    return bool(_WHOLE_HOUSE_WORDS.search(_NOT_WHOLE_HOUSE.sub(" ", fold(text))))


# The home itself, not « toutes les lumières du salon », which asks_whole_house lets sweep too
_EVERY_ROOM_WORDS = re.compile(rf"\b(?:{_HOME_WORDS}|toutes les pieces)\b")


def asks_every_room(text: str) -> bool:
    """Whether a request names the home itself: la maison, l'appartement, partout, toutes les pièces (AD-102)."""
    return bool(_EVERY_ROOM_WORDS.search(fold(text)))


# « allume le chauffage », « active-le », « remets le chauffage »: on, with no mode said; « en confort », « en
# réduit », « coupe » say one. The heating's « on » is Auto, its program (AD-071, AD-082)
_TURN_ON_WORDS = re.compile(r"\b(?:r?allum|(?:re)?activ)\w*|\b(?:re)?(?:mets|met|mettre)\b")
_HEATING_MODE_WORDS = re.compile(
    r"\b(?:confort|comfort|reduit|eco|auto|automatique|programme|off|eteins|coupe|arrete?)\b"
)


def asks_heating_on(text: str) -> bool:
    """Whether a request turns something on and names no heating mode: « allume le chauffage » is Auto."""
    flat = fold(text)
    return bool(_TURN_ON_WORDS.search(flat)) and not _HEATING_MODE_WORDS.search(flat)


# « la clim », « climatisation », heard « Klim » too, as a device is named; and what one does to a room
_CLIMATE_NAMES = re.compile(r"\b[ck]lim(?:s|ati\w+)?\b|air conditionne|\bthermostat")
_CLIMATE_VERBS = re.compile(r"\b(?:re)?chauff|\brafraichi")
_SEVERAL_CLIMATES = re.compile(r"\b(?:les|clims|climatiseurs|climatisations|thermostats)\b")
# The words of « mets la clim à 22 degrés en mode froid, s'il te plaît »: any other may say which, « d'en haut »
_CLIMATE_ALONE = set(
    "clim klim climatisation climatiseur thermostat chauffage allume allumer rallume mets met mettre remets active lance "
    "demarre passe regle peux pourrais tu me moi nous a sur en mode degre degres et s il te vous plait merci stp un deux "
    "trois quatre cinq dix huit neuf vingt chaud froid auto automatique ventilation deshumidification".split()
)
# Something turned on or off by name, « éteins le salon »; not « éteins celle du salon », « éteins-la dans le salon »
_TURNS_A_NAME = re.compile(
    r"\b(?:r?allum|etein|coupe)\w*\b(?!\W+(?:celles?|l[ea]s? (?:dans|du|de|au|aux))\b|\W+l[ea]s?\W*$)"
)


def names_the_climate(text: str) -> bool:
    """Whether a text names an air conditioner or a thermostat (AD-130)."""
    return bool(_CLIMATE_NAMES.search(fold(text)))


def about_the_climate(text: str) -> bool:
    """Whether a request is about one: it names it, or speaks of heating or cooling a room (AD-130)."""
    return names_the_climate(text) or bool(_CLIMATE_VERBS.search(fold(text)))


def asks_several_climates(text: str) -> bool:
    """Whether a request may mean several air conditioners: « les clims », « celle du salon et … », partout (AD-130)."""
    if asks_whole_house(text) or _SEVERAL_CLIMATES.search(fold(text)):
        return True
    return bool(_LIST.search(text)) and not climate_alone(text)  # « à 22, s'il te plaît »


def climate_alone(text: str) -> bool:
    """Whether a request speaks of an air conditioner and says nothing of which (AD-130)."""
    return about_the_climate(text) and not {word for word in words(text) if not word.isdigit()} - _CLIMATE_ALONE


def turns_by_name(text: str) -> bool:
    """Whether a request says what it turns on or off, by more than « la » or « celle… » (AD-130)."""
    return bool(_TURNS_A_NAME.search(fold(text)))


# A request a ring at the building door may be about: « ouvre la porte », « ouvre », « tu peux ouvrir ? » (AD-111)
_DOOR_WORDS = re.compile(r"\b(?:porte|ouvr)")


def about_a_door(text: str) -> bool:
    """Whether a request may be about a door: the ring is read for it alone, not for the rest, 40 to 60 ms each."""
    return bool(_DOOR_WORDS.search(fold(text)))


# « ouvre le volet », « tu me le rouvres », « ferme-le »: all the way, unless the request says how far (« à moitié »,
# « un peu », « à 30 % », « pas complètement »). gemma read « au niveau de la table à manger » (by it) as a level:
# 50 %, 10 of 10 (AD-099). Words that may say how far are many, and any of them leaves the model's call as it is
_COVER_OPEN_WORDS = re.compile(r"\b(?:r?ouvr(?:e|es|ez|ir)|(?:re)?mont(?:e|es|ez|er)|(?:re)?lev(?:e|es|ez|er))\b")
_COVER_CLOSE_WORDS = re.compile(r"\b(?:re)?ferm(?:e|es|ez|er)\b|\bbaiss(?:e|es|ez|er)\b|\bdescend(?:s|ez|re)?\b")
_COVER_HOW_FAR = re.compile(
    r"\d|pour ?cent|moitie|\bmi\b|demi|quart|tiers|hauteur|\bpeu\b|poil|legerement|presque|a peine|entr'?ouv"
    r"|entrebaill|\bcran|davantage|\bplus\b|\bmoins\b|\bpas (?:completement|entierement|tout|trop|jusqu)"
    r"|\b(?:dix|vingt|trente|quarante|cinquante|soixante|quatre-vingts?|cent)\b"
)


def cover_all_the_way(text: str) -> Optional[str]:
    """open_cover or close_cover for a request that opens or closes and says not how far, else None."""
    flat = fold(text).replace("’", "'")
    if _COVER_HOW_FAR.search(flat):
        return None
    opens, closes = bool(_COVER_OPEN_WORDS.search(flat)), bool(_COVER_CLOSE_WORDS.search(flat))
    if opens == closes:  # neither, or both ways
        return None
    return "open_cover" if opens else "close_cover"


# Several said in one: « la cuisine et le salon », « cuisine, salon »; devices too, « Douche, Lavabo » (AD-125)
_LIST = re.compile(r",|\bet\b|&|\+", re.IGNORECASE)


class Refusal(Exception):
    """Why nothing was done, said after « Rien n'a été fait : »."""


def wants_whole_home(room: Optional[str]) -> bool:
    """No room, or the home itself said (« partout », « tout le logement », « l'appartement »)."""
    return not room or is_whole_house(room) or asks_every_room(room)


def rooms_params(plan: dict, regions: list[str]) -> dict:
    """A start's params that keep it to these regions of a robot's map, as iRobot's app sends them and its
    schedules hold them."""
    rooms = [{"region_id": region, "type": "rid"} for region in regions]
    return {"ordered": 1, "pmap_id": plan["pmap_id"], "regions": rooms, "user_pmapv_id": plan["user_pmapv_id"]}


# difflib ratio for a misheard name: at 0.4, « télé » found the light « Entrée » (0.5) and « lumière »
# Charlie's « Plafonnier » (0.47); a typo or a plural stays above 0.8
_FUZZY_CUTOFF = 0.75


def _area_matches(norm_area: str, norm_room: str) -> bool:
    """Loose room match, either name inside the other.

    No area means in no room, not in every one ("" is in any name)."""
    return bool(norm_area) and (norm_room in norm_area or norm_area in norm_room)


# Sub-kinds inside the `cover` domain. A house can have roller shutters and roof
# windows side by side — both are HA covers, but they are not interchangeable
# (opening a skylight when asked for a shutter lets the rain in).
# The name's word comes first (« Volet salon » reported as window by Z-Wave JS); device_class
# for names that say nothing (HomeKit Controller exposes Velux shutters with no class).
# Mosquito screens have no device_class of their own: their name is all that tells them apart
# (the Paris RFPlayer reports none), and « ferme les volets » must leave them up.
COVER_KIND_BY_DEVICE_CLASS = {
    "window": "fenetre",
    "shutter": "volet",
    "blind": "volet",
    "shade": "volet",
    "curtain": "volet",
    "awning": "volet",
}
COVER_KIND_KEYWORDS = {
    "volet": ("volet", "volets", "store", "stores"),
    "fenetre": ("fenetre", "fenetres", "velux"),
    "moustiquaire": ("moustiquaire", "moustiquaires"),
}


def is_heating(state: dict) -> bool:
    """Whether a select sets a heating's mode, as Charras's Ökofen circuits do (Off, Auto, Confort, Réduit): the
    one kind kept. Others are settings, a sensor's sensitivity or a contact's kind of door (AD-071)."""
    return any(fold(str(option)) in ("confort", "comfort") for option in state.get("attributes", {}).get("options", []))


def _heating_name(name: str) -> str:
    """A circuit's name without « mode »: « Radiateurs — mode » is the radiators, as a request says them."""
    return re.sub(r"[\s—–-]*\bmode\b[\s—–-]*", " ", name, flags=re.IGNORECASE).strip() or name


def _degrees(value) -> str:
    """A temperature as French says it: 20.0 is « 20 », 18.1 « 18,1 »."""
    return f"{float(value):g}".replace(".", ",")


def _setpoint_words(mode: str, setpoint: Optional[dict]) -> str:
    """What a heating circuit heats to, read from its setpoint sensor (home-infra charras/oekofen/): Confort's or
    Réduit's temperature by its mode, in Auto the one of the time program's phase now, the other beside it.
    Nothing when Off or when the box was not read (AD-075)."""
    attrs = (setpoint or {}).get("attributes", {})
    temps = {"confort": attrs.get("confort"), "réduit": attrs.get("reduit")}
    # Confort or Réduit by the select's mode, which a mode just set shows before the box's next read
    phase = attrs.get("phase") if mode == "Auto" else mode.lower()
    if phase not in temps or None in temps.values():
        return ""
    if mode != "Auto":
        return f", à {_degrees(temps[phase])} degrés"
    other = next(p for p in temps if p != phase)
    return f", en {phase} en ce moment à {_degrees(temps[phase])} degrés ({_degrees(temps[other])} en {other})"


# An air conditioner's modes as set_temperature names them: HA's, and how its state says it (AD-130)
CLIMATE_MODES = {
    "chaud": ("heat", "en mode chaud"),
    "froid": ("cool", "en mode froid"),
    "auto": ("auto", "en mode automatique"),
    "chaud et froid": ("heat_cool", "en mode chaud et froid"),
    "déshumidification": ("dry", "en mode déshumidification"),
    "ventilation": ("fan_only", "en mode ventilation"),
}
_CLIMATE_STATES = {"off": "à l'arrêt", **{state: f"en marche, {words}" for state, words in CLIMATE_MODES.values()}}
# The modes that heat or cool to a temperature: ventilation only blows
_WITHOUT_SETPOINT = {"off", "fan_only"}

# An alarm's modes as arm_alarm names them: its service, the state it ends in, the supported_features bit that
# offers it (HA's AlarmControlPanelEntityFeature). Charras's Somfy has absence and nuit, its « partielle » (AD-083)
ALARM_MODES = {
    "absence": ("alarm_arm_away", "armed_away", 2),
    "nuit": ("alarm_arm_night", "armed_night", 4),
    "présence": ("alarm_arm_home", "armed_home", 1),
    "vacances": ("alarm_arm_vacation", "armed_vacation", 32),
}
# The modes that watch the whole house: one of them changes to another by voice, but not to a lesser one,
# which watches less and takes a disarm first (AD-083)
_ALARM_FULL = {"armed_away", "armed_vacation"}
_ALARM_STATES = {
    "disarmed": "désarmée",
    **{state: f"armée en mode {mode}" for mode, (_, state, _) in ALARM_MODES.items()},
    "armed_custom_bypass": "armée en mode personnalisé",
    "arming": "en cours d'armement",
    "disarming": "en cours de désarmement",
    "pending": "sur le point de se déclencher",
    "triggered": "déclenchée",
}
# The devices a home has one of, which their tools name by no entity (AD-083, AD-106): the word, and how another
# home's is offered (« Il y en a une à Charras : demande si c'est celle-là »)
HOME_DEVICES = {"alarm_control_panel": ("alarme", "une", "celle-là"), "vacuum": ("aspirateur", "un", "celui-là")}
# A robot vacuum's states (HA's VacuumActivity) as said after its name (AD-106)
_VACUUM_STATES = {
    "cleaning": "en train de faire le ménage",
    "docked": "sur sa base",
    "returning": "en train de rentrer à sa base",
    "paused": "en pause",
    "idle": "arrêté hors de sa base",
    "error": "en erreur",
}
# The vacuum tool's actions, HA's vacuum services, and the states each leaves the robot in (AD-106)
VACUUM_ACTIONS = {"start": {"cleaning"}, "pause": {"paused", "docked", "idle"}, "return_to_base": {"returning", "docked"}}
# How long a robot vacuum takes to say it does what it was told: Paris's Roomba, over its local MQTT
VACUUM_CONFIRM_SECONDS = 10
# The services that read and write a Roomba's schedules: Paris's custom integration (AD-108, home-infra paris/)
SCHEDULE_SERVICE = "roomba_schedule"
# A ring this recent at a building door's panel makes « ouvre la porte » that door (AD-111): the ring sensor on at some
# moment of the last minute. Paris's Comelit board turns it off 30 s after a ring, and opens at once within 60 s of
# one, else switches the panel's camera on first, 4 s (home-infra paris/README.md)
RING_SECONDS = 60
# A building door's button pressed: what the model is told, as nothing tells whether the door opened (AD-111); its
# last sentence, without which 10 replies of 60 said it unlocked, is the model's alone (AD-120)
_BUILDING_DOOR_SENT = (
    "Ordre d'ouverture envoyé à la porte de l'immeuble : elle se débloquera dans quelques secondes, il faudra la "
    "pousser"
)
BUILDING_DOOR_OPENED = ToolResult(
    f"{_BUILDING_DOOR_SENT}. Dis que l'ordre est envoyé, pas qu'elle est ouverte ou déverrouillée", _BUILDING_DOOR_SENT
)


def mode_named(said, modes) -> Optional[str]:
    """The one of these modes that is said, whatever its case and accents; None if none."""
    return next((mode for mode in modes if fold(mode) == fold(str(said))), None)


def alarm_mode(said) -> Optional[str]:
    """arm_alarm's mode as ALARM_MODES names it, whatever its case and accents (« Presence »); None if none."""
    return mode_named(said, ALARM_MODES)


# How long an alarm takes to say it is armed or disarmed: Charras's goes through the Somfy cloud and back
# through SomfyProtect2MQTT, which reads the site again a second after each order (AD-083)
ALARM_CONFIRM_SECONDS = 15
# A lock's states, as said
_LOCK_WORDS = {
    "locked": "verrouillée",
    "unlocked": "déverrouillée",
    "locking": "en cours de verrouillage",
    "unlocking": "en cours de déverrouillage",
    "jammed": "bloquée",
    "open": "ouverte",
    "opening": "en cours d'ouverture",
}
# LockEntityFeature.OPEN: a lock that pulls its latch, which opens the door unlocked or not (Strasbourg's Nuki)
LOCK_OPEN = 1
# How long a tap's unlock or open is awaited: a Nuki over MQTT is unlocked or open within 1 to 6 s
LOCK_CONFIRM_SECONDS = 15


def cover_kind(info: dict) -> Optional[str]:
    """Classify a cover as 'volet', 'fenetre' or 'moustiquaire', None if undetermined.

    The name's word first: Z-Wave JS reports the Paris living-room shutters as device_class
    "window", and « Volet salon » says what it is. device_class for names that say nothing.
    """
    words = set(normalize(info.get("friendly_name", "")).split())
    for kind, keywords in COVER_KIND_KEYWORDS.items():
        if words.intersection(keywords):
            return kind
    return COVER_KIND_BY_DEVICE_CLASS.get(info.get("attributes", {}).get("device_class"))


class HAClient:
    """Home Assistant REST API client with area-based entity discovery."""

    def __init__(self, base_url: str, token: str, home: str, config: dict):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.home_name = home  # the site's name, left out of device names
        self.config = config  # its household's config.local.json, never another's (AD-128)
        # entity_id -> {friendly_name, domain, state, attributes, area_id, area_name}
        self.entities: dict[str, dict] = {}
        self.areas: dict[str, str] = {}  # area_id -> area_name
        # entity_id -> area_id, for every domain — sensors aren't in self.entities
        # but search_sensors still wants to know which room they belong to.
        self.entity_areas: dict[str, str] = {}
        # The home as configured in HA: latitude, longitude, time_zone
        self.home: dict = {}
        # media_player entities with a screen, to show pictures on
        self.screens: list[str] = []
        # A heating circuit's select -> the sensor of its setpoint, which names it (AD-075)
        self.setpoints: dict[str, str] = {}
        # Entities the model never reaches (_fetch_hidden): the last list read, kept when a read fails
        self.hidden: set[str] = set()
        # Whether this HA reads and writes its Roomba's schedules: Paris's custom integration (AD-108)
        self.robot_schedules = False
        # The building's street door, if this HA has the button config.local.json names for one: {"button", "ring"}
        # (AD-111)
        self.building_door: Optional[dict] = None
        self._session: Optional[aiohttp.ClientSession] = None

    async def connect(self) -> bool:
        """Create session, verify connectivity, fetch areas and entities."""
        self._session = aiohttp.ClientSession(
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=aiohttp.ClientTimeout(total=10),
        )
        try:
            async with self._session.get(f"{self.base_url}/api/") as resp:
                if resp.status != 200:
                    logger.error(f"HA API returned {resp.status}")
                    return False
                data = await resp.json()
                logger.info(f"Home Assistant connected: {data.get('message', 'OK')}")
            async with self._session.get(f"{self.base_url}/api/config") as resp:
                config = await resp.json()
                self.home = {
                    "latitude": config.get("latitude"),
                    "longitude": config.get("longitude"),
                    "time_zone": config.get("time_zone"),
                }
        except Exception as e:
            logger.error(f"Cannot reach Home Assistant at {self.base_url}: {e}")
            return False

        return await self.refresh_entities()

    async def close(self):
        """Close the aiohttp session."""
        if self._session:
            await self._session.close()

    async def _render_template(self, template: str, timeout: Optional[float] = None) -> Optional[str]:
        """Render a template with HA's template API — the REST way into the registries. None on failure."""
        try:
            # Never timeout=None: aiohttp reads it as no timeout at all, not the session's 10 s. On
            # 2026-10-14 one call caught by a reboot of the Paris HA, through the SSH tunnel, waited
            # 45 min, and every home's refresh with it.
            async with self._session.post(
                f"{self.base_url}/api/template",
                json={"template": template},
                timeout=aiohttp.ClientTimeout(total=timeout) if timeout else self._session.timeout,
            ) as r:
                if r.status != 200:
                    logger.warning(f"HA template API returned {r.status}")
                    return None
                return await r.text()
        except Exception as e:
            logger.warning(f"HA template API error: {e}")
            return None

    async def _fetch_areas(self):
        """Fetch area registry via HA template API."""
        text = await self._render_template("{% for a in areas() %}{{ a }}|{{ area_name(a) }}\n{% endfor %}")
        if text is None:
            logger.warning("Could not fetch areas")
            return
        areas = {}
        for line in text.strip().split("\n"):
            if "|" in line:
                area_id, area_name = line.split("|", 1)
                areas[area_id.strip()] = area_name.strip()
        if areas != self.areas:
            self.areas = areas
            logger.info(f"Areas: {', '.join(areas.values())}")

    async def _fetch_entity_areas(self) -> Optional[dict[str, str]]:
        """Fetch entity -> area_id mapping via HA template API, all areas in one call. None on failure."""
        text = await self._render_template(
            "{% for a in areas() %}{% for e in area_entities(a) %}{{ e }}|{{ a }}\n{% endfor %}{% endfor %}"
        )
        if text is None:
            return None
        return dict(line.split("|", 1) for line in text.split() if "|" in line)

    async def _fetch_hidden(self) -> Optional[set[str]]:
        """Entities the model never reaches, None if HA did not say: those hidden in HA, replaced by another
        (Paris hides two Fibaro lights for their endpoints), and the switches an alarm's maker made, its
        siren's and its sensors' settings (Charras's Somfy has 56; its siren sounds at « allume »), AD-083."""
        text = await self._render_template(
            "{% set makers = states.alarm_control_panel | map(attribute='entity_id')"
            " | map('device_attr', 'manufacturer') | reject('none') | list %}"
            "{% for s in states if is_hidden_entity(s.entity_id)"
            " or (makers and s.domain == 'switch' and device_attr(s.entity_id, 'manufacturer') in makers) %}"
            "{{ s.entity_id }}\n{% endfor %}"
        )
        return None if text is None else set(text.split())

    async def _loaded(self, component: str) -> Optional[bool]:
        """Whether HA has loaded an integration (`/api/config`'s components), None if it did not say."""
        try:
            async with self._session.get(f"{self.base_url}/api/config") as resp:
                if resp.status == 200 and isinstance(config := await resp.json(), dict):
                    return component in config.get("components", [])
        except Exception as e:
            logger.warning(f"HA config not read: {e}")
        return None

    async def _fetch_screens(self) -> list[str]:
        """media_player entities with a screen — Google's Nest Hubs, told apart by device model.

        HA has no "has a display" attribute: a Nest Hub Max reports the same supported
        features as a Google Home speaker.
        """
        text = await self._render_template(
            "{% for s in states.media_player %}"
            "{% if 'Hub' in (device_attr(s.entity_id, 'model') or '') %}{{ s.entity_id }}\n{% endif %}"
            "{% endfor %}"
        )
        return [eid for eid in (text or "").split() if eid in self.entities]

    async def refresh_entities(self) -> bool:
        """Fetch all states from HA, filter to supported domains, attach area info. False, and the devices kept as they
        were, when HA does not give them: it answers before its states do while it starts."""
        try:
            async with self._session.get(f"{self.base_url}/api/states") as resp:
                if resp.status != 200:
                    logger.error(f"Failed to fetch HA states: {resp.status}")
                    return False
                states = await resp.json()
        except Exception as e:
            logger.error(f"Error fetching HA states: {e}")
            return False

        await self._fetch_areas()
        # A failed call keeps the rooms already known, rather than placing every device nowhere
        if (fetched := await self._fetch_entity_areas()) is not None:
            self.entity_areas = fetched
        entity_to_area = self.entity_areas
        # Kept when the read fails: the siren must not become reachable for want of one
        if (fetched_hidden := await self._fetch_hidden()) is not None:
            self.hidden = fetched_hidden
        hidden = self.hidden
        # config.local.json's `ignored`: what HA keeps for its own pages, an appliance's settings, speakers that play
        # none of our streams (AD-129)
        ignored = self.config.get("ignored", [])
        known = set(self.entities)

        self.entities.clear()
        left_out = []
        for state in states:
            entity_id = state["entity_id"]
            domain = entity_id.split(".")[0]
            if domain not in SUPPORTED_DOMAINS:
                continue

            friendly_name = state.get("attributes", {}).get("friendly_name", entity_id)
            if domain == "select":
                if not is_heating(state):
                    continue
                friendly_name = _heating_name(friendly_name)

            # Fibaro sub-entities and unnamed devices, told by the name HA shows, never by the id, which a
            # rename keeps: Paris's `light.dimmer_2_basic_15` is « Canapés » where its light was hidden,
            # and the light was out of reach for five weeks
            if (
                "Basic" in friendly_name
                or friendly_name.endswith("(2)")
                or friendly_name.strip() in ("Dimmer 2", "Double Smart Module", "Single Switch 2", "Smart Module", "")
            ):
                if entity_id not in hidden:
                    left_out.append(friendly_name)
                continue
            # An unavailable one stays known: a sleeping battery speaker (the Paris Sonos Roam), left
            # out, let « la radio sur Sonos » go to the one speaker of the room the LLM made up
            if entity_id in hidden or any(fnmatch.fnmatch(entity_id, pattern) for pattern in ignored):
                continue

            area_id = entity_to_area.get(entity_id)
            area_name = self.areas.get(area_id, "") if area_id else ""

            self.entities[entity_id] = {
                "friendly_name": without_home(friendly_name.strip(), self.home_name),
                "domain": domain,
                "state": state["state"],
                "attributes": state.get("attributes", {}),
                "area_id": area_id,
                "area_name": area_name,
            }

        # A home's one alarm is « Alarme » in the prompt and the replies, not « Somfy Home Alarm Maison » (AD-083);
        # its one vacuum « Aspirateur », not « Parispi », the name the family gave it in iRobot's app (AD-106)
        for domain, (word, *_) in HOME_DEVICES.items():
            if len(found := [eid for eid, info in self.entities.items() if info["domain"] == domain]) == 1:
                self.entities[found[0]]["friendly_name"] = word.capitalize()

        # A setpoint sensor names its circuit's select: « Radiateurs consigne » has `circuit:
        # select.radiateurs_mode` (home-infra charras/oekofen/)
        self.setpoints = {
            circuit: state["entity_id"]
            for state in states
            if state["entity_id"].startswith("sensor.")
            and (circuit := state.get("attributes", {}).get("circuit")) in self.entities
        }

        # Logged grouped by area when it changed: refreshed every few minutes
        if set(self.entities) != known:
            by_area: dict[str, list[str]] = {}
            for eid, info in self.entities.items():
                area = info["area_name"] or "Sans pièce"
                by_area.setdefault(area, []).append(f"{info['friendly_name']} ({info['domain']})")
            for area, items in sorted(by_area.items()):
                logger.info(f"  {area}: {', '.join(items)}")
            logger.info(f"Total: {len(self.entities)} entities in {len(by_area)} areas")
            if left_out:
                logger.info(f"Left out by their name, not hidden in HA: {', '.join(sorted(left_out))}")

        # A building's street door, Paris's Comelit board (home-infra paris/README.md): by the button config.local.json
        # names with the sensor a ring at the flat turns on, never by HA's buttons, of which this is the one the server
        # may press (AD-111)
        present = {state["entity_id"] for state in states}
        door = next(
            ({"button": button, "ring": config.get("ring")} for button, config in self.config.get("building_doors", {}).items()
             if button in present),
            None,
        )  # fmt: skip
        if door != self.building_door:
            self.building_door = door
            logger.info(f"Building door: {door['button'] if door else 'none'}")

        screens = await self._fetch_screens()
        if screens != self.screens:
            self.screens = screens
            logger.info(f"Screens: {', '.join(screens) or 'none'}")
        if (schedules := await self._loaded(SCHEDULE_SERVICE)) is not None:
            self.robot_schedules = schedules
        return True

    @property
    def room_groups(self) -> dict[str, list[str]]:
        """Sets of rooms said as one. The whole house's names are built in, whatever the config lists for them."""
        return {name: rooms for name, rooms in self.config.get("room_groups", {}).items() if not is_whole_house(name)}

    def _group_rooms(self, room: str) -> Optional[list[str]]:
        """The rooms of the group a room names, also said with more words (« les chambres des enfants »)."""
        said = set(normalize(room).split())
        return next((rooms for name, rooms in self.room_groups.items() if set(normalize(name).split()) <= said), None)

    def rooms_named(self, room: str, known: list[str]) -> tuple[list[str], list[str]]:
        """The rooms of `known` a room argument names, in its order, and its parts that name none (AD-107). Parts are
        split on « , » and « et », a group (« enfants ») is its rooms, and a part is the room so named, else each one
        _area_matches finds: « chambre » is every bedroom, « salle de bain de Zoé » the one bathroom the robot knows."""
        known_norm = {name: normalize(name) for name in known}
        found, unknown = [], []
        for part in _LIST.split(room):
            for said in self._group_rooms(part) or [part]:
                if not (norm := normalize(said)):
                    continue
                exact = [name for name, each in known_norm.items() if each == norm]
                matched = exact or [name for name, each in known_norm.items() if _area_matches(each, norm)]
                found += [name for name in matched if name not in found]
                if not matched:
                    unknown.append(said.strip())
        return found, unknown

    def vacuum_map(self, entity_id: str) -> dict:
        """The map a robot vacuum cleans rooms of (config.local.json's `vacuum_rooms`, AD-107): its ids in iRobot's
        app, and each room's region on it. Empty: it cleans only the whole home."""
        return self.config.get("vacuum_rooms", {}).get(entity_id, {})

    def map_rooms(self, entity_id: str, room: str, name: str) -> list[str]:
        """The rooms of a robot vacuum's map a room argument names (AD-107); raises Refusal, said with its `name`."""
        if not (regions := self.vacuum_map(entity_id).get("rooms")):
            raise Refusal(f"{name} ne connaît pas les pièces, il ne fait que tout le logement")
        rooms, unknown = self.rooms_named(room, list(regions))
        if unknown or not rooms:
            raise Refusal(f"{name} ne connaît pas « {', '.join(unknown) or room} ». Ses pièces : {', '.join(regions)}")
        return rooms

    @property
    def only_by_name(self) -> set[str]:
        """The devices turned on only by a request that says their name (config.local.json's `only_by_name`): a plug
        feeding a fan heater, which « allume la cuisine » must leave off (AD-128)."""
        return set(self.config.get("only_by_name", []))

    def without_unnamed(self, said: str) -> "HAClient":
        """This home as a request that says `said` may turn things on in it: without the devices of only_by_name whose
        whole name it does not hold."""
        return self._without_unsaid(self.only_by_name, said)

    def without_climates(self, said: str) -> "HAClient":
        """This home without its air conditioners but those whose whole name `said` holds: « éteins tout », « éteins le
        salon », mean the lights, and in winter these are the heating (AD-130)."""
        return self._without_unsaid(self.climates, said)

    def _without_unsaid(self, entity_ids, said: str) -> "HAClient":
        kept_out = {
            eid for eid in entity_ids
            if eid in self.entities and not words(self.entities[eid]["friendly_name"]) <= words(said)
        }  # fmt: skip
        if not kept_out:
            return self
        home = copy.copy(self)
        home.entities = {eid: info for eid, info in self.entities.items() if eid not in kept_out}
        return home

    @property
    def climates(self) -> dict[str, dict]:
        return {eid: info for eid, info in self.entities.items() if info["domain"] == "climate"}

    def climate_modes(self, entity_id: Optional[str] = None) -> list[str]:
        """The modes an air conditioner or a thermostat can be set to (AD-130); any of this home's without one."""
        infos = [self.entities[entity_id]] if entity_id else self.climates.values()
        offered = {mode for info in infos for mode in info["attributes"].get("hvac_modes", [])}
        return [name for name, (mode, _) in CLIMATE_MODES.items() if mode in offered]

    def get_entity_list_for_prompt(self) -> str:
        """Return entity names grouped by room for the system prompt."""
        by_area: dict[str, dict[str, list[str]]] = {}
        for entity_id, info in self.entities.items():
            # A switch HA puts in no room is a setting more than a plug (Charras's 56 alarm-zone
            # switches, ~600 tokens; the Paris Sonos's loudness): still reachable by its name
            if info["domain"] == "switch" and not info["area_name"]:
                continue
            area = info["area_name"] or "Autre"
            domain_label = {
                "light": "lumières",
                "switch": "prises",
                "cover": "volets",
                "climate": "thermostats",
                "media_player": "médias",
                "lock": "serrures",
                "select": "chauffage",
                "alarm_control_panel": "alarme",
                "vacuum": "aspirateur",
            }.get(info["domain"], info["domain"])
            # Roof windows and mosquito screens are covers too — list them apart so the LLM never
            # offers a skylight, or a screen, when the user asked for a roller shutter.
            if info["domain"] == "cover":
                domain_label = {"fenetre": "fenêtres", "moustiquaire": "moustiquaires"}.get(
                    cover_kind(info), domain_label
                )
            if info["domain"] == "climate" and "cool" in info["attributes"].get("hvac_modes", []):
                domain_label = "clims"
            # And the screen apart from the speakers: Paris's Nest Hub is « Google Home », which the model said had
            # none (AD-114)
            if entity_id in self.screens:
                domain_label = "écran"
            # Left out, « allume la prise de la cuisine » was told that there was none (AD-128)
            if entity_id in self.only_by_name:
                domain_label = "à n'allumer que si on le nomme"
            by_area.setdefault(area, {}).setdefault(domain_label, []).append(info["friendly_name"])

        parts = []
        for area, devices in sorted(by_area.items()):
            device_parts = []
            for dtype, names in sorted(devices.items()):
                device_parts.append(f"{dtype}: {', '.join(names)}")
            parts.append(f"{area} ({'; '.join(device_parts)})")
        # Append room groups
        if groups := self.room_groups:
            group_parts = [f"{name} = {' + '.join(rooms)}" for name, rooms in groups.items()]
            parts.append(f"Groupes: {', '.join(group_parts)}")
        return ". ".join(parts)

    # Generic names that mean "all entities of this domain in the room".
    # Keys are normalize()d; the second element narrows covers to a sub-kind.
    _GENERIC_NAMES = {
        **{word: ("cover", kind) for kind, words in COVER_KIND_KEYWORDS.items() for word in words},
        "lumiere": ("light", None),
        "lumieres": ("light", None),
        "lampe": ("light", None),
        "lampes": ("light", None),
        "prise": ("switch", None),
        "prises": ("switch", None),
        "porte": ("lock", None),
        "portes": ("lock", None),
        "serrure": ("lock", None),
        "serrures": ("lock", None),
        "verrou": ("lock", None),
        "chauffage": ("select", None),
        "alarme": ("alarm_control_panel", None),
        "alarmes": ("alarm_control_panel", None),
        "l'alarme": ("alarm_control_panel", None),  # normalize() keeps an elided article
        "aspirateur": ("vacuum", None),
        "aspirateurs": ("vacuum", None),
        "l'aspirateur": ("vacuum", None),
        "robot": ("vacuum", None),
        "roomba": ("vacuum", None),
        "clim": ("climate", None),
        "clims": ("climate", None),
        "climatisation": ("climate", None),
        "climatiseur": ("climate", None),
        "climatiseurs": ("climate", None),
        "thermostat": ("climate", None),
        "thermostats": ("climate", None),
    }

    # Kinds that are the home's, not a room's: « le chauffage » is every circuit of it, HA puts them nowhere
    # (AD-071); « l'alarme », the house's (AD-083); « l'aspirateur », which cleans it all from its dock's room (AD-106)
    _HOME_WIDE = {"select", "alarm_control_panel", "vacuum"}

    # Kinds of which a name several hold means them all (« Lumière terrasse », AD-096); « la Sonos » is one
    # speaker, and a switch or a window is not acted on unnamed
    _ALL_HOLDING_THE_NAME = {"light"}

    def is_generic(self, name: str) -> bool:
        """Whether a name says a kind of device (« volets », « la lumière ») rather than one device."""
        return normalize(name) in self._GENERIC_NAMES

    def needs_room(self, name: str) -> bool:
        """Whether a name says a kind of device that only a room narrows (« les volets »), not the home's own."""
        kind = self._GENERIC_NAMES.get(normalize(name), (None,))[0]
        if kind == "climate" and not self.climates:  # « la clim » where there is none: no room would find it
            return False
        return kind not in (None, *self._HOME_WIDE)

    def knows_room(self, room: Optional[str]) -> bool:
        """Whether a room is one HA has, a group of them, or the whole house."""
        if not room:
            return False
        return is_whole_house(room) or self._area_exists(normalize(room)) or self._group_rooms(room) is not None

    def _area_exists(self, norm_room: str) -> bool:
        """Whether HA knows this area, using the same loose matching as the filter."""
        return any(_area_matches(normalize(area), norm_room) for area in self.areas.values())

    def _filter_by_cover_kind(self, entity_ids: list[str], kind: Optional[str]) -> list[str]:
        """Keep only covers of the requested kind (volet / fenetre / moustiquaire)."""
        if not kind:
            return entity_ids
        covers = [e for e in entity_ids if self.entities[e]["domain"] == "cover"]
        # If no cover here is named for its kind, this house doesn't make the
        # distinction — keep everything rather than resolving to nothing.
        if not any(cover_kind(self.entities[e]) for e in covers):
            return entity_ids
        return [e for e in entity_ids if self.entities[e]["domain"] != "cover" or cover_kind(self.entities[e]) == kind]

    def resolve_all_entities(
        self, name: str, room: str | None = None, domain_hints: list[str] | None = None
    ) -> list[str]:
        """Resolve entity name, expanding room groups and generic names into multiple entity_ids."""
        # A device so named whole is that one, its name neither split here nor read as a list below
        words = normalize(name).split()
        named_whole = any(
            normalize(info["friendly_name"]).split() == words
            for info in self.entities.values()
            if not domain_hints or info["domain"] in domain_hints
        )
        # « lumière du salon » with no room: a generic word, then where (« du salon et de la cuisine »: both). « Volet
        # Cuisine Évier » moved the kitchen's two shutters, and « Lampe de chevet Ivan » was found nowhere
        if not room and not named_whole and len(words) > 1 and words[0] in self._GENERIC_NAMES:
            name, room = words[0], " ".join(words[1:])
        # Several names in one, each a device of the same room: gemma sent « éteins les lumières de la salle de bain de
        # Zoé » as `Douche, Lavabo` 2 times of 5, read whole, and one light of two went off (AD-125)
        whole = normalize(name)
        parts = [part.strip() for part in _LIST.split(name) if normalize(part)]
        if len(parts) > 1 and not named_whole:
            found = (eid for part in parts for eid in self.resolve_all_entities(part, room, domain_hints))
            return list(dict.fromkeys(found))
        # Generic name (e.g. "volet" -> all shutters in the room), with its cover sub-kind
        target_domain, generic_kind = self._GENERIC_NAMES.get(whole, (None, None))
        # A home's alarm or vacuum is never in the room said: the vacuum's is where it cleans (AD-107)
        if target_domain in HOME_DEVICES or (target_domain in self._HOME_WIDE and not room):
            room = "tout"
        whole_house = is_whole_house(room)
        is_group = False
        rooms_to_search = [room]
        if target_domain:
            # A generic name of another kind names nothing this action can reach: « ferme la
            # porte » sent as a shutter must close no shutter, nor send a cover service to the lock
            if domain_hints and target_domain not in domain_hints:
                logger.info(f"'{name}' is a {target_domain}, not one of {domain_hints}")
                return []
            # It keeps to its own domain, fallbacks included: « la lumière » of a room without
            # one is not its speaker or a plug; « la porte » is the lock, not a switch named Porte
            domain_hints = [target_domain]

        # Expand room groups (e.g. "enfants" -> ["Chambre Zoé", "Chambre Charlie"])
        if room and not whole_house and (group_rooms := self._group_rooms(room)) is not None:
            rooms_to_search, is_group = group_rooms, True

        # A group sweeps under a name that says a kind of cover: for « ferme les volets des enfants »,
        # gemma4:12b names the shutters of one room (« Petit volet », « Grand volet », 6 times out of
        # 6) and never Charlie's « Volet ». Any other name is that device in each of the group's
        # rooms: « la lampe de chevet des enfants » is not every light there.
        name_kind = cover_kind({"friendly_name": name})
        named_device = is_group and not (target_domain or name_kind or is_whole_house(name))
        sweep = (is_group or whole_house) and not named_device

        # ALL entities in scope, for a room group, the whole house, or a generic name in a room
        # ("les volets des enfants" -> all covers in all children's rooms)
        if target_domain:
            domains = [target_domain]
        elif sweep and domain_hints:
            # A sweep that names no kind (« éteins tout ») takes no switch: at Charras one cuts
            # the Freebox Wi-Fi, others are speaker settings; nor an air conditioner, a home's heating (AD-130)
            domains = [d for d in domain_hints if d not in ("switch", "climate")]
        else:
            domains = None
        if domains and room:
            areas = [normalize(r) for r in rooms_to_search]

            def in_scope(info: dict) -> bool:
                norm_area = normalize(info.get("area_name", ""))
                if whole_house:
                    # Every light, placed in a room or not; a sweep over several domains keeps to
                    # devices in a room, leaving out what HA has nowhere (the Paris Sonos)
                    return bool(target_domain or norm_area)
                return any(_area_matches(norm_area, a) for a in areas)

            entity_ids = [eid for eid, info in self.entities.items() if info["domain"] in domains and in_scope(info)]
            # The kind the name says (« Fenêtre… », « Volet… »); a sweep naming none leaves the
            # roof windows shut, only the shutters move
            kind = generic_kind or name_kind or ("volet" if sweep else None)
            entity_ids = self._filter_by_cover_kind(entity_ids, kind)
            if entity_ids:
                logger.info(f"Resolve all: '{name}' (room={room}) -> {entity_ids}")
                return entity_ids

        # Specific name: resolve individually per room
        return list(dict.fromkeys(eid for r in rooms_to_search for eid in self._match(name, r, domain_hints)))

    def _candidates(self, norm_name: str, norm_room: Optional[str], domain_hints: Optional[list[str]]) -> dict:
        """entity_id -> normalized name, for the domains and room given."""
        found = {}
        for eid, info in self.entities.items():
            if domain_hints and info["domain"] not in domain_hints:
                continue
            if norm_room and not _area_matches(normalize(info.get("area_name", "")), norm_room):
                continue
            found[eid] = normalize(info["friendly_name"])
        # "les volets" must never fall back onto a roof window (both are covers)
        kind = self._GENERIC_NAMES.get(norm_name, (None, None))[1]
        if kind:
            found = {eid: found[eid] for eid in self._filter_by_cover_kind(list(found), kind)}
        return found

    def resolve_entity(
        self, name: str, room: str | None = None, domain_hints: list[str] | None = None
    ) -> Optional[str]:
        """Match a spoken name to an entity_id, optionally scoped to a room."""
        return next(iter(self._match(name, room, domain_hints)), None)

    def _match(self, name: str, room: str | None = None, domain_hints: list[str] | None = None) -> list[str]:
        """The device a spoken name means, optionally scoped to a room: one, or the lights its words are part of."""
        norm_input = normalize(name)
        norm_room = normalize(room) if room else None
        generic = self.is_generic(name)

        candidates = self._candidates(norm_input, norm_room, domain_hints)
        in_known_room = bool(candidates) and bool(norm_room)
        if norm_room and norm_input and not generic and norm_input not in candidates.values():
            # The exact name of a device HA places in no room is that device, whatever room the model
            # adds: « Home mini Charlie » in « Chambre de Charlie » was not found, being nowhere in HA
            unplaced = [
                eid
                for eid, n in self._candidates(norm_input, None, domain_hints).items()
                if n == norm_input and not self.entities[eid].get("area_name")
            ]
            if len(unplaced) == 1:
                logger.info(f"Entity match: '{name}' (room='{room}') -> {unplaced[0]} (exact name, in no room)")
                return unplaced
        if not candidates and norm_room:
            # When the area exists and simply holds no such device, searching the rest of the house
            # is how "ouvre tous les volets sauf celui de Charlie" ended up opening Charlie's: the LLM
            # invented a shutter in Zoé's room, nothing matched there, and the unscoped retry landed
            # on the one room to avoid. Admitting there is no such device beats actuating another room's.
            if self._area_exists(norm_room):
                logger.info(f"No match for '{name}' in room '{room}' (room exists, no such device)")
                return []
            # A room HA doesn't know: Paris names some lights after their room instead of placing
            # them in one (« Couloir », « Bibliothèque »), so the room's words in a name locate it
            room_words = set(norm_room.split())
            candidates = {
                eid: n
                for eid, n in self._candidates(norm_input, None, domain_hints).items()
                if room_words <= set(n.split())
            }
            if not candidates:
                # "salon" for an area called "Living Room": the name alone may still say which
                logger.info(f"Room '{room}' unknown to HA, retrying without room filter")
                return self._match(name, room=None, domain_hints=domain_hints)
        if not candidates:
            return []

        # A generic name says which device only within a room: without one, « volets » held the
        # « Volet » of the guest room, first of three so named among nine shutters (AD-058)
        if norm_input and (norm_room or not generic):
            # The closest name containing the request: the exact name first, then one that answers
            # (« la Sonos » at Charras is two, and the shorter name was off, 2026-10-26); else the
            # longest name the request contains (« lumière du salon » holds « salon »)
            containing = sorted(
                (eid for eid, n in candidates.items() if norm_input in n),
                key=lambda e: (candidates[e] != norm_input, self.unavailable(e), len(candidates[e])),
            )
            # Lights whose names hold every word of the request, none named so exactly, are all meant: « les
            # lumières de la terrasse » came as « Lumière terrasse », which « … séjour » and « … parents » both
            # hold, and the first alone went off (AD-096). Not other kinds (_ALL_HOLDING_THE_NAME)
            domains = {self.entities[e]["domain"] for e in containing}
            if norm_input not in candidates.values() and domains <= self._ALL_HOLDING_THE_NAME:
                asked = words(norm_input)
                if len(holding := [eid for eid in containing if asked <= words(candidates[eid])]) > 1:
                    logger.info(f"Entity match: '{name}' (room='{room}') -> {holding} (the lights holding the name)")
                    return holding
            contained = sorted(
                (eid for eid, n in candidates.items() if n and n in norm_input), key=lambda e: -len(candidates[e])
            )
            for how, found in (("containing", containing), ("contained", contained)):
                if found:
                    logger.info(f"Entity match: '{name}' (room='{room}') -> {found[0]} ({how})")
                    return [found[0]]

        # The one device left is meant when the request names no particular device (« la lumière »,
        # or the room itself for a speaker), when a one-domain action is scoped to a room HA knows
        # (the only cover of the bedroom), or for a lock, whose names are said many ways. Not
        # otherwise: "télé" is not the light Entrée, nor a Sonos left out the Google Home.
        unnamed = not norm_input or generic or norm_input == norm_room
        one_domain = bool(domain_hints) and len(domain_hints) == 1
        any_name = domain_hints == ["lock"] or (in_known_room and one_domain)
        if len(candidates) == 1 and (unnamed or any_name):
            eid = next(iter(candidates))
            logger.info(f"Entity match: '{name}' (room='{room}') -> {eid} (only match in room)")
            return [eid]

        # « les lumières » of a room with several: all of them, as in a room HA knows; here, one HA does not
        # know, whose words their names hold (« terrasse », AD-096). resolve_entity takes the first
        if norm_room and generic:
            logger.info(f"Entity match: '{name}' (room='{room}') -> {list(candidates)} (generic name, all in room)")
            return list(candidates)

        # A misheard or slightly different name; never for a generic one, which is no name at all
        if norm_input and not generic:
            norm_to_eid = {v: k for k, v in candidates.items()}
            matches = difflib.get_close_matches(norm_input, norm_to_eid.keys(), n=1, cutoff=_FUZZY_CUTOFF)
            if matches:
                eid = norm_to_eid[matches[0]]
                logger.info(f"Entity match: '{name}' -> {eid} (fuzzy: {matches[0]})")
                return [eid]

        logger.warning(f"No entity match for '{name}' (room={room})")
        return []

    # Never by voice, whatever route a call takes to get here (AD-041); unlocking is unlock()'s alone (AD-068),
    # disarming disarm()'s (AD-083). An alarm is never set off: no trigger, and its siren's switch is out of reach. No
    # button is pressed, press being a button's one service: the building door's alone, by open_building_door (AD-111)
    _NOT_BY_VOICE = "Rien n'a été fait : le {} ne se fait pas à la voix"
    _FORBIDDEN_SERVICES = {
        ("lock", "unlock"): _NOT_BY_VOICE.format("déverrouillage"),
        ("lock", "open"): _NOT_BY_VOICE.format("déverrouillage"),
        ("alarm_control_panel", "alarm_disarm"): _NOT_BY_VOICE.format("désarmement"),
        ("alarm_control_panel", "alarm_trigger"): "Rien n'a été fait : l'alarme ne se déclenche jamais d'ici",
        ("button", "press"): "Rien n'a été fait : aucun bouton ne se presse d'ici",
    }

    async def call_service(self, domain: str, service: str, entity_id: str, **kwargs) -> str:
        """Call a HA service and return a French result string for TTS."""
        if refused := self._FORBIDDEN_SERVICES.get((domain, service)):
            logger.warning(f"Refused {domain}.{service} -> {entity_id}")
            return refused
        return await self._call_service(domain, service, entity_id, **kwargs)

    def can_open(self, entity_id: str) -> bool:
        """Whether a lock pulls its latch (LOCK_OPEN), which unlock() then offers to do."""
        return bool(int(self.entities.get(entity_id, {}).get("attributes", {}).get("supported_features") or 0) & LOCK_OPEN)

    async def unlock(self, entity_id: str, open_door: bool = False) -> str:
        """Unlock a door, or with `open_door` pull its latch, which opens it: only for a tap on the web app's
        confirmation button, never for the model (AD-068, AD-136). Awaited until the lock says it is so: HA's 200
        is the order handed on, and a lock already unlocked is not unlocked again (Paloma's « en cours de
        déverrouillage » moved nothing, and the door stayed shut)."""
        name = self.display_name(entity_id)

        def words(state: dict, adverb: str = "") -> str:
            return f"{name} est {f'{adverb} ' if adverb else ''}{_LOCK_WORDS.get(state['state'], state['state'])}"

        if not open_door and ((await self.get_entity_state(entity_id)) or {}).get("state") in ("unlocked", "open"):
            reply = f"{name} était déjà déverrouillée : rien n'a bougé"
            return f"{reply}. « Ouvrir » tire le pêne" if self.can_open(entity_id) else reply
        if error := await self._send("lock", "open" if open_door else "unlock", entity_id):
            return error
        # Opening, the Nuki is opening, open, then unlocked: 4 to 9 s of the first two, read every half second
        wanted = {"opening", "open"} if open_door else {"unlocked", "open"}
        return await self._reached(entity_id, wanted, LOCK_CONFIRM_SECONDS, words)

    async def open_building_door(self) -> str:
        """The building's street door released by its button, config.local.json's, the one button the server presses
        (AD-111). Its board takes a few seconds to act, and nothing says the door opened: the order sent is all the
        result says. One HA says is offline is not pressed: HA would take the press and drop it."""
        if not (door := self.building_door):
            return "Rien n'a été fait : pas de porte d'immeuble ici"
        if ((await self.get_entity_state(door["button"], timeout=2)) or {}).get("state") == "unavailable":
            return "Rien n'a été fait : la porte de l'immeuble ne répond pas (hors ligne)"
        status, _ = await self._post_service("button", "press", {"entity_id": door["button"]})
        if status is None:
            return "Rien n'a été fait : Home Assistant injoignable"
        return BUILDING_DOOR_OPENED if status == 200 else "Rien n'a été fait : erreur de Home Assistant"

    async def rang(self) -> bool:
        """Whether someone rang the flat at the building door's panel within RING_SECONDS: its ring sensor on at some
        moment of them, by HA's history, where the board back on the Wi-Fi (unavailable, then off) rings nothing
        (AD-111). Paris's answers in 40 to 60 ms; False when HA does not say within 1 s: « ouvre la porte » is then the
        flat's, which unlocks nothing without a tap."""
        if not (ring := (self.building_door or {}).get("ring")):
            return False
        since = (datetime.now(timezone.utc) - timedelta(seconds=RING_SECONDS)).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            async with self._session.get(
                f"{self.base_url}/api/history/period/{since}",
                params={"filter_entity_id": ring, "minimal_response": "", "no_attributes": ""},
                timeout=aiohttp.ClientTimeout(total=1),
            ) as resp:
                history = await resp.json() if resp.status == 200 else []
        except Exception as e:
            logger.warning(f"Ring not read ({ring}): {e}")
            return False
        return any(entry.get("state") == "on" for states in history for entry in states)

    async def disarm(self, entity_id: str) -> str:
        """Disarm an alarm: only for a tap on the web app's confirmation button, never for the model (AD-083)."""
        if error := await self._send("alarm_control_panel", "alarm_disarm", entity_id):
            return error
        return await self._alarm_reached(entity_id, {"disarmed"})

    def alarm_modes(self, entity_id: Optional[str] = None) -> list[str]:
        """The modes an alarm can be armed in, by its supported_features; every alarm's of this home without one."""
        panels = [entity_id] if entity_id else self.alarm_panels
        features = [int(self.entities.get(e, {}).get("attributes", {}).get("supported_features") or 0) for e in panels]
        return [mode for mode, (_, _, bit) in ALARM_MODES.items() if any(f & bit for f in features)]

    async def arm(self, entity_id: str, mode: str) -> str:
        """Arm an alarm in a mode, from disarmed, or from one mode to one that watches the whole house; awaited
        until the alarm says it is armed, as whoever leaves on « alarme armée » must be told when it is not
        (AD-083)."""
        name = self.display_name(entity_id)
        if mode not in (modes := self.alarm_modes(entity_id)):
            return f"Rien n'a été fait : {name} n'a pas de mode {mode} ({', '.join(modes) or 'aucun mode'})"
        service, armed, _ = ALARM_MODES[mode]
        state = await self.get_entity_state(entity_id)
        if not state:
            return f"Impossible de lire l'état de {name}"
        current, attributes = state["state"], state.get("attributes", {})
        if current == armed:
            return self.alarm_words(entity_id, armed, "déjà")
        if current.startswith("armed_") and armed not in _ALARM_FULL:
            # « mets l'alarme en mode nuit », heard from a radio while the house is empty, watches less
            return (
                f"Rien n'a été fait : {self.alarm_words(entity_id, current)}. Pour passer en mode {mode}, il faut "
                "d'abord la désarmer, depuis l'application du téléphone"
            )
        if current != "disarmed" and not current.startswith("armed_"):
            return f"Rien n'a été fait : {self.alarm_words(entity_id, current)}"
        if attributes.get("code_arm_required") and attributes.get("code_format"):
            return f"Rien n'a été fait : {name} demande un code pour s'armer, sur son clavier ou son application"
        if error := await self._send("alarm_control_panel", service, entity_id):
            return error
        return await self._alarm_reached(entity_id, {armed, "arming"})

    async def vacuum(self, entity_id: str, action: str, room: str = "") -> str:
        """A robot vacuum started, in the rooms said if any (AD-107), paused or sent back to its dock (AD-106). Not
        sent when it already is so: a start while it cleans would begin its round again. Awaited until it says it
        is so, for VACUUM_CONFIRM_SECONDS, as the robot may refuse what HA handed on (a flat battery, a full bin)."""
        wanted = VACUUM_ACTIONS[action]
        rooms = []
        if action == "start" and not wants_whole_home(room):
            try:
                rooms = self.map_rooms(entity_id, room, self.display_name(entity_id))
            except Refusal as refusal:
                return f"Rien n'a été fait : {refusal}"
        if (state := await self.get_entity_state(entity_id)) and state.get("state") in ("unavailable", "unknown"):
            return self.vacuum_words(entity_id, state)  # off the Wi-Fi: HA would take the order and drop it
        if state and state.get("state") in wanted:
            return self.vacuum_words(entity_id, state, adverb="déjà")
        if rooms:  # HA's iRobot integration has no room: the command iRobot's app sends, as is (roombapy)
            plan = self.vacuum_map(entity_id)
            params = rooms_params(plan, [plan["rooms"][each] for each in rooms])
            error = await self._send("vacuum", "send_command", entity_id, command="start", params=params)
        else:
            error = await self._send("vacuum", action, entity_id)
        if error:
            return error
        done = self._build_response("vacuum", action, self.display_name(entity_id), {"rooms": rooms})
        words = partial(self.vacuum_words, entity_id)
        return await self._reached(entity_id, wanted, VACUUM_CONFIRM_SECONDS, words, done)

    async def climate(self, entity_id: str, on: bool = True, mode: str = "", temperature: Optional[float] = None) -> str:
        """An air conditioner or a thermostat turned off, or on: in the mode said, else the one it kept while off, and
        to the temperature said (AD-130). Awaited, as whoever leaves on « clim éteinte » must be told when it is not.

        The mode goes by a call of its own: MELCloud Home's set_temperature drops the one given with it, and leaves an
        air conditioner that is off so. Each order is a call to the maker's cloud, one at a time: none for what it
        already is. The mode it kept, which HA says of none that is off, is read once it is on."""
        name = self.display_name(entity_id)
        if not (state := await self.get_entity_state(entity_id)):
            return f"Impossible de lire l'état de {name}"
        value, attributes = state["state"], state.get("attributes", {})
        if value == "unavailable":  # gone since the last refresh: HA would take the order and drop it
            return self.offline_reply([entity_id])
        target = attributes.get("temperature")
        if mode and mode not in (modes := self.climate_modes(entity_id)):
            return f"Rien n'a été fait : {name} n'a pas de mode {mode} ({', '.join(modes)})"
        wanted = CLIMATE_MODES[mode][0] if mode else value
        orders = []
        if not on:
            wanted = "off"
            orders += [("turn_off", {})] if value != "off" else []
        elif mode:
            orders += [("set_hvac_mode", {"hvac_mode": wanted})] if value != wanted else []
        elif value == "off":
            wanted = ""  # the mode it kept
            orders.append(("turn_on", {}))
        if temperature is not None:
            low, high = attributes.get("min_temp"), attributes.get("max_temp")
            if low is not None and high is not None and not low <= temperature <= high:
                return f"Rien n'a été fait : {name} se règle entre {_degrees(low)} et {_degrees(high)} degrés"
            target = temperature
            orders.append(("set_temperature", {"temperature": temperature}))
        if not orders:
            return self.climate_words(entity_id, value, target, "déjà")
        for service, data in orders:
            if error := await self._send("climate", service, entity_id, **data):
                return error
        if wanted:
            return self.climate_words(entity_id, wanted, target)
        kept = (await self.get_entity_state(entity_id) or {}).get("state")
        if kept == "off" or kept not in _CLIMATE_STATES:  # HA not told yet
            return self.climate_words(entity_id, "", target)
        # In December, on in the mode summer left it in: « réglée à 22 degrés » told nobody that it cooled
        said = self.climate_words(entity_id, kept, target)
        return ToolResult(f"{said}. Dis aussi son mode", said)

    def climate_words(self, entity_id: str, value: str, target, adverb: str = "") -> str:
        """An air conditioner's state as said: « Clim combles en marche, en mode chaud, consigne à 20 degrés »."""
        said = " ".join(filter(None, (self.display_name(entity_id), adverb, _CLIMATE_STATES.get(value, "en marche"))))
        if value not in _WITHOUT_SETPOINT and target is not None:
            said += f", consigne à {_degrees(target)} degrés"
        return said

    async def _alarm_reached(self, entity_id: str, wanted: set[str]) -> str:
        def words(state: dict, adverb: str = "") -> str:
            return self.alarm_words(entity_id, state["state"], adverb)

        return await self._reached(entity_id, wanted, ALARM_CONFIRM_SECONDS, words)

    async def _reached(self, entity_id: str, wanted: set[str], seconds: float, words, done: str = "") -> str:
        """`done` (else the device's words) once its state is a wanted one, read every half second; else what it
        still is after `seconds`. HA's 200 only means the order was handed on: to MQTT at Charras, which goes
        through the alarm's own cloud and is never back at once; to the robot over its own MQTT at Paris."""
        deadline = time.monotonic() + seconds
        while True:
            await asyncio.sleep(0.5)
            state = await self.get_entity_state(entity_id) or {}
            state = {**state, "state": state.get("state") or "injoignable"}
            if state["state"] in wanted:
                return done or words(state)
            if time.monotonic() > deadline:
                logger.warning(f"{entity_id} still {state['state']} after {seconds} s, not {wanted}")
                return f"Pas de confirmation : {words(state, adverb='toujours')} {seconds} secondes après l'ordre"

    async def _post_service(self, domain: str, service: str, payload: dict, answer: bool = False) -> tuple:
        """Post a service call: HA's status, None when unreached, and with `answer` the service's response."""
        try:
            url = f"{self.base_url}/api/services/{domain}/{service}{'?return_response' if answer else ''}"
            logger.info(f"HA service call: {domain}.{service} -> {payload}")
            async with self._session.post(url, json=payload) as resp:
                if resp.status == 200:
                    return 200, (await resp.json()).get("service_response") if answer else None
                logger.error(f"HA service error {resp.status}: {await resp.text()}")
                return resp.status, None
        except Exception as e:
            # repr: a timeout's str() is empty, and the call is named, many running at once in the background
            logger.error(f"HA service call failed: {domain}.{service} -> {payload}: {e!r}")
            return None, None

    async def _send(self, domain: str, service: str, entity_id: str, **kwargs) -> Optional[str]:
        """Post a service call: None once HA took it, else what went wrong, in French."""
        status, _ = await self._post_service(domain, service, {"entity_id": entity_id, **kwargs})
        if status is None:
            return "Impossible de contacter Home Assistant"
        return None if status == 200 else f"Erreur lors du contrôle de {self.display_name(entity_id)}"

    async def service_response(self, domain: str, service: str, **data) -> Optional[dict]:
        """A service's answer (`return_response`), None if it gave none."""
        return (await self._post_service(domain, service, data, answer=True))[1]

    async def _call_service(self, domain: str, service: str, entity_id: str, **kwargs) -> str:
        if error := await self._send(domain, service, entity_id, **kwargs):
            return error
        return self._build_response(domain, service, self.display_name(entity_id), kwargs)

    async def search_sensors(self, query: str, limit: int = 15) -> str:
        """Search read-only sensors by keyword and return their current values.

        Sensors are deliberately kept out of `self.entities` and out of the system
        prompt: there are hundreds of them (273 at Charras vs 92 actionable
        entities) and they are only ever read, never controlled. Searching on
        demand keeps the prompt small while leaving every sensor reachable —
        including those HA gives no device_class (pool pH, salinity, chlorine) —
        but those hidden in HA (Paris's shutter switches measure by the window).
        States are read live rather than from the discovery snapshot, since the
        whole point of a sensor is that its value moves.
        """
        if not normalize(query).split():
            return "Précise ce que tu cherches"

        try:
            async with self._session.get(f"{self.base_url}/api/states") as resp:
                if resp.status != 200:
                    return "Capteurs non disponibles"
                states = await resp.json()
        except Exception as e:
            logger.error(f"Error fetching sensor states: {e}")
            return "Capteurs non disponibles"

        return self.match_sensors(states, query, limit)

    def match_sensors(self, states: list[dict], query: str, limit: int = 15) -> str:
        """Rank sensor states against a keyword query. Pure — see search_sensors.

        A heating circuit's setpoint answers as get_state does, with the circuit's mode, Off included: « le
        chauffage est allumé ? » searched the sensors too (AD-075)."""
        words = normalize(query).split()
        selects = {state["entity_id"]: state for state in states if state["entity_id"] in self.setpoints}
        circuits = {sensor: select for select, sensor in self.setpoints.items() if select in selects}
        matches = []
        for state in states:
            eid = state["entity_id"]
            if not eid.startswith("sensor.") or eid in self.hidden:
                continue
            value = state["state"]
            select = circuits.get(eid)
            if value in ("unknown", "unavailable", "") and not select:
                continue
            attrs = state.get("attributes", {})
            name = attrs.get("friendly_name") or eid
            area = self.areas.get(self.entity_areas.get(eid, ""), "")
            heating = " chauffage" if select else ""  # « chauffage » finds « Radiateurs consigne »
            score = sum(1 for w in words if w in normalize(f"{name} {area}{heating}"))
            if not score:
                continue
            unit = attrs.get("unit_of_measurement") or ""
            if select:
                line = self.format_state_for_speech(select, selects[select], state)
            else:
                line = f"{name}: {value} {unit}".strip()
            # A measurement beats a raw status code when results get truncated.
            matches.append((score, bool(unit), line))

        if not matches:
            return f"Aucun capteur trouvé pour « {query} »"

        matches.sort(key=lambda m: (-m[0], not m[1], m[2]))
        lines = [m[2] for m in matches[:limit]]
        if len(matches) > limit:
            lines.append(f"({len(matches) - limit} autres capteurs non affichés)")
        logger.info(f"Sensor search '{query}' -> {len(matches)} matches")
        return "\n".join(lines)

    async def get_entity_state(self, entity_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Get the current state of an entity, None if HA does not say (within `timeout`, else the session's)."""
        try:
            async with self._session.get(
                f"{self.base_url}/api/states/{entity_id}",
                timeout=aiohttp.ClientTimeout(total=timeout) if timeout else self._session.timeout,
            ) as resp:
                if resp.status == 200:
                    return await resp.json()
                return None
        except Exception as e:
            logger.error(f"Error getting state for {entity_id}: {e}")
            return None

    async def spoken_state(self, entity_id: str) -> Optional[str]:
        """The device's state as a sentence for the reply, a heating circuit's with what it heats to (AD-075)."""
        if entity_id.startswith("vacuum."):
            # Its battery is a sensor of its own, named after it (iRobot's integration: `sensor.parispi_battery`)
            battery = f"sensor.{entity_id.split('.', 1)[1]}_battery"
            state, battery = await asyncio.gather(self.get_entity_state(entity_id), self.get_entity_state(battery))
            return self.vacuum_words(entity_id, state, battery) if state else None
        if not (state := await self.get_entity_state(entity_id)):
            return None
        setpoint = await self.get_entity_state(sensor) if (sensor := self.setpoints.get(entity_id)) else None
        return self.format_state_for_speech(entity_id, state, setpoint)

    def vacuum_words(self, entity_id: str, state: dict, battery: Optional[dict] = None, adverb: str = "") -> str:
        """A robot vacuum's state as said, with its battery when known: « Aspirateur sur sa base, en charge,
        batterie à 14 % », « Aspirateur déjà en pause » (AD-106)."""
        value = state.get("state")
        if value in ("unavailable", "unknown"):
            return self.format_state_for_speech(entity_id, state)
        attributes = state.get("attributes", {})
        words = [" ".join(filter(None, (self.display_name(entity_id), adverb, _VACUUM_STATES.get(value, value))))]
        if value == "docked" and str(attributes.get("status", "")).lower() == "charging":
            words.append("en charge")
        level = (battery or {}).get("state") or attributes.get("battery_level")
        try:
            words.append(f"batterie à {round(float(level))} %")
        except (TypeError, ValueError):
            pass
        return ", ".join(words)

    @property
    def speakers(self) -> list[str]:
        return [eid for eid, info in self.entities.items() if info["domain"] == "media_player"]

    @property
    def alarm_panels(self) -> list[str]:
        return [eid for eid, info in self.entities.items() if info["domain"] == "alarm_control_panel"]

    @property
    def vacuums(self) -> list[str]:
        return [eid for eid, info in self.entities.items() if info["domain"] == "vacuum"]

    def alarm_words(self, entity_id: str, state: str, adverb: str = "") -> str:
        """An alarm's state as said: « Alarme armée en mode nuit », « Alarme déjà désarmée »."""
        return " ".join(filter(None, (self.display_name(entity_id), adverb, _ALARM_STATES.get(state, state))))

    @property
    def heating_modes(self) -> list[str]:
        """The modes this home's heating can be set to, as its selects list them (AD-071); none without one."""
        selects = (
            info["attributes"].get("options", []) for info in self.entities.values() if info["domain"] == "select"
        )
        return list(dict.fromkeys(mode for options in selects for mode in options))

    def display_name(self, entity_id: str) -> str:
        """The device's name for the reply, with its room for a generic one like "Plafonnier" or "Volet"."""
        info = self.entities.get(entity_id, {})
        friendly = info.get("friendly_name", entity_id)
        area = info.get("area_name", "")
        return f"{friendly} {area}" if area and friendly in ("Plafonnier", "Volet") else friendly

    def offline_reply(self, entity_ids: list[str]) -> str:
        """The result for devices HA cannot reach, which the reply must not report done. A count
        past a few: the closed Charras house has 18 Velux, which the reply would read out."""
        if len(entity_ids) == 1:
            return f"{self.display_name(entity_ids[0])} ne répond pas (hors ligne)"
        names = f"{len(entity_ids)} appareils" if len(entity_ids) > 3 else ", ".join(map(self.display_name, entity_ids))
        return f"{names} ne répondent pas (hors ligne)"

    def unavailable(self, entity_id: str) -> bool:
        return self.entities.get(entity_id, {}).get("state") == "unavailable"

    async def reachable(self, entity_ids: list[str]) -> list[str]:
        """The devices HA can reach among these. Those the last refresh found unavailable are read
        again, in one short call: a speaker woken up since would otherwise be refused for five minutes."""
        if suspects := [eid for eid in entity_ids if self.unavailable(eid)]:
            template = "{% for e in " + json.dumps(suspects) + " %}{{ e }} {{ states(e) }}\n{% endfor %}"
            text = await self._render_template(template, timeout=2)
            for line in (text or "").splitlines():
                eid, _, state = line.partition(" ")
                if eid in self.entities:
                    self.entities[eid]["state"] = state
        return [eid for eid in entity_ids if not self.unavailable(eid)]

    async def playing_volumes(self) -> dict[str, float]:
        """The speakers playing, with their volume; not a voice satellite, which lowers its own music."""
        text = await self._render_template(
            "{% for s in states.media_player if s.state == 'playing' and s.attributes.volume_level is number"
            " and not s.attributes.is_volume_muted and 'Voice' not in (device_attr(s.entity_id, 'model') or '') %}"
            "{{ s.entity_id }} {{ s.attributes.volume_level }}\n{% endfor %}",
            timeout=2,
        )
        return {eid: float(level) for eid, _, level in (line.partition(" ") for line in (text or "").splitlines())}

    async def set_volumes(self, volumes: dict[str, float]) -> None:
        calls = (self.call_service("media_player", "volume_set", eid, volume_level=v) for eid, v in volumes.items())
        await asyncio.gather(*calls)

    def _build_response(self, domain: str, service: str, display_name: str, kwargs: dict) -> str:
        """Build a natural French TTS response for a service call."""
        # Include brightness in response when specified
        if domain == "light" and service == "turn_on" and "brightness" in kwargs:
            pct = round(kwargs["brightness"] / 255 * 100)
            return f"{display_name} réglé à {pct}%"

        responses = {
            ("light", "turn_on"): f"{display_name} allumé",
            ("light", "turn_off"): f"{display_name} éteint",
            ("switch", "turn_on"): f"{display_name} allumé",
            ("switch", "turn_off"): f"{display_name} éteint",
            ("cover", "open_cover"): f"{display_name} en cours d'ouverture",
            ("cover", "close_cover"): f"{display_name} en cours de fermeture",
            ("cover", "set_cover_position"): f"{display_name} réglé à {kwargs.get('position', '?')}%",
            ("media_player", "turn_on"): f"{display_name} allumé",
            ("media_player", "turn_off"): f"{display_name} éteint",
            ("media_player", "play_media"): f"Lecture sur {display_name}",
            ("media_player", "media_stop"): f"{display_name} arrêté",
            ("media_player", "media_pause"): f"{display_name} en pause",
            ("media_player", "media_play"): f"Lecture sur {display_name}",
            (
                "media_player",
                "volume_set",
            ): f"Volume à {round(kwargs.get('volume_level', 0) * 100)} pour cent",
            ("media_player", "volume_up"): "Plus fort",
            ("media_player", "volume_down"): "Moins fort",
            ("lock", "lock"): f"{display_name} en cours de verrouillage",
            ("select", "select_option"): f"{display_name} en mode {kwargs.get('option', '?')}",
            # « Passe l'aspirateur dans la cuisine » got « je lance l'aspirateur dans la cuisine » (AD-106)
            ("vacuum", "start"): (
                f"{display_name} lancé dans ces pièces seulement : {', '.join(kwargs['rooms'])}"
                if kwargs.get("rooms")
                else f"{display_name} lancé dans tout le logement"
            ),
            ("vacuum", "pause"): f"{display_name} en pause",
            ("vacuum", "return_to_base"): f"{display_name} renvoyé à sa base",
        }
        return responses.get((domain, service), "C'est fait")

    def format_state_for_speech(self, entity_id: str, state_data: dict, setpoint: Optional[dict] = None) -> str:
        """Format an entity state as a French sentence for TTS. `setpoint`: a heating circuit's setpoint sensor."""
        friendly = state_data.get("attributes", {}).get("friendly_name", entity_id)
        state = state_data.get("state", "inconnu")
        domain = entity_id.split(".")[0]

        # Not "éteint" for a switch nobody can reach
        if state == "unavailable":
            return self.offline_reply([entity_id])
        if state == "unknown":
            return f"L'état de {friendly} est inconnu"

        if domain == "light":
            if state == "on":
                brightness = state_data.get("attributes", {}).get("brightness")
                if brightness:
                    pct = round(brightness / 255 * 100)
                    return f"{friendly} est allumé à {pct} pourcent"
                return f"{friendly} est allumé"
            return f"{friendly} est éteint"

        if domain == "cover":
            state_map = {
                "open": "ouvert",
                "closed": "fermé",
                "opening": "en cours d'ouverture",
                "closing": "en cours de fermeture",
            }
            position = state_data.get("attributes", {}).get("current_position")
            label = state_map.get(state, state)
            if position is not None and 0 < position < 100:
                return f"{friendly} est {label} à {position} pourcent"
            return f"{friendly} est {label}"

        if domain == "climate":
            attributes = state_data.get("attributes", {})
            temp = attributes.get("current_temperature")
            measured = f". Il y fait {_degrees(temp)} degrés" if temp is not None else ""
            return self.climate_words(entity_id, state, attributes.get("temperature")) + measured

        if domain == "switch":
            return f"{friendly} est {'allumé' if state == 'on' else 'éteint'}"

        if domain == "select":  # a heating's mode, under the circuit's name as the prompt lists it
            return f"{self.display_name(entity_id)} en mode {state}{_setpoint_words(state, setpoint)}"

        if domain == "lock":
            return f"{friendly} est {_LOCK_WORDS.get(state, state)}"

        if domain == "alarm_control_panel":
            return self.alarm_words(entity_id, state)

        if domain == "vacuum":
            return self.vacuum_words(entity_id, state_data)

        if domain == "media_player":
            # Not « est off »: a Google Home playing nothing says off, which the model took for a speaker unable
            # to play, and it said none was left (2026-10-26)
            state_map = {"playing": "est en lecture", "buffering": "est en lecture", "paused": "est en pause"}
            return f"{friendly} {state_map.get(state, 'ne joue rien, disponible')}"

        return f"{friendly} est {state}"
