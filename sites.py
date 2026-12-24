"""Sites: one per home, each with its voice satellite and its Home Assistant, served by one server.

`SITES=paris,charras` names them; each then reads its settings with its name as prefix
(`PARIS_HA_URL`, `CHARRAS_ESP_HOST`…). The satellite's port, keys and wake words may be shared, unprefixed.
Without `SITES`, the unprefixed variables describe a single site, as before.

Households: the sites of `SITES` are one family's, which reach each other. `HOUSEHOLDS=parents` adds others, each with
its own sites (`PARENTS_SITES=strasbourg`) and web app key (`PARENTS_WEB_UI_KEY`); nothing crosses from one household
to another (AD-128).
"""

import asyncio
import ipaddress
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from yarl import URL

from ha_client import LOCAL_CONFIG, read_config
import voiceprint
from language import HOME, language_of
from timer import TimerManager

logger = logging.getLogger(__name__)

_Address = ipaddress.IPv4Address | ipaddress.IPv6Address
# Read as NAME_KEY for a named site; these may also be set once, unprefixed, for all sites
_SHARED_KEYS = {"ESP_PORT", "ESP_PASSWORD", "ESP_NOISE_PSK", "WAKE_WORDS"}


@dataclass(eq=False)
class Conversation:
    """What the model hears again of a conversation, forgotten after a silence (CONVERSATION_TIMEOUT)."""

    history: list = field(default_factory=list)
    id: Optional[int] = None
    last_time: float = 0
    shown_images: set = field(default_factory=set)  # pictures not to show twice
    # The last photos the web app showed, and their search: « affiche-les sur l'écran » casts those (AD-114)
    app_photos: Optional[tuple[dict, list]] = None
    drawing: Optional[Any] = None  # drawings.Drawing, the last picture made up: « ajoute-lui un chapeau » (AD-145)
    events: list = field(default_factory=list)  # ids of the calendar events it made: « ce rendez-vous » (AD-072)
    # That of its last request after a wake word: a follow-up in another isn't one (AD-093). None when that request
    # came out of Parakeet as nothing: the one asked again sets it (AD-094)
    language: Optional[str] = HOME
    # Its voice, that of its last request after a wake word (voiceprint.Voiceprints.embed); None when unknown (AD-134)
    voiceprint: Optional[Any] = None

    def called(self, functions: set[str]) -> bool:
        """Whether the history holds a call to one of these."""
        calls = (call for message in self.history for call in message.get("tool_calls") or ())
        return any(call["function"]["name"] in functions for call in calls)

    @property
    def last_messages(self) -> list[dict]:
        """The last exchange kept: its request, its calls and their results, the reply."""
        start = max((i for i, message in enumerate(self.history) if message["role"] == "user"), default=0)
        return self.history[start:]

    @property
    def last_exchange(self) -> str:
        """What was said in the last exchange kept: the request, its calls' results, the reply."""
        return "\n".join(message.get("content") or "" for message in self.last_messages)

    def is_request(self, transcript: str, follow_up: bool) -> bool:
        """Whether a transcript is a request: a follow-up in another language than the conversation's is the
        room talking (« C'est bon, il y en a un qui va se laver » came out « De volta lá, você sabe. »). A
        request after a wake word sets that language, French unless fastText is sure of another (AD-093), as does one
        asked again (AD-094). A follow-up in French, the home's, is always one: the music under a wake word came out
        « That's what you want to do. », and « Chanson suivante. » after it was cut (2026-11-23, AD-119)."""
        language = language_of(transcript)
        if not follow_up or not self.language:
            self.language = language or HOME
        elif language and language not in (self.language, HOME):
            logger.info(f"Follow-up in {language}, the conversation in {self.language}: not a request")
            return False
        return True

    def heard(self, voice: Optional[Any], follow_up: bool) -> Optional[float]:
        """How alike a follow-up's voice and the conversation's are (`voiceprint.alike`), None when either is unknown.
        A request after a wake word gives the conversation its voice, as does a follow-up when it has none: a request
        too short to tell, or asked again (AD-094). Another voice may be the room talking, which the model is told
        (AD-134)."""
        if not follow_up or self.voiceprint is None:
            self.voiceprint = voice
            return None
        return None if voice is None else voiceprint.alike(self.voiceprint, voice)


@dataclass(eq=False)
class Household:
    """A family: its homes, which reach each other, and what is its own. Nothing here is another's: what a request
    reads or writes is found through the site it serves, so through its household (AD-128).

    The first household has the server's accounts (Spotify, Immich) and its files beside the code, as before there were
    others. Another keeps all its files in one folder, `households/<name>/`."""

    name: str = ""  # "" for the first
    sites: list["Site"] = field(default_factory=list)
    web_ui_key: str = ""  # its web app's, through Funnel (AD-048); "" lets nobody in
    directory: Path = Path(__file__).parent
    config: dict = field(default_factory=dict)  # its config.local.json: family, room_groups…
    voice_site: Optional["Site"] = None  # where someone last spoke: the site of a request that names none

    # None for what it does not have
    spotify: Optional[Any] = None  # spotify.Spotify, through go-librespot: one player, one account
    immich: Optional[Any] = None  # photos.Immich, the family's photos (AD-112)
    calendar_client: Optional[Any] = None  # calendar_client.CalendarClient
    exchange_log: Optional[Any] = None  # web_ui.ExchangeLog
    push: Optional[Any] = None  # push.Push, the browsers a timer rings on (AD-070)
    recordings: Optional[Any] = None  # recordings.Recordings
    drawings: Optional[Any] = None  # drawings.Drawings, the pictures it had made up (AD-145)


@dataclass(eq=False)
class Voice:
    """A satellite's request being heard or answered; each home's has its own, so that two may speak at once."""

    pipeline_running: bool = False
    is_recording: bool = False
    is_followup: bool = False  # the run started right after a reply that asked for a follow-up
    audio_buffer: bytearray = field(default_factory=bytearray)
    audio_channel_1: bytearray = field(default_factory=bytearray)  # the other microphone, its wake word's (AD-113)
    quiet_mic: Optional[int] = None  # the level of speech too quiet for the VAD (AD-113)
    speech: Optional[Any] = None  # vad.SpeechEnd, a fresh one for each recording
    recording_task: Optional[asyncio.Task] = None
    thinking_since: float = 0.0  # when the satellite was last sent STT_VAD_END (monotonic)
    ducked: Optional[dict[str, float]] = None  # the speakers turned down while it is heard: their own volumes (AD-049)
    volume_lock: asyncio.Lock = field(default_factory=asyncio.Lock)  # turning them down and back up, in turn

    @property
    def busy(self) -> bool:
        return self.is_recording or self.pipeline_running


# Compared by identity: a site is a home with live state, not a value
@dataclass(eq=False)
class Site:
    name: str  # "" for a single, unnamed site
    household: Household = field(repr=False)
    esp_host: str = ""  # "" when the site has no satellite (still usable from the web UI)
    esp_port: int = 6053
    esp_password: str = ""
    esp_noise_psk: str = ""
    wake_words: list[str] = field(default_factory=list)  # ids (okay_nabu…); [] leaves the satellite's own
    ha_url: str = ""
    ha_token: str = ""
    tts_base_url: str = ""  # "" for this host's LAN address
    public_host: str = ""  # name of the home's internet address (its box): a phone on its Wi-Fi comes from it

    # Runtime state, per home: a request at one site must not see the other's
    voice: Voice = field(default_factory=Voice)
    # Cap on concurrent tool calls: fast enough for a whole-house command while staying gentle on the single HomeKit
    # bridge relaying every Velux
    tool_semaphore: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(4))
    ha_client: Optional[Any] = None  # ha_client.HAClient
    http_base_url: str = ""  # TTS URL announced to this site's speakers
    timer_manager: TimerManager = field(default_factory=TimerManager)
    # The satellite's, and that of requests from no browser of the web app (curl from the tailnet)
    conversation: Conversation = field(default_factory=Conversation)
    # Each browser of the web app has its own, by the id it gives itself: two devices, two conversations (AD-061)
    app_conversations: dict[str, Conversation] = field(default_factory=dict)
    # The tests have one of their own, dry runs and requests from this machine (a development session's curl): a
    # multi-turn test needs one, and the family's must neither see it nor be kept alive by it (AD-047, AD-100)
    tests: Conversation = field(default_factory=Conversation)
    last_media_target: Optional[tuple[str, str]] = None
    # The radio last started here: its speaker, station and URL, for « passe le son sur la Sonos » (AD-063)
    radio: Optional[tuple[tuple[str, str], str, str]] = None
    slideshow: Optional[Any] = None  # photos.Slideshow, the family's photos on its screen (AD-112)

    @property
    def label(self) -> str:
        return self.name or "default"

    def end_slideshow(self, screen: str) -> None:
        """Its slideshow ended, if on that screen: something else is played there, or it is stopped (AD-112)."""
        if self.slideshow and self.slideshow.screen == screen:
            self.slideshow.stop()
            self.slideshow = None

    def conversation_of(self, client: Optional[str]) -> Conversation:
        """The conversation of whoever asks: a browser of the web app by its id, else the satellite (AD-061)."""
        return self.app_conversations.setdefault(client, Conversation()) if client else self.conversation


def _names(env: Mapping[str, str], variable: str) -> list[str]:
    names = [name.strip().lower() for name in env.get(variable, "").split(",") if name.strip()]
    # A name is an env prefix: « paris-nord » could never be configured, a duplicate would share a satellite
    if bad := [n for n in names if not re.fullmatch(r"[a-z0-9_]+", n)]:
        raise ValueError(f"{variable}: invalid names {bad} (letters, digits, _)")
    return names


def load_households(env: Mapping[str, str] = os.environ) -> list[Household]:
    """The households and their sites, SITES's first. Raises ValueError on what would let one into another: a site
    given to two, a key two share, a household with no site of its own."""
    first = Household(web_ui_key=env.get("WEB_UI_KEY", ""), config=LOCAL_CONFIG)
    first.sites = [_load_site(env, name, first) for name in _names(env, "SITES") or [""]]
    households = [first]
    for name in _names(env, "HOUSEHOLDS"):
        directory = first.directory / "households" / name
        config = read_config(directory / "config.local.json")
        key = env.get(f"{name.upper()}_WEB_UI_KEY", "")
        household = Household(name=name, web_ui_key=key, directory=directory, config=config)
        if not (sites := _names(env, f"{name.upper()}_SITES")):
            raise ValueError(f"HOUSEHOLDS: {name} has no site ({name.upper()}_SITES)")
        household.sites = [_load_site(env, site, household) for site in sites]
        households.append(household)

    for what, values in (
        ("household", [household.name for household in households]),
        ("site", [site.name for household in households for site in household.sites]),
        ("web app key", [household.web_ui_key for household in households if household.web_ui_key]),
    ):
        if len(set(values)) != len(values):  # the values left out: keys are secrets
            raise ValueError(f"SITES, HOUSEHOLDS: the same {what} twice")
    if len(households) > 1 and not first.sites[0].name:
        raise ValueError("HOUSEHOLDS: needs SITES, the first household's homes named")
    for household in households:
        household.voice_site = household.sites[0]
    return households


def _load_site(env: Mapping[str, str], name: str, household: Household) -> Site:
    def setting(key: str, default: str = "") -> str:
        if name and f"{name.upper()}_{key}" in env:
            return env[f"{name.upper()}_{key}"]
        # Not another household's: the shared password and key are the first's
        if not name or (key in _SHARED_KEYS and not household.name):
            return env.get(key, default)
        return default

    return Site(
        name=name,
        household=household,
        esp_host=setting("ESP_HOST"),
        esp_port=int(setting("ESP_PORT") or 6053),
        esp_password=setting("ESP_PASSWORD"),
        esp_noise_psk=setting("ESP_NOISE_PSK"),
        wake_words=[w.strip() for w in setting("WAKE_WORDS").split(",") if w.strip()],
        ha_url=setting("HA_URL"),
        ha_token=setting("HA_TOKEN"),
        tts_base_url=setting("TTS_BASE_URL"),
        public_host=setting("PUBLIC_HOST"),
    )


def _same_connection(client: _Address, home: _Address) -> bool:
    """IPv4: the box's address, shared by the whole home. IPv6: each device has its own, in the box's /64."""
    if client.version != home.version:
        return False
    if client.version == 4:
        return client == home
    return ipaddress.ip_network(f"{home}/64", strict=False) == ipaddress.ip_network(f"{client}/64", strict=False)


async def _addresses(host: str) -> list[_Address]:
    """What a host's name resolves to now; raises OSError if it does not."""
    found = await asyncio.get_running_loop().getaddrinfo(host, None)
    return [ipaddress.ip_address(sockaddr[0]) for *_, sockaddr in found]


async def is_another_s_box(households: list[Household], address: str) -> bool:
    """Whether a tailnet address is another household's Home Assistant. The tailnet is the first household's, trusted
    without a key, but for those, which are on it for this server to reach: told apart by the address their `HA_URL`
    resolves to, so that no setting has to be remembered. Raises OSError when one does not resolve."""
    client = ipaddress.ip_address(address)
    urls = [site.ha_url for household in households[1:] for site in household.sites if site.ha_url]
    return any([client in await _addresses(URL(url).host) for url in urls])


async def site_at_address(sites: list[Site], address: str) -> Optional[Site]:
    """The site whose internet connection a client's public address belongs to, if any."""
    try:
        client = ipaddress.ip_address(address)
    except ValueError:
        return None
    client = getattr(client, "ipv4_mapped", None) or client
    for site in sites:
        if not site.public_host:
            continue
        try:
            homes = await _addresses(site.public_host)
        except OSError:
            continue
        if any(_same_connection(client, home) for home in homes):
            return site
    return None
