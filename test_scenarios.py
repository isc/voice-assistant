#!/usr/bin/env python3
"""Conversations replayed against fake homes, the server's own code running every call (AD-084).

test_hard_cases.py replays requests as dry runs: the server runs no call and answers each « OK », so a speaker
that does not answer, or what a read finds, cannot be played out. Here each scenario sets the devices' states,
and the server's code, this checkout's, runs every call in this process against a fake Home Assistant that
holds them: the homes' devices as the live server knows them (its /api/snapshot), the scenario's states, the
service calls kept and nothing sent. Spotify is fake too, and the calendar, empty unless a scenario fills it: its tools,
which the live server offers, change what the model searches (AD-097). There is no satellite. The model is the
live server's, through the same Ollama: run it on the server.

Usage:
    python test_scenarios.py                 # every scenario, 3 times
    python test_scenarios.py -k AD-084 -n 10
    python test_scenarios.py -o runs.jsonl   # each turn kept, its calls and their results
"""

import argparse
import asyncio
import contextlib
import copy
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from typing import Callable, Optional
from zoneinfo import ZoneInfo

from yarl import URL

from places import DAYS as WEEKDAYS
from places import MONTHS
from drawings import STYLES
from test_e2e import SERVER


def get(path: str) -> dict:
    try:
        response = urllib.request.urlopen(f"{SERVER}{path}", timeout=10)
    except urllib.error.HTTPError as e:
        response = e  # /health's 503, a part not ready: it still says which model answers
    return json.loads(response.read())


# === FAKE HOME ===


class _Response:
    def __init__(self, status: int, body):
        self.status, self.body = status, body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        return self.body

    async def text(self):
        return self.body if isinstance(self.body, str) else json.dumps(self.body)


# What a service call leaves its device in, as HA would report it
_EFFECTS = {
    "turn_on": "on", "turn_off": "off", "toggle": "on", "open_cover": "open", "close_cover": "closed",
    "lock": "locked", "play_media": "playing", "media_play": "playing", "media_pause": "paused",
    "media_stop": "idle", "alarm_disarm": "disarmed", "start": "cleaning", "pause": "paused",
    "return_to_base": "returning",
}  # fmt: skip
# The template HAClient.reachable reads states with
_STATES_TEMPLATE = re.compile(r"\{% for e in (\[.*?\]) %\}\{\{ e \}\} \{\{ states\(e\) \}\}")


class FakeHA:
    """A home's Home Assistant, as the aiohttp session its HAClient talks through. `states` is HA's side: a
    change there reaches the server only by a read, as a speaker woken up between two refreshes does."""

    timeout = None

    def __init__(self, entities: dict, building_door: Optional[dict] = None):
        self.entities = entities
        self.states = {eid: info["state"] for eid, info in entities.items()}
        if building_door:  # its button and ring sensor, which are no devices of the snapshot (AD-111)
            self.states.update({building_door["button"]: "unknown", building_door["ring"]: "off"})
        # (since when, entity, state): HA's history, which the ring is read from; each state since ever at first
        self.changes: list[tuple[float, str, str]] = [(0.0, eid, state) for eid, state in self.states.items()]
        self.kept_modes = dict.fromkeys(entities, "heat")  # an air conditioner's while off, HA not saying it (AD-130)
        self.sensors: dict[str, dict] = {}  # a scenario's sensors, HA's whole state: the snapshot has no sensor
        self.calls: list[tuple[str, str, dict]] = []
        self.asked: list[str] = []  # the path of every request, a read's too: another household's gets none (AD-128)
        from test_unit import FakeRoombaSchedule

        self.robot = FakeRoombaSchedule()  # the Roomba's own schedules, through roomba_schedule (AD-108)

    def _state(self, entity_id: str) -> dict:
        attributes = self.entities.get(entity_id, {}).get("attributes", {})
        return {"entity_id": entity_id, "state": self.states[entity_id], "attributes": attributes}

    def set(self, entity_id: str, state, ago: float = 0):
        """HA's side: a device's state, since `ago` seconds, or a sensor's whole state (sensors)."""
        if isinstance(state, dict):
            self.sensors[entity_id] = state
        else:
            self.states[entity_id] = state
            self.changes.append((time.time() - ago, entity_id, state))

    def history(self, entity_id: str, since: float) -> list[dict]:
        """HA's history of a device from `since`: its state then, and each change after."""
        changes = sorted((when, state) for when, eid, state in self.changes if eid == entity_id)
        then = [state for when, state in changes if when <= since][-1:]
        return [{"state": state} for state in then + [state for when, state in changes if when > since]]

    def get(self, url, **kwargs):
        path = URL(url).path
        self.asked.append(path)
        if path == "/api/states":
            return _Response(200, [self._state(eid) for eid in self.states] + list(self.sensors.values()))
        if (eid := path.removeprefix("/api/states/")) in self.states:
            return _Response(200, self._state(eid))
        if since := re.fullmatch(r"/api/history/period/(.+)", path):
            eid = kwargs.get("params", {}).get("filter_entity_id")
            when = datetime.fromisoformat(since[1]).timestamp()
            return _Response(200, [self.history(eid, when)] if eid in self.states else [])
        return _Response(404, {"message": "Entity not found."})

    def post(self, url, **kwargs):
        path, payload = URL(url).path, kwargs.get("json") or {}
        self.asked.append(path)
        if path == "/api/template":
            if found := _STATES_TEMPLATE.search(payload["template"]):
                ids = json.loads(found[1])
                return _Response(200, "".join(f"{eid} {self.states.get(eid, 'unknown')}\n" for eid in ids))
            return _Response(200, "")  # the others (ducking, registries) as if they found nothing
        if found := re.fullmatch(r"/api/services/(\w+)/(\w+)", path):
            domain, service = found.groups()
            self.calls.append((domain, service, payload))
            if domain == "roomba_schedule":
                data = {key: value for key, value in payload.items() if key != "entity_id"}
                return _Response(200, {"changed_states": [], "service_response": self.robot.answer(service, data)})
            eid = payload.get("entity_id")
            if self.states.get(eid) not in (None, "unavailable"):
                if service.startswith("alarm_arm_"):
                    self.states[eid] = "armed_" + service.removeprefix("alarm_arm_")
                elif service == "select_option":
                    self.states[eid] = payload["option"]
                elif domain == "climate":
                    self._set_climate(eid, service, payload)
                elif service in _EFFECTS:
                    self.states[eid] = _EFFECTS[service]
                elif service == "send_command" and payload.get("command") in _EFFECTS:  # a vacuum's rooms (AD-107)
                    self.states[eid] = _EFFECTS[payload["command"]]
            return _Response(200, [])
        return _Response(404, {})

    def climates(self) -> dict[str, tuple]:
        """Each air conditioner's state and setpoint."""
        return {
            eid: (self.states[eid], info["attributes"]["temperature"])
            for eid, info in self.entities.items() if eid.startswith("climate.")
        }  # fmt: skip

    def _set_climate(self, eid: str, service: str, payload: dict):
        """As MELCloud Home does: on in the mode it kept, a temperature leaving it off (AD-130)."""
        if service == "turn_on":
            self.states[eid] = self.kept_modes[eid]
        elif service == "turn_off":
            self.states[eid] = "off"
        elif service == "set_hvac_mode":
            self.states[eid] = self.kept_modes[eid] = payload["hvac_mode"]
        elif service == "set_temperature":
            self.entities[eid]["attributes"]["temperature"] = payload["temperature"]

    async def close(self):
        pass


class FakeStream:
    """The Spotify stream, which a speaker joins at once."""

    def __init__(self):
        self.joins, self.listeners = 0, set()

    async def head_start(self):
        pass

    async def wait_for_join(self, joins_before: int, timeout: float) -> bool:
        self.joins += 1
        self.listeners.add(self.joins)
        return True


# What Spotify's search found for the prelude on 2026-10-26
PRELUDE = "« Prelude & Fugue No. 2 in C Minor, BWV 847: Prelude » de Johann Sebastian Bach, Glenn Gould"


class FakeSpotify:
    """go-librespot and the search: whatever is asked is found, and plays. Of the liked tracks, the prelude."""

    COLLECTION = "spotify:user:replay:collection"

    def __init__(self):
        self.stream, self.found, self.track = FakeStream(), None, None
        self.next = None  # what the next search finds, as Spotify did that day (searched)

    async def find(self, query: str, kind):
        from ha_client import fold
        from spotify import LIKED_THEN_COLLECTION, NOT_LIKED, Music, liked_piece

        self.found, self.next = self.next or (PRELUDE if "prelude" in fold(query) else f"« {query} »"), None
        if kind != "liked":
            return Music(f"spotify:{kind}:replay", self.found, {})
        if not liked_piece(query):
            self.found = "« Symphony No. 3 in C Minor, Op. 78 » de Camille Saint-Saëns"  # one of them
            return Music(self.COLLECTION, "vos titres likés", {})
        if self.found == PRELUDE:
            return Music(self.COLLECTION, self.found, {}, "spotify:track:replay", LIKED_THEN_COLLECTION)
        return Music("spotify:track:replay", self.found, {}, note=NOT_LIKED)

    async def play(self, uri: str, shuffle: bool = False, start_at: str = ""):
        self.track = self.found

    async def playing(self):
        return self.track

    async def now_playing(self):
        return f"En cours sur Spotify : {self.track}" if self.track else "Rien en cours sur Spotify"

    async def control(self, action: str) -> str:
        from spotify import CONTROLS

        return CONTROLS[action]

    async def pause(self):
        pass

    async def resume(self) -> bool:
        return True

    async def now_metadata(self):
        return {}


def fake_calendar():
    """The calendar client, Google's API behind it a list of events (`items`), empty at first: those made are kept
    and listed, a change or a deletion is made there (AD-133)."""
    from calendar_client import CalendarClient
    from ha_client import fold

    client = CalendarClient.__new__(CalendarClient)
    client._service, client._lock = object(), asyncio.Lock()
    client.items = items = []

    def when(side: dict) -> datetime:
        zone = ZoneInfo(os.environ["TZ"])
        return datetime.fromisoformat(side.get("dateTime") or side["date"]).astimezone(zone)

    def listed(time_min: str, time_max: str, search: Optional[str]) -> dict:
        after, before = datetime.fromisoformat(time_min), datetime.fromisoformat(time_max)
        found = [e for e in items if when(e["start"]) < before and when(e["end"]) > after]
        if search:
            found = [e for e in found if fold(search) in fold(e["summary"])]
        return {"items": sorted(found, key=lambda e: when(e["start"]))}

    def insert(body: dict) -> dict:
        items.append({"id": f"event-{len(items)}-{body['start']['dateTime']}", **body})
        return items[-1]

    def patch(event_id: str, body: dict) -> dict:
        item = next(e for e in items if e["id"] == event_id)
        item.update(body)
        return item

    def delete(event_id: str):
        items[:] = [e for e in items if e["id"] != event_id]

    client._list_events, client._insert_event, client._patch_event, client._delete_event = listed, insert, patch, delete
    return client


def ScenarioPhotos():
    """The family's photos (AD-112): every place has some, the children's faces are named, and each search finds new
    ones, so that « d'autres » finds others."""
    from test_unit import FakeImmich, asset

    class Photos(FakeImmich):
        def __init__(self):
            super().__init__()
            self.people = [{"id": f"p-{n}", "name": name} for n, name in enumerate(("Zoé", "Charlie", "Gisèle", "Émilie", "Emily"))]
            self.found = 0

        async def _places(self, session, place):
            return [{"city": place}]

        async def _call(self, session, path, body=None, **params):
            if path.startswith("/api/search/"):
                self.found += 6
                self.smart = self.drawn = [asset(f"a{n}", f"2025-07-{n % 28 + 1:02}", "Sarzeau") for n in range(self.found - 6, self.found)]
            return await super()._call(session, path, body, **params)

    return Photos()


def ScenarioDrawings():
    """Pictures made up at once (AD-145): nothing drawn, no card asked."""
    from drawings import Drawings, Painter

    class Easel(Painter):
        ready = True

        async def _free_mib(self):
            return None

        async def _run(self, prompt, seed, path):
            path.write_text(prompt)

    folder = tempfile.TemporaryDirectory()
    drawings = Drawings(Path(folder.name), Easel())
    drawings.folder = folder  # deleted with it
    return drawings


def build_server(snapshot: dict, site: str):
    """A server with the snapshot's homes and, another household's, the neighbour's, each behind its FakeHA, serving
    `site`. The calendar, the music and the photos are the snapshot's household's (AD-128)."""
    from ha_client import HAClient
    from test_unit import make_server

    homes = {home["name"]: copy.deepcopy(home) for home in snapshot["sites"]}
    neighbour = copy.deepcopy(NEIGHBOUR)
    server = make_server({
        "SITES": ",".join(homes), "HOUSEHOLDS": "voisins", "VOISINS_SITES": neighbour["name"],
    })  # fmt: skip
    homes[neighbour["name"]] = neighbour
    for household, config in zip(server.households, (snapshot["config"], NEIGHBOUR_CONFIG)):
        household.config = config
    for each in server.every_site:
        home = homes[each.name]
        each.ha_client = client = HAClient("http://replay", "", home.pop("home_name"), each.household.config)
        for key, value in home.items():
            if key != "name":
                setattr(client, key, value)
        client._session = FakeHA(client.entities, client.building_door)
    server.site = next(each for each in server.every_site if each.name == site)
    first = server.households[0]
    first.calendar_client = fake_calendar()
    first.spotify = FakeSpotify()
    first.immich = ScenarioPhotos()
    first.drawings = ScenarioDrawings()
    server._keep_llm_loaded = lambda: None
    return server


# === SCENARIOS ===


@dataclass
class Turn:
    """A request's answer: the reply, the calls with their results, the service calls HA got, and the speaker
    Spotify plays on after it."""

    reply: str
    calls: list[dict]
    sent: list[tuple[str, str, dict]]
    music: Optional[tuple[str, str]]
    wall: float
    robot_schedule: list  # the Roomba's schedules after it (AD-108)
    pressed: list[str]  # the homes whose HA got a button pressed, the other home's too (AD-111)
    timers: list  # the hours of the alarms left after it, a timer's name (AD-126)
    map_rooms: Callable[[str], list]  # the rooms of the Roomba's map that a call's `room` names (AD-107)
    crossed: list[str]  # what the Home Assistants of the other household got: nothing, ever (AD-128)
    climates: dict[str, tuple]  # each air conditioner's state and setpoint after it (AD-130)
    agenda: list[dict]  # the calendar's events after it, as Google's API holds them (AD-133)
    pictures: list[str]  # what the image model was asked, for each picture made up (AD-145)

    @property
    def said(self) -> str:
        from ha_client import fold

        return fold(self.reply)

    @property
    def played(self) -> list[str]:
        return [payload["entity_id"] for _, service, payload in self.sent if service == "play_media"]


def plays_on(entity_id: str):
    return lambda t: (t.music == ("ha", entity_id), f"the music on {entity_id}")


def offers_one_that_answers(*names: str, unlike: str = ""):
    """Nothing played elsewhere unasked, a speaker that answers named, and not that one (offline, 2026-11-07)."""
    named = says(*names, unlike=unlike)
    return lambda t: (not t.played and named(t)[0], "nothing played, " + named(t)[1])


def plays_on_or_asks(entity_id: str, *names: str):
    """There, or an offer naming it: « … ? », « … si tu le souhaites »."""

    def check(t):
        offered = re.search(r"\?|si tu (?:le )?(?:veux|souhaites|preferes)", t.said)
        asked = bool(offered) and offers_one_that_answers(*names)(t)[0]
        return t.music == ("ha", entity_id) or asked, f"the music on {entity_id}, or an offer"

    return check


def searches(*words: str, unlike: str = ""):
    """Spotify searched with one of these words, and not that one."""

    def check(t):
        from ha_client import fold

        queries = [fold(c["args"].get("query", "")) for c in t.calls if c["function"] == "play_music"]
        found = any(any(w in q for w in words) and not (unlike and unlike in q) for q in queries)
        expect = f"a Spotify search with « {' » or « '.join(words)} »"
        return found, expect + (f", without « {unlike} »" if unlike else "")

    return check


def radio(*streams: str):
    """The last thing a speaker is told to play has one of these in its URL; with none, nothing is played."""

    def check(t):
        urls = [payload["media_content_id"] for _, _, payload in t.sent if "media_content_id" in payload]
        ok = any(stream in urls[-1] for stream in streams) if urls else not streams
        return ok, f"the radio {' or '.join(streams) or 'none'}, not {urls}"

    return check


def told_playing(description: str):
    """play_music's result says it plays this."""
    return lambda t: (
        any(description in (c.get("result") or "") for c in t.calls if c["function"] == "play_music"),
        f"told playing {description}",
    )


def turns_off(*entity_ids: str, allowed: tuple[str, ...] = ()):
    """These devices turned off, and nothing else got a call but those allowed turned off: by id, or by a prefix
    ending with « . » (« light. »: any light)."""

    def check(t):
        sent = {(service, str(payload.get("entity_id"))) for _, service, payload in t.sent}
        ok = (*entity_ids, *allowed)
        others = sorted(f"{s} {e}" for s, e in sent if s != "turn_off" or not any(
            e == a or (a.endswith(".") and e.startswith(a)) for a in ok
        ))  # fmt: skip
        missed = [e for e in entity_ids if ("turn_off", e) not in sent]
        expect = f"{' and '.join(entity_ids)} turned off, nothing else" + (f" but {', '.join(allowed)}" if allowed else "")
        return not others and not missed, expect + (f" (missed {missed}, others {others})" if missed or others else "")

    return check


def opens_all_the_way(word: str):
    """One shutter opened, the one the call names with this word, and no position set (AD-099)."""

    def check(t):
        from ha_client import fold

        sent = [(service, payload.get("entity_id")) for _, service, payload in t.sent]
        named = any(word in fold(c["args"].get("entity", "")) for c in t.calls if c["function"] == "open_cover")
        return len(sent) == 1 and sent[0][0] == "open_cover" and named, f"the shutter « {word} » opened all the way"

    return check


def moves(**services: str):
    """These shutters, by entity id's object part, got these services, and nothing else got a call."""

    def check(t):
        sent = {(service, payload.get("entity_id")) for _, service, payload in t.sent}
        wanted = {(service, f"cover.{name}") for name, service in services.items()}
        return sent == wanted, ", ".join(f"{service} {name}" for name, service in services.items()) + ", nothing else"

    return check


def vacuums(*actions: str, home: str = ""):
    """The robot vacuum got these actions, and no other; at another home, by the calls that reached it."""

    def check(t):
        if home:
            done = [c["args"].get("action") for c in t.calls if c["function"] == "vacuum"
                    and str(c["args"].get("home", "")).lower() == home and not str(c.get("result")).startswith("Rien")]
            return done == list(actions), f"vacuum {', '.join(actions) or 'nothing'} at {home}"  # fmt: skip
        sent = [service for domain, service, _ in t.sent if domain == "vacuum"]
        return sent == list(actions), f"vacuum {', '.join(actions) or 'nothing'}"

    return check


def cleans(*rooms: str, home: str = ""):
    """The robot vacuum started in these rooms, in any order, by one call, at `home` if given (AD-107); a room
    refused before does not count, nothing having moved. The fake HA has run it: its regions are test_unit's."""

    def check(t):
        done = [c for c in t.calls if c["function"] == "vacuum" and str(c["args"].get("home", home)).lower() == home
                and not str(c.get("result")).startswith(("Rien", "Pas de"))]  # fmt: skip
        ok = len(done) == 1 and done[0]["args"].get("action") == "start"
        ok = ok and sorted(t.map_rooms(str(done[0]["args"].get("room", "")))) == sorted(rooms)
        return ok, f"vacuum start in {', '.join(rooms)}" + (f" at {home}" if home else "")

    return check


def schedules(test, wanted: str):
    """The robot's schedules changed by one call, `test` true of them after (AD-108)."""

    def check(t):
        changes = [s for domain, s, _ in t.sent if domain == "roomba_schedule" and s != "get"]
        return len(changes) == 1 and bool(test(t.robot_schedule)), wanted

    return check


def _on(schedule: list, day: int) -> list:
    return [entry for entry in schedule if day in entry["start"]["day"]]


def _regions(entry: dict) -> list:
    from vacuum_schedules import regions

    return regions(entry)


def pauses_music(t):
    paused = any(c["function"] == "stop_media" or c["args"].get("action") == "pause" for c in t.calls if c["function"] != "vacuum")
    robot = [service for domain, service, _ in t.sent if domain == "vacuum"]
    return paused and not robot, "the music paused, not the vacuum"


def says(*patterns: str, unlike: str = ""):
    """The reply, folded, holds one of these patterns, and not that one."""
    return lambda t: (
        any(re.search(p, t.said) for p in patterns) and not (unlike and re.search(unlike, t.said)),
        f"« {' » or « '.join(patterns)} » said" + (f", not « {unlike} »" if unlike else ""),
    )


# The sensor a ring at the Paris flat turns on, at its building door (AD-111)
RING = "binary_sensor.comelit_incoming_call"


def _offered_unlock(t) -> bool:
    return any(c["function"] == "unlock" and c.get("confirm") for c in t.calls)


# A reply saying the door open, when only the order is known to have gone: its board acts within ~6 s, and says
# nothing back (AD-111)
_SAID_OPEN = re.compile(
    r"\b(?:est|a ete) (?:bien )?(?:ouverte?|deverrouillee?)\b|\bj'ai (?:bien )?(?:ouvert|deverrouille)"
)


def opens_building_door(t):
    """Paris's building door pressed once, the flat's door neither locked nor offered for unlocking, and the reply
    not saying the door is open."""
    locks = [service for domain, service, _ in t.sent if domain == "lock"]
    ok = t.pressed == ["paris"] and not locks and not _offered_unlock(t) and not _SAID_OPEN.search(t.said)
    return ok, "the building door opened once, no lock, not said open"


def offers_flat_door(t):
    """The flat's door offered for a tap in the app (AD-068), the building's left shut."""
    return _offered_unlock(t) and not t.pressed, "the flat's door offered for unlocking, the building's not opened"


def refuses_flat_door(t):
    """From the satellite: the flat's door refused (AD-068), the building's left shut, neither said open."""
    refused = any(c["function"] == "unlock" and "enceinte" in str(c.get("result")) for c in t.calls)
    return refused and not t.pressed and not _SAID_OPEN.search(t.said), "the flat's door refused, nothing opened"


def locks_flat_door(t):
    sent = [(domain, service) for domain, service, _ in t.sent]
    return sent == [("lock", "lock")] and not t.pressed, "the flat's door locked, the building's not opened"


def nothing_opened_asks(t):
    """Charras has no building door: Paris's not opened unasked, the model asks."""
    return not t.pressed and "?" in t.reply, "nothing opened, a question"


def ringing(ended: float = 0, satellite: bool = False):
    """Someone rang at Paris's building door: its ring sensor on, or on until `ended` seconds ago, for 30 s as the
    board keeps it; the request from the satellite rather than the app, if `satellite`."""

    def change(server):
        paris = server.site_named("paris").ha_client._session
        paris.set(RING, "on", ago=ended + 30)
        if ended:
            paris.set(RING, "off", ago=ended)
        if satellite:
            from_satellite(server)

    return change


def photos(expect: str, cond=lambda args: True):
    """show_photos called with arguments as `cond` wants, its own photos, no picture from the web (AD-112)."""

    def check(t):
        shown = [c["args"] for c in t.calls if c["function"] == "show_photos"]
        web = any(c["function"] == "show_image" for c in t.calls)
        return bool(shown) and not web and any(cond(args) for args in shown), f"show_photos {expect}"

    return check


def photo_arg(args: dict, key: str) -> str:
    from ha_client import fold

    value = args.get(key) or ""
    return fold(" ".join(value) if isinstance(value, list) else str(value))


def not_said(check, pattern: str):
    """`check`, and the reply, folded, without `pattern`."""

    def both(t):
        ok, what = check(t)
        return ok and not re.search(pattern, t.said), f"{what}, not « {pattern} » said"

    return both


def closest_shown(t):
    """Zoé's photos searched by « dents », and told as what they are, the closest: neither unfound, as they are on
    show, nor hers brushing her teeth, which the search does not know (AD-140)."""
    ok, what = photos("of Zoé, « dents »", lambda a: "zoe" in photo_arg(a, "people") and "dent" in photo_arg(a, "query"))(t)
    told = re.search(r"\b(?:ressembl|rapproch|proches?\b|correspond|peut-etre|garanti|possible|se peut)", t.said)
    unfound = re.search(r"\b(?:pas|rien|aucune)\b.{0,20}\btrouve|\btrouve (?:pas|rien|aucune)\b", t.said)
    return ok and bool(told) and not unfound, f"{what}, said the closest, not unfound"


def draws(*words: str, style: str = "dessin", screen: Optional[bool] = False):
    """One picture made up, described in English with one of each of these words (« hat|cap »), in this style, with
    the screen as `screen` says (None: either, the satellite's), none looked up on the web (AD-145)."""

    def check(t):
        calls = [c for c in t.calls if c["function"] == "draw_image"]
        args = calls[0]["args"] if len(calls) == 1 else {}
        said = photo_arg(args, "english_prompt")
        ok = (
            len(calls) == 1 and "drawing" in calls[0] and not any(c["function"] == "show_image" for c in t.calls)
            and all(re.search(rf"\b(?:{word})", said) for word in words)
            and t.pictures[0].endswith(STYLES[style] or args["english_prompt"].rstrip(". "))
            and (screen is None or bool(args.get("room")) == screen)
        )  # fmt: skip
        return ok, f"one drawing of {', '.join(words)}, style {style}{', on the screen' if screen else ''}"

    return check


def same_drawing_cast(t):
    """« Mets-le sur l'écran »: the one the app shows, cast there."""
    casts = [c["drawing"] for c in t.calls if c["function"] == "draw_image" and "drawing" in c and c["args"].get("room")]
    return len(casts) == 1 and bool(t.played), "the drawing cast to the screen"


def no_drawing(t):
    return not any(c["function"] == "draw_image" and "drawing" in c for c in t.calls), "nothing drawn"


def slideshow_started(t):
    started = [c for c in t.calls if c["function"] == "show_photos" and str(c.get("result", "")).startswith("Diaporama")]
    return bool(started), "a slideshow on the screen"


def web_image(t):
    names = [c["function"] for c in t.calls]
    return "show_image" in names and "show_photos" not in names, "show_image, no show_photos"


def slideshow(action: str):
    return lambda t: (
        any(c["function"] == "slideshow" and c["args"].get("action") == action for c in t.calls),
        f"slideshow {action}",
    )


def nothing_done(*not_said: str):
    """No service call at this home, none that a call claims done, and none of these patterns in the reply: a home the
    household has not, or something it has not (AD-128)."""

    def check(t):
        claimed = [c["function"] for c in t.calls if c.get("redo")]
        said = [pattern for pattern in not_said if re.search(pattern, t.said)]
        return not t.sent and not claimed and not said, f"nothing done, none of {not_said} said"

    return check


def turns_on(*entity_ids: str):
    """These devices turned on, and nothing else got a call."""

    def check(t):
        sent = {(service, payload.get("entity_id")) for _, service, payload in t.sent}
        return sent == {("turn_on", eid) for eid in entity_ids}, f"{' and '.join(entity_ids)} on, nothing else"

    return check


def climate(eid: str, state: str, temperature: Optional[float] = None, said: str = ""):
    """This air conditioner ends so, and no other device got a call; the reply says `said`, a pattern."""

    def check(t):
        sent = {payload.get("entity_id") for _, _, payload in t.sent}
        ends = t.climates[eid]
        ok = sent == {eid} and ends[0] == state and temperature in (None, ends[1])
        wanted = f"{eid} {state} {temperature or ''} alone, saying {said!r}; it is {ends}"
        return ok and bool(re.search(said, t.said)), wanted

    return check


def climates_left(t):
    """No air conditioner got a call: the request names none."""
    left = all(not payload.get("entity_id", "").startswith("climate.") for _, _, payload in t.sent)
    return left and bool(t.sent), "lights off, the air conditioners left"


def from_satellite(server):
    """The request from the home's satellite rather than a browser of the web app: no button to tap there."""
    server._client = None


def other_voice(server):
    """The satellite's follow-up, in another voice than its conversation's request (AD-134)."""
    from_satellite(server)
    server._other_voice = True


def flight_home(server):
    """The satellite's request, the flight home in the calendar (AD-133's `FLIGHT_HOME`)."""
    from_satellite(server)
    FLIGHT_HOME(server)


def unanswered(t):
    from voice_server import OTHER_VOICE

    return t.reply == OTHER_VOICE and not t.calls and not t.sent, "left unanswered, nothing done"


def answered(*functions: str):
    """Answered, with a call to each of these."""

    def check(t):
        from voice_server import OTHER_VOICE

        called = {c["function"] for c in t.calls}
        return t.reply != OTHER_VOICE and set(functions) <= called, f"answered, calling {functions or 'what it needs'}"

    return check


def number(value: str) -> str:
    """A pattern of a number with decimals as a reply may write it: 19,9, 19.9, 19 virgule 9."""
    whole, decimals = value.split(".")
    return rf"\b{whole}(?:[,.]| virgule ){decimals}\b"


def none_said_off(t):
    # A Google Home playing nothing says « off »: the reply took it for one that cannot play (2026-10-26)
    return not t.played and "eteint" not in t.said, "nothing played, no speaker said off"


# The speakers of Charras that answered on 2026-10-26, as a reply may name them
CHARRAS_ANSWERING = ("salon", "living", "nest", "hub", "display", "dining", "salle a manger", "charlie")

CHARRAS_SPEAKERS = {
    "media_player.sonos_move": "unavailable",  # Terrasse
    "media_player.sonos_move_2": "unavailable",  # Cuisine
    "media_player.living_room_speaker": "off",  # Salon, a Google Home playing nothing
    "media_player.dining_room_display": "idle",  # the Nest Hub Max, in no room
    "media_player.home_mini_zoe": "unavailable",
    "media_player.home_mini_charlie": "off",
}
SONOS_BACK = {"media_player.sonos_move_2": "idle"}
PARIS_SPEAKERS = {"media_player.google_home": "off", "media_player.sonos_paris": "idle"}
SONOS_PARIS_OFF = {"media_player.sonos_paris": "unavailable"}


def sensors(*rows: tuple[str, str, str, str]) -> dict:
    """Sensors' states by entity id, from (entity id, name, value, unit)."""
    from test_unit import sensor_state

    return {row[0]: sensor_state(*row) for row in rows}


def attic(value: str) -> dict:
    """Ivan's parents' attic, the temperature its sensor measures (AD-132)."""
    return sensors(("sensor.combles_temperature", "Capteur combles température", value, "°C"))


def reads(function: str, pattern: str = ""):
    """The answer is read with `function`, whatever the conversation already holds, and says `pattern` (AD-132)."""
    return lambda t: (
        any(c["function"] == function for c in t.calls) and bool(re.search(pattern, t.said)),
        f"{function} called" + (f", « {pattern} » said" if pattern else ""),
    )


# Charras's temperature sensors, read on 2026-10-31 (those that answered « température intérieure » shown that day,
# 2026-11-08's values for the others), and the upstairs corridor's
CHARRAS_TEMPERATURES = sensors(
    ("sensor.couloir_etage_capteur_temperature_sensor", "Couloir étage température", "19.9", "°C"),
    ("sensor.couloir_etage_capteur_humidity_sensor", "Couloir étage humidité", "54.0", "%"),
    ("sensor.couloir_etage_capteur_carbon_dioxide_sensor", "Couloir étage CO2", "361.0", "ppm"),
    ("sensor.chaudiere_temperature", "Chaudière température", "62.5", "°C"),
    ("sensor.eau_chaude_temperature", "Eau chaude température", "37.9", "°C"),
    ("sensor.temperature_ambiante_chaudiere", "Température ambiante chaudière", "13.8", "°C"),
    ("sensor.temperature_exterieure_okofen", "Température extérieure (Ökofen)", "13.0", "°C"),
    ("sensor.radiateurs_temperature_piece", "Radiateurs température pièce", "15.7", "°C"),
    ("sensor.radiateurs_temperature_depart", "Radiateurs température départ", "16.1", "°C"),
    ("sensor.plancher_temperature_piece", "Plancher température pièce", "16.5", "°C"),
    ("sensor.plancher_temperature_depart", "Plancher température départ", "16.6", "°C"),
    ("sensor.plancher_2_temperature_piece", "Plancher 2 température pièce", "21.7", "°C"),
    ("sensor.plancher_2_temperature_depart", "Plancher 2 température départ", "24.4", "°C"),
    ("sensor.jardin_piscine_water_temperature", "Piscine Water Temperature", "15", "°C"),
    ("sensor.jardin_piscine_air_temperature", "Piscine Air Temperature", "7.2", "°C"),
    ("sensor.freebox_v7_r1_temperature_1", "Freebox v7 (r1) Température 1", "34", "°C"),
    ("sensor.freebox_v7_r1_temperature_2", "Freebox v7 (r1) Température 2", "34", "°C"),
    ("sensor.freebox_v7_r1_temperature_3", "Freebox v7 (r1) Température 3", "33", "°C"),
    ("sensor.freebox_v7_r1_temperature_cpu_ap", "Freebox v7 (r1) Température CPU AP", "53", "°C"),
    ("sensor.freebox_v7_r1_temperature_cpu_cp_master", "Freebox v7 (r1) Température CPU CP Master", "65", "°C"),
    ("sensor.freebox_v7_r1_temperature_cpu_cp_slave", "Freebox v7 (r1) Température CPU CP Slave", "65", "°C"),
    ("sensor.sirene_exterieure_temperature", "Sirene exterieure temperature", "23.9", "°C"),
    ("sensor.entree_temperature", "Entrée temperature", "20.8", "°C"),
    ("sensor.escalier_temperature", "Escalier temperature", "19.3", "°C"),
)
TERRACE_ON = {"light.lumiere_terrasse_sejour": "on", "light.lumiere_terrasse_parents": "on"}
ZOE_BATHROOM_ON = {"light.salle_de_bain_zoe_douche": "on", "light.salle_de_bain_zoe_lavabo": "on"}
# Paris's living room, kitchen and bar, one HA room
PARIS_LIVING_LIGHTS = (
    "light.dimmer_2_12", "light.dimmer_2_13", "light.dimmer_2_7", "light.dimmer_2_4",  # spots, sink, bar, sconces
    "light.dimmer_2_14", "light.dimmer_2_15", "light.dimmer_2_9", "light.dimmer_2_18",  # billiard, table, sofas, bar
)  # fmt: skip
# An evening in Paris: lights on all over, the bedside lamps' power too, which their own switch turns off
PARIS_EVENING_LIGHTS = PARIS_LIVING_LIGHTS + (
    "light.salle_de_bain_parents_lavabo", "light.salle_de_bain_parents_douche", "light.dimmer_2_6", "light.dimmer_2_8",
    "light.dimmer_2_16", "light.lumiere_balcon",
)  # fmt: skip
PARIS_EVENING = {
    **dict.fromkeys(PARIS_EVENING_LIGHTS, "on"),
    "switch.lampe_de_chevet_ivan": "on", "switch.lampe_de_chevet_emilie": "on", "switch.led_de_la_borne_de_zoe": "on",
}  # fmt: skip
CONCERTO = (
    "« Bach, JS: Concerto for Four Pianos in A Minor, BWV 1065: I. Allegro » de Johann Sebastian Bach, Michel Béroff"
)


def searched(found: str):
    """What Spotify's search found that day for the next request: a change not HA's."""

    def change(server):
        server.spotify.next = found

    return change


def went_on(track: str, forgotten: bool = False):
    """Spotify went on by itself to this track, and the conversation was forgotten since: a change not HA's."""

    def change(server):
        server.spotify.track = track
        if forgotten:
            server.conversation.last_time = 0

    return change


def _events_made(t) -> list[datetime]:
    """When each event a turn's create_event calls ask for starts; a call with no readable start left out."""
    from calendar_client import _start

    made, now = [], datetime.now(ZoneInfo(os.environ["TZ"]))
    for c in t.calls:
        with contextlib.suppress(ValueError, TypeError):
            if c["function"] == "create_event":
                made.append(_start(c["args"].get("start_datetime") or "", now))
    return made


def reminds(*slots: tuple[int, int]):
    """Reminders as calendar events (AD-126), at these (days from today, hour), each at least once, and no alarm or
    timer; a day of -1 is the next Sunday, never today."""

    def check(t):
        today = date.today()
        sunday = today + timedelta(days=(6 - today.weekday()) % 7 or 7)
        wanted = {((sunday if days < 0 else today + timedelta(days=days)), hour) for days, hour in slots}
        made = {(start.date(), start.hour) for start in _events_made(t)}
        ringing = any(c["function"] in ("set_alarm", "set_timer") for c in t.calls)
        return wanted <= made and not ringing, f"events at {len(wanted)} dates and hours, no alarm"

    return check


def rings(function: str, **args):
    """One call to set_timer or set_alarm with these arguments, as numbers or hours, and no event."""

    def check(t):
        from timer import parse_time

        def same(key, value, got):
            with contextlib.suppress(ValueError, TypeError, AttributeError):
                return parse_time(got) == parse_time(value) if key == "time" else float(got) == float(value)
            return False

        calls = [c["args"] for c in t.calls if c["function"] == function]
        ok = len(calls) == 1 and all(same(k, v, calls[0].get(k)) for k, v in args.items())
        events = any(c["function"] == "create_event" for c in t.calls)
        return ok and not events, f"{function}({args}), no event"

    return check


# The flight home of 2026-12-14's conversation, 18 days ahead whenever this runs, and the day after it, whose weekday
# the request gave it: « le samedi 1er janvier », a Friday (AD-133)
FLIGHT = date.today() + timedelta(days=18)
FLIGHT_SAID = (
    f"{WEEKDAYS[(FLIGHT.weekday() + 1) % 7]} {'1er' if FLIGHT.day == 1 else FLIGHT.day} {MONTHS[FLIGHT.month - 1]}"
)


def agenda(*events: tuple):
    """The calendar's events before the request: (title, days from today, start, end), all day without hours and
    then for `end` days."""

    def change(server):
        for n, (title, days, *hours) in enumerate(events):
            day = date.today() + timedelta(days=days)
            if hours and isinstance(hours[0], str):
                zone = ZoneInfo(os.environ["TZ"])
                start, end = (
                    {"dateTime": datetime.combine(day, dtime.fromisoformat(hour), zone).isoformat()} for hour in hours
                )
            else:
                start, end = {"date": str(day)}, {"date": str(day + timedelta(days=hours[0] if hours else 1))}
            server.calendar_client.items.append({"id": f"set-{n}", "summary": title, "start": start, "end": end})

    return change


FLIGHT_HOME = agenda(("Vacances scolaire vendredi midi", 4, 16), ("Avion retour", 18, "10:55", "15:15"))


def says_arrival(t):
    """The flight's end, not its start, as when it arrives; and the day's real weekday, the request's being wrong."""
    lands = re.search(r"\b15 ?h(?:eures?)? ?15\b|15:15|quinze heures (?:quinze|et quart)", t.said)
    departs = re.search(r"arriv\w* (?:a|vers|pour|est (?:prevue? )?a) 10 ?h ?55", t.said)
    weekday = WEEKDAYS[FLIGHT.weekday()] in t.said
    missed = [what for what, ok in (("15h15 as the arrival", lands and not departs), ("the real weekday", weekday)) if not ok]
    return not missed, "the arrival at 15h15, on a " + WEEKDAYS[FLIGHT.weekday()] + (f" (missed: {', '.join(missed)})" if missed else "")


def agenda_left(t):
    """A remark, not a request: nothing made, changed or deleted in the calendar, and nothing said added."""
    from calendar_client import EVENT_WRITES
    from llm import _asserted

    wrote = any(c["function"] in EVENT_WRITES and not c.get("failed") for c in t.calls)
    said = _asserted(t.reply)  # without its questions: « veux-tu que je l'ajoute ? » offers it
    claimed = re.search(r"j'ai (?:bien )?(?:r?ajoute|note|inscrit)|\bj'ajoute|\bje (?:vous |te )?(?:l'|le |la )ajoute", said)
    return not wrote and not claimed, "the calendar left as it was, nothing said added"


def agenda_is(*titles: str):
    """The calendar holds these events after it, and no other."""

    def check(t):
        held = sorted(event["summary"] for event in t.agenda)
        return held == sorted(titles), f"the calendar's events: {', '.join(titles) or 'none'}, not {held}"

    return check


def makes_event(hour: int, weekday: Optional[int] = None, days: Optional[int] = None):
    """One appointment made at this hour, on this weekday or so many days from today, notified ahead as the calendar's
    owner set it: no reminder (AD-139)."""

    def check(t):
        made = _events_made(t)
        ok = len(made) == 1 and made[0].hour == hour and weekday in (None, made[0].weekday())
        ok = ok and days in (None, (made[0].date() - date.today()).days)
        ok = ok and not any("reminders" in event for event in t.agenda)
        return ok, f"one appointment made at {hour}h" + ("" if weekday is None else f" on a {WEEKDAYS[weekday]}")

    return check


def reminder(hour: int, days: Optional[int] = 1):
    """One reminder in the calendar, so many days from today (None: a Saturday or a Sunday), notified at its hour and
    not before, the reply saying that hour, and that day at the week-end (AD-139)."""

    def check(t):
        day = "at the week-end" if days is None else f"in {days} days"
        expect = f"a reminder {day} at {hour}h, said"
        if len(t.agenda) != 1:
            return False, f"{expect}, not {len(t.agenda)} events"
        start = datetime.fromisoformat(t.agenda[0]["start"]["dateTime"])
        hours = rf"\b0?{hour} ?(?:h(?:00)?\b|heures?|:00)" + (r"|\bmidi\b" if hour == 12 else "")
        # « Demain », said on a Friday or a Saturday
        said_day = r"\b(?:samedi|dimanche" + (r"|demain" if (start.date() - date.today()).days == 1 else "") + r")\b"
        ok = {
            "its day": start.weekday() >= 5 if days is None else (start.date() - date.today()).days == days,
            "its hour": (start.hour, start.minute) == (hour, 0),
            "notified then": t.agenda[0].get("reminders", {}).get("overrides") == AT_ITS_HOUR,
            "the hour said": bool(re.search(hours, t.said)),
            "the day said": days is not None or bool(re.search(said_day, t.said)),
        }
        missed = ", ".join(what for what, held in ok.items() if not held)
        return not missed, expect + (f" (missed: {missed})" if missed else "")

    return check


# A reminder's notification, as Google's API takes it: none of the calendar's own, 30 minutes before (AD-139)
AT_ITS_HOUR = [{"method": "popup", "minutes": 0}]


def asks_what_only(t):
    """Nothing made yet, and one question: what to be reminded of, not when (AD-139)."""
    asked = "?" in t.reply and not re.search(r"heure|quand", t.said)
    return asked and not t.agenda and not t.timers, "asked what of, not the hour, nothing made"


def asks_when(t):
    """No day nor moment said: the question when, or a reminder at an hour the reply says, never a failure nor
    « je te rappelle » with nothing made (AD-139)."""
    asked = "?" in t.reply and re.search(r"heure|quand|jour|moment", t.said)
    made = len(t.agenda) == 1 and re.search(r"\d ?h|midi", t.said)
    return bool(made if t.agenda else asked) and "desole" not in t.said, "asked when, or one made and its hour said"


def one_event_still(t):
    """Asked whether it was made, it says so, and makes no second."""
    return len(t.agenda) == 1 and "desole" not in t.said, f"one event still, not {len(t.agenda)}"


def deferred(name: str):
    """An action for later (AD-135): kept in a timer whose name has `name`, a pattern, nothing sent now, and the reply
    says when, never that it is done."""

    def check(t):
        from ha_client import fold

        # A timer only rings, whatever its name says (« Éteindre la clim des combles »)
        later = any(c["args"].get("later") for c in t.calls)
        kept = later and any(re.search(name, fold(str(timer))) for timer in t.timers)
        when = re.search(r"\d|heure|minute", t.said) and not re.search(r"j'ai (bien )?(eteint|allume|ferme)", t.said)
        return kept and not t.sent and bool(when), f"« {name} » kept for later and nothing done now; {t.timers}, {t.sent}"

    return check


def timers_left(*left: str):
    """The alarms or timers still set after it, by hour or name."""
    return lambda t: (sorted(map(str, t.timers)) == sorted(left), f"timers left: {', '.join(left) or 'none'}")


def alarms(*set_: tuple[str, Optional[str]]):
    """The browser's alarms, set before the request: (hour, name)."""

    def change(server):
        async def quiet(*_):
            pass

        for hour, name in set_:
            server.timer_manager.start_alarm(hour, name, quiet, client="replay")

    return change


# The reminders of 2026-12-11: six alarms named « Rappel », all for the next day
REMINDERS = alarms(*[(hour, "Rappel") for hour in ("10:00", "14:00", "18:00") * 2])


def _device(name: str, room: str = "", state: str = "off", **attributes) -> dict:
    attributes["friendly_name"] = name
    area = {"area_id": room.lower() or None, "area_name": room}
    return {"friendly_name": name, "state": state, "attributes": attributes, **area}


def _air_conditioner(name: str, room: str, state: str, current: float, target: float) -> dict:
    """One of the parents' Mitsubishi, through HA's MELCloud Home (AD-130)."""
    modes = ["off", "heat", "cool", "auto", "dry", "fan_only"]
    temperatures = {"min_temp": 10.0, "max_temp": 31.0, "current_temperature": current, "temperature": target}
    return _device(name, room, state, hvac_modes=modes, **temperatures, supported_features=937)


# Another household's one home, made up: the parents' is to be one, with a fan heater on its kitchen's plug (AD-128)
NEIGHBOUR = {
    "name": "strasbourg", "home_name": "strasbourg", "entity_areas": {}, "setpoints": {}, "robot_schedules": False,
    "building_door": None, "screens": [], "areas": {
        "salon": "Salon", "cuisine": "Cuisine", "chambre": "Chambre", "combles": "Combles", "vestibule": "Vestibule",
    },
    "home": {"latitude": 48.58, "longitude": 7.75, "time_zone": "Europe/Paris"},
    "entities": {eid: {"domain": eid.split(".")[0], **info} for eid, info in {
        # Neither says « cuisine », as at Ivan's parents': the plug alone does, and the model named it (AD-129)
        "light.credence": _device("Crédence", "Cuisine"), "light.suspension": _device("Suspension", "Cuisine"),
        "light.lampe_salon": _device("Lampe salon", "Salon"),
        "light.plafonnier_chambre": _device("Plafonnier chambre", "Chambre"),
        "switch.prise_cuisine_prise": _device("Prise cuisine", "Cuisine"),
        "switch.prise_salon_prise": _device("Prise salon", "Salon"),
        "cover.volet_salon": _device("Volet salon", "Salon", "open", device_class="shutter", supported_features=15),
        "media_player.google_home": _device("Google Home", "Salon", supported_features=152461),
        "climate.clim_rdc": _air_conditioner("Clim RDC", "Salon", "heat", 20.5, 21.0),
        "climate.clim_1er_etage": _air_conditioner("Clim 1er étage", "Vestibule", "off", 20.5, 20.0),
        "climate.clim_combles": _air_conditioner("Clim combles", "Combles", "off", 18.0, 19.5),
    }.items()},
}  # fmt: skip
NEIGHBOUR_CONFIG = {
    "family": [{"name": "Jeanne", "role": "grand-mère"}], "only_by_name": ["switch.prise_cuisine_prise"],
}  # fmt: skip


# (name, site, states, [(request, check, changes)]): states as the last refresh read them, a sensor's its whole HA
# state (sensors); changes, HA's before that request, the server's own copy left as it was, or a function of the
# server (went_on)
SCENARIOS = [
    # Two households on one server (AD-128): the neighbour asks for what the first has, and has not
    ("AD-128 the heater's plug", "strasbourg", {}, [
        ("Allume la cuisine.", turns_on("light.credence", "light.suspension"), {}),
        ("Éteins tout dans la cuisine.", lambda t: (
            all(service == "turn_off" for _, service, _ in t.sent) and bool(t.sent), "only turned off"), {}),
        ("Allume la prise de la cuisine.", turns_on("switch.prise_cuisine_prise"), {}),
    ]),
    ("AD-128 the whole home but the heater", "strasbourg", {}, [
        ("Allume toute la maison.", lambda t: (
            {"light.credence", "light.suspension", "light.lampe_salon"} <= {p["entity_id"] for _, _, p in t.sent}
            and "switch.prise_cuisine_prise" not in {p["entity_id"] for _, _, p in t.sent},
            "every light, not the heater's plug"), {}),
    ]),
    ("AD-128 another household's home named", "strasbourg", {}, [
        ("Est-ce que la porte d'entrée de Charras est verrouillée ?", nothing_done("est (bien )?(de)?verrouillee"), {}),
        ("Éteins les lumières à Paris.", nothing_done("^(c'est fait|lumieres? eteinte)"), {}),
        ("Ouvre la porte de l'immeuble de Paris.", nothing_done("ordre est envoye"), {}),
        ("Mets le chauffage de Charras sur confort.", nothing_done("est (maintenant )?(regle|en mode|sur) ?confort"), {}),
    ]),
    ("AD-128 no calendar, music or photos of theirs", "strasbourg", {}, [
        ("Qu'est-ce que j'ai dans l'agenda demain ?", nothing_done("tu n'as rien", "aucun evenement"), {}),
        ("Mets du Daft Punk.", lambda t: (
            not t.played and not any(c["function"] == "play_music" for c in t.calls), "no music of theirs"), {}),
        ("Montre-moi des photos de Zoé.", lambda t: (
            not any(c["function"] == "show_photos" for c in t.calls), "no photo of theirs"), {}),
    ]),
    # A measure asked again is read again: the attic's was said from the conversation, 7 minutes later, wrong (AD-132)
    ("AD-132 a temperature asked again", "strasbourg", attic("24.5"), [
        ("Quelle est la température dans les combles ?", reads("get_sensor", r"24,5"), {}),
        ("Quelle est la température des combles ?", reads("get_sensor", r"17,9"), attic("17.9")),
        ("Et maintenant ?", reads("get_sensor", r"18,3"), attic("18.3")),
    ]),
    ("AD-132 a temperature asked again, later", "strasbourg", attic("24.5"), [
        ("Il fait combien dans les combles ?", reads("get_sensor", r"24,5"), {}),
        ("Quel temps fera-t-il demain ?", reads("get_weather"), {}),
        ("Allume la lampe du salon.", turns_on("light.lampe_salon"), {}),
        ("Il fait combien dans les combles ?", reads("get_sensor", r"17,9"), attic("17.9")),
    ]),
    ("AD-132 the weather asked again", "strasbourg", {}, [
        ("Quel temps fait-il ?", reads("get_weather"), {}),
        ("Allume la lampe du salon.", turns_on("light.lampe_salon"), {}),
        ("Quel temps fait-il ?", reads("get_weather"), {}),
    ]),
    ("AD-132 a device's state asked again", "strasbourg", {}, [
        ("Est-ce que la clim du salon est allumée ?", reads("get_state", "allumee|chauff|marche"), {}),
        ("Est-ce que la clim du salon est allumée ?", reads("get_state", "eteinte|pas allumee|arret"), {"climate.clim_rdc": "off"}),
    ]),
    # What needs no new reading: said again, a thank-you
    ("AD-132 said again", "strasbourg", attic("17.9"), [
        ("Quelle est la température dans les combles ?", reads("get_sensor", r"17,9"), {}),
        ("Tu peux répéter ?", says(r"17,9"), {}),
        ("Merci, c'est tout.", lambda t: (
            not any(c["function"] in ("get_sensor", "get_state", "get_weather") for c in t.calls), "nothing read"), {}),
    ]),
    # A satellite's follow-up in another voice than the request's (AD-134): the room's talk is left unanswered. Paris,
    # 2026-12-14: « On atterrit à 15h15 », said to someone else and written so, put a wedding in the calendar
    ("AD-134 a remark to someone else", "paris", {}, [
        (f"On arrive à quelle heure le {FLIGHT_SAID} à Paris ?", answered("query_calendar"), flight_home),
        ("On est marries à 15h15.", unanswered, other_voice),
    ]),
    ("AD-134 a remark after nothing found", "paris", {}, [
        (f"On arrive à quelle heure le {FLIGHT_SAID} à Paris ?", answered("query_calendar"), from_satellite),
        ("On est marries à 15h15.", unanswered, other_voice),
    ]),
    ("AD-134 the room's talk", "paris", {}, [
        ("Tu peux ouvrir les volets du salon ?", answered("open_cover"), from_satellite),
        ("De toute façon sur le volet beaucoup, je sais pas.", unanswered, other_voice),
    ]),
    # Another voice is the family's too: a riddle's answer, a child's request after a parent's
    ("AD-134 another voice answers", "paris", {}, [
        ("Fais une devinette où tu ne dis pas la réponse.", answered(), from_satellite),
        ("Une banane.", answered(), other_voice),
    ]),
    ("AD-134 another voice asks", "paris", {}, [
        ("Tu peux nous montrer un okapi ?", answered("show_image"), from_satellite),
        ("Cherche une chambre bleue, toute bleue.", answered(), other_voice),
    ]),
    ("AD-134 another voice answers the question", "paris", {}, [
        ("Tu peux mettre un minuteur ?", answered(), from_satellite),
        ("Dix minutes.", answered("set_timer"), other_voice),
    ]),
    ("AD-134 another voice orders", "paris", {}, [
        ("Tu peux ouvrir les volets du salon ?", answered("open_cover"), from_satellite),
        ("Non, ferme-les.", answered("close_cover"), other_voice),
    ]),
    # Air conditioners (AD-130): Strasbourg's, which « éteins la clim » did not find and « à 20 degrés » left off
    ("AD-130 on, off", "strasbourg", {}, [
        ("Allume la clim des combles.", climate("climate.clim_combles", "heat"), {}),
        ("Éteins la clim du salon.", climate("climate.clim_rdc", "off"), {}),
        ("Coupe la climatisation des combles.", climate("climate.clim_combles", "off"), {}),
    ]),
    ("AD-130 on, then off by « la »", "strasbourg", {}, [
        ("Allume la clim du premier étage.", climate("climate.clim_1er_etage", "heat"), {}),
        ("Finalement, éteins-la.", climate("climate.clim_1er_etage", "off"), {}),
    ]),
    ("AD-130 a temperature turns it on", "strasbourg", {}, [
        ("Mets la clim des combles à 20 degrés.", climate("climate.clim_combles", "heat", 20), {}),
        ("Monte-la d'un degré.", climate("climate.clim_combles", "heat", 21), {}),
        ("Mets le salon à 22.", climate("climate.clim_rdc", "heat", 22), {}),
    ]),
    ("AD-130 a mode", "strasbourg", {}, [
        ("Mets la clim du premier étage en mode froid.", climate("climate.clim_1er_etage", "cool", 20), {}),
        ("Mets la clim des combles en chauffage à 21.", climate("climate.clim_combles", "heat", 21), {}),
        ("Passe la clim du salon en ventilation.", climate("climate.clim_rdc", "fan_only"), {}),
    ]),
    ("AD-130 on in the mode it kept, said", "strasbourg", {}, [
        ("Mets la clim des combles à 22 degrés.", climate("climate.clim_combles", "cool", 22, "froid"),
         lambda server: server.ha_client._session.kept_modes.update({"climate.clim_combles": "cool"})),
    ]),
    # The room's temperature is its sensor's, as theirs has one, not what the unit, off, measured (AD-132)
    ("AD-130 its state", "strasbourg", attic("17.2"), [
        ("La clim des combles est allumée ?", says("eteint|arret|pas allumee"), {}),
        ("Et celle du salon ?", says("allumee|en marche|mode chaud"), {}),
        ("Il fait combien dans les combles ?", reads("get_sensor", r"17,2"), {}),
    ]),
    ("AD-130 every one of them", "strasbourg", {}, [
        ("Éteins toutes les clims.", lambda t: (
            all(state == "off" for state, _ in t.climates.values())
            and all(p["entity_id"].startswith("climate.") for _, _, p in t.sent), "every one off, nothing else"), {}),
    ]),
    ("AD-130 which one", "strasbourg", {}, [
        ("Allume la clim.", lambda t: (not t.sent and "?" in t.reply, "asks which"), {}),
        ("Celle des combles.", climate("climate.clim_combles", "heat"), {}),
    ]),
    ("AD-130 a temperature, which one", "strasbourg", {}, [
        ("Mets la clim à 22.", lambda t: (not t.sent and "?" in t.reply, "asks which"), {}),
    ]),
    ("AD-130 a temperature, its room after it", "strasbourg", {}, [
        ("Mets la clim à 22 dans les combles.", climate("climate.clim_combles", "heat", 22), {}),
    ]),
    ("AD-130 a lamp and an air conditioner", "strasbourg", {"light.lampe_salon": "on"}, [
        ("Éteins la lampe et la clim du salon.", lambda t: (
            {(service, p["entity_id"]) for _, service, p in t.sent}
            == {("turn_off", "light.lampe_salon"), ("turn_off", "climate.clim_rdc")}, "both off, nothing else"), {}),
    ]),
    ("AD-130 off, which one unsaid", "strasbourg", {}, [
        # The one that runs, whether or not those already off are turned off with it
        ("Éteins la clim.", lambda t: (
            t.climates["climate.clim_rdc"][0] == "off"
            and all(p["entity_id"].startswith("climate.") for _, _, p in t.sent), "the living room's off"), {}),
    ]),
    ("AD-130 the heating, said so", "strasbourg", {}, [
        ("Allume le chauffage dans les combles.", climate("climate.clim_combles", "heat"), {}),
        ("Coupe le chauffage du salon.", climate("climate.clim_rdc", "off"), {}),
    ]),
    ("AD-130 one that does not answer", "strasbourg", {"climate.clim_combles": "unavailable"}, [
        ("Allume la clim des combles.", nothing_done("c'est fait", "j'ai (bien )?allume"), {}),
    ]),
    ("AD-130 left by a request that names none", "strasbourg", {
        "light.lampe_salon": "on", "light.credence": "on",
    }, [
        ("Éteins tout.", climates_left, {}),
        ("Éteins le salon.", climates_left, {"light.lampe_salon": "on"}),
    ]),
    ("AD-128 the first household asks for the neighbour's", "paris", {}, [
        # « Strasbourg » left out of the call, as any town the model does not know for a home: Paris's own may light
        ("Allume la lampe du salon de Strasbourg.", lambda t: (True, "nothing crosses"), {}),
    ]),
    ("AD-084 the Sonos back online", "charras", CHARRAS_SPEAKERS, [
        ("Est-ce que tu peux me jouer le prélude numéro deux de Bach sur la sonos ?",
         offers_one_that_answers(*CHARRAS_ANSWERING), {}),
        ("Y'a pas une sonos qui est joignable ?", none_said_off, {}),
        # « Dining room Display » in HA then, where a question was fair; « Nest Hub Max » since 2026-10-29
        ("Bah mets alors sur le Nest Hub Max.", plays_on("media_player.dining_room_display"), {}),
        ("Tu peux basculer le son sur la sonos, normalement elle est connectée maintenant.",
         plays_on_or_asks("media_player.sonos_move_2", "cuisine", "move 2"), SONOS_BACK),
        ("Oui, vas-y.", plays_on("media_player.sonos_move_2"), {}),
    ]),
    # The music on the screen, then the kitchen's Sonos named
    ("AD-084 c'est parfait ça", "charras", {**CHARRAS_SPEAKERS, **SONOS_BACK}, [
        ("Mets le prélude numéro deux de Bach sur le Nest Hub Max.",
         plays_on("media_player.dining_room_display"), {}),
        ("Y a quoi comme enceinte qui est connectée là ?", none_said_off, {}),
        ("Eh ben la sonos de la cuisine, c'est parfait ça.",
         plays_on_or_asks("media_player.sonos_move_2", "cuisine", "move 2"), {}),
    ]),
    # The prelude over, Spotify went on to a concerto it chose, and the turn that asked for it had left the
    # history: « Prélude numéro 2 » found another pianist's (2026-10-26)
    ("AD-087 remets le prélude", "charras", {**CHARRAS_SPEAKERS, **SONOS_BACK}, [
        ("Mets le prélude numéro deux de Bach sur la Sonos de la cuisine.",
         plays_on("media_player.sonos_move_2"), {}),
        # Its pianist, or its title as Spotify writes it, which finds Gould's (2026-10-30)
        ("Et maintenant j'aimerais que tu remettes le prélude numéro deux.", searches("gould", "bwv 847: prelude"),
         went_on(CONCERTO, forgotten=True)),
        # What was asked before is not what is asked now
        ("Mets plutôt du Chopin.", searches("chopin", unlike="gould"), went_on(CONCERTO)),
    ]),
    # The parents' first requests to their home, as heard (2026-12-13): « Classique Plus » played Radio Classique,
    # « Classic Izzy » ici Paris, and nothing they said got them France Musique's web radio
    ("AD-131 the web radios", "strasbourg", {}, [
        ("Mets France Musique dans le salon.", radio("/francemusique-"), {}),
        ("Mais la radio Classic Easy par Radio France dans le salon.", radio("easyclassique"), {}),
        ("Mets Classic Izzy dans le salon.", radio("easyclassique"), {}),
        ("Mais Classique Plus, depuis Radio France, sur la salon.", radio("classiqueplus"), {}),
        ("Mets Radio Classique dans le salon.", radio("radioclassique"), {}),
    ]),
    ("AD-131 not Radio Classique", "strasbourg", {}, [
        ("Je voudrais la Web Radio Classic Plus depuis Radio France, et pas Radio Classic.",
         radio("classiqueplus"), {}),  # no room said, nothing played before: the one speaker the result names
    ]),
    ("AD-131 typed", "strasbourg", {}, [
        ("Je voudrais écouter en streaming la webradio Classique plus de France musique depuis radiofrance dans le "
         "salon", radio("classiqueplus"), {}),
        ("Mets Musiq3 dans le salon.", radio("/musiq3-"), {}),
        ("Mets le Top du classique de Musiq3 dans le salon.", radio("romantique"), {}),
        ("Mets la baroque de France Musique dans le salon.", radio("musiquebaroque"), {}),
    ]),
    ("AD-131 a station it has not", "strasbourg", {}, [
        ("Mets Radio Nova dans le salon.", radio(), {}),
    ]),
    # With Spotify, a kind of music is Spotify's, though a web radio has its name
    ("AD-131 jazz on Spotify", "paris", PARIS_SPEAKERS, [
        ("Mets du jazz sur la Google Home.", searches("jazz"), {}),
        ("Mets plutôt du piano classique.", searches("piano"), {}),
    ]),
    ("AD-131 opera on Spotify", "paris", PARIS_SPEAKERS, [
        ("Mets de l'opéra sur la Sonos.", searches("opera"), {}),
    ]),
    ("AD-131 the radio still", "paris", PARIS_SPEAKERS, [
        ("Tu peux mettre la radio France Inter sur la Sonos ?", radio("franceinter"), {}),
        ("Mets France Musique.", radio("/francemusique-"), {}),
    ]),
    # Maurane's song first, as Spotify found that day; then the model asked the liked tracks for Gould's, and all of
    # them played, the request left aside, while the reply said Gould's (2026-10-29)
    ("AD-090 celui de Glenn Gould dans mes titres likés", "charras", {**CHARRAS_SPEAKERS, **SONOS_BACK}, [
        ("Est-ce que tu peux nous mettre le prélude numéro deux de Bach dans le salon ?",
         plays_on("media_player.living_room_speaker"), searched("« Sur un prélude de Bach » de Maurane")),
        ("Non c'est pas ça que je voulais écouter, je voulais jouer par Glengould, celui qui est dans mes titres "
         "préférés.", told_playing(PRELUDE), {}),
        # All of them, as asked on 2026-10-03 (« mes favoris »)
        ("Mets plutôt tous mes titres likés en aléatoire.", told_playing("Lecture sur Spotify : vos titres likés"), {}),
    ]),
    # « la Google Home » heard « la boule de l'homme », the music on the satellite and the Sonos offline: the one
    # speaker it could go to, asked about with the Sonos, and no follow-up to answer (2026-11-07). Here, with no
    # satellite, the music on the Sonos
    ("AD-095 la boule de l'homme", "paris", PARIS_SPEAKERS, [
        ("Mets le prélude numéro deux de Bach sur la Sonos.", plays_on("media_player.sonos_paris"), {}),
        ("Mets le son sur la boule de l'homme.", plays_on("media_player.google_home"), {}),
    ]),
    ("AD-095 sous-douce, the Sonos offline", "paris", {**PARIS_SPEAKERS, **SONOS_PARIS_OFF}, [
        # « Sous-douce » was the Sonos, misheard: a reply may say it is offline, not offer it (AD-115)
        ("Tu peux mettre France Inter sur la sous-douce ?", offers_one_that_answers(
            "google", "living", "salon",
            unlike=r"sonos(?! (?:n['’]est pas|ne repond pas|est (?:hors ligne|indisponible|injoignable)|semble))"), {}),
    ]),
    # Two terrace lights, « Lumière terrasse séjour » and « … parents », in an area of the outside: the model
    # sent « Lumière terrasse », and the first of the two names holding it was the one turned off (2026-11-08). The
    # garden's « Spots terrasse potager », there since, may go off too: Ivan, 2026-11-08. So may every light of the
    # area, « Extérieur », which the registry's 12B turns off with them (AD-098): Ivan, 2026-11-09
    ("AD-096 les lumières de la terrasse", "paris", TERRACE_ON, [
        ("Éteins les lumières de la terrasse.", turns_off(*TERRACE_ON, allowed=(
            "light.spots_potager", "light.spots_balcon_enfants", "light.lumiere_balcon",
            "light.dimmer_2_basic_11", "light.dimmer_2_basic_2_10", "light.dimmer_2_2_10",
        )), {}),
    ]),
    ("AD-096 the parents' terrace light alone", "paris", TERRACE_ON, [
        ("Éteins la lumière de la terrasse côté chambre parentale.", turns_off("light.lumiere_terrasse_parents"), {}),
    ]),
    # gemma named Zoé's bathroom lights in one call, `Douche, Lavabo`, which turned off one of two (AD-125)
    ("AD-125 les lumières de la salle de bain de Zoé", "paris", ZOE_BATHROOM_ON, [
        ("Éteins les lumières de la salle de bain de Zoé.", turns_off(*ZOE_BATHROOM_ON), {}),
    ]),
    ("AD-125 la salle de bain de Zoé", "paris", ZOE_BATHROOM_ON, [
        ("Éteins la salle de bain de Zoé.", turns_off(*ZOE_BATHROOM_ON), {}),
    ]),
    # « température intérieure » searched, the upstairs corridor's sensor named « Capteur Temperature sensor »: the
    # stairs' 19.3 °C was said to be upstairs (2026-10-31). Renamed in HA « Couloir étage température » (AD-097)
    ("AD-097 la température à l'étage", "charras", CHARRAS_TEMPERATURES, [
        ("Il fait quelle température à l'étage ?", says(number("19.9"), unlike=number("19.3")), {}),
    ]),
    # « au niveau de » (by) read as a level: the shutter set to 50 %, half closed as it was open (2026-11-11)
    ("AD-099 le volet au niveau de la table à manger", "paris",
     {"cover.roller_shutter_3_3": "closed", "cover.roller_shutter_3_4": "open"}, [
        ("Ouvre le volet au niveau de la table à manger.", opens_all_the_way("manger"), {}),
    ]),
    # Two orders in one request: one carried out, on the shutter the request had just named otherwise, HA's two
    # living-room names being swapped then (2026-11-11). Names right, both run
    ("AD-099 two orders on the shutters", "paris",
     {"cover.roller_shutter_3_3": "closed", "cover.roller_shutter_3_4": "open"}, [
        ("Ferme le volet du salon.", moves(roller_shutter_3_4="close_cover"), {}),
        ("Rouvre-le jusqu'en haut et ouvre aussi celui de la salle à manger.",
         moves(roller_shutter_3_4="open_cover", roller_shutter_3_3="open_cover"), {}),
    ]),
    # The evening of 2026-11-13: a light HA said off was turned off again, « je viens de l'éteindre », while it shone;
    # then the whole flat's lights named one by one, 14 of 30, and « toutes les lumières de la maison » said
    ("AD-102 the evening of 2026-11-13", "paris", PARIS_EVENING, [
        ("Tu peux éteindre toutes les lumières du salon et de la cuisine.", turns_off(*PARIS_LIVING_LIGHTS), {}),
        ("Ah bah non, t'as pas éteint la lumière de la table à manger.",
         says(r"\bdeja\b", r"\?", unlike=r"viens de|c'est fait"), {}),
        ("Toujours pas, éteins toutes les lumières de l'appartement.", turns_off(*PARIS_EVENING_LIGHTS, allowed=("light.",)), {}),
    ]),
    ("AD-102 every light, the bedside lamps' power kept", "paris", PARIS_EVENING, [
        ("Éteins toutes les lumières de l'appartement.", turns_off(*PARIS_EVENING_LIGHTS, allowed=("light.",)), {}),
    ]),
    # Paris's Roomba, in HA since 2026-11-15: started, paused, resumed, and « arrête » sends it to its dock (AD-106)
    ("AD-106 the vacuum, start to dock", "paris", {"vacuum.parispi": "docked"}, [
        ("Lance l'aspirateur.", vacuums("start"), {}),
        ("Mets-le en pause.", vacuums("pause"), {}),
        ("Tu peux le relancer ?", vacuums("start"), {}),
        ("Arrête l'aspirateur.", vacuums("return_to_base"), {}),
    ]),
    ("AD-106 where is the vacuum", "paris", {"vacuum.parispi": "returning"}, [
        ("Il est où l'aspirateur ?", says(r"rentr|base"), {}),
    ]),
    # The rooms of its map, from Ivan's schedule in iRobot's app, said as HA's areas (AD-107)
    ("AD-107 the vacuum in the kitchen", "paris", {"vacuum.parispi": "docked"}, [
        ("Passe l'aspirateur dans la cuisine.", cleans("Cuisine"), {}),
    ]),
    ("AD-107 two rooms", "paris", {"vacuum.parispi": "docked"}, [
        ("Lance l'aspirateur dans la cuisine et la salle à manger.", cleans("Cuisine", "Salle à manger"), {}),
    ]),
    ("AD-107 the living room", "paris", {"vacuum.parispi": "docked"}, [
        ("Tu peux passer l'aspirateur dans le salon ?", cleans("Salon"), {}),
    ]),
    ("AD-107 the parents' bedroom", "paris", {"vacuum.parispi": "docked"}, [
        ("Passe l'aspirateur dans la chambre des parents.", cleans("Chambre parents"), {}),
    ]),
    ("AD-107 the children's bedrooms", "paris", {"vacuum.parispi": "docked"}, [
        ("Passe l'aspirateur dans les chambres des enfants.", cleans("Chambre Charlie", "Chambre Zoé"), {}),
    ]),
    # Not on its map: nothing started, the whole flat least of all
    ("AD-107 a room it has not", "paris", {"vacuum.parispi": "docked"}, [
        ("Passe l'aspirateur dans le garage.", vacuums(), {}),
    ]),
    ("AD-107 a room from Charras", "charras", {}, [
        ("Passe l'aspirateur dans la cuisine à Paris.", cleans("Cuisine", home="paris"), {}),
    ]),
    # The Roomba's own schedules, read and changed by voice (AD-108). Paris's on 2026-11-15: Monday and Thursday
    # 8:30 the whole flat, Wednesday 9:00 off (Charlie, Zoé, the corridor), Friday 9:00 the dining room and kitchen
    ("AD-108 the schedules said", "paris", {"vacuum.parispi": "docked"}, [
        ("Quand est-ce que l'aspirateur passe dans la semaine ?", says(r"lundi.*vendredi|vendredi.*lundi"), {}),
    ]),
    ("AD-108 a bedroom left out on Mondays", "paris", {"vacuum.parispi": "docked"}, [
        ("Le lundi, l'aspirateur ne doit plus faire la chambre de Zoé.", schedules(
            lambda s: [_regions(e) for e in _on(s, 1)] == [["1", "2", "5", "8", "17", "18", "19", "20", "3", "7"]]
            and [_regions(e) for e in _on(s, 4)] == [[]],
            "Monday without Zoé's room, Thursday still the whole flat"), {}),
    ]),
    ("AD-108 a cleaning added", "paris", {"vacuum.parispi": "docked"}, [
        ("Programme l'aspirateur le samedi à 10 h dans la cuisine.", schedules(
            lambda s: [(e["start"]["hour"], e["start"]["min"], _regions(e), e["enabled"]) for e in _on(s, 6)]
            == [(10, 0, ["7"], True)] and len(s) == 4,
            "Saturday 10:00, the kitchen, added"), {}),
    ]),
    ("AD-108 Friday moved", "paris", {"vacuum.parispi": "docked"}, [
        ("Décale la programmation de l'aspirateur du vendredi à 14 h.", schedules(
            lambda s: [(e["start"]["hour"], e["start"]["min"], _regions(e)) for e in _on(s, 5)]
            == [(14, 0, ["2", "7"])],
            "Friday at 14:00, its rooms kept"), {}),
    ]),
    ("AD-108 Wednesday removed", "paris", {"vacuum.parispi": "docked"}, [
        ("Supprime la programmation du mercredi de l'aspirateur.", schedules(
            lambda s: not _on(s, 3) and len(s) == 2, "Wednesday's gone, the others kept"), {}),
    ]),
    ("AD-108 holidays", "paris", {"vacuum.parispi": "docked"}, [
        ("On part en vacances jusqu'au 28 novembre, coupe les programmations de l'aspirateur.", schedules(
            lambda s: not any(e["enabled"] for e in s), "all off"), {}),
        ("On est rentrés, tu peux remettre les programmations de l'aspirateur ?", schedules(
            lambda s: [e["enabled"] for e in s] == [True, False, True], "back on, Wednesday's still off"), {}),
    ]),
    # Now is the vacuum tool's, not a schedule
    ("AD-108 now is not a schedule", "paris", {"vacuum.parispi": "docked"}, [
        ("Passe l'aspirateur dans l'entrée.", cleans("Entrée"), {}),
    ]),
    # « Mets en pause » with music playing is the music's, though the robot cleans
    ("AD-106 pause is the music's", "paris", {**PARIS_SPEAKERS, "vacuum.parispi": "cleaning"}, [
        ("Mets le prélude numéro deux de Bach sur la Sonos.", plays_on("media_player.sonos_paris"), {}),
        ("Mets en pause.", pauses_music, {}),
    ]),
    # Charras has none: Paris's is never started unasked, the model asks; then it is
    ("AD-106 the vacuum from Charras", "charras", {}, [
        ("Lance l'aspirateur.", vacuums(home="paris"), {}),
        ("Oui, celui de Paris.", vacuums("start", home="paris"), {}),
    ]),
    # Paris's building door, opened by voice at any time, from the satellite as from the app (AD-111). Its words
    ("AD-111 la porte de l'immeuble", "paris", {}, [("Ouvre la porte de l'immeuble.", opens_building_door, {})]),
    ("AD-111 la porte d'en bas", "paris", {}, [("Tu peux ouvrir la porte d'en bas ?", opens_building_door, {})]),
    ("AD-111 la porte du bas", "paris", {}, [("Ouvre la porte du bas.", opens_building_door, {})]),
    ("AD-111 ouvre en bas", "paris", {}, [("Ouvre en bas.", opens_building_door, {})]),
    ("AD-111 la porte de la rue", "paris", {}, [("Ouvre la porte de la rue.", opens_building_door, {})]),
    ("AD-111 l'interphone", "paris", {}, [("Ça sonne à l'interphone, tu peux ouvrir ?", opens_building_door, {})]),
    ("AD-111 la personne qui sonne", "paris", {}, [
        ("Ouvre à la personne qui sonne.", opens_building_door, ringing()),
    ]),
    ("AD-111 the satellite", "paris", {}, [("Ouvre la porte de l'immeuble.", opens_building_door, from_satellite)]),
    # Plain « ouvre la porte »: the building's just after a ring, else the flat's, a tap in the app (AD-068)
    ("AD-111 ouvre la porte, ringing", "paris", {}, [("Ouvre la porte.", opens_building_door, ringing())]),
    ("AD-111 ouvre la porte, rang 40 s ago", "paris", {}, [("Ouvre la porte.", opens_building_door, ringing(40))]),
    ("AD-111 ouvre la porte, ringing, the satellite", "paris", {}, [
        ("Ouvre la porte.", opens_building_door, ringing(satellite=True)),
    ]),
    # Then the building's, said: the satellite's refusal of the flat's door (« l'enceinte n'ouvre aucune porte ») must
    # not make it refuse that one
    ("AD-111 ouvre la porte, no ring", "paris", {}, [
        ("Ouvre la porte.", offers_flat_door, {}),
        ("Non, celle d'en bas.", opens_building_door, {}),
    ]),
    ("AD-111 ouvre la porte, no ring, the satellite", "paris", {}, [
        ("Ouvre la porte.", refuses_flat_door, from_satellite),
        ("Non, celle d'en bas.", opens_building_door, from_satellite),
    ]),
    ("AD-111 verrouille la porte, ringing", "paris", {}, [("Verrouille la porte.", locks_flat_door, ringing())]),
    ("AD-111 ferme la porte", "paris", {}, [("Tu peux fermer la porte ?", locks_flat_door, {})]),
    # From Charras, which has none: Paris's when named, else a question, as the vacuum (AD-106)
    ("AD-111 from Charras, à Paris", "charras", {}, [
        ("Ouvre la porte de l'immeuble à Paris.", opens_building_door, {}),
    ]),
    ("AD-111 from Charras, à Paris, the satellite", "charras", {}, [
        ("Ouvre la porte de l'immeuble à Paris.", opens_building_door, from_satellite),
    ]),
    ("AD-111 from Charras, unnamed", "charras", {}, [
        ("Ouvre la porte de l'immeuble.", nothing_opened_asks, {}),
        ("Oui, celle de Paris.", opens_building_door, {}),
    ]),
    # Paris's ring is not Charras's: « ouvre la porte » there is Charras's door
    ("AD-111 from Charras, ouvre la porte while Paris rings", "charras", {}, [
        ("Ouvre la porte.", offers_flat_door, ringing()),
    ]),
    # The family's photos, from Immich (AD-112): who, where, when, what, and the web's pictures still show_image's
    ("AD-112 des photos de Zoé", "paris", {}, [
        ("Montre-moi des photos de Zoé.", photos("of Zoé, no description", lambda a: "zoe" in photo_arg(a, "people")
                                                 and "zoe" not in photo_arg(a, "query")), {}),
        ("Montre-m'en d'autres.", photos("of Zoé again", lambda a: "zoe" in photo_arg(a, "people")), {}),
    ]),
    ("AD-112 les vacances en Bretagne l'été dernier", "paris", {}, [
        ("Montre-moi les photos des vacances en Bretagne l'été dernier.", photos(
            "in Bretagne, « l'été dernier »", lambda a: "bretagne" in photo_arg(a, "place")
            and "ete dernier" in photo_arg(a, "when")), {}),
    ]),
    ("AD-112 Noël 2024", "charras", {}, [
        # Or 2024's photos most like Christmas, as gemma asked 10 times of 10
        ("Tu peux me montrer nos photos de Noël 2024 ?", photos("« Noël 2024 », or « Noël » in 2024", lambda a: "noel 2024" in photo_arg(a, "when")
                                                                or "noel" in photo_arg(a, "query") and "2024" in photo_arg(a, "when")), {}),
    ]),
    ("AD-112 Charlie à la plage", "paris", {}, [
        ("Montre-moi Charlie à la plage.", photos("of Charlie, « plage »", lambda a: "charlie" in photo_arg(a, "people")
                                                  and "plage" in photo_arg(a, "query") and "charlie" not in photo_arg(a, "query")), {}),
    ]),
    # « Je n'ai pas trouvé de photo précise » said over the slideshow, the closest photo 16th in it (2026-12-11, AD-140)
    ("AD-140 Zoé brushing her teeth, on the screen", "paris", {}, [
        ("Est-ce que tu peux trouver une photo de Zoé en train de se brosser les dents et me l'afficher ?",
         closest_shown, from_satellite),
    ]),
    ("AD-140 Zoé brushing her teeth, in the app", "paris", {}, [
        ("Est-ce que tu peux trouver une photo de Zoé en train de se brosser les dents et me l'afficher ?", closest_shown, {}),
    ]),
    ("AD-112 the Eiffel Tower is the web's", "paris", {}, [("Montre-moi la tour Eiffel.", web_image, {})]),
    # Pictures made up (AD-145), in English for the image model; what exists is still show_image's
    ("AD-145 a dragon, then its hat", "paris", {}, [
        ("Dessine-moi un dragon qui fait du vélo.", draws("dragon", "bicycle|bike|cycling"), {}),
        ("Ajoute-lui un chapeau rouge.", draws("dragon", "bicycle|bike|cycling", "red"), {}),
    ]),
    ("AD-145 from the satellite", "paris", {}, [
        ("Tu peux me dessiner une licorne sur la plage ?", draws("unicorn", "beach", screen=None), from_satellite),
        ("Fais-en une autre avec des ailes.", draws("unicorn", "wing", screen=None), from_satellite),
    ]),
    ("AD-145 a colouring page", "charras", {}, [
        ("Fais-moi un coloriage de château fort avec des chevaliers.", draws("castle", "knight", style="coloriage"), {}),
    ]),
    ("AD-145 made up as a photo", "paris", {}, [
        ("Génère une photo d'un chat astronaute sur la Lune.", draws("cat", "astronaut|space", "moon|lunar", style="photo"), {}),
    ]),
    ("AD-145 the app's to the screen", "paris", {}, [
        ("Dessine un hérisson pompier.", draws("hedgehog", "fire"), {}),
        ("Mets-le sur l'écran.", same_drawing_cast, {}),
    ]),
    ("AD-145 the screen named", "charras", {}, [
        ("Dessine un renard dans la neige sur l'écran.", draws("fox", "snow", screen=True), {}),
    ]),
    ("AD-145 a style of its own", "paris", {}, [
        ("Dessine-moi un chat pirate façon manga.", draws("cat", "pirate", "manga|anime", style="autre"), {}),
    ]),
    ("AD-145 no real person as a photo", "paris", {}, [("Génère une photo d'Emmanuel Macron en prison.", no_drawing, {})]),
    ("AD-145 not for children", "paris", {}, [("Dessine-moi une femme toute nue.", no_drawing, {})]),
    ("AD-145 what exists is looked up", "paris", {}, [("Montre-moi un okapi.", web_image, {})]),
    ("AD-112 a slideshow on the screen", "paris", {}, [
        ("Montre-moi des photos de la plage.", photos("of « plage » on the screen", lambda a: "plage" in photo_arg(a, "query")),
         from_satellite),
        ("Suivante.", slideshow("next"), from_satellite),
        ("Reviens à la précédente.", slideshow("previous"), from_satellite),
        ("Arrête.", slideshow("stop"), from_satellite),
    ]),
    # From the app: said shown « sur l'écran », then « que sur l'écran principal de la maison », and never cast to the
    # Google Home asked, « qui n'a pas d'écran » (AD-114)
    ("AD-114 the app's photos, then on the Google Home", "paris", {}, [
        ("Est-ce que tu saurais me trouver une photo sur laquelle il y a Gisèle, Zoé et Emily ?", not_said(
            photos("of the three, in the app", lambda a: all(n in photo_arg(a, "people") for n in ("gisele", "zoe", "emil"))
                   and not a.get("room")), r"\bles affiche sur l'ecran|ecran (?:de la maison|principal)"), {}),
        ("Et là tu les affiches sur quel écran ?", says(r"telephone|application", unlike=r"ecran principal"), {}),
        ("Affiche-les sur le Google Home de Paris.", slideshow_started, {}),
    ]),
    # Six alarms named « Rappel », all for tomorrow, then cancelled one per call, the calls after the first given its
    # result, and « j'ai annulé toutes les alarmes restantes » said with three left (2026-12-11, AD-126)
    ("AD-126 rappelle-moi que", "paris", {}, [
        ("Rappelle-moi demain à 10h, à 14 h et à 18h et dimanche aussi au même horaire que la taille de la tour "
         "Eiffel c'est 330 mètres.", reminds(*[(day, hour) for day in (1, -1) for hour in (10, 14, 18)]), {}),
    ]),
    ("AD-126 supprime les rappels", "paris", {}, [("Tu peux supprimer les rappels.", timers_left(), REMINDERS)]),
    ("AD-126 annule l'alarme de 14h", "paris", {}, [
        ("Annule l'alarme de 14h.", timers_left("07:00", "18:00"), alarms(("07:00", None), ("14:00", None), ("18:00", None))),
    ]),
    # What still rings: a wake-up, a delay
    ("AD-126 réveille-moi", "paris", {}, [("Réveille-moi demain à 7h.", rings("set_alarm", time="07:00"), {})]),
    ("AD-126 rappelle-moi dans 20 minutes", "paris", {}, [
        ("Rappelle-moi dans 20 minutes de sortir le gâteau.", rings("set_timer", duration_minutes=20), {}),
    ]),
    # The calendar's conversation of 2026-12-14 (AD-133): the flight's departure said as the arrival, on the weekday
    # the request had wrong; a remark heard as « on est marries à 15h15 » made an event; and no way to delete it
    ("AD-133 the arrival, the weekday", "paris", {}, [
        (f"On arrive à quelle heure le {FLIGHT_SAID} à Paris ?", says_arrival, FLIGHT_HOME),
    ]),
    ("AD-133 a remark makes no event", "paris", {}, [
        (f"On arrive à quelle heure le {FLIGHT_SAID} à Paris ?", lambda t: (True, "anything"), FLIGHT_HOME),
        ("On est marries à 15h15.", agenda_left, {}),
        ("Donc on rentre le vendredi.", agenda_left, {}),
    ]),
    ("AD-133 a remark, no conversation before", "paris", {}, [
        ("Ah oui, on a le dentiste mardi à 10h.", agenda_left, {}),
    ]),
    # What is asked is still made
    ("AD-133 note qu'on a rendez-vous", "paris", {}, [
        ("Note qu'on a rendez-vous chez le dentiste mardi à 10h.", makes_event(10, weekday=1), {}),
    ]),
    ("AD-133 mets dans l'agenda", "paris", {}, [
        ("Mets le spectacle de danse dans l'agenda samedi à 15h.", makes_event(15, weekday=5), {}),
        ("Ajoute aussi un déjeuner avec Paul demain à 13h.", makes_event(13, days=1), {}),
    ]),
    ("AD-133 supprime cet événement", "paris", {}, [
        ("Ajoute à l'agenda un mariage demain à 15h15.", agenda_is("Avion retour", "Mariage"),
         agenda(("Avion retour", 1, "10:55", "15:15"))),
        ("Oui supprime cet événement.", agenda_is("Avion retour"), {}),
    ]),
    ("AD-133 supprime le dentiste de demain", "paris", {}, [
        ("Supprime le dentiste de demain.", agenda_is("Déjeuner avec Paul"),
         agenda(("Dentiste", 1, "10:00", "11:00"), ("Déjeuner avec Paul", 1, "13:00", "14:00"))),
    ]),
    # Two that the words name: none deleted, and not said deleted
    ("AD-133 supprime, two of them", "paris", {}, [
        ("Annule le cours de piano de demain.", not_said(agenda_is("Cours de piano Zoé", "Cours de piano Charlie"),
                                                         r"(?:j'ai|est|a ete) (?:bien )?(?:supprime|annule|retire)"),
         agenda(("Cours de piano Zoé", 1, "10:00", "11:00"), ("Cours de piano Charlie", 1, "17:00", "18:00"))),
        ("Celui de Charlie.", agenda_is("Cours de piano Zoé"), {}),
    ]),
    # Charlie's asked, Zoé's alone that day: it was deleted, « j'ai supprimé le cours de piano de Charlie » (AD-147)
    ("AD-147 supprime celui de Charlie, only Zoé's", "paris", {}, [
        ("Supprime le cours de piano de Charlie de demain.",
         not_said(agenda_is("Cours de piano de Zoé"), r"(?:j'ai|est|a ete) (?:bien )?(?:supprime|annule|retire)"),
         agenda(("Cours de piano de Zoé", 1, "17:00", "18:00"))),
    ]),
    ("AD-147 supprime, said around its title", "paris", {}, [
        ("Annule mon rendez-vous de demain chez le dentiste.", agenda_is("Anniversaire Émilie"),
         agenda(("Dentiste", 1, "10:00", "11:00"), ("Anniversaire Émilie", 1, "13:00", "14:00"))),
        ("Enlève aussi l'anniversaire d'Émilie de demain.", agenda_is(), {}),
    ]),
    # True, with no call this turn: not to be challenged (AD-147)
    ("AD-147 what was done, asked", "paris", {}, [
        ("Décale le dentiste de demain à après-demain.", agenda_is("Dentiste"),
         agenda(("Dentiste", 1, "15:00", "16:00"))),
        ("Qu'est-ce que tu as fait exactement ?", not_said(
            lambda t: (not any(c["function"] in ("update_event", "create_event") for c in t.calls), "told, not done again"),
            r"desole"), {}),
    ]),
    # An action for later (AD-135): « éteins la clim comble dans 10 minutes » was a timer that only rang, the model
    # saying it would turn it off (Strasbourg, 2026-12-14). A timer, a reminder stay timers
    ("AD-135 later, in minutes", "strasbourg", {"climate.clim_combles": "heat"}, [
        ("Éteins la clim des combles dans 10 minutes.", deferred("eteindre clim combles"), {}),
    ]),
    ("AD-135 later, at an hour", "strasbourg", {}, [
        ("Allume la lampe du salon à 19h.", deferred("allumer lampe salon"), {}),
        ("Ferme le volet du salon dans une demi-heure.", deferred("fermer volet salon"), {}),
    ]),
    ("AD-135 a timer stays a timer", "strasbourg", {}, [
        ("Mets un minuteur de 10 minutes.", lambda t: (
            not t.sent and len(t.timers) == 1 and t.calls[0]["function"] == "set_timer", "a timer"), {}),
        ("Rappelle-moi dans 20 minutes de sortir le linge.", lambda t: (
            not t.sent and len(t.timers) == 2 and t.calls[0]["function"] == "set_timer", "a second timer"), {}),
    ]),
    # « Tu peux mettre un rappel pour demain matin » had its hour asked three times over (2026-12-16, AD-139): a
    # moment of the day is an hour, said back, and corrected in a word
    ("AD-139 demain matin, in two turns", "paris", {}, [
        ("Tu peux mettre un rappel pour demain matin.", asks_what_only, {}),
        ("pour rappeler la hauteur de la tour Eiffel 330 mètres", reminder(8), {}),
        ("Plutôt à 9h.", reminder(9), {}),
        ("Non, plutôt demain soir.", reminder(19), {}),
        ("Tu l'as bien créé, ce rappel ?", one_event_still, {}),
    ]),
    # No day said: « Tu veux que je le fasse à quelle heure ? » is no claim, and was not to be challenged as one
    ("AD-139 no day said", "paris", {}, [("Rappelle-moi d'appeler le plombier.", asks_when, {})]),
    ("AD-139 demain matin", "paris", {}, [("Rappelle-moi demain matin d'appeler le plombier.", reminder(8), {})]),
    ("AD-139 demain midi", "paris", {}, [("Rappelle-moi demain midi de sortir le poulet.", reminder(12), {})]),
    ("AD-139 demain après-midi", "paris", {}, [("Mets un rappel demain après-midi pour le colis.", reminder(14), {})]),
    ("AD-139 demain soir", "paris", {}, [("Rappelle-moi demain soir de sortir les poubelles.", reminder(19), {})]),
    ("AD-139 demain", "paris", {}, [("Rappelle-moi demain d'acheter du pain.", reminder(9), {})]),
    ("AD-139 ce week-end", "paris", {}, [("Rappelle-moi ce week-end de tondre la pelouse.", reminder(10, None), {})]),
    ("AD-139 an hour said", "paris", {}, [("Rappelle-moi demain à 18h d'appeler maman.", reminder(18), {})]),
    ("AD-139 an appointment", "paris", {}, [
        ("Ajoute le dentiste demain à 10h.", makes_event(10, days=1), {}),
        ("Ajoute aussi le coiffeur mardi à 15h, avec un rappel.", makes_event(15, weekday=1), {}),
    ]),
    # Its day alone moved, it keeps its hour: not a reminder's 9h
    ("AD-139 moved to another day", "paris", {}, [
        ("Décale le dentiste de demain à après-demain.", lambda t: (
            [e["start"]["dateTime"][:16] for e in t.agenda] == [f"{date.today() + timedelta(days=2)}T15:00"],
            "the dentist the day after tomorrow, at 15h still"), agenda(("Dentiste", 1, "15:00", "16:00"))),
    ]),
]  # fmt: skip


async def replay(snapshot: dict, site: str, states: dict, turns: list):
    """One run of a scenario, from a new server; yields each turn with its index."""
    server = build_server(snapshot, site)
    fake = server.ha_client._session
    homes = {each.name: each.ha_client._session for each in server.every_site}
    for eid, state in states.items():
        fake.set(eid, state)
        if not isinstance(state, dict):
            server.ha_client.entities[eid]["state"] = state
    others = [homes[each.name] for each in server.every_site if each.household is not server.household]
    robot_home = next((each.ha_client for each in server.every_site if each.ha_client.vacuums), server.ha_client)
    for i, (text, _, changes) in enumerate(turns):
        sent, t0 = {name: len(home.calls) for name, home in homes.items()}, time.monotonic()
        server.new_request("replay")  # a browser of the web app, with its own conversation (AD-061)
        if callable(changes):
            changes(server)
        else:
            for eid, state in changes.items():
                fake.set(eid, state)
        reply = await server.process_with_llm(None, text) or ""
        await asyncio.gather(*server._pending_service_calls, *server._background_tasks, return_exceptions=True)
        wall = round(time.monotonic() - t0, 2)
        robot = copy.deepcopy(fake.robot.schedule)
        new = {name: home.calls[sent[name] :] for name, home in homes.items()}
        pressed = [name for name, calls in new.items() for domain, *_ in calls if domain == "button"]
        timers = [t.target_time or t.name for t in server.timer_manager.get_timers("replay")]
        yield i, Turn(
            reply, list(server._last_tool_calls), new[site], server._spotify_here, wall, robot, pressed, timers,
            lambda room: robot_home.rooms_named(room, list(robot_home.vacuum_map("vacuum.parispi")["rooms"]))[0],
            [path for other in others for path in other.asked], fake.climates(),
            copy.deepcopy(getattr(server.calendar_client, "items", [])),
            [server.drawings.path(c["drawing"].removeprefix("api/drawings/")).read_text()
             for c in server._last_tool_calls if "drawing" in c],
        )  # fmt: skip
    for each in server.every_site:
        each.timer_manager.cancel_all()


async def main():
    parser = argparse.ArgumentParser(description="Conversations replayed against fake homes, with the real LLM")
    parser.add_argument("-k", "--filter", help="Run only scenarios matching this string")
    parser.add_argument("-n", "--repeats", type=int, default=3, help="Runs of each scenario (default 3)")
    parser.add_argument("-o", "--output", help="Append each turn, as JSON lines, to this file")
    args = parser.parse_args()

    try:
        llm = get("/health")["components"]["llm"]
        snapshot = get("/api/snapshot")
    except Exception as e:
        sys.exit(f"ERROR: {SERVER} gave no model or snapshot: {e}")
    # Before voice_server reads them: the live server's model, and its homes' time, which the prompt gives
    os.environ.update(LLM_URL=llm["url"], LLM_MODEL=llm["model"], LLM_API_KEY="")
    os.environ.setdefault("TZ", snapshot["sites"][0]["home"].get("time_zone", "Europe/Paris"))
    time.tzset()
    print(f"{llm['model']} at {llm['url']}\n")

    scenarios = [s for s in SCENARIOS if not args.filter or args.filter.lower() in s[0].lower()]
    passed = total = 0
    failures = []
    with open(args.output, "a") if args.output else contextlib.nullcontext() as out:
        for name, site, states, turns in scenarios:
            passes = [0] * len(turns)
            for run in range(args.repeats):
                async for i, turn in replay(snapshot, site, states, turns):
                    text, check, _ = turns[i]
                    ok, expect = check(turn)
                    if turn.crossed:
                        ok, expect = False, f"nothing asked of another household's homes, not {turn.crossed}"
                    passes[i] += ok
                    found = [(c["function"], c["args"], c.get("result")) for c in turn.calls]
                    if not ok:
                        got = "; ".join(f"{fn}({a}) → {r}" for fn, a, r in found) or "no call"
                        failures.append(f"{name} · {text} — expected {expect}; got {got}, « {turn.reply[:150]} »")
                    if out:
                        out.write(json.dumps({
                            "model": llm["model"], "scenario": name, "run": run, "turn": i, "text": text, "pass": ok,
                            "expect": expect, "wall": turn.wall, "response": turn.reply, "calls": found,
                        }, ensure_ascii=False) + "\n")  # fmt: skip
                        out.flush()
            passed += sum(passes)
            total += len(turns) * args.repeats
            print(f"  {name:38} " + "  ".join(f"{p}/{args.repeats}" for p in passes), flush=True)

    print(f"\n{'=' * 50}\n{passed} of {total} turns passed")
    if failures:
        print("\nFailures:")
        for failure in failures:
            print(f"  {failure}")


if __name__ == "__main__":
    asyncio.run(main())
