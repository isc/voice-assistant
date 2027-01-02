#!/usr/bin/env python3
"""Unit tests for deterministic Python logic (no server, no LLM, no HA).

Tests entity resolution, room groups, normalize, text tool call parser,
and build_response. Uses a fake entity registry loaded in-memory.

Usage:
    python test_unit.py
    python test_unit.py -v
    python test_unit.py -k normalize
"""

import asyncio
import contextlib
import contextvars
import copy
import json
import logging
import os
import re
import socket
import sys
import tempfile
import time
import unittest
import wave
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import aiohttp
import numpy as np
from aioesphomeapi import (
    MediaPlayerCommand,
    VoiceAssistantConfigurationResponse,
    VoiceAssistantEventType,
    VoiceAssistantTimerEventType,
    VoiceAssistantWakeWord,
)
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from opening_hours import ParserError

from ha_client import (
    LOCAL_CONFIG,
    fold,
    HAClient,
    asks_every_room,
    asks_heating_on,
    asks_whole_house,
    cover_all_the_way,
    cover_kind,
    normalize,
    without_home,
)
from calendar_client import days_ahead, names_a_day
import drawings
from drawings import Drawings, Painter
from images import Picture, is_about
import photos
from photos import Immich, Photo, Slideshow, period, summary
import llm
from llm import claims_change, claims_completed_action, get_tool_definitions
from places import week
from recordings import Recordings
from review.collect import NOISE, interactions, of_reviewed, reviewed
import review.nightly as nightly
from review.nightly import UNSTABLE, compare, failure, new_turns, scores_of
import sites
from sites import load_households, site_at_address
from vad import APP_QUIET_LEVEL, FOLLOW_UP_SKIP, FRAME_BYTES, SpeechEnd, level, quiet_speech
import voiceprint
from web_ui import (
    KEY_COOKIE, access_control, cross_site_guard, from_this_machine, is_trusted_client, setup_routes
)

# ---------------------------------------------------------------------------
# Fixture: fake entity registry (mirrors a typical HA setup)
# ---------------------------------------------------------------------------

FAKE_ENTITIES = {
    "light.appliques_salon": {
        "friendly_name": "Appliques salon",
        "domain": "light",
        "state": "off",
        "attributes": {},
        "area_id": "living_room",
        "area_name": "Living Room",
    },
    "light.spots_cuisine": {
        "friendly_name": "Spots cuisine",
        "domain": "light",
        "state": "on",
        "attributes": {"brightness": 255},
        "area_id": "living_room",
        "area_name": "Living Room",
    },
    "light.plafonnier_charlie": {
        "friendly_name": "Plafonnier",
        "domain": "light",
        "state": "off",
        "attributes": {},
        "area_id": "chambre_charlie",
        "area_name": "Chambre Charlie",
    },
    "light.plafonnier_invites": {
        "friendly_name": "Plafonnier",
        "domain": "light",
        "state": "on",
        "attributes": {"brightness": 128},
        "area_id": "chambre_invites",
        "area_name": "Chambre invités",
    },
    "light.plafonnier_zoe": {
        "friendly_name": "Plafonnier",
        "domain": "light",
        "state": "off",
        "attributes": {},
        "area_id": "chambre_zoe",
        "area_name": "Chambre Zoé",
    },
    "cover.volet_charlie": {
        "friendly_name": "Volet",
        "domain": "cover",
        "state": "open",
        "attributes": {},
        "area_id": "chambre_charlie",
        "area_name": "Chambre Charlie",
    },
    "cover.volet_invites": {
        "friendly_name": "Volet",
        "domain": "cover",
        "state": "closed",
        "attributes": {},
        "area_id": "chambre_invites",
        "area_name": "Chambre invités",
    },
    "cover.volet_zoe": {
        "friendly_name": "Volet",
        "domain": "cover",
        "state": "open",
        "attributes": {},
        "area_id": "chambre_zoe",
        "area_name": "Chambre Zoé",
    },
    "cover.volet_parents": {
        "friendly_name": "Volet",
        "domain": "cover",
        "state": "open",
        "attributes": {},
        "area_id": "chambre_parents",
        "area_name": "Chambre parents",
    },
    "climate.thermostat_salon": {
        "friendly_name": "Thermostat salon",
        "domain": "climate",
        "state": "heat",
        "attributes": {"temperature": 20},
        "area_id": "living_room",
        "area_name": "Living Room",
    },
}


def make_server(env=None):
    """A VoiceAssistantServer with its sites and nothing started (no models, HA or satellite)."""
    from voice_server import VoiceAssistantServer

    server = VoiceAssistantServer.__new__(VoiceAssistantServer)
    server.households = load_households(env or {})
    server.site = server.every_site[0]
    server.devices = {}
    server.device_media_keys = {}
    server.device_media_states = {}
    server._wait_phrases = {}
    server._played_at = {}
    server._playing = set()
    server._followup_by = {}
    server.device_restart_keys = {}
    server._satellite_restarted = {}
    server._pending_service_calls = set()
    server._spotify_at = None
    server._background_tasks = set()
    server._offers = {}
    server._satellite_up = defaultdict(asyncio.Event)
    server.warm_llm = MagicMock()  # no LLM to warm; deleted for the real one
    server.voiceprints = MagicMock(embed=MagicMock(return_value=None))  # no model: no voice is told (AD-134)
    server.painter = Painter(gpu="")  # no card to draw on (AD-145)
    for household in server.households:
        household.drawings = Drawings(household.directory / "drawings", server.painter)
    return server


async def app_client(test: unittest.IsolatedAsyncioTestCase, server, phone: bool = True) -> TestClient:
    """The web app's routes, asked by a phone; else from this machine, as a development session's curl (AD-100):
    TestClient's requests all come from loopback."""
    if phone:
        test.enterContext(patch("web_ui.from_this_machine", return_value=False))
    app = web.Application()
    setup_routes(app, server)
    client = TestClient(TestServer(app))
    await client.start_server()
    test.addAsyncCleanup(client.close)
    return client


def make_client() -> HAClient:
    """Create an HAClient with fake entities (no HA connection)."""
    client = HAClient.__new__(HAClient)
    client.base_url = "http://fake"
    client.token = "fake"
    client.home_name = ""
    client.config = LOCAL_CONFIG
    client.entities = dict(FAKE_ENTITIES)
    client.entity_areas = {}
    client.areas = {
        "living_room": "Living Room",
        "chambre_charlie": "Chambre Charlie",
        "chambre_invites": "Chambre invités",
        "chambre_zoe": "Chambre Zoé",
        "chambre_parents": "Chambre parents",
    }
    client.home = {}
    client.screens = []
    client.setpoints = {}
    client.hidden = set()
    client.robot_schedules = False
    client.building_door = None
    client._session = None
    return client


def make_screen_client() -> HAClient:
    """make_client's home, with a Nest Hub for its screen."""
    client = make_client()
    client.entities["media_player.google_home"] = {
        "friendly_name": "Google Home", "domain": "media_player", "state": "idle",
        "attributes": {}, "area_id": "living_room", "area_name": "Living Room",
    }  # fmt: skip
    client.screens = ["media_player.google_home"]
    client.call_service = AsyncMock(return_value="ok")
    return client


# ---------------------------------------------------------------------------
# Tests: normalize
# ---------------------------------------------------------------------------


class TestToolResult(unittest.TestCase):
    """A result some words of which are the model's alone: a str to the model, its other words to the app (AD-120)."""

    def test_read_whole_shown_without(self):
        from ha_client import ToolResult

        result = ToolResult("Fait. Ne dis pas X", "Fait")
        self.assertEqual(result, "Fait. Ne dis pas X")
        added = result + " (Paris)"
        self.assertEqual((added, added.shown), ("Fait. Ne dis pas X (Paris)", "Fait (Paris)"))
        # Where a result goes: the log's JSON, the history's copies and cuts
        self.assertEqual(json.loads(json.dumps({"result": result})), {"result": "Fait. Ne dis pas X"})
        self.assertEqual(copy.deepcopy(result).shown, "Fait")
        self.assertEqual(result[:4], "Fait")


class TestNormalize(unittest.TestCase):
    def test_lowercase_and_accents(self):
        self.assertEqual(normalize("Étagère"), "etagere")

    def test_strips_stopwords(self):
        self.assertEqual(normalize("la lumière du salon"), "lumiere salon")

    def test_apostrophe_not_stripped(self):
        # normalize splits on spaces only, so l' is kept attached
        # This is acceptable because fuzzy matching still works
        self.assertEqual(normalize("l'entrée"), "l'entree")

    def test_empty(self):
        self.assertEqual(normalize(""), "")


# ---------------------------------------------------------------------------
# Tests: resolve_entity (single entity fuzzy match)
# ---------------------------------------------------------------------------


class TestWithoutHome(unittest.TestCase):
    def test_the_home_name_left_out(self):
        self.assertEqual(without_home("Sonos Paris", "paris"), "Sonos")
        self.assertEqual(without_home("Sonos Paris Loudness", "paris"), "Sonos Loudness")
        self.assertEqual(without_home("Paris", "paris"), "Paris")  # nothing would be left
        self.assertEqual(without_home("Sonos Paris", ""), "Sonos Paris")  # a single, unnamed site
        self.assertEqual(without_home("Lampe Parisienne", "paris"), "Lampe Parisienne")

    def test_the_former_name_still_finds_it(self):
        client = make_client()
        client.entities["media_player.sonos_paris"] = {
            "friendly_name": "Sonos", "domain": "media_player", "area_name": "", "area_id": None, "attributes": {}
        }  # fmt: skip
        self.assertEqual(
            client.resolve_entity("Sonos Paris", domain_hints=["media_player"]), "media_player.sonos_paris"
        )


class TestResolveEntity(unittest.TestCase):
    def setUp(self):
        self.client = make_client()

    def test_exact_match(self):
        eid = self.client.resolve_entity("Appliques salon")
        self.assertEqual(eid, "light.appliques_salon")

    def test_match_with_room(self):
        eid = self.client.resolve_entity("Plafonnier", room="Chambre invités")
        self.assertEqual(eid, "light.plafonnier_invites")

    def test_same_name_different_rooms(self):
        eid1 = self.client.resolve_entity("Plafonnier", room="Chambre Charlie")
        eid2 = self.client.resolve_entity("Plafonnier", room="Chambre invités")
        self.assertEqual(eid1, "light.plafonnier_charlie")
        self.assertEqual(eid2, "light.plafonnier_invites")
        self.assertNotEqual(eid1, eid2)

    def test_fuzzy_match(self):
        eid = self.client.resolve_entity("Spot cuisine")
        self.assertEqual(eid, "light.spots_cuisine")

    def test_no_match(self):
        eid = self.client.resolve_entity("Grille-pain")
        self.assertIsNone(eid)

    def test_fallback_without_room(self):
        # Non-existent room → falls back to global search
        eid = self.client.resolve_entity("Appliques salon", room="Garage")
        self.assertEqual(eid, "light.appliques_salon")

    def test_domain_hint_filters(self):
        eid = self.client.resolve_entity("Volet", room="Chambre Charlie", domain_hints=["cover"])
        self.assertEqual(eid, "cover.volet_charlie")

    def test_exact_name_of_a_device_in_no_room(self):
        # 2026-10-26 18:16: get_state({'entity': 'Home mini Charlie', 'room': 'Chambre de Charlie'}) was
        # « non trouvé », the speaker being in no room in HA
        self.client.entities["media_player.home_mini_charlie"] = {
            "friendly_name": "Home mini Charlie", "domain": "media_player", "area_name": "", "attributes": {}
        }  # fmt: skip
        for hints in (None, ["media_player"]):
            eid = self.client.resolve_entity("Home mini Charlie", room="Chambre Charlie", domain_hints=hints)
            self.assertEqual(eid, "media_player.home_mini_charlie")
        # Only by its exact name: a room's generic speaker is still not one placed nowhere
        self.assertIsNone(self.client.resolve_entity("Home mini", room="Chambre Charlie", domain_hints=["media_player"]))


# ---------------------------------------------------------------------------
# Tests: resolve_all_entities (groups, generic names, multi-entity)
# ---------------------------------------------------------------------------


class TestResolveAllEntities(unittest.TestCase):
    # Room groups come from the gitignored config.local.json: the tests bring their own,
    # over the fake areas, so that they pass on any machine. The whole house needs none.
    ROOM_GROUPS = {"enfants": ["Chambre Charlie", "Chambre Zoé"]}

    def setUp(self):
        self.client = make_client()
        groups = patch.dict("ha_client.LOCAL_CONFIG", {"room_groups": self.ROOM_GROUPS})
        groups.start()
        self.addCleanup(groups.stop)

    def test_room_group_enfants(self):
        eids = self.client.resolve_all_entities("volet", room="enfants", domain_hints=["cover"])
        self.assertIn("cover.volet_charlie", eids)
        self.assertIn("cover.volet_zoe", eids)
        self.assertNotIn("cover.volet_invites", eids)

    def add(self, entity_id, name, area_id="", attributes=None):
        self.client.entities[entity_id] = {
            "friendly_name": name,
            "domain": entity_id.split(".")[0],
            "state": "off",
            "attributes": attributes or {},
            "area_id": area_id or None,
            "area_name": self.client.areas.get(area_id, ""),
        }

    TURN_OFF = ["light", "switch", "media_player"]

    def test_unknown_room_found_in_a_device_name(self):
        """Paris names some lights after their room instead of placing them in one."""
        self.add("light.couloir", "Couloir")
        self.assertEqual(
            self.client.resolve_all_entities("lumière", room="couloir", domain_hints=self.TURN_OFF), ["light.couloir"]
        )

    def test_lights_holding_the_name_are_all_meant(self):
        """« Les lumières de la terrasse » came as « Lumière terrasse », and only the first went off (AD-096)."""
        self.client.areas["exterieur"] = "Extérieur"
        self.add("light.terrasse_sejour", "Lumière terrasse séjour", "exterieur")
        self.add("light.terrasse_parents", "Lumière terrasse parents", "exterieur")
        self.add("light.balcon", "Lumière balcon", "exterieur")
        both = ["light.terrasse_sejour", "light.terrasse_parents"]
        for name, room in (("Lumière terrasse", "Extérieur"), ("Lumière terrasse", None), ("lumières", "terrasse")):
            with self.subTest(name=name, room=room):
                self.assertCountEqual(self.client.resolve_all_entities(name, room=room, domain_hints=self.TURN_OFF), both)
        # The one named, and a name all its own, stay that one
        for name, eid in (("Lumière terrasse parents", "light.terrasse_parents"), ("Lumière balcon", "light.balcon")):
            with self.subTest(name=name):
                self.assertEqual(
                    self.client.resolve_all_entities(name, room="Extérieur", domain_hints=self.TURN_OFF), [eid]
                )

    def test_names_joined_in_one_are_each_meant(self):
        """« Les lumières de la salle de bain de Zoé » came as `Douche, Lavabo`, and one light of two went off (AD-125)."""
        for area, room in (("sdb_zoe", "Salle de bain Zoé"), ("sdb_invites", "Salle de bain invités")):
            self.client.areas[area] = room
            self.add(f"light.{area}_douche", "Douche", area)
            self.add(f"light.{area}_lavabo", "Lavabo", area)
        douche, lavabo = "light.sdb_zoe_douche", "light.sdb_zoe_lavabo"

        def resolve(name, room="Salle de bain Zoé"):
            return self.client.resolve_all_entities(name, room=room, domain_hints=self.TURN_OFF)

        for name in ("Douche, Lavabo", "Douche et Lavabo", "Lumière Lavabo, Douche", "Lumières douche et lavabo"):
            with self.subTest(name=name):
                self.assertCountEqual(resolve(name), [douche, lavabo])
        self.assertEqual(resolve("Lavabo, Douche, lavabo,"), [lavabo, douche])  # in order, each once
        # A device so named whole is that one alone
        self.add("light.sdb_invites_miroir", "Miroir et lavabo", "sdb_invites")
        self.assertEqual(resolve("Miroir et lavabo", "Salle de bain invités"), ["light.sdb_invites_miroir"])
        # A generic word, then rooms: both rooms' lights, as before
        for area in ("salon", "cuisine"):
            self.client.areas[area] = area.capitalize()
            self.add(f"light.{area}", "Plafonnier", area)
        lights = self.client.resolve_all_entities("Lumières du salon et de la cuisine", domain_hints=self.TURN_OFF)
        self.assertCountEqual(lights, ["light.salon", "light.cuisine"])

    def test_an_exact_name_is_that_light_alone(self):
        self.client.areas["terrasse"] = "Terrasse"
        self.add("light.spots", "Spots", "terrasse")
        self.add("light.spots_terrasse", "Spots terrasse", "terrasse")
        eids = self.client.resolve_all_entities("Spots", room="Terrasse", domain_hints=self.TURN_OFF)
        self.assertEqual(eids, ["light.spots"])

    def test_a_word_only_begun_is_not_held(self):
        """« Spot » is in « Spots bar » and « Spots évier », but is not one of their words: the closest alone."""
        self.add("light.spots_bar", "Spots bar")
        self.add("light.spots_evier", "Spots évier")
        self.assertEqual(self.client.resolve_all_entities("Spot", domain_hints=self.TURN_OFF), ["light.spots_bar"])

    def test_a_speaker_is_one_speaker(self):
        """« La Sonos » at Charras is two speakers, and plays on one (2026-10-26)."""
        self.add("media_player.sonos_move", "Sonos Move")
        self.add("media_player.sonos_move_2", "Sonos Move cuisine")
        eids = self.client.resolve_all_entities("Sonos", domain_hints=["media_player"])
        self.assertEqual(eids, ["media_player.sonos_move"])

    def test_generic_name_then_room_in_one(self):
        eids = self.client.resolve_all_entities("lumière du salon", domain_hints=self.TURN_OFF)
        self.assertEqual(eids, ["light.appliques_salon"])

    def test_no_lookalike_for_an_unrelated_name(self):
        """At 0.4, « télé » found the light Entrée and « lumière » Charlie's Plafonnier."""
        self.add("light.entree", "Entrée")
        self.assertEqual(self.client.resolve_all_entities("télé", domain_hints=self.TURN_OFF), [])
        self.assertEqual(
            self.client.resolve_all_entities("lumière", room="salle de bain", domain_hints=self.TURN_OFF), []
        )

    def test_lone_speaker_is_not_another_one(self):
        """The Sonos asleep, « mets la radio sur la Sonos » must not land on the Google Home."""
        self.add("media_player.google_home", "Google Home", "living_room")
        for name, room in (("Sonos Paris", "Sonos Paris"), ("Sonos Paris", None)):
            self.assertEqual(self.client.resolve_all_entities(name, room=room, domain_hints=["media_player"]), [])

    def test_generic_name_keeps_its_domain_when_nothing_matches(self):
        self.client.areas["garage"] = "Garage"
        self.add("switch.freebox_wifi", "Freebox Wi-Fi", "garage")
        self.assertEqual(self.client.resolve_all_entities("lumière", room="Garage", domain_hints=self.TURN_OFF), [])

    def test_whole_house_sweep_takes_no_switch(self):
        """« éteins tout » at Charras swept the Freebox's Wi-Fi switch."""
        self.client.areas["garage"] = "Garage"
        self.add("switch.freebox_wifi", "Freebox Wi-Fi", "garage")
        eids = self.client.resolve_all_entities("tout", room="tout", domain_hints=self.TURN_OFF)
        self.assertNotIn("switch.freebox_wifi", eids)
        self.assertIn("light.plafonnier_charlie", eids)

    def test_specific_name_in_a_group_sweeps_the_group(self):
        """gemma4:12b sends « Petit volet » + « Grand volet » (Zoé's) for « les volets des enfants »."""
        self.add("cover.grand_volet_zoe", "Grand volet", "chambre_zoe")
        eids = self.client.resolve_all_entities("Grand volet", room="enfants", domain_hints=["cover"])
        self.assertEqual(sorted(eids), ["cover.grand_volet_zoe", "cover.volet_charlie", "cover.volet_zoe"])

    def test_a_named_light_in_a_group_is_that_light(self):
        """The group sweep is for covers named by kind; « la lampe de chevet des enfants » is one lamp."""
        self.add("light.chevet_zoe", "Lampe de chevet", "chambre_zoe")
        eids = self.client.resolve_all_entities("Lampe de chevet", room="enfants", domain_hints=self.TURN_OFF)
        self.assertEqual(eids, ["light.chevet_zoe"])

    def test_group_said_with_more_words(self):
        eids = self.client.resolve_all_entities("volets", room="les chambres des enfants", domain_hints=["cover"])
        self.assertEqual(sorted(eids), ["cover.volet_charlie", "cover.volet_zoe"])

    def test_whole_house_without_config(self):
        for room in ("partout", "tout", "toute la maison"):
            eids = self.client.resolve_all_entities("volet", room=room, domain_hints=["cover"])
            self.assertEqual(len(eids), 4, room)  # all covers

    def test_whole_house_and_devices_without_a_room(self):
        """Every light, placed or not; but "tout" leaves alone a speaker's settings switches (Paris Sonos)."""
        for eid, domain in (("light.couloir", "light"), ("switch.sonos_loudness", "switch")):
            self.client.entities[eid] = {
                "friendly_name": eid,
                "domain": domain,
                "state": "on",
                "attributes": {},
                "area_id": None,
                "area_name": "",
            }
        hints = ["light", "switch", "media_player"]
        eids = self.client.resolve_all_entities("lumières", room="partout", domain_hints=hints)
        self.assertIn("light.couloir", eids)
        self.assertIn("light.spots_cuisine", eids)
        eids = self.client.resolve_all_entities("tout", room="partout", domain_hints=hints)
        self.assertIn("light.spots_cuisine", eids)
        self.assertNotIn("switch.sonos_loudness", eids)
        self.assertNotIn("light.couloir", eids)

    def test_generic_name_keeps_to_its_domain(self):
        """turn_off hints light, switch and media_player; "les lumières" means the lights only."""
        self.client.entities["switch.veilleuse_charlie"] = {
            "friendly_name": "Veilleuse",
            "domain": "switch",
            "state": "on",
            "attributes": {},
            "area_id": "chambre_charlie",
            "area_name": "Chambre Charlie",
        }
        hints = ["light", "switch", "media_player"]
        eids = self.client.resolve_all_entities("lumières", room="enfants", domain_hints=hints)
        self.assertEqual(sorted(eids), ["light.plafonnier_charlie", "light.plafonnier_zoe"])
        # A sweep naming no kind takes no switch (at Charras, one cuts the Wi-Fi)
        eids = self.client.resolve_all_entities("tout", room="enfants", domain_hints=hints)
        self.assertEqual(sorted(eids), ["light.plafonnier_charlie", "light.plafonnier_zoe"])

    def test_generic_name_volet_in_room(self):
        eids = self.client.resolve_all_entities("volet", room="Chambre invités")
        self.assertEqual(eids, ["cover.volet_invites"])

    def test_generic_name_lumiere_in_room(self):
        eids = self.client.resolve_all_entities("lumière", room="Living Room")
        self.assertIn("light.appliques_salon", eids)
        self.assertIn("light.spots_cuisine", eids)

    def test_specific_name(self):
        eids = self.client.resolve_all_entities("Appliques salon")
        self.assertEqual(eids, ["light.appliques_salon"])

    def test_no_area_leak(self):
        """Entities without area should not appear in room-scoped queries."""
        # Add an entity without area
        self.client.entities["light.orphan"] = {
            "friendly_name": "Orphan",
            "domain": "light",
            "state": "off",
            "attributes": {},
            "area_id": None,
            "area_name": "",
        }
        eids = self.client.resolve_all_entities("lumière", room="Living Room")
        self.assertNotIn("light.orphan", eids)

    def test_no_area_leak_by_name(self):
        """A speaker with no area must not answer for another speaker's name or room."""
        for eid, name, area in (("media_player.google_home", "Google Home", "Living Room"),
                                ("media_player.sonos", "Sonos Paris", "")):  # fmt: skip
            self.client.entities[eid] = {
                "friendly_name": name, "domain": "media_player", "state": "idle",
                "attributes": {}, "area_id": None, "area_name": area,
            }  # fmt: skip
        for room in ("Google Home", "Living Room"):
            eids = self.client.resolve_all_entities(room, room=room, domain_hints=["media_player"])
            self.assertEqual(eids, ["media_player.google_home"], room)
        eids = self.client.resolve_all_entities("Sonos", room="Sonos", domain_hints=["media_player"])
        self.assertEqual(eids, ["media_player.sonos"])


# ---------------------------------------------------------------------------
# Tests: cover sub-kinds (roller shutters vs roof windows, both `cover`)
# ---------------------------------------------------------------------------


class TestCoverKinds(unittest.TestCase):
    def setUp(self):
        self.client = make_client()
        # A room with both a roof window and its shutter, as Velux exposes them:
        # device_class set on the window, absent on the shutter.
        self.client.entities["cover.velux_window_cuisine"] = {
            "friendly_name": "Fenêtre Cuisine",
            "domain": "cover",
            "state": "closed",
            "attributes": {"device_class": "window"},
            "area_id": "cuisine",
            "area_name": "Cuisine",
        }
        self.client.entities["cover.velux_shutter_cuisine"] = {
            "friendly_name": "Volet Cuisine",
            "domain": "cover",
            "state": "closed",
            "attributes": {},
            "area_id": "cuisine",
            "area_name": "Cuisine",
        }
        self.client.areas["cuisine"] = "Cuisine"

    def test_device_class_wins_over_name(self):
        """An unhelpfully named cover is still classified by its device_class."""
        self.assertEqual(
            cover_kind({"friendly_name": "Toiture 3", "attributes": {"device_class": "window"}}),
            "fenetre",
        )
        self.assertEqual(
            cover_kind({"friendly_name": "Toiture 3", "attributes": {"device_class": "shutter"}}),
            "volet",
        )

    def test_name_says_more_than_device_class(self):
        """Z-Wave JS reports the Paris living-room shutters as device_class window."""
        self.assertEqual(
            cover_kind({"friendly_name": "Volet salon", "attributes": {"device_class": "window"}}), "volet"
        )

    def test_sweep_leaves_roof_windows_shut(self):
        eids = self.client.resolve_all_entities("tout", room="partout", domain_hints=["cover"])
        self.assertIn("cover.velux_shutter_cuisine", eids)
        self.assertNotIn("cover.velux_window_cuisine", eids)

    def test_name_fallback_when_no_device_class(self):
        self.assertEqual(cover_kind({"friendly_name": "Volet Cuisine", "attributes": {}}), "volet")
        self.assertEqual(cover_kind({"friendly_name": "Fenêtre Cuisine", "attributes": {}}), "fenetre")
        self.assertIsNone(cover_kind({"friendly_name": "Portail", "attributes": {}}))

    def test_volet_does_not_match_window(self):
        eids = self.client.resolve_all_entities("volets", room="Cuisine")
        self.assertEqual(eids, ["cover.velux_shutter_cuisine"])

    def test_fenetre_does_not_match_shutter(self):
        eids = self.client.resolve_all_entities("fenêtres", room="Cuisine")
        self.assertEqual(eids, ["cover.velux_window_cuisine"])

    def test_resolve_entity_scoped_by_kind(self):
        eid = self.client.resolve_entity("volet", room="Cuisine", domain_hints=["cover"])
        self.assertEqual(eid, "cover.velux_shutter_cuisine")

    def test_undistinguished_house_keeps_all_covers(self):
        """A house whose covers carry no kind at all must behave as before."""
        eids = self.client.resolve_all_entities("volet", room="Chambre invités")
        self.assertEqual(eids, ["cover.volet_invites"])

    def test_prompt_lists_windows_apart(self):
        prompt = self.client.get_entity_list_for_prompt()
        self.assertIn("fenêtres: Fenêtre Cuisine", prompt)
        self.assertIn("volets: Volet Cuisine", prompt)


class TestMosquitoScreens(unittest.TestCase):
    """The Paris bedrooms: a shutter and a mosquito screen each, the screen with no device_class."""

    def setUp(self):
        self.client = make_client()
        rooms = (("chambre_zoe", "Chambre Zoé", "Zoé"), ("chambre_charlie", "Chambre Charlie", "Charlie"))
        for room_id, room, who in rooms:
            self.client.entities[f"cover.moustiquaire_{room_id}"] = {
                "friendly_name": f"Moustiquaire {who}",
                "domain": "cover",
                "state": "open",
                "attributes": {},
                "area_id": room_id,
                "area_name": room,
            }

    def test_named_a_screen(self):
        self.assertEqual(cover_kind({"friendly_name": "Moustiquaire Zoé", "attributes": {}}), "moustiquaire")

    def test_shutters_leave_the_screen_up(self):
        self.assertEqual(self.client.resolve_all_entities("volets", room="Chambre Zoé"), ["cover.volet_zoe"])

    def test_every_screen_of_the_house(self):
        """It was only Zoé's: « moustiquaires » was matched as one device's name."""
        eids = self.client.resolve_all_entities("moustiquaires", room="partout")
        self.assertEqual(sorted(eids), ["cover.moustiquaire_chambre_charlie", "cover.moustiquaire_chambre_zoe"])

    def test_the_screen_of_a_room(self):
        eids = self.client.resolve_all_entities("moustiquaire", room="Chambre Charlie")
        self.assertEqual(eids, ["cover.moustiquaire_chambre_charlie"])

    def test_sweep_leaves_the_screens(self):
        eids = self.client.resolve_all_entities("tout", room="partout", domain_hints=["cover"])
        self.assertIn("cover.volet_zoe", eids)
        self.assertNotIn("cover.moustiquaire_chambre_zoe", eids)

    def test_prompt_lists_screens_apart(self):
        self.assertIn("moustiquaires: Moustiquaire Zoé", self.client.get_entity_list_for_prompt())


class TestTemplateTimeout(unittest.IsolatedAsyncioTestCase):
    async def test_no_timeout_given_keeps_the_sessions(self):
        """timeout=None in aiohttp is no timeout at all: a hung HA must not hang the caller."""

        async def hang(request):
            await asyncio.sleep(5)
            return web.Response(text="late")

        app = web.Application()
        app.router.add_post("/api/template", hang)
        async with TestServer(app) as server:
            client = make_client()
            client.base_url = str(server.make_url("")).rstrip("/")
            client._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=0.2))
            try:
                started = asyncio.get_running_loop().time()
                self.assertIsNone(await client._render_template("{{ 1 }}"))
                self.assertLess(asyncio.get_running_loop().time() - started, 2)
            finally:
                await client._session.close()


# ---------------------------------------------------------------------------
# Tests: detecting an action claimed without any function call
# ---------------------------------------------------------------------------


class TestActionClaimDetection(unittest.TestCase):
    def test_claims(self):
        for text in [
            "C'est fait, j'ai ouvert toutes les fenêtres à l'exception de celle de Charlie.",
            "C'est entendu, je ferme tous les volets sauf celui de la chambre de Charlie.",
            "Voilà, la lumière du salon est allumée.",
            "J'ai bien réglé le thermostat à 20 degrés.",
            "J'ai éteint les lumières.",
            "J'ai éteint les lumières. Autre chose ?",
            "J'ai verrouillé la porte d'entrée.",
            "C’est fait.",
        ]:
            self.assertTrue(claims_completed_action(text), text)

    def test_claims_retries_and_promises(self):
        """2026-10-24: « il ne se rouvre pas » got « je vais essayer de le rouvrir », and no call (AD-078)."""
        for text in [
            "Je suis désolé, je vais essayer de le rouvrir à nouveau pour toi.",
            "Je vais le rouvrir.",
            "Je vais tenter d'ouvrir le volet des combles.",
            "Je vais l'ouvrir tout de suite.",
            "Je vais rallumer la lumière du salon.",
            "Je rouvre le volet.",
            "Je relance l'ouverture du volet des combles.",
            "Je referme la fenêtre.",
            "J'ai rouvert le volet.",
            "J'ai refermé les volets de la cuisine.",
            "Pas de souci, je m'en occupe.",
            "Je suis désolé, je vais essayer de forcer l'ouverture du volet des combles à nouveau.",
            "Je viens de renvoyer l'ordre pour ouvrir le volet des combles.",
            "Je réessaie.",
            # « il continue de se fermer, et il ne se rouvre pas »: no call behind it, 2 of 5 (AD-082)
            "Je suis désolé que le volet ne réagisse pas correctement. Je vais vérifier son état actuel.",
            "Je vais le vérifier.",
            "Je vérifie l'état du volet.",
            "J'ai vérifié, le volet est fermé.",
            # The music on the Nest Hub, no call (2026-10-26)
            "C'est parfait, je laisse le son sur la Sonos de la cuisine alors.",
            "Je passe la musique sur la Sonos.",
            "J'ai transféré le son sur la Google Home.",
            "J'envoie la musique sur la Sonos.",
            # The calendar's: nothing deleted, nothing added (2026-12-14, AD-133)
            "Désolé, je n'ai pas pu le supprimer directement. Je vais essayer de le retirer de votre agenda tout de suite.",
            "Je vais le supprimer de l'agenda.",
            "Je supprime cet événement.",
            "J'ai retiré le mariage de votre agenda.",
            "C'est noté, j'ajoute le rendez-vous chez le dentiste à ton agenda pour mardi à 10h.",
            "C'est noté, je l'ajoute à votre agenda pour 15h15.",
            "J'ouvre le volet.",
        ]:
            self.assertTrue(claims_completed_action(text), text)

    def test_claims_of_stopping_moving_changing(self):
        """« J'ai arrêté la radio », « j'ai déplacé le rendez-vous » went unchallenged (AD-147)."""
        for text in (
            "J'ai arrêté la radio.", "D'accord, j'ai arrêté la lecture.", "J'ai déplacé le rendez-vous à mardi.",
            "J'ai décalé ton rendez-vous chez le dentiste.", "Je l'ai coupée à nouveau pour toi.", "J'ai coupé le son.",
            "J'ai bien modifié l'heure du dentiste.", "Je les ai éteintes.", "Je t'ai mis un rappel pour demain.",
            "Je viens de l'éteindre pour toi.", "Je viens d'arrêter la radio.", "Je viens d'ouvrir les volets.",
            "J'arrête la musique.", "Je coupe le chauffage.", "Je l'arrête.", "Je déplace le rendez-vous à mardi.",
            "Je vais arrêter la radio.", "Je vais l'arrêter tout de suite.", "Je vais décaler le dentiste.",
            "J'ai augmenté le volume.", "J'ai repris la lecture.",
        ):  # fmt: skip
            self.assertTrue(claims_completed_action(text), text)
        for text in ("J'ai déplacé le rendez-vous.", "J'ai arrêté la radio.", "Je l'ai modifié.", "Je viens de l'éteindre."):
            self.assertTrue(claims_change(text), text)  # after a read too
        for text in ("Je viens de vérifier, la radio est coupée.", "J'ai trouvé deux rendez-vous."):
            self.assertFalse(claims_change(text), text)

    def test_the_same_verbs_said_of_something_else(self):
        for text in (
            "D'accord, j'arrête mes blagues.", "J'arrête de vous embêter.", "D'accord, j'arrête tout.",
            "Je m'arrête là.", "Pas de souci, je change de sujet.", "J'ai changé d'avis.",
            "Je reprends le vouvoiement dès maintenant.", "J'ai bien noté que vous rentrez le vendredi.",
            "Je les affiche sur l'écran de la maison.", "La radio est arrêtée.", "Je l'ai déjà éteinte.",
            "Je ne suis pas sûr de ce que tu souhaites que je lance.", "Dis-moi si tu veux que j'arrête la radio.",
            "Je ne l'ai pas arrêtée.", "Je n'ai pas déplacé le rendez-vous.", "Je t'ai montré la tour Eiffel.",
            "Je peux déplacer le rendez-vous si tu veux.", "Veux-tu que j'arrête la radio ?", "Ton rendez-vous est décalé.",
            "J'ai essayé d'éteindre les spots, mais ils étaient déjà éteints.", "Je ne peux pas transférer le son.",
        ):  # fmt: skip
            self.assertFalse(claims_completed_action(text), text)

    def test_what_was_done_told_when_asked(self):
        from llm import tells_what_was_done

        told = "J'ai modifié ton rendez-vous chez le dentiste."
        for asked in (
            "Qu'est-ce que tu as fait exactement ?", "Tu l'as bien déplacé ?", "T'as éteint quoi au juste ?",
            "Tu les as éteintes ?", "C'est fait ?", "Qu’as-tu changé ?",
        ):  # fmt: skip
            self.assertTrue(tells_what_was_done(asked, told), asked)
            self.assertFalse(tells_what_was_done(asked, "Je vais le déplacer."), asked)
        for asked in (
            "Décale le dentiste.", "Tu l'as pas éteinte ?", "T'as pas éteint la table à manger.", "Tu peux l'éteindre ?",
            "Tu as éteint la lumière du salon ?", "", None,
        ):  # fmt: skip
            self.assertFalse(tells_what_was_done(asked, told), asked)

    def test_a_reminder_said_made(self):
        """« C'est noté, je te le rappelle demain matin », and no event made (AD-139); not what it tells or asks."""
        for text in (
            "C'est noté, je te le rappelle demain matin.", "D'accord, je te rappellerai d'appeler le plombier.",
            "Je te le rappelle demain matin. Autre chose ?",
        ):  # fmt: skip
            self.assertTrue(claims_completed_action(text), text)
        for text in (
            "Je te rappelle que tu as un rendez-vous à 10h.",
            "C'est noté, je te rappelle d'appeler le plombier. Tu veux que je le fasse à quelle heure ?",
            "Que souhaites-tu que je rappelle demain matin ?",
        ):
            self.assertFalse(claims_completed_action(text), text)

    def test_promises(self):
        """What a reply says it is about to do: nothing follows a reply (AD-133)."""
        from llm import promises_action, without_promises

        promise = "Je vais essayer de le retirer de votre agenda tout de suite."
        for text in (promise, "Je vais le rouvrir.", "Je réessaie.", "Je vais vérifier son état."):
            self.assertTrue(promises_action(text), text)
        for text in ("J'ai supprimé l'événement.", "C'est fait.", "Veux-tu que je vais essayer de le supprimer ?", ""):
            self.assertFalse(promises_action(text), text)
        sorry = "Désolé, je n'ai pas pu le supprimer directement."
        self.assertEqual(without_promises(f"{sorry} {promise}"), sorry)
        self.assertEqual(without_promises(promise), "")

    def test_does_not_flag_refusals_or_forecasts(self):
        for text in [
            "Je ne vais pas ouvrir la fenêtre, il pleut.",
            "Le volet va se rouvrir dans quelques secondes.",
            "Veux-tu que je le rouvre ?",
            "Je te laisse profiter de la musique.",
            "Je vais te laisser profiter de ta soirée.",
            "Je peux mettre la musique sur la Sonos de la cuisine, si tu veux.",
        ]:
            self.assertFalse(claims_completed_action(text), text)

    def test_does_not_flag_state_reports(self):
        """Reading a state out loud is not claiming to have changed it."""
        for text in [
            "Oui, le volet de la salle de jeux est fermé.",
            "Non, les volets de la cuisine sont actuellement fermés.",
            "L'eau de la piscine est à 29,8 degrés.",
            "Il est actuellement 20h32.",
            "Lundi 27 juillet, tu as la livraison du piano.",
            "Je n'ai pas accès à cette information.",
            "Oui, la porte d'entrée est verrouillée.",
        ]:
            self.assertFalse(claims_completed_action(text), text)

    def test_does_not_flag_questions(self):
        """Offering an action is not claiming it (2026-10-10: the challenge made it play music)."""
        for text in [
            "Je ne suis pas sûr de comprendre ce que vous voulez dire par cette dernière phrase. "
            "Souhaitez-vous que je lance de la musique ou que j'affiche une image d'une ville ?",
            "Voulez-vous que je ferme les volets du salon?",
        ]:
            self.assertFalse(claims_completed_action(text), text)

    def test_empty(self):
        self.assertFalse(claims_completed_action(""))
        self.assertFalse(claims_completed_action(None))


# ---------------------------------------------------------------------------
# Tests: a named room must never leak into another room
# ---------------------------------------------------------------------------


class TestNoCrossRoomFallback(unittest.TestCase):
    def setUp(self):
        self.client = make_client()
        # Mirror Charras: Zoé's room has no cover at all, Charlie's next door does.
        del self.client.entities["cover.volet_zoe"]

    def test_existing_room_without_the_device_resolves_to_nothing(self):
        eid = self.client.resolve_entity("Volet Chambre de Zoé", room="Chambre Zoé", domain_hints=["cover"])
        self.assertIsNone(eid)

    def test_does_not_actuate_a_neighbouring_room(self):
        eids = self.client.resolve_all_entities("volet", room="Chambre Zoé", domain_hints=["cover"])
        self.assertEqual(eids, [])
        self.assertNotIn("cover.volet_charlie", eids)

    def test_unknown_room_still_falls_back(self):
        """The rescue path stays: HA has no 'Garage' area, so the filter is dropped."""
        eid = self.client.resolve_entity("Appliques salon", room="Garage")
        self.assertEqual(eid, "light.appliques_salon")


class TestFibaroSubEntities(unittest.IsolatedAsyncioTestCase):
    async def test_told_by_the_name_ha_shows(self):
        """A sub-entity renamed in HA stands for its light: Paris's Canapés, gone 2026-10-10 to 11-14."""
        client = make_client()

        def light(entity_id, name):
            return {"entity_id": f"light.{entity_id}", "state": "off", "attributes": {"friendly_name": name}}

        states = [
            light("dimmer_2_15", "Canapés"),  # the light, hidden in HA for its Basic, renamed
            light("dimmer_2_basic_15", "Canapés"),
            light("dimmer_2_basic_16", "Entrée Basic"),
            light("dimmer_2_2_15", "Entrée (2)"),
            light("dimmer_2_19", "Dimmer 2"),
        ]
        client._session = MagicMock()
        response = MagicMock(status=200, json=AsyncMock(return_value=states))
        client._session.get.return_value.__aenter__.return_value = response
        client._fetch_areas, client._fetch_entity_areas = AsyncMock(), AsyncMock(return_value={})
        client._fetch_hidden = AsyncMock(return_value={"light.dimmer_2_15"})
        client._fetch_screens = AsyncMock(return_value=[])
        with self.assertLogs("ha_client", "INFO") as logs:
            await client.refresh_entities()
        self.assertEqual(set(client.entities), {"light.dimmer_2_basic_15"})
        self.assertIn("Left out by their name, not hidden in HA: Dimmer 2, Entrée (2), Entrée Basic", logs.output[-1])


class TestServiceCallFailureLogged(unittest.IsolatedAsyncioTestCase):
    async def test_a_timeout_names_its_call_and_error(self):
        """Paris, 2026-11-27 08:28:11: three of 31 lights' turn_off failed as « HA service call failed: », a
        timeout's str() being empty: neither the lights nor the error could be told."""
        client = make_client()
        client._session = MagicMock()
        client._session.post.side_effect = asyncio.TimeoutError()
        with self.assertLogs("ha_client", "ERROR") as logs:
            status = await client._post_service("light", "turn_off", {"entity_id": "light.dimmer_2_9"})
        self.assertEqual(status, (None, None))
        self.assertIn("light.turn_off", logs.output[-1])
        self.assertIn("light.dimmer_2_9", logs.output[-1])
        self.assertIn("TimeoutError", logs.output[-1])


class TestWholeHouseAsked(unittest.IsolatedAsyncioTestCase):
    """Paris, 2026-10-12: « Tu peux fermer les volets là, je suis un désolé » (« … dans la chambre
    de Zoé », misheard) became close_cover room « partout », and every shutter of the flat closed (AD-058)."""

    def setUp(self):
        self.client = make_client()
        self.client.call_service = AsyncMock(return_value="ok")
        self.client._render_template = AsyncMock(return_value=None)  # the discovery's states hold
        self.server = make_server()
        self.server.ha_client = self.client
        self.server.new_request()

    def test_said_in_so_many_words(self):
        for text in (
            "Ouvre tous les volets.", "éteins tout", "ferme les volets partout", "allume toutes les lumières",
            "ferme les volets de toute la maison", "ferme les volets de l'appart",
        ):  # fmt: skip
            self.assertTrue(asks_whole_house(text), text)
        for text in (
            "Tu peux fermer les volets là, je suis un désolé.", "Ferme les volets.",
            "ferme les volets tout de suite", "ferme les volets, c'est tout", "ferme le volet de Zoé",
        ):  # fmt: skip
            self.assertFalse(asks_whole_house(text), text)

    def test_heating_on_said(self):
        """« allume », « active », « remets » with no mode is the heating's program (AD-082)."""
        for text in ("allume le chauffage", "Tu peux activer le chauffage ?", "remets le chauffage", "Rallume-le"):
            self.assertTrue(asks_heating_on(text), text)
        for text in (
            "mets le chauffage en confort", "allume le chauffage en réduit", "coupe le chauffage",
            "désactive le chauffage", "remets le chauffage en auto", "quel temps fait-il ?", "la météo",
        ):  # fmt: skip
            self.assertFalse(asks_heating_on(text), text)

    def test_cover_all_the_way(self):
        """« ouvre », « ferme » with no amount said is all the way: « au niveau de » is no level (AD-099)."""
        for text, whole in (
            ("Ouvre le volet au niveau de la table à manger.", "open_cover"),
            ("tu me le rouvres jusqu'en haut", "open_cover"),
            ("Et celui que tu as descendu, il faut le remonter.", "open_cover"),
            ("ferme le volet de Zoé", "close_cover"),
            ("Baisse les volets du salon", "close_cover"),
            ("Tu peux le refermer complètement ?", "close_cover"),
        ):
            self.assertEqual(cover_all_the_way(text), whole, text)
        for text in (
            "ferme le volet à moitié", "ouvre un peu le volet", "ouvre le volet à 30 %", "ferme-le presque",
            "ouvre le volet à trente pour cent", "mets le volet à mi-hauteur", "ne le ferme pas complètement",
            "entrouvre le volet", "ferme les volets aux trois quarts", "ouvre-le un peu plus",
            "règle le volet à 40", "le volet est fermé, ouvre-le", "quel temps fait-il ?",
        ):  # fmt: skip
            self.assertIsNone(cover_all_the_way(text), text)

    async def test_not_asked_not_run(self):
        result = await self.server.execute_function("close_cover", {"entity": "volets", "room": "partout"})
        self.assertIn("quelle pièce", result)
        self.client.call_service.assert_not_called()

    async def test_asked_runs(self):
        self.server._whole_house = True
        result = await self.server.execute_function("close_cover", {"entity": "volets", "room": "partout"})
        self.assertEqual(result, "Tous les volets en cours de fermeture")
        await asyncio.gather(*self.server._pending_service_calls)
        self.assertEqual(self.client.call_service.call_count, 4)

    def test_the_home_itself_said(self):
        """What a light-by-light answer is folded into one sweep for (AD-102): the home named, not one room's « toutes »."""
        for text in (
            "Toujours pas, éteint toutes les lumières de l'appartement.", "éteins les lumières de la maison",
            "allume partout", "éteins les lumières dans toutes les pièces", "éteins tout l'appart",
        ):  # fmt: skip
            self.assertTrue(asks_every_room(text), text)
        for text in (
            "Tu peux éteindre toutes les lumières du salon et de la cuisine.", "éteins tout", "éteins toutes les lumières",
        ):  # fmt: skip
            self.assertFalse(asks_every_room(text), text)

    async def test_lights_named_one_by_one_are_one_sweep(self):
        """« éteins toutes les lumières de l'appartement »: gemma named 14 of Paris's 30 lights, room by room, and said
        « toutes » (2026-11-13). One sweep instead, the bedside lamp's plug left on (Ivan, 2026-11-14), AD-102."""
        self.client.entities["switch.lampe_de_chevet_ivan"] = {
            **self.client.entities["light.appliques_salon"], "friendly_name": "Lampe de chevet Ivan", "domain": "switch",
            "state": "on", "area_name": "Chambre parents",
        }  # fmt: skip

        def calls(*named):
            return [{"id": str(i), "function": {"name": f, "arguments": json.dumps(a)}} for i, (f, a) in enumerate(named)]

        def said(tool_calls):
            return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in tool_calls]

        one_by_one = [
            ("turn_off", {"entity": "Appliques salon", "room": "Living Room"}),
            ("turn_off", {"entity": "Plafonnier", "room": "Chambre Charlie"}),
            ("close_cover", {"entity": "Volet", "room": "Chambre Zoé"}),
            ("turn_off", {"entity": "Plafonnier", "room": "Chambre Zoé"}),
            ("turn_off", {"entity": "Lampe de chevet Ivan", "room": "Chambre parents"}),
        ]
        self.assertEqual(said(self.server._one_sweep(calls(*one_by_one))), one_by_one)  # the home not named
        self.server._every_room = self.server._whole_house = True
        self.assertEqual(said(self.server._one_sweep(calls(*one_by_one[:2]))), one_by_one[:2])  # two rooms
        swept = self.server._one_sweep(calls(*one_by_one))
        self.assertEqual(said(swept), [
            ("turn_off", {"entity": "lumières", "room": "toute la maison"}), ("close_cover", one_by_one[2][1]),
        ])  # fmt: skip
        self.assertEqual(await self.server.execute_function(*said(swept)[0]), "Toutes les lumières éteintes")
        await asyncio.gather(*self.server._pending_service_calls)
        self.assertNotIn("switch.lampe_de_chevet_ivan", [c.args[2] for c in self.client.call_service.call_args_list])

    async def test_already_so_said(self):
        """« je viens de l'éteindre » of a light HA said off, while another shone (2026-11-13): said so, sent again."""
        self.client.get_entity_state = AsyncMock(return_value={"state": "off", "attributes": {}})
        call = ("turn_off", {"entity": "Appliques salon", "room": "Living Room"})
        self.assertEqual(await self.server.execute_function(*call), "Appliques salon était déjà éteint selon Home Assistant")
        await asyncio.gather(*self.server._pending_service_calls)
        self.client.call_service.assert_awaited_once_with("light", "turn_off", "light.appliques_salon")
        self.client.get_entity_state.return_value = {"state": "on", "attributes": {}}
        self.assertEqual(await self.server.execute_function(*call), "Appliques salon éteint")
        self.client.get_entity_state.return_value = None  # HA did not say
        self.assertEqual(await self.server.execute_function(*call), "Appliques salon éteint")

    async def test_reading_needs_no_asking(self):
        self.client.get_entity_state = AsyncMock(return_value={"state": "open", "attributes": {}})
        result = await self.server.execute_function("get_state", {"entity": "volets", "room": "partout"})
        self.assertNotIn("quelle pièce", result)

    async def test_no_room_picks_no_shutter(self):
        """« volets » held Charlie's « Volet »: in Paris, the guest room's, first of three so named."""
        self.assertEqual(self.client.resolve_all_entities("volets", domain_hints=["cover"]), [])
        self.assertEqual(self.client.resolve_all_entities("volets", room="parcourt", domain_hints=["cover"]), [])
        for room in (None, "parcourt"):
            result = await self.server.execute_function("close_cover", {"entity": "volets", "room": room})
            self.assertIn("quelle pièce", result)
        self.client.call_service.assert_not_called()
        # A room HA has, without one: none there
        del self.client.entities["cover.volet_zoe"]
        result = await self.server.execute_function("close_cover", {"entity": "volets", "room": "Chambre Zoé"})
        self.assertEqual(result, "Appareil volets non trouvé")


# ---------------------------------------------------------------------------
# Tests: door lock, locked by voice, unlocked only by a tap in the web app
# ---------------------------------------------------------------------------


class TestLock(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = make_client()
        # Mirror Paris and Charras: a lock in no room, and alarm-sensor switches named after doors
        devices = (
            ("lock.smart_lock_pro", "Smart Lock Pro", "lock", ""),
            ("switch.bas_porte_salon_night_mode", "Bas Porte salon night_mode", "switch", "Living Room"),
        )
        for eid, name, domain, area in devices:
            self.client.entities[eid] = {
                "friendly_name": name, "domain": domain, "state": "unlocked",
                "attributes": {}, "area_id": None, "area_name": area,
            }  # fmt: skip

    def test_door_state_reads_the_lock(self):
        self.assertEqual(self.client.resolve_all_entities("porte"), ["lock.smart_lock_pro"])
        self.assertEqual(self.client.resolve_all_entities("la serrure"), ["lock.smart_lock_pro"])

    def test_door_is_not_a_cover_nor_a_switch(self):
        self.assertEqual(self.client.resolve_all_entities("porte", domain_hints=["cover"]), [])
        hints = ["light", "switch", "media_player"]
        self.assertEqual(self.client.resolve_all_entities("porte", room="Living Room", domain_hints=hints), [])

    def test_any_name_reaches_the_only_lock(self):
        self.assertEqual(
            self.client.resolve_all_entities("porte d'entrée", domain_hints=["lock"]), ["lock.smart_lock_pro"]
        )

    def test_tool_offered_only_with_a_lock(self):
        self.assertLessEqual({"lock", "unlock"}, {t["name"] for t in get_tool_definitions(self.client, locks=True)})
        self.assertFalse({"lock", "unlock"} & {t["name"] for t in get_tool_definitions(self.client)})

    def test_state_and_response(self):
        state = {"state": "unlocked", "attributes": {"friendly_name": "Smart Lock Pro"}}
        self.assertEqual(
            self.client.format_state_for_speech("lock.smart_lock_pro", state), "Smart Lock Pro est déverrouillée"
        )
        self.assertIn("verrouillage", self.client._build_response("lock", "lock", "Smart Lock Pro", {}))

    async def test_only_the_lock_service_reaches_a_lock(self):
        server = make_server()
        server.ha_client = self.client
        self.client.call_service = AsyncMock(return_value="ok")
        for invented in ("open", "lock_door"):
            result = await server.execute_function(invented, {"entity": "porte"})
            self.assertIn("inconnue", result)
        server.new_request()  # the satellite's
        self.assertIn("enceinte", await server.execute_function("unlock", {"entity": "porte"}, {}))
        await server.execute_function("lock", {"entity": "porte"})
        self.client.call_service.assert_awaited_once_with("lock", "lock", "lock.smart_lock_pro")

    async def test_a_tap_unlocks_until_the_lock_says_so(self):
        """AD-136: Paloma « en cours de déverrouillage » was already unlocked, and its door stayed shut."""
        lock, client = "lock.smart_lock_pro", self.client
        client._send = AsyncMock(return_value=None)
        client.get_entity_state = AsyncMock(return_value={"state": "unlocked"})
        self.assertEqual(await client.unlock(lock), "Smart Lock Pro était déjà déverrouillée : rien n'a bougé")
        client._send.assert_not_awaited()
        client.entities[lock]["attributes"]["supported_features"] = 1  # a Nuki: it pulls its latch
        self.assertIn("« Ouvrir » tire le pêne", await client.unlock(lock))
        with patch("ha_client.asyncio.sleep", AsyncMock()):
            client.get_entity_state = AsyncMock(side_effect=[{"state": "locked"}, {"state": "unlocked"}])
            self.assertEqual(await client.unlock(lock), "Smart Lock Pro est déverrouillée")
            client._send.assert_awaited_once_with("lock", "unlock", lock)
            # Opened, unlocked or not: the latch pulled, without reading the state first
            client.get_entity_state = AsyncMock(side_effect=[{"state": "unlocked"}, {"state": "opening"}])
            self.assertEqual(await client.unlock(lock, open_door=True), "Smart Lock Pro est en cours d'ouverture")
            client._send.assert_awaited_with("lock", "open", lock)

    async def test_ha_client_never_unlocks(self):
        for service in ("unlock", "open"):
            result = await self.client.call_service("lock", service, "lock.smart_lock_pro")  # no session: no HTTP
            self.assertIn("pas à la voix", result)


class TestUnlockAndOtherHome(unittest.IsolatedAsyncioTestCase):
    """A door unlocked from the web app alone, by a tap on the button its request shows; the door, or a
    state, of the other home, named from this one (AD-068)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        from web_ui import ExchangeLog

        server = self.server = make_server({"SITES": "paris,charras"})
        server.exchange_log = ExchangeLog(Path(tmp.name) / "exchanges.json")
        server.spotify, server.calendar_client = None, None
        self.paris, self.charras = server.sites
        for site, eid, name in (
            (self.paris, "lock.smart_lock_pro", "Smart Lock Pro"),
            (self.charras, "lock.entree_porte_d_entree", "Porte d'entrée"),
        ):
            site.ha_client = make_client()
            site.ha_client.entities = {
                eid: {"friendly_name": name, "domain": "lock", "state": "locked",
                      "attributes": {}, "area_id": None, "area_name": ""},
            }  # fmt: skip
            site.ha_client.call_service = AsyncMock(return_value=f"{name} en cours de verrouillage")
            site.ha_client.unlock = AsyncMock(return_value=f"{name} en cours de déverrouillage")
        server.site = self.paris

    async def client(self):
        return await app_client(self, self.server)

    async def offer(self, args: dict, browser: str = "phone42") -> dict:
        """The app's request to unlock, at Paris: the call as the log keeps it."""
        self.server.new_request(browser)
        call = {"function": "unlock", "args": args}
        call["result"] = await self.server.execute_function("unlock", args, call)
        return call

    async def test_the_satellite_refuses(self):
        from voice_server import _NOTHING_DONE

        self.server.new_request()
        call = {"function": "unlock", "args": {"entity": "porte"}}
        result = await self.server.execute_function("unlock", call["args"], call)
        self.assertIn("l'enceinte n'ouvre aucune porte", result)
        self.assertTrue(_NOTHING_DONE.search(result))  # the page shows it failed
        self.assertNotIn("confirm", call)
        self.assertEqual(self.server._offers, {})

    async def test_the_app_proposes_and_a_tap_unlocks_once(self):
        from voice_server import _NOTHING_DONE

        call = await self.offer({"entity": "porte"})
        self.assertIn("bouton « Déverrouiller »", call["result"])
        self.assertIsNone(_NOTHING_DONE.search(call["result"]))  # not shown as failed
        self.paris.ha_client.unlock.assert_not_awaited()
        self.assertEqual(call["confirm"]["target"], "Smart Lock Pro · Paris")  # what the button says
        client = await self.client()
        offer_id = call["confirm"]["id"]
        another = await client.post("/api/confirm", json={"offer": offer_id, "client": "tablet7"})
        self.assertEqual(another.status, 410)  # another browser's tap
        tap = await client.post("/api/confirm", json={"offer": offer_id, "client": "phone42", "site": "paris"})
        self.assertEqual((await tap.json())["response"], "Smart Lock Pro en cours de déverrouillage")
        self.paris.ha_client.unlock.assert_awaited_once_with("lock.smart_lock_pro")
        self.paris.ha_client.call_service.assert_not_awaited()
        self.assertTrue(call["confirm"]["done"])  # the page hides the button
        entry = self.server.exchange_log.entries[-1]
        self.assertEqual(
            (entry["source"], entry["input"], entry["client"], entry["site"]),
            ("confirm", "Déverrouiller · Smart Lock Pro · Paris", "phone42", "paris"),
        )
        again = await client.post("/api/confirm", json={"offer": offer_id, "client": "phone42"})
        self.assertEqual(again.status, 410)
        self.paris.ha_client.unlock.assert_awaited_once()

    async def test_a_lock_that_opens_offers_to(self):
        """AD-136: « Ouvrir » beside « Déverrouiller » for a lock that pulls its latch, on the same offer."""
        self.paris.ha_client.entities["lock.smart_lock_pro"]["attributes"]["supported_features"] = 1
        call = await self.offer({"entity": "porte"})
        self.assertEqual(call["confirm"]["open"], "Ouvrir")
        self.assertIn("« Déverrouiller » ou « Ouvrir »", call["result"])
        client = await self.client()
        tap = {"offer": call["confirm"]["id"], "open": True, "client": "phone42"}
        self.assertEqual((await client.post("/api/confirm", json=tap)).status, 200)
        self.paris.ha_client.unlock.assert_awaited_once_with("lock.smart_lock_pro", open_door=True)
        self.assertEqual(self.server.exchange_log.entries[-1]["input"], "Ouvrir · Smart Lock Pro · Paris")
        self.assertEqual((await client.post("/api/confirm", json=tap)).status, 410)  # once
        # A lock that cannot: no such button, and a tap that says it opens does nothing
        call = await self.offer({"entity": "porte", "home": "charras"})
        self.assertNotIn("open", call["confirm"])
        tap = {"offer": call["confirm"]["id"], "open": True, "client": "phone42"}
        self.assertEqual((await client.post("/api/confirm", json=tap)).status, 410)
        self.charras.ha_client.unlock.assert_not_awaited()

    async def test_an_offer_expires(self):
        call = await self.offer({"entity": "porte"})
        self.server._offers[call["confirm"]["id"]].expires = 0
        client = await self.client()
        tap = await client.post("/api/confirm", json={"offer": call["confirm"]["id"], "client": "phone42"})
        self.assertEqual(tap.status, 410)
        self.paris.ha_client.unlock.assert_not_awaited()

    async def test_the_door_of_the_other_home(self):
        """From Paris: Charras's door, by the home the model names, or one said in the door's name or room."""
        charras = self.charras.ha_client.call_service
        for args in (
            {"entity": "porte", "home": "charras"},
            {"entity": "porte de Charras"},
            {"entity": "porte", "room": "Charras"},
        ):
            self.server.new_request()
            result = await self.server.execute_function("lock", args)
            self.assertEqual(result, "Porte d'entrée en cours de verrouillage (Charras)", args)
            charras.assert_awaited_with("lock", "lock", "lock.entree_porte_d_entree")
            self.assertIs(self.server.site, self.paris)  # the request's home stays
        self.paris.ha_client.call_service.assert_not_awaited()
        await self.server.execute_function("lock", {"entity": "porte", "home": "paris"})
        self.paris.ha_client.call_service.assert_awaited_once_with("lock", "lock", "lock.smart_lock_pro")

    async def test_the_other_home_unlocked_from_this_one(self):
        call = await self.offer({"entity": "porte", "home": "charras"})
        self.assertEqual(call["confirm"]["target"], "Porte d'entrée · Charras")
        self.server.new_request("phone42")
        reply = await self.server.confirm(call["confirm"]["id"])
        self.charras.ha_client.unlock.assert_awaited_once_with("lock.entree_porte_d_entree")
        self.paris.ha_client.unlock.assert_not_awaited()
        self.assertEqual(reply["input"], "Déverrouiller · Porte d'entrée · Charras")
        self.assertEqual(self.server.exchange_log.entries[-1]["site"], "paris")  # the page's, where it was asked

    async def test_the_other_home_in_effect(self):
        state = AsyncMock(return_value={"state": "locked"})
        self.assertTrue(await self.server._call_in_effect("lock", {"entity": "porte", "home": "charras"}, state))
        state.assert_awaited_once_with("lock.entree_porte_d_entree")

    def test_the_home_offered_where_another_may_be_named(self):
        tools = {t["name"]: t["parameters"]["properties"] for t in self.server._tools()}
        for name in ("lock", "unlock", "get_state"):
            self.assertEqual(tools[name]["home"]["enum"], ["paris", "charras"])
        self.assertNotIn("home", tools["turn_on"])
        del self.paris.ha_client.entities["lock.smart_lock_pro"]
        self.assertIn("unlock", {t["name"] for t in self.server._tools()})  # Charras's door, from Paris
        del self.charras.ha_client.entities["lock.entree_porte_d_entree"]
        self.assertNotIn("unlock", {t["name"] for t in self.server._tools()})
        one_home = get_tool_definitions(self.charras.ha_client, locks=True)
        self.assertNotIn("home", next(t for t in one_home if t["name"] == "lock")["parameters"]["properties"])

    def test_a_parameter_said_as_another_tools_is_in_that_tool(self):
        """« comme pour X » points to a tool given before it, which says that parameter in full (AD-115)."""
        every = get_tool_definitions(
            self.paris.ha_client, calendar_client=object(), music=True, homes=["paris", "charras"], locks=True,
            heating=["Auto"], alarm=["absence"], vacuum=True, vacuum_rooms=["cuisine"], vacuum_schedules=True,
            building_door=True, photos=True,
        )
        for tools in (every, self.server._tools()):
            seen = {}
            for tool in tools:
                for name, param in tool["parameters"]["properties"].items():
                    if said := re.search(r"comme pour (\w+)", param.get("description", "")):
                        self.assertIn(name, seen.get(said.group(1), {}), f"{tool['name']}.{name}")
                        self.assertNotIn("comme pour", seen[said.group(1)][name].get("description", ""))
                seen[tool["name"]] = tool["parameters"]["properties"]


# ---------------------------------------------------------------------------
# Tests: an alarm, armed by voice, disarmed only by a tap in the web app (AD-083)
# ---------------------------------------------------------------------------

ALARM = "alarm_control_panel.somfy_home_alarm_maison"


def alarm_panel(state: str = "disarmed", features: int = 14) -> dict:
    """Charras's Somfy as HA has it through SomfyProtect2MQTT (arm_away, arm_night and trigger: 14), and as
    refresh_entities keeps it, the home's one alarm: « Alarme »."""
    attributes = {"friendly_name": "Somfy Home Alarm Maison", "supported_features": features}
    return {"friendly_name": "Alarme", "domain": "alarm_control_panel", "state": state,
            "attributes": {**attributes, "code_arm_required": False, "code_format": None},
            "area_id": None, "area_name": ""}  # fmt: skip


class TestAlarm(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = make_client()
        self.client.entities[ALARM] = alarm_panel()

    def test_listed_resolved_and_said(self):
        self.assertIn("alarme: Alarme", self.client.get_entity_list_for_prompt())
        for name in ("alarme", "l'alarme", "Alarme"):
            self.assertEqual(self.client.resolve_all_entities(name), [ALARM], name)
        self.assertNotIn(ALARM, self.client.resolve_all_entities("porte"))
        self.assertFalse(self.client.needs_room("alarme"))  # the home's, as the heating
        for state, said in (
            ("disarmed", "Alarme désarmée"),
            ("armed_away", "Alarme armée en mode absence"),
            ("armed_night", "Alarme armée en mode nuit"),
            ("arming", "Alarme en cours d'armement"),
            ("triggered", "Alarme déclenchée"),
            ("unavailable", "Alarme ne répond pas (hors ligne)"),
        ):
            self.assertEqual(self.client.format_state_for_speech(ALARM, {"state": state, "attributes": {}}), said)

    def test_modes_by_supported_features(self):
        self.assertEqual(self.client.alarm_modes(), ["absence", "nuit"])
        self.client.entities[ALARM]["attributes"]["supported_features"] = 1 | 32
        self.assertEqual(self.client.alarm_modes(ALARM), ["présence", "vacances"])
        del self.client.entities[ALARM]
        self.assertEqual(self.client.alarm_modes(), [])

    def test_tools_offered_only_with_an_alarm(self):
        tools = {t["name"]: t for t in get_tool_definitions(self.client, alarm=["absence", "nuit"])}
        self.assertEqual(tools["arm_alarm"]["parameters"]["properties"]["mode"]["enum"], ["absence", "nuit"])
        self.assertIn("partielle", tools["arm_alarm"]["parameters"]["properties"]["mode"]["description"])
        self.assertIn("disarm_alarm", tools)
        self.assertFalse({"arm_alarm", "disarm_alarm"} & {t["name"] for t in get_tool_definitions(self.client)})

    async def test_ha_client_never_disarms_nor_triggers(self):
        for service in ("alarm_disarm", "alarm_trigger"):
            result = await self.client.call_service("alarm_control_panel", service, ALARM)  # no session: no HTTP
            self.assertRegex(result, "^Rien n.a été fait : (le désarmement ne se fait pas|l.alarme ne se déclenche)")

    async def test_the_siren_is_out_of_reach(self):
        """A switch of the alarm's maker is never an entity, even when HA could not say which they are."""
        client = self.client
        states = [
            {"entity_id": ALARM, "state": "disarmed", "attributes": alarm_panel()["attributes"]},
            {"entity_id": "switch.somfy_home_alarm_siren", "state": "off", "attributes": {"friendly_name": "Siren"}},
            {"entity_id": "switch.prise_salon", "state": "off", "attributes": {"friendly_name": "Prise salon"}},
        ]
        client._session = MagicMock()
        response = MagicMock(status=200, json=AsyncMock(return_value=states))
        client._session.get.return_value.__aenter__.return_value = response
        client._fetch_areas, client._fetch_entity_areas = AsyncMock(), AsyncMock(return_value={})
        client._fetch_screens = AsyncMock(return_value=[])
        for hidden in ({"switch.somfy_home_alarm_siren"}, None):  # then a failed read: the last list kept
            client._fetch_hidden = AsyncMock(return_value=hidden)
            await client.refresh_entities()
            self.assertEqual(set(client.entities), {ALARM, "switch.prise_salon"})
        self.assertEqual(client.entities[ALARM]["friendly_name"], "Alarme")  # the home's one

    async def arm(self, mode: str, *states: str) -> str:
        """arm(), the alarm read as `states` one after another, the last for good; the order sent faked."""
        reads = [{"state": state, "attributes": alarm_panel()["attributes"]} for state in states]
        self.client.get_entity_state = AsyncMock(side_effect=lambda _: reads.pop(0) if len(reads) > 1 else reads[0])
        self.client._send = AsyncMock(return_value=None)
        with patch("ha_client.asyncio.sleep", AsyncMock()):
            return await self.client.arm(ALARM, mode)

    async def test_armed_and_confirmed(self):
        armed = await self.arm("absence", "disarmed", "disarmed", "armed_away")
        self.assertEqual(armed, "Alarme armée en mode absence")
        self.client._send.assert_awaited_once_with("alarm_control_panel", "alarm_arm_away", ALARM)
        self.assertEqual(await self.arm("nuit", "disarmed", "arming"), "Alarme en cours d'armement")
        self.client._send.assert_awaited_once_with("alarm_control_panel", "alarm_arm_night", ALARM)
        # From the night to the whole house: it watches more
        self.assertEqual(await self.arm("absence", "armed_night", "armed_away"), "Alarme armée en mode absence")

    async def test_not_armed_unconfirmed(self):
        with patch("ha_client.ALARM_CONFIRM_SECONDS", 0):
            result = await self.arm("absence", "disarmed")
        self.assertTrue(result.startswith("Pas de confirmation : Alarme toujours désarmée"), result)

    async def test_nothing_sent(self):
        for mode, state, said in (
            ("nuit", "armed_night", "Alarme déjà armée en mode nuit"),
            # A lesser mode watches less: a disarm first, which takes the tap
            ("nuit", "armed_away", "il faut d'abord la désarmer"),
            ("absence", "triggered", "Rien n'a été fait : Alarme déclenchée"),
            ("présence", "disarmed", "pas de mode présence"),
        ):
            self.assertIn(said, await self.arm(mode, state), mode)
            self.client._send.assert_not_awaited()

    async def test_disarmed_and_confirmed(self):
        self.client.get_entity_state = AsyncMock(side_effect=[{"state": "armed_away"}, {"state": "disarmed"}])
        self.client._send = AsyncMock(return_value=None)
        with patch("ha_client.asyncio.sleep", AsyncMock()):
            self.assertEqual(await self.client.disarm(ALARM), "Alarme désarmée")
        self.client._send.assert_awaited_once_with("alarm_control_panel", "alarm_disarm", ALARM)

    def test_shortcut_in_effect(self):
        from voice_server import _device_in_effect

        self.assertTrue(_device_in_effect("arm_alarm", {"mode": "Nuit"}, {"state": "armed_night"}))
        self.assertTrue(_device_in_effect("arm_alarm", {"mode": "absence"}, {"state": "arming"}))
        self.assertFalse(_device_in_effect("arm_alarm", {"mode": "absence"}, {"state": "armed_night"}))
        self.assertFalse(_device_in_effect("arm_alarm", {}, {"state": "disarmed"}))

    def test_claims(self):
        self.assertTrue(claims_completed_action("J'ai armé l'alarme en mode nuit."))
        self.assertTrue(claims_completed_action("J'ai désarmé l'alarme."))
        self.assertFalse(claims_completed_action("L'alarme est armée en mode nuit."))


class TestAlarmFromTheServer(unittest.IsolatedAsyncioTestCase):
    """Charras's alarm armed by voice, from either home; disarmed by a tap on the button its request shows in
    the web app alone; Paris has none (AD-083)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        from web_ui import ExchangeLog

        server = self.server = make_server({"SITES": "paris,charras"})
        server.exchange_log = ExchangeLog(Path(tmp.name) / "exchanges.json")
        server.spotify, server.calendar_client = None, None
        self.paris, self.charras = server.sites
        for site in server.sites:
            site.ha_client = make_client()
            site.ha_client.call_service = AsyncMock(return_value="C'est fait")
        alarm = self.charras.ha_client
        alarm.entities = {ALARM: alarm_panel("armed_night")}
        alarm.get_entity_state = AsyncMock(return_value={"state": "armed_night"})
        alarm.arm = AsyncMock(return_value="Alarme armée en mode absence")
        alarm.disarm = AsyncMock(return_value="Alarme désarmée")
        server.site = self.charras

    async def run_call(self, function: str, args: dict, browser=None) -> dict:
        self.server.new_request(browser)
        call = {"function": function, "args": args}
        call["result"] = await self.server.execute_function(function, args, call)
        return call

    async def test_armed_in_the_mode_said(self):
        call = await self.run_call("arm_alarm", {"mode": "Absence"})
        self.assertEqual(call["result"], "Alarme armée en mode absence")
        self.charras.ha_client.arm.assert_awaited_once_with(ALARM, "absence")
        call = await self.run_call("arm_alarm", {})  # no mode: none guessed
        self.assertEqual(call["result"], "Rien n'a été fait : précise le mode (absence, nuit)")
        self.charras.ha_client.arm.assert_awaited_once()

    async def test_the_satellite_refuses_to_disarm(self):
        from voice_server import _NOTHING_DONE

        call = await self.run_call("disarm_alarm", {})
        self.assertIn("l'enceinte ne désarme pas l'alarme", call["result"])
        self.assertTrue(_NOTHING_DONE.search(call["result"]))
        self.assertNotIn("confirm", call)
        self.charras.ha_client.disarm.assert_not_awaited()
        self.assertEqual(self.server._refused("disarm_alarm", {}), call["result"])  # what a dry run gets too

    async def test_the_app_proposes_and_a_tap_disarms_once(self):
        from voice_server import _NOTHING_DONE

        call = await self.run_call("disarm_alarm", {}, "phone42")
        self.assertIn("l'alarme reste armée", call["result"])
        self.assertIn("bouton « Désarmer »", call["result"])
        self.assertIsNone(_NOTHING_DONE.search(call["result"]))
        self.assertEqual((call["confirm"]["action"], call["confirm"]["target"]), ("Désarmer", "Alarme · Charras"))
        self.charras.ha_client.disarm.assert_not_awaited()
        client = await app_client(self, self.server)
        offer = call["confirm"]["id"]
        another = await client.post("/api/confirm", json={"offer": offer, "client": "tablet7"})
        self.assertEqual(another.status, 410)
        tap = await client.post("/api/confirm", json={"offer": offer, "client": "phone42", "site": "charras"})
        self.assertEqual((await tap.json())["response"], "Alarme désarmée")
        self.charras.ha_client.disarm.assert_awaited_once_with(ALARM)
        self.charras.ha_client.call_service.assert_not_awaited()
        self.assertTrue(call["confirm"]["done"])
        entry = self.server.exchange_log.entries[-1]
        self.assertEqual((entry["source"], entry["input"]), ("confirm", "Désarmer · Alarme · Charras"))
        self.assertEqual(entry["tool_calls"][0]["function"], "disarm_alarm")
        again = await client.post("/api/confirm", json={"offer": offer, "client": "phone42"})
        self.assertEqual(again.status, 410)

    async def test_no_button_for_an_alarm_already_disarmed(self):
        self.charras.ha_client.get_entity_state.return_value = {"state": "disarmed"}
        call = await self.run_call("disarm_alarm", {}, "phone42")
        self.assertEqual(call["result"], "Alarme déjà désarmée")
        self.assertNotIn("confirm", call)

    async def test_from_paris(self):
        self.server.site = self.paris
        call = await self.run_call("arm_alarm", {"mode": "nuit", "home": "charras"})
        self.assertEqual(call["result"], "Alarme armée en mode absence (Charras)")
        self.charras.ha_client.arm.assert_awaited_once_with(ALARM, "nuit")
        self.assertIs(self.server.site, self.paris)
        call = await self.run_call("disarm_alarm", {"home": "charras"}, "phone42")
        self.assertEqual(call["confirm"]["target"], "Alarme · Charras")
        # No home said: Paris's, which has none; Charras's is never armed unasked, the model asks
        call = await self.run_call("arm_alarm", {"mode": "absence"})
        self.assertEqual(
            call["result"], "Rien n'a été fait : pas d'alarme ici. Il y en a une à Charras : demande si c'est celle-là"
        )
        self.charras.ha_client.arm.assert_awaited_once()

    def test_tools_and_their_home(self):
        tools = {t["name"]: t["parameters"]["properties"] for t in self.server._tools()}
        self.assertEqual(tools["arm_alarm"]["mode"]["enum"], ["absence", "nuit"])
        self.assertEqual(tools["disarm_alarm"]["home"]["enum"], ["paris", "charras"])
        self.charras.ha_client.entities = {}
        self.assertNotIn("arm_alarm", {t["name"] for t in self.server._tools()})


# ---------------------------------------------------------------------------
# Tests: the building's street door, opened by voice at any time, from either home (AD-111)
# ---------------------------------------------------------------------------

DOOR_BUTTON, RING = "button.comelit_open_door", "binary_sensor.comelit_incoming_call"


def history_answer(*states: str, status: int = 200) -> MagicMock:
    """HA's session, answering the ring sensor's history of the last minute with these states."""
    session = MagicMock()
    response = MagicMock(status=status, json=AsyncMock(return_value=[[{"state": s} for s in states]] if states else []))
    session.get.return_value.__aenter__.return_value = response
    return session


# What the web app shows of the building door opened where no model spoke (AD-120)
DOOR_SENT = (
    "Ordre d'ouverture envoyé à la porte de l'immeuble : elle se débloquera dans quelques secondes, il faudra la "
    "pousser"
)


class TestBuildingDoor(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = make_client()
        self.client.building_door = {"button": DOOR_BUTTON, "ring": RING}

    async def test_found_by_the_button_the_config_names(self):
        """A door is the button config.local.json names, when this HA has it; no other button ever is, and it is
        no device the other tools reach."""
        client = make_client()
        states = [
            {"entity_id": DOOR_BUTTON, "state": "unknown", "attributes": {"friendly_name": "Comelit Open Door"}},
            {"entity_id": "button.freebox_reboot", "state": "unknown", "attributes": {"friendly_name": "Reboot"}},
        ]
        client._session = MagicMock()
        response = MagicMock(status=200, json=AsyncMock(return_value=states))
        client._session.get.return_value.__aenter__.return_value = response
        client._fetch_areas, client._fetch_entity_areas = AsyncMock(), AsyncMock(return_value={})
        client._fetch_hidden, client._fetch_screens = AsyncMock(return_value=set()), AsyncMock(return_value=[])
        client._loaded = AsyncMock(return_value=False)
        for doors, found in (
            ({DOOR_BUTTON: {"ring": RING}}, {"button": DOOR_BUTTON, "ring": RING}),
            ({"button.comelit_other": {"ring": RING}}, None),  # Charras: its HA has no such button
            ({}, None),
        ):
            with patch.dict("ha_client.LOCAL_CONFIG", {"building_doors": doors}):
                await client.refresh_entities()
            self.assertEqual(client.building_door, found)
            self.assertEqual(client.entities, {})

    async def test_call_service_presses_no_button(self):
        """Whatever route a call takes, no button is pressed there, the door's included: open_building_door's alone."""
        self.client._post_service = AsyncMock(return_value=(200, None))
        for button in (DOOR_BUTTON, "button.freebox_reboot"):
            result = await self.client.call_service("button", "press", button)
            self.assertEqual(result, "Rien n'a été fait : aucun bouton ne se presse d'ici")
        self.client._post_service.assert_not_awaited()

    async def test_pressed_and_said_sent_not_open(self):
        """Nothing says the door opened: its board takes up to ~6 s, and HA's press answers at once."""
        from voice_server import _NOTHING_DONE

        self.client.get_entity_state = AsyncMock(return_value={"state": "2026-11-19T07:22:02+00:00"})
        self.client._post_service = AsyncMock(return_value=(200, None))
        result = await self.client.open_building_door()
        self.client._post_service.assert_awaited_once_with("button", "press", {"entity_id": DOOR_BUTTON})
        # The words AD-111 measured, the model's to the letter: without the last sentence, 10 replies of 60 said it
        # « déverrouillée »; the web app, which shows the result where no model spoke, shows what was done (AD-120)
        self.assertEqual(
            result,
            "Ordre d'ouverture envoyé à la porte de l'immeuble : elle se débloquera dans quelques secondes, il faudra "
            "la pousser. Dis que l'ordre est envoyé, pas qu'elle est ouverte ou déverrouillée",
        )
        self.assertEqual(result.shown, DOOR_SENT)
        self.assertIsNone(_NOTHING_DONE.search(result))  # the app does not show it failed

    async def test_not_pressed_offline_nor_said_done_on_failure(self):
        from voice_server import _NOTHING_DONE

        self.client._post_service = AsyncMock(return_value=(200, None))
        self.client.get_entity_state = AsyncMock(return_value={"state": "unavailable"})
        offline = await self.client.open_building_door()
        self.assertEqual(offline, "Rien n'a été fait : la porte de l'immeuble ne répond pas (hors ligne)")
        self.client._post_service.assert_not_awaited()
        self.client.get_entity_state.return_value = {"state": "unknown"}  # never pressed since HA has it
        for status, said in ((500, "erreur de Home Assistant"), (None, "Home Assistant injoignable")):
            self.client._post_service.return_value = (status, None)
            result = await self.client.open_building_door()
            self.assertEqual(result, f"Rien n'a été fait : {said}")
            self.assertTrue(_NOTHING_DONE.search(result))
        self.client.building_door = None
        self.assertEqual(await self.client.open_building_door(), "Rien n'a été fait : pas de porte d'immeuble ici")

    async def test_a_ring_by_the_history_of_the_last_minute(self):
        """The ring sensor on at some moment of the last minute is a ring, off since or not; the board back on the
        Wi-Fi (unavailable, then off), as on 2026-11-18 at 21:45 UTC, is none."""
        for states, rang in (
            (("on",), True),
            (("off", "on", "off"), True),
            (("off",), False),
            (("unavailable", "off"), False),
            ((), False),  # the sensor in no history
        ):
            self.client._session = history_answer(*states)
            self.assertEqual(await self.client.rang(), rang, states)
        url, kwargs = self.client._session.get.call_args.args[0], self.client._session.get.call_args.kwargs
        self.assertRegex(url, r"^http://fake/api/history/period/\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(kwargs["params"]["filter_entity_id"], RING)
        self.client._session = history_answer("on", status=500)
        self.assertFalse(await self.client.rang())
        self.client._session.get.side_effect = asyncio.TimeoutError
        self.assertFalse(await self.client.rang())  # not said: « ouvre la porte » stays the flat's
        self.client._session = history_answer("on")
        self.client.building_door = {"button": DOOR_BUTTON, "ring": None}
        self.assertFalse(await self.client.rang())
        self.client.building_door = None
        self.assertFalse(await self.client.rang())
        self.client._session.get.assert_not_called()

    def test_offered_only_with_a_building_door(self):
        self.assertIn("open_building_door", {t["name"] for t in get_tool_definitions(self.client, building_door=True)})
        self.assertNotIn("open_building_door", {t["name"] for t in get_tool_definitions(self.client)})


class TestBuildingDoorFromTheServer(unittest.IsolatedAsyncioTestCase):
    """Paris's building door opened from the satellite and the web app alike, with no tap; from Charras, which has
    none, only when the call names Paris (AD-111)."""

    def setUp(self):
        from ha_client import BUILDING_DOOR_OPENED
        from web_ui import ExchangeLog

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        server = self.server = make_server({"SITES": "paris,charras"})
        server.exchange_log = ExchangeLog(Path(tmp.name) / "exchanges.json")
        server.spotify, server.calendar_client = None, None
        server._keep_llm_loaded = lambda: None
        self.paris, self.charras = server.sites
        for site in server.sites:
            site.ha_client = make_client()
            site.ha_client.call_service = AsyncMock(return_value="C'est fait")
            site.ha_client.rang = AsyncMock(return_value=False)
        self.door = self.paris.ha_client
        self.door.building_door = {"button": DOOR_BUTTON, "ring": RING}
        self.door.open_building_door = AsyncMock(return_value=BUILDING_DOOR_OPENED)
        server.site = self.paris

    async def run_call(self, args: dict, browser=None) -> dict:
        self.server.new_request(browser)
        call = {"function": "open_building_door", "args": args}
        call["result"] = await self.server.execute_function("open_building_door", args, call)
        return call

    async def test_opened_from_the_satellite_and_the_app_with_no_tap(self):
        for browser in (None, "phone42"):
            call = await self.run_call({}, browser)
            self.assertTrue(call["result"].startswith("Ordre d'ouverture envoyé"), browser)
            self.assertNotIn("confirm", call)
        self.assertEqual(self.door.open_building_door.await_count, 2)
        self.assertEqual(self.server._offers, {})
        self.assertIsNone(self.server._refused("open_building_door", {}))  # what a dry run gets: « OK »
        self.door.call_service.assert_not_awaited()

    async def test_from_charras_only_named(self):
        self.server.site = self.charras
        call = await self.run_call({})
        self.assertEqual(
            call["result"],
            "Rien n'a été fait, aucune porte ouverte : Charras n'a pas de porte d'immeuble. "
            "Celle de Paris reste fermée : demande si c'est celle-là",
        )
        self.door.open_building_door.assert_not_awaited()
        call = await self.run_call({"home": "paris"})
        self.assertTrue(call["result"].endswith("(Paris)"), call["result"])
        self.door.open_building_door.assert_awaited_once()
        self.assertIs(self.server.site, self.charras)  # the request's home stays
        self.door.building_door = None
        self.assertEqual((await self.run_call({}))["result"], "Rien n'a été fait : pas de porte d'immeuble ici")

    def test_offered_where_some_home_has_one(self):
        tools = {t["name"]: t["parameters"]["properties"] for t in self.server._tools()}
        self.assertEqual(tools["open_building_door"]["home"]["enum"], ["paris", "charras"])
        self.door.building_door = None
        self.assertNotIn("open_building_door", {t["name"] for t in self.server._tools()})

    async def test_a_shortcut_shows_what_was_done_not_the_models_words(self):
        """On 2026-11-22 and 23 the shortcut « Porte de l'immeuble » showed « … Dis que l'ordre est envoyé, pas
        qu'elle est ouverte ou déverrouillée », its result as is: no model spoke (AD-120)."""
        from ha_client import BUILDING_DOOR_OPENED

        for site, args, said in ((self.paris, {}, ""), (self.charras, {"home": "paris"}, " (Paris)")):
            self.server.site = site
            self.server.new_request("phone42")
            await self.server.redo([{"function": "open_building_door", "args": args}], "Porte de l'immeuble")
            entry = self.server.exchange_log.entries[-1]
            self.assertEqual(entry["response"], DOOR_SENT + said)
            self.assertEqual(entry["tool_calls"][0]["result"], BUILDING_DOOR_OPENED + said)  # as the model reads it
            self.assertTrue(entry["tool_calls"][0]["redo"])
        self.assertEqual(self.door.open_building_door.await_count, 2)

    async def test_a_shortcut_never_in_effect(self):
        from voice_server import _redoable

        self.assertTrue(_redoable("open_building_door", {}))
        self.assertFalse(await self.server._call_in_effect("open_building_door", {}, AsyncMock()))

    async def ask(self, text: str, dry_run: bool = False) -> list:
        """A request at the home served, the model calling open_building_door: the messages it was given."""
        call = {"id": "c1", "function": {"name": "open_building_door", "arguments": "{}"}}
        replies = [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "assistant", "content": "Ok."}]
        with patch("llm.chat_completion", AsyncMock(side_effect=replies)) as completion:
            await self.server.process_with_llm(None, text, dry_run=dry_run)
        return completion.await_args_list[0].args[3]

    async def test_the_model_silent_its_words_left_out(self):
        """The model's reply empty after the call: the results are said, as a shortcut's (AD-120)."""
        call = {"id": "c1", "function": {"name": "open_building_door", "arguments": "{}"}}
        replies = [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "assistant", "content": ""}]
        self.server.new_request()
        with patch("llm.chat_completion", AsyncMock(side_effect=replies)):
            self.assertEqual(await self.server.process_with_llm(None, "ouvre la porte de l'immeuble"), DOOR_SENT)

    async def test_a_dry_run_presses_nothing(self):
        self.server.new_request()
        await self.ask("ouvre la porte de l'immeuble", dry_run=True)
        self.assertEqual(self.server._last_tool_calls[0]["result"], "OK")
        self.door.open_building_door.assert_not_awaited()

    async def test_a_ring_said_to_the_model_at_its_home_alone(self):
        """Plain « ouvre la porte » is the building's just after a ring: the context message says it, then only."""
        from voice_server import _RANG

        def context(messages: list) -> str:
            return next(m["content"] for m in messages[1:] if m["content"].startswith("Date et heure actuelles"))

        self.door.rang.return_value = True
        self.server.new_request()
        self.assertIn(_RANG, context(await self.ask("ouvre la porte")))
        self.server.site = self.charras  # the ring is Paris's: at Charras, « ouvre la porte » is Charras's
        self.server.new_request()
        self.assertNotIn(_RANG, context(await self.ask("ouvre la porte")))
        self.server.site = self.paris
        self.door.rang.reset_mock()
        self.server.new_request()  # about no door: HA's history not read, 40 to 60 ms saved
        self.assertNotIn(_RANG, context(await self.ask("quelle heure est-il ?")))
        self.door.rang.assert_not_awaited()
        self.door.rang.return_value = False
        self.server.new_request()
        messages = await self.ask("ouvre la porte")
        self.assertNotIn(_RANG, context(messages))
        self.assertNotIn("sonner", messages[0]["content"])  # the system prompt never changes with a ring


# ---------------------------------------------------------------------------
# Tests: a robot vacuum, started, paused or sent home by voice (AD-106)
# ---------------------------------------------------------------------------

VACUUM = "vacuum.parispi"


def robot_vacuum(state: str = "docked", status: str = "Charging") -> dict:
    """Paris's Roomba i5 as HA's iRobot integration has it (start, state, locate, send_command, return_home, stop,
    pause: 13084), and as refresh_entities keeps it, the home's one vacuum: « Aspirateur », in its dock's room."""
    attributes = {"friendly_name": "Parispi", "supported_features": 13084, "status": status, "bin_full": False}
    return {"friendly_name": "Aspirateur", "domain": "vacuum", "state": state, "attributes": attributes,
            "area_id": "living_room", "area_name": "Living Room"}  # fmt: skip


# Paris's flat as the Roomba's map has it, the app's names said as HA's areas (AD-107)
ROOMBA_MAP = {
    "pmap_id": "o04SgdBESJqT3WlpquN87A",
    "user_pmapv_id": "240326T112356",
    "rooms": {
        "Salon": "1", "Salle à manger": "2", "Chambre parents": "5", "Toilettes": "8", "Entrée": "17",
        "Salle de bain": "18", "Chambre invités": "19", "Couloir": "20", "Chambre Charlie": "3", "Chambre Zoé": "4",
        "Cuisine": "7",
    },
}  # fmt: skip


def roomba_map(test):
    """The Roomba's map in config.local.json, and the room group « enfants », for this test."""
    test.enterContext(patch.dict("ha_client.LOCAL_CONFIG", {"vacuum_rooms": {VACUUM: ROOMBA_MAP}}))
    test.enterContext(patch.dict("ha_client.LOCAL_CONFIG", {"room_groups": TestResolveAllEntities.ROOM_GROUPS}))


class TestVacuum(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = make_client()
        self.client.entities[VACUUM] = robot_vacuum()

    def test_listed_resolved_and_said(self):
        self.assertIn("aspirateur: Aspirateur", self.client.get_entity_list_for_prompt())
        for name in ("aspirateur", "l'aspirateur", "Aspirateur", "robot", "roomba"):
            self.assertEqual(self.client.resolve_all_entities(name), [VACUUM], name)
        self.assertNotIn(VACUUM, self.client.resolve_all_entities("lumières", room="Living Room"))
        self.assertFalse(self.client.needs_room("aspirateur"))  # the home's: it cleans all of it
        for state, status, said in (
            ("docked", "Charging", "Aspirateur sur sa base, en charge"),
            ("cleaning", "Running", "Aspirateur en train de faire le ménage"),
            ("returning", "End Mission", "Aspirateur en train de rentrer à sa base"),
            ("error", "Error", "Aspirateur en erreur"),
            ("unavailable", "", "Aspirateur ne répond pas (hors ligne)"),
        ):
            state_data = {"state": state, "attributes": {"status": status}}
            self.assertEqual(self.client.format_state_for_speech(VACUUM, state_data), said)

    async def test_its_battery_said(self):
        states = {VACUUM: {"state": "docked", "attributes": {"status": "Charging"}}, "sensor.parispi_battery": {"state": "14"}}
        self.client.get_entity_state = AsyncMock(side_effect=lambda eid, **_: states.get(eid))
        self.assertEqual(await self.client.spoken_state(VACUUM), "Aspirateur sur sa base, en charge, batterie à 14 %")
        del states["sensor.parispi_battery"]
        self.assertEqual(await self.client.spoken_state(VACUUM), "Aspirateur sur sa base, en charge")

    async def test_the_one_vacuum_is_aspirateur(self):
        client = self.client
        states = [{"entity_id": VACUUM, "state": "docked", "attributes": robot_vacuum()["attributes"]}]
        client._session = MagicMock()
        response = MagicMock(status=200, json=AsyncMock(return_value=states))
        client._session.get.return_value.__aenter__.return_value = response
        client._fetch_areas, client._fetch_entity_areas = AsyncMock(), AsyncMock(return_value={})
        client._fetch_screens, client._fetch_hidden = AsyncMock(return_value=[]), AsyncMock(return_value=set())
        await client.refresh_entities()
        self.assertEqual(client.entities[VACUUM]["friendly_name"], "Aspirateur")

    async def act(self, action: str, *states: str, room: str = "") -> str:
        """vacuum(), the robot read as `states` one after another, the last for good; the order sent faked."""
        reads = [{"state": state, "attributes": {}} for state in states]
        self.client.get_entity_state = AsyncMock(side_effect=lambda _: reads.pop(0) if len(reads) > 1 else reads[0])
        self.client._send = AsyncMock(return_value=None)
        with patch("ha_client.asyncio.sleep", AsyncMock()):
            return await self.client.vacuum(VACUUM, action, room)

    async def test_done_and_confirmed(self):
        for action, states, said in (
            ("start", ("docked", "docked", "cleaning"), "Aspirateur lancé dans tout le logement"),
            ("pause", ("cleaning", "paused"), "Aspirateur en pause"),
            ("return_to_base", ("paused", "returning"), "Aspirateur renvoyé à sa base"),
        ):
            self.assertEqual(await self.act(action, *states), said, action)
            self.client._send.assert_awaited_once_with("vacuum", action, VACUUM)

    async def test_not_sent_when_already_so(self):
        """A start while it cleans would begin its round again."""
        for action, state, said in (
            ("start", "cleaning", "Aspirateur déjà en train de faire le ménage"),
            ("return_to_base", "docked", "Aspirateur déjà sur sa base"),
            ("pause", "docked", "Aspirateur déjà sur sa base"),
            ("start", "unavailable", "Aspirateur ne répond pas (hors ligne)"),  # off the Wi-Fi: HA would drop it
        ):
            self.assertEqual(await self.act(action, state), said, action)
            self.client._send.assert_not_awaited()

    async def test_not_started_unconfirmed(self):
        """The robot may refuse what HA handed on: a flat battery, a full bin."""
        with patch("ha_client.VACUUM_CONFIRM_SECONDS", 0):
            result = await self.act("start", "docked")
        from voice_server import _NOTHING_DONE

        self.assertEqual(result, "Pas de confirmation : Aspirateur toujours sur sa base 0 secondes après l'ordre")
        self.assertTrue(_NOTHING_DONE.search(result))

    def test_tool_offered_only_with_a_vacuum(self):
        tools = {t["name"]: t for t in get_tool_definitions(self.client, vacuum=True)}
        properties = tools["vacuum"]["parameters"]["properties"]
        self.assertEqual(properties["action"]["enum"], ["start", "pause", "return_to_base"])
        self.assertNotIn("room", properties)  # no map: the whole home only
        self.assertNotIn("vacuum", {t["name"] for t in get_tool_definitions(self.client)})
        rooms = ["Salon", "Cuisine"]
        tools = {t["name"]: t for t in get_tool_definitions(self.client, vacuum=True, vacuum_rooms=rooms)}
        self.assertTrue(tools["vacuum"]["parameters"]["properties"]["room"]["description"].endswith(": Salon, Cuisine"))
        self.assertIn("certaines pièces", tools["vacuum"]["description"])

    def test_rooms_named(self):
        roomba_map(self)
        known = list(ROOMBA_MAP["rooms"])
        for room, found, unknown in (
            ("Cuisine", ["Cuisine"], []),
            ("la cuisine et la salle à manger", ["Cuisine", "Salle à manger"], []),  # in the order said
            ("salon, entrée", ["Salon", "Entrée"], []),
            ("chambre de Zoé", ["Chambre Zoé"], []),
            ("Chambre Zoe", ["Chambre Zoé"], []),
            ("enfants", ["Chambre Charlie", "Chambre Zoé"], []),  # a room group
            ("les chambres des enfants", ["Chambre Charlie", "Chambre Zoé"], []),
            ("la chambre", ["Chambre parents", "Chambre invités", "Chambre Charlie", "Chambre Zoé"], []),
            ("les chambres", [], ["les chambres"]),  # as the lights' rooms: the model has the map's names
            ("la salle de bains", ["Salle de bain"], []),
            ("salle de bain de Zoé", ["Salle de bain"], []),  # the one the robot knows
            ("les toilettes", ["Toilettes"], []),
            ("cuisine et garage", ["Cuisine"], ["garage"]),
            ("buanderie", [], ["buanderie"]),
        ):
            self.assertEqual(make_client().rooms_named(room, known), (found, unknown), room)

    async def test_started_in_the_rooms_said(self):
        roomba_map(self)
        said = await self.act("start", "docked", "cleaning", room="la cuisine et la salle à manger")
        self.assertEqual(said, "Aspirateur lancé dans ces pièces seulement : Cuisine, Salle à manger")
        regions = [{"region_id": "7", "type": "rid"}, {"region_id": "2", "type": "rid"}]
        params = {"ordered": 1, "pmap_id": ROOMBA_MAP["pmap_id"], "regions": regions, "user_pmapv_id": "240326T112356"}
        self.client._send.assert_awaited_once_with("vacuum", "send_command", VACUUM, command="start", params=params)

    async def test_whole_home_or_no_room_kept(self):
        roomba_map(self)
        for room in ("partout", "tout le logement", "toutes les pièces", "l'appartement"):
            said = await self.act("start", "docked", "cleaning", room=room)
            self.assertEqual(said, "Aspirateur lancé dans tout le logement", room)
            self.client._send.assert_awaited_once_with("vacuum", "start", VACUUM)
        self.assertEqual(await self.act("pause", "cleaning", "paused", room="Cuisine"), "Aspirateur en pause")
        self.client._send.assert_awaited_once_with("vacuum", "pause", VACUUM)

    async def test_a_room_it_does_not_know(self):
        roomba_map(self)
        said = await self.act("start", "docked", room="garage")
        self.assertTrue(said.startswith("Rien n'a été fait : Aspirateur ne connaît pas « garage ». Ses pièces : Salon"))
        self.client._send.assert_not_awaited()
        with patch.dict("ha_client.LOCAL_CONFIG", {"vacuum_rooms": {}}):  # no map: never the whole home instead
            said = await self.act("start", "docked", room="Cuisine")
        self.assertTrue(said.startswith("Rien n'a été fait : Aspirateur ne connaît pas les pièces"), said)
        self.client._send.assert_not_awaited()

    def test_shortcut_in_effect(self):
        from voice_server import _device_in_effect

        self.assertTrue(_device_in_effect("vacuum", {"action": "start"}, {"state": "cleaning"}))
        self.assertTrue(_device_in_effect("vacuum", {"action": "return_to_base"}, {"state": "docked"}))
        self.assertFalse(_device_in_effect("vacuum", {"action": "start"}, {"state": "docked"}))
        self.assertFalse(_device_in_effect("vacuum", {}, {"state": "cleaning"}))

    def test_claims(self):
        self.assertTrue(claims_completed_action("J'ai lancé l'aspirateur."))
        self.assertTrue(claims_completed_action("Je renvoie l'aspirateur à sa base."))
        self.assertFalse(claims_completed_action("L'aspirateur est sur sa base."))


class TestVacuumFromTheServer(unittest.IsolatedAsyncioTestCase):
    """Paris's vacuum, from either home; Charras has none, and never gets Paris's unasked (AD-106)."""

    def setUp(self):
        server = self.server = make_server({"SITES": "paris,charras"})
        server.spotify, server.calendar_client = None, None
        self.paris, self.charras = server.sites
        for site in server.sites:
            site.ha_client = make_client()
            site.ha_client.call_service = AsyncMock(return_value="C'est fait")
            site.ha_client.reachable = AsyncMock(side_effect=lambda ids: ids)
        robot = self.paris.ha_client
        robot.entities[VACUUM] = robot_vacuum()
        robot.vacuum = AsyncMock(return_value="Aspirateur lancé")
        server.site = self.paris

    async def run_call(self, function: str, args: dict) -> str:
        self.server.new_request(None)
        return await self.server.execute_function(function, args, {"function": function, "args": args})

    async def test_started_in_the_action_said(self):
        self.assertEqual(await self.run_call("vacuum", {"action": "start"}), "Aspirateur lancé")
        self.paris.ha_client.vacuum.assert_awaited_once_with(VACUUM, "start", "")
        self.paris.ha_client.call_service.assert_not_awaited()
        result = await self.run_call("vacuum", {"action": "stop"})  # none guessed
        self.assertEqual(result, "Rien n'a été fait : précise l'action (start, pause, return_to_base)")
        self.paris.ha_client.vacuum.assert_awaited_once()

    async def test_from_charras(self):
        self.server.site = self.charras
        result = await self.run_call("vacuum", {"action": "start"})  # no home said: never Paris's unasked
        self.assertEqual(result, "Rien n'a été fait : pas d'aspirateur ici. Il y en a un à Paris : demande si c'est celui-là")
        self.paris.ha_client.vacuum.assert_not_awaited()
        self.assertEqual(await self.run_call("vacuum", {"action": "start", "home": "paris"}), "Aspirateur lancé (Paris)")
        self.paris.ha_client.vacuum.assert_awaited_once_with(VACUUM, "start", "")
        self.assertIs(self.server.site, self.charras)

    async def test_its_room_is_where_it_cleans(self):
        """Not where it is: the robot's dock is in the living room, and « dans la cuisine » found no vacuum there."""
        self.assertEqual(await self.run_call("vacuum", {"action": "start", "room": "Cuisine"}), "Aspirateur lancé")
        self.paris.ha_client.vacuum.assert_awaited_once_with(VACUUM, "start", "Cuisine")
        self.assertEqual(self.paris.ha_client.resolve_all_entities("aspirateur", room="Cuisine"), [VACUUM])
        # « partout », the default anyway: no « which room? » when the request said none
        self.assertEqual(await self.run_call("vacuum", {"action": "start", "room": "partout"}), "Aspirateur lancé")

    def test_tool_and_its_home(self):
        tools = {t["name"]: t["parameters"]["properties"] for t in self.server._tools()}
        self.assertEqual(tools["vacuum"]["home"]["enum"], ["paris", "charras"])
        self.assertNotIn("room", tools["vacuum"])
        roomba_map(self)  # its rooms, from the home that has it
        tools = {t["name"]: t["parameters"]["properties"] for t in self.server._tools()}
        self.assertIn(": Salon, Salle à manger, Chambre parents,", tools["vacuum"]["room"]["description"])
        del self.paris.ha_client.entities[VACUUM]
        self.assertNotIn("vacuum", {t["name"] for t in self.server._tools()})


# Paris's Roomba's schedules on 2026-11-15 (AD-108)
def paris_schedule() -> list[dict]:
    from ha_client import rooms_params

    def entry(on: bool, days: list, hour: int, minute: int, *regions: str) -> dict:
        cmd = {"command": "start", **(rooms_params(ROOMBA_MAP, list(regions)) if regions else {})}
        return {"enabled": on, "type": 0, "start": {"day": days, "hour": hour, "min": minute}, "cmd": cmd}

    return [entry(True, [1, 4], 8, 30), entry(False, [3], 9, 0, "3", "4", "20"), entry(True, [5], 9, 0, "2", "7")]


class FakeRoombaSchedule:
    """Paris HA's roomba_schedule services, as its custom integration answers them (home-infra paris/
    custom_components/roomba_schedule), over a robot that takes every list sent."""

    def __init__(self):
        self.schedule, self.held, self.until, self.sent = paris_schedule(), None, None, []

    def answer(self, service: str, data: dict) -> dict:
        same = lambda a, b: {**a, "enabled": None} == {**b, "enabled": None}  # noqa: E731
        changed = []
        if service == "set":
            self.schedule = copy.deepcopy(data["schedule"])
        elif service == "suspend":
            if changed := [{**e, "enabled": False} for e in self.schedule if e["enabled"]]:
                self.held = [{**e, "enabled": True} for e in changed]
                self.schedule = [{**e, "enabled": False} for e in self.schedule]
            if self.held is not None:
                self.until = data.get("until")
        elif service == "resume":
            new = [{**e, "enabled": True} if any(same(e, k) for k in self.held or []) else e for e in self.schedule]
            changed = [e for e, was in zip(new, self.schedule) if e != was]
            self.schedule, self.held, self.until = new, None, None
        if service != "get":
            self.sent.append((service, data))
            return {"schedule": copy.deepcopy(self.schedule), "confirmed": True, "changed": changed}
        return {"schedule": copy.deepcopy(self.schedule), "suspended": self.held is not None, "until": self.until}


class TestVacuumSchedules(unittest.IsolatedAsyncioTestCase):
    """The Roomba's own weekly schedules, by voice, through Paris's roomba_schedule services (AD-108)."""

    def setUp(self):
        import vacuum_schedules

        self.vs = vacuum_schedules
        roomba_map(self)
        self.client = make_client()
        self.client.entities[VACUUM] = robot_vacuum()
        self.robot = FakeRoombaSchedule()

        async def service(domain, service, entity_id, **data):
            self.assertEqual((domain, entity_id), ("roomba_schedule", VACUUM))
            return self.robot.answer(service, data)

        self.client.service_response = AsyncMock(side_effect=service)

    async def run_tool(self, action: str, **args) -> str:
        return await self.vs.run(self.client, VACUUM, {"action": action, **args})

    def words(self) -> str:
        return self.vs.schedule_words(self.robot.schedule, ROOMBA_MAP)

    def test_said(self):
        self.assertEqual(
            self.words(),
            "Lundi et jeudi à 8 h 30 : tout le logement. Mercredi à 9 h, désactivée : Chambre Charlie, Chambre Zoé, "
            "Couloir. Vendredi à 9 h : Salle à manger, Cuisine",
        )
        self.assertEqual(self.vs.days_words([0, 6, 1]), "lundi, samedi et dimanche")  # Monday first

    def test_days_and_times_read(self):
        for text, day in (("mardi", 2), ("le dimanche", 0), ("Les lundis", 1), ("Vendredi", 5)):
            self.assertEqual(self.vs.day_of(text), day, text)
        for text, at in (("9:30", (9, 30)), ("9h30", (9, 30)), ("10 h", (10, 0)), ("08:05", (8, 5))):
            self.assertEqual(self.vs.time_of(text), at, text)
        for wrong in ("demain", None):
            self.assertRaises(self.vs.Refusal, self.vs.day_of, wrong)
        for wrong in ("25:00", "midi", "9:75"):
            self.assertRaises(self.vs.Refusal, self.vs.time_of, wrong)

    async def test_shown(self):
        self.assertEqual(await self.run_tool("show"), f"Programmations de l'aspirateur : {self.words()}.")
        self.assertEqual(self.robot.sent, [])

    async def test_another_hour_than_the_day_s_only_one(self):
        said = await self.run_tool("remove", day="vendredi", time="14:00")
        self.assertIn("pas de programmation le vendredi à cette heure", said)
        self.assertEqual(self.robot.sent, [])

    async def test_a_room_left_out_of_one_day(self):
        """« Le lundi, pas la chambre de Zoé »: Monday split off Monday and Thursday, the whole flat but hers."""
        said = await self.run_tool("change", day="lundi", except_room="chambre de Zoé")
        self.assertTrue(said.startswith("Programmation changée : lundi à 8 h 30 : Salon, Salle à manger, "), said)
        self.assertNotIn("Zoé", said)
        thursday, monday = self.robot.schedule[:2]
        self.assertEqual((thursday["start"]["day"], thursday["cmd"]), ([4], {"command": "start"}))
        self.assertEqual(monday["start"], {"day": [1], "hour": 8, "min": 30})
        self.assertEqual(self.vs.regions(monday), ["1", "2", "5", "8", "17", "18", "19", "20", "3", "7"])
        self.assertEqual(monday["cmd"]["pmap_id"], ROOMBA_MAP["pmap_id"])

    async def test_added_moved_removed(self):
        said = await self.run_tool("add", day="samedi", time="10:00", room="la cuisine")
        self.assertEqual(said, "Programmation ajoutée : samedi à 10 h : Cuisine")
        said = await self.run_tool("change", day="vendredi", time="14:15")
        self.assertEqual(said, "Programmation changée : vendredi à 14 h 15 : Salle à manger, Cuisine")
        said = await self.run_tool("change", day="vendredi", room="tout")
        self.assertEqual(said, "Programmation changée : vendredi à 14 h 15 : tout le logement")
        said = await self.run_tool("remove", day="mercredi")
        wednesday = "mercredi à 9 h, désactivée : Chambre Charlie, Chambre Zoé, Couloir"
        self.assertEqual(said, f"Programmation supprimée : {wednesday}")
        self.assertEqual([e["start"]["day"] for e in self.robot.schedule], [[1, 4], [5], [6]])

    async def test_refused(self):
        for action, args, said in (
            ("change", {"day": "mardi", "time": "9:00"}, "Rien n'a été fait : pas de programmation le mardi. Lundi et jeudi"),
            ("change", {"day": "mercredi"}, "Rien n'a été fait : précise ce qui change"),
            ("change", {"day": "vendredi", "except_room": "salle à manger, cuisine"}, "Rien n'a été fait : il ne resterait aucune pièce"),
            ("change", {"day": "vendredi", "except_room": "garage"}, "Rien n'a été fait : « garage » n'est pas dans cette programmation"),
            ("add", {"day": "samedi", "time": "10:00", "room": "garage"}, "Rien n'a été fait : l'aspirateur ne connaît pas « garage »"),
            ("add", {"day": "samedi"}, "Rien n'a été fait : précise l'heure"),
            ("enable", {"day": "mardi"}, "Rien n'a été fait : pas de programmation le mardi"),
            ("disable", {"day": "mercredi"}, "Rien n'a été fait : déjà ainsi"),
            ("disable", {"until": "le 28"}, "Rien n'a été fait : précise la date de retour"),
            ("start", {}, "Rien n'a été fait : précise l'action"),
        ):  # fmt: skip
            result = await self.run_tool(action, **args)
            self.assertTrue(result.startswith(said), result)
        self.assertEqual(self.robot.sent, [])

    async def test_holidays(self):
        """Off until the day back, Home Assistant turning them on then; back, those that were on (AD-108)."""
        said = await self.run_tool("disable", until="2026-11-28")
        self.assertEqual(
            said,
            "Programmations désactivées jusqu'au 28 novembre, remises ce jour-là : lundi et jeudi à 8 h 30 : tout le "
            "logement; vendredi à 9 h : Salle à manger, Cuisine",
        )
        self.assertEqual(self.robot.sent, [("suspend", {"until": "2026-11-28"})])
        said = await self.run_tool("disable", until="2026-11-30")  # « finalement jusqu'au 30 »
        self.assertEqual(said, "Programmations déjà désactivées, remises le 30 novembre")
        self.assertTrue((await self.run_tool("show")).endswith(" Suspendues jusqu'au 30 novembre."))
        said = await self.run_tool("enable")  # back early: not Wednesday's, off before
        self.assertTrue(said.startswith("Programmations activées : lundi et jeudi à 8 h 30 : tout le logement; "), said)
        self.assertEqual([e["enabled"] for e in self.robot.schedule], [True, False, True])
        await self.run_tool("enable")  # none held: every one, Wednesday's too
        self.assertEqual([e["enabled"] for e in self.robot.schedule], [True, True, True])

    async def test_unconfirmed(self):
        self.client.service_response = AsyncMock(side_effect=[self.robot.answer("get", {}), {"confirmed": False}])
        said = await self.run_tool("disable", day="vendredi")
        self.assertEqual(said, "Pas de confirmation : le robot n'a pas repris la programmation")

    def server(self):
        server = make_server({})
        server.spotify, server.calendar_client = None, None
        server.site.ha_client = self.client
        return server

    def test_tool_offered_with_its_service(self):
        self.assertNotIn("vacuum_schedule", {t["name"] for t in self.server()._tools()})
        self.client.robot_schedules = True
        tools = {t["name"]: t["parameters"]["properties"] for t in self.server()._tools()}
        actions = ["show", "add", "change", "remove", "disable", "enable"]
        self.assertEqual(tools["vacuum_schedule"]["action"]["enum"], actions)
        self.assertIn("comme pour vacuum", tools["vacuum_schedule"]["room"]["description"])  # its list said once
        self.assertIn(": Salon, Salle à manger,", tools["vacuum"]["room"]["description"])

    async def test_run_by_the_server(self):
        server = self.server()
        self.client.reachable = AsyncMock(side_effect=lambda ids: ids)
        server.new_request(None)

        async def call(args):
            return await server.execute_function("vacuum_schedule", args, {"function": "vacuum_schedule", "args": args})

        self.assertTrue((await call({"action": "show"})).startswith("Rien n'a été fait : les programmations"))
        self.client.robot_schedules = True
        self.assertEqual(await call({"action": "show"}), f"Programmations de l'aspirateur : {self.words()}.")
        # Its rooms are where it cleans, not where it is
        said = await call({"action": "add", "day": "samedi", "time": "10:00", "room": "Cuisine"})
        self.assertEqual(said, "Programmation ajoutée : samedi à 10 h : Cuisine")


class TestAppWords(unittest.TestCase):
    def test_every_tool_has_its_words_in_the_app(self):
        """A call the web app has no verb and icon for shows the tool's name: « vacuum », under a reply (2026-11-15)."""
        html = (Path(__file__).parent / "static" / "index.html").read_text()
        said = set(re.findall(r"(\w+): \[", re.search(r"\nconst TOOLS = \{(.*?)\n\};", html, re.S)[1]))
        every = get_tool_definitions(
            make_client(), MagicMock(), music=True, homes=("paris", "charras"), locks=True, heating=["Auto"],
            alarm=["absence"], vacuum=True, vacuum_schedules=True, building_door=True,
        )  # fmt: skip
        self.assertEqual({t["name"] for t in every} - said, {"end_conversation"})  # never shown


HEATING_MODES = ["Off", "Auto", "Confort", "Réduit"]


def heating_select(name: str, state: str = "Off") -> dict:
    """A circuit of Charras's Ökofen boiler, as refresh_entities keeps it."""
    return {"friendly_name": name, "domain": "select", "state": state, "attributes": {"options": HEATING_MODES},
            "area_id": None, "area_name": ""}  # fmt: skip


class TestHeating(unittest.IsolatedAsyncioTestCase):
    """Charras's heating, a mode per circuit of its boiler, set from either home; and its temperatures (AD-071)."""

    def setUp(self):
        server = self.server = make_server({"SITES": "paris,charras"})
        server.spotify, server.calendar_client = None, None
        self.paris, self.charras = server.sites
        for site in server.sites:
            site.ha_client = make_client()
            site.ha_client.call_service = AsyncMock(side_effect=lambda domain, service, eid, **kw: f"{eid} {kw}")
            site.ha_client.search_sensors = AsyncMock(return_value=f"Températures de {site.name}")
        self.charras.ha_client.entities = {
            "select.radiateurs_mode": heating_select("Radiateurs"),
            "select.plancher_mode": heating_select("Plancher"),
            "select.plancher_2_mode": heating_select("Plancher 2"),
        }
        server.site = self.paris
        server.new_request("phone42")

    def test_only_a_heating_mode_is_kept_of_the_selects(self):
        from ha_client import _heating_name, is_heating

        self.assertTrue(is_heating({"attributes": {"options": HEATING_MODES}}))
        for options in (["low", "medium", "high"], ["slidedoor", "window", "externdoor"], []):
            self.assertFalse(is_heating({"attributes": {"options": options}}), options)
        self.assertEqual(_heating_name("Radiateurs — mode"), "Radiateurs")
        self.assertEqual(_heating_name("Plancher 2 — mode"), "Plancher 2")

    def test_the_heating_is_every_circuit_and_a_circuit_its_own(self):
        client = self.charras.ha_client
        self.assertEqual(len(client.resolve_all_entities("chauffage", None, ["select"])), 3)
        self.assertEqual(client.resolve_all_entities("radiateurs", None, ["select"]), ["select.radiateurs_mode"])
        self.assertIn("Autre (chauffage: Radiateurs, Plancher, Plancher 2)", client.get_entity_list_for_prompt())

    async def test_set_at_the_other_home(self):
        result = await self.server.execute_function("set_heating", {"entity": "chauffage", "mode": "auto",
                                                                    "home": "charras"})  # fmt: skip
        self.assertTrue(result.endswith("(Charras)"), result)
        calls = self.charras.ha_client.call_service.await_args_list
        self.assertEqual([c.args[:2] for c in calls], [("select", "select_option")] * 3)
        self.assertEqual({c.kwargs["option"] for c in calls}, {"Auto"})  # the select's own spelling
        self.paris.ha_client.call_service.assert_not_awaited()
        self.assertIs(self.server.site, self.paris)

    async def test_a_mode_it_has_not_nor_a_home_without_heating(self):
        result = await self.server.execute_function("set_heating", {"entity": "chauffage", "mode": "Turbo",
                                                                    "home": "charras"})  # fmt: skip
        self.assertEqual(result, "Mode Turbo inconnu : Off, Auto, Confort, Réduit (Charras)")
        # Not « which room? »: the heating is the home's. Not Charras's: an action stays at its home
        result = await self.server.execute_function("set_heating", {"entity": "chauffage", "mode": "Auto"})
        self.assertEqual(result, "Appareil chauffage non trouvé")
        self.charras.ha_client.call_service.assert_not_awaited()

    async def test_its_state_read_at_the_one_home_that_has_it(self):
        """« Il est déjà allumé hein », from Paris about Charras's heating, got get_state with no home (AD-077)."""
        self.charras.ha_client.get_entity_state = AsyncMock(return_value={"state": "Auto"})
        read = self.server.execute_function
        self.assertEqual(
            await read("get_state", {"entity": "chauffage"}),
            "Pas de chauffage ici, mais à Charras : Radiateurs en mode Auto. Plancher en mode Auto. Plancher 2 en "
            "mode Auto",
        )
        self.assertIs(self.server.site, self.paris)
        # A room only the other home has, rather than which room; not a kind both have, that a room narrows
        for eid, name in (("cover.fenetre_cuisine", "Fenêtre Cuisine Évier"), ("cover.volet_cuisine", "Volet Cuisine")):
            self.charras.ha_client.entities[eid] = {
                "friendly_name": name, "domain": "cover", "state": "closed",
                "attributes": {}, "area_id": "cuisine", "area_name": "Cuisine",
            }  # fmt: skip
        self.charras.ha_client.areas["cuisine"] = "Cuisine"
        window = await read("get_state", {"entity": "fenêtre", "room": "cuisine"})
        self.assertEqual(window, "Pas de fenêtre ici, mais à Charras : cover.fenetre_cuisine est Auto")
        from voice_server import _WHICH_ROOM

        self.assertEqual(await read("get_state", {"entity": "volets"}), _WHICH_ROOM)
        # Paris said: there only
        paris = await read("get_state", {"entity": "chauffage", "home": "paris"})
        self.assertEqual(paris, "Appareil chauffage non trouvé")
        # Charras said, and a device only Paris has: not Paris's in its place, Smart Lock Pro for Charras's door
        self.paris.ha_client.entities["lock.smart_lock_pro"] = {
            "friendly_name": "Smart Lock Pro", "domain": "lock", "state": "locked",
            "attributes": {}, "area_id": None, "area_name": "",
        }  # fmt: skip
        self.paris.ha_client.get_entity_state = AsyncMock(return_value={"state": "locked"})
        result = await read("get_state", {"entity": "Smart Lock Pro", "home": "charras"})
        self.assertEqual(result, "Appareil Smart Lock Pro non trouvé (Charras)")
        self.paris.ha_client.get_entity_state.assert_not_awaited()

    async def test_the_other_homes_temperatures(self):
        search = self.server.execute_function
        for args in ({"query": "température", "home": "charras"}, {"query": "température Charras"}):
            self.assertEqual(await search("get_sensor", args), "Températures de charras (Charras)")
        self.charras.ha_client.search_sensors.assert_awaited_with("température")
        self.assertEqual(await search("get_sensor", {"query": "température"}), "Températures de paris")

    async def test_in_effect_by_the_mode(self):
        state = AsyncMock(return_value={"state": "Auto"})
        args = {"entity": "chauffage", "mode": "auto", "home": "charras"}
        self.assertTrue(await self.server._call_in_effect("set_heating", args, state))
        self.assertFalse(await self.server._call_in_effect("set_heating", {**args, "mode": "Off"}, state))

    def test_offered_where_some_home_has_heating(self):
        tools = {t["name"]: t["parameters"]["properties"] for t in self.server._tools()}
        self.assertEqual(tools["set_heating"]["mode"]["enum"], HEATING_MODES)
        self.assertEqual(tools["set_heating"]["home"]["enum"], ["paris", "charras"])
        self.assertIn("home", tools["get_sensor"])
        self.charras.ha_client.entities = {}
        self.assertNotIn("set_heating", {t["name"] for t in self.server._tools()})

    def test_its_state_and_reply(self):
        client = self.charras.ha_client
        state = {"state": "Off", "attributes": {"friendly_name": "Radiateurs — mode"}}
        self.assertEqual(client.format_state_for_speech("select.radiateurs_mode", state), "Radiateurs en mode Off")
        reply = client._build_response("select", "select_option", "Radiateurs", {"option": "Auto"})
        self.assertEqual(reply, "Radiateurs en mode Auto")

    def test_its_state_says_what_it_heats_to(self):
        """« Avec quelle température on consigne ? », from Paris on 2026-10-21: the mode alone left it out (AD-075)."""

        def say(mode, setpoint):
            return self.charras.ha_client.format_state_for_speech("select.radiateurs_mode", {"state": mode}, setpoint)

        auto = "Radiateurs en mode Auto, en "
        self.assertEqual(say("Auto", setpoint("confort")), auto + "confort en ce moment à 20 degrés (18,1 en réduit)")
        self.assertEqual(say("Auto", setpoint("réduit")), auto + "réduit en ce moment à 18,1 degrés (20 en confort)")
        # Set a moment ago, before the box's next read: the mode says which
        self.assertEqual(say("Confort", setpoint("réduit")), "Radiateurs en mode Confort, à 20 degrés")
        self.assertEqual(say("Réduit", setpoint("confort")), "Radiateurs en mode Réduit, à 18,1 degrés")
        self.assertEqual(say("Off", setpoint(None)), "Radiateurs en mode Off")
        self.assertEqual(say("Auto", {"state": "unavailable", "attributes": {}}), "Radiateurs en mode Auto")
        self.assertEqual(say("Auto", None), "Radiateurs en mode Auto")

    async def test_its_state_at_the_other_home(self):
        client = self.charras.ha_client
        client.setpoints = {"select.radiateurs_mode": "sensor.radiateurs_consigne"}
        states = {
            "select.radiateurs_mode": {"state": "Auto"},
            "select.plancher_mode": {"state": "Auto"},
            "select.plancher_2_mode": {"state": "Off"},
            "sensor.radiateurs_consigne": setpoint("confort"),
        }
        client.get_entity_state = AsyncMock(side_effect=states.get)
        result = await self.server.execute_function("get_state", {"entity": "chauffage", "home": "charras"})
        self.assertEqual(
            result,
            "Radiateurs en mode Auto, en confort en ce moment à 20 degrés (18,1 en réduit). Plancher en mode Auto. "
            "Plancher 2 en mode Off (Charras)",
        )

    def test_the_sensors_say_it_as_its_state_does(self):
        """« Le chauffage est allumé ? » searched the sensors for « chauffage » 2 times out of 3 (AD-075)."""
        client = self.charras.ha_client
        client.setpoints = {"select.radiateurs_mode": "sensor.radiateurs_consigne",
                            "select.plancher_mode": "sensor.plancher_consigne"}  # fmt: skip
        states = [
            sensor_state("select.radiateurs_mode", "Radiateurs — mode", "Auto"),
            sensor_state("select.plancher_mode", "Plancher — mode", "Off"),
            {"entity_id": "sensor.radiateurs_consigne", **setpoint("confort")},
            sensor_state("sensor.plancher_consigne", "Plancher consigne", "unknown"),
            sensor_state("sensor.radiateurs_temperature_piece", "Radiateurs température pièce", "21.0", "°C"),
        ]
        self.assertEqual(
            client.match_sensors(states, "chauffage"),
            "Plancher en mode Off\nRadiateurs en mode Auto, en confort en ce moment à 20 degrés (18,1 en réduit)",
        )
        self.assertEqual(client.match_sensors(states, "température"), "Radiateurs température pièce: 21.0 °C")

    async def test_a_circuit_finds_its_setpoint_sensor(self):
        client = self.charras.ha_client
        states = [
            sensor_state("select.radiateurs_mode", "Radiateurs — mode", "Auto", options=HEATING_MODES),
            sensor_state("select.plancher_mode", "Plancher — mode", "Auto", options=HEATING_MODES),
            sensor_state("sensor.radiateurs_consigne", "Radiateurs consigne", "20.0", circuit="select.radiateurs_mode"),
            sensor_state("sensor.gone_consigne", "Plancher 3 consigne", "20.6", circuit="select.plancher_3_mode"),
            sensor_state("sensor.radiateurs_temperature_piece", "Radiateurs température pièce", "21.0", "°C"),
        ]
        client._session = MagicMock()
        response = MagicMock(status=200, json=AsyncMock(return_value=states))
        client._session.get.return_value.__aenter__.return_value = response
        client._fetch_areas, client._fetch_entity_areas = AsyncMock(), AsyncMock(return_value={})
        client._fetch_hidden, client._fetch_screens = AsyncMock(return_value=set()), AsyncMock(return_value=[])
        await client.refresh_entities()
        self.assertEqual(client.setpoints, {"select.radiateurs_mode": "sensor.radiateurs_consigne"})


def setpoint(phase: str | None) -> dict:
    """The Radiateurs' setpoint sensor, as home-infra charras/oekofen/ makes it (AD-075)."""
    return {"state": "20.0", "attributes": {"confort": 20.0, "reduit": 18.1, "phase": phase}}


# ---------------------------------------------------------------------------
# Tests: sensor search (read-only, kept out of the system prompt)
# ---------------------------------------------------------------------------


def sensor_state(entity_id, name, state, unit=None, **attributes):
    attrs = {"friendly_name": name, **attributes}
    if unit:
        attrs["unit_of_measurement"] = unit
    return {"entity_id": entity_id, "state": state, "attributes": attrs}


FAKE_SENSOR_STATES = [
    sensor_state("sensor.piscine_water_temperature", "Piscine Water Temperature", "29.8", "°C"),
    sensor_state("sensor.piscine_air_temperature", "Piscine Air Temperature", "23", "°C"),
    sensor_state("sensor.piscine_ph_level", "Piscine pH Level", "7.2"),
    sensor_state("sensor.piscine_pump_state", "Piscine Pump State", "unknown"),
    sensor_state("sensor.piscine_cover_state", "Piscine Pool Cover State", "unavailable"),
    sensor_state("sensor.chaudiere_temperature", "Chaudière température", "51.4", "°C"),
    # Not a sensor: must never surface, whatever it is called.
    {
        "entity_id": "light.piscine",
        "state": "on",
        "attributes": {"friendly_name": "Lumière piscine"},
    },
]


class TestSensorSearch(unittest.TestCase):
    def setUp(self):
        self.client = make_client()

    def search(self, query, limit=15):
        return self.client.match_sensors(FAKE_SENSOR_STATES, query, limit)

    def test_finds_by_keyword(self):
        out = self.search("piscine")
        self.assertIn("Piscine Water Temperature: 29.8 °C", out)
        self.assertIn("Piscine pH Level: 7.2", out)

    def test_skips_unknown_and_unavailable(self):
        out = self.search("piscine")
        self.assertNotIn("Pump State", out)
        self.assertNotIn("Pool Cover State", out)

    def test_ignores_non_sensor_domains(self):
        self.assertNotIn("Lumière piscine", self.search("piscine"))

    def test_skips_sensors_hidden_in_ha(self):
        """Paris's shutter switches measure by the window, a few degrees under the room: hidden, never read."""
        self.client.hidden = {"sensor.piscine_air_temperature"}
        out = self.search("piscine")
        self.assertNotIn("Air Temperature", out)
        self.assertIn("Piscine Water Temperature: 29.8 °C", out)

    def test_more_specific_query_ranks_first(self):
        """Both words matching beats one — 'piscine ph' must not lead with a temperature."""
        self.assertTrue(self.search("piscine ph").startswith("Piscine pH Level"))

    def test_accent_and_case_insensitive(self):
        self.assertIn("Chaudière température: 51.4 °C", self.search("CHAUDIERE"))

    def test_no_match(self):
        self.assertIn("Aucun capteur trouvé", self.search("tracteur"))

    def test_truncates_and_says_so(self):
        out = self.search("piscine", limit=2)
        self.assertEqual(len(out.split("\n")), 3)
        self.assertIn("1 autres capteurs non affichés", out)


# ---------------------------------------------------------------------------
# Tests: _build_response
# ---------------------------------------------------------------------------


class TestBuildResponse(unittest.TestCase):
    def setUp(self):
        self.client = make_client()

    def test_light_on(self):
        r = self.client._build_response("light", "turn_on", "Plafonnier", {})
        self.assertEqual(r, "Plafonnier allumé")

    def test_light_off(self):
        r = self.client._build_response("light", "turn_off", "Spots", {})
        self.assertEqual(r, "Spots éteint")

    def test_light_brightness(self):
        r = self.client._build_response("light", "turn_on", "Plafonnier", {"brightness": 128})
        self.assertIn("50%", r)

    def test_cover_close(self):
        r = self.client._build_response("cover", "close_cover", "Volet", {})
        self.assertIn("fermeture", r)

    def test_unknown_service(self):
        r = self.client._build_response("fan", "turn_on", "Ventilo", {})
        self.assertEqual(r, "C'est fait")


# ---------------------------------------------------------------------------
# Tests: pictures for the screen
# ---------------------------------------------------------------------------


class TestIsAbout(unittest.TestCase):
    """Top Wikipedia hits measured on 2026-10-10 for spoken requests."""

    def test_article_about_the_query(self):
        self.assertTrue(is_about("tour Eiffel", "Tour Eiffel"))
        self.assertTrue(is_about("la Tour Eiffel", "Tour Eiffel"))
        self.assertTrue(is_about("Zinedine Zidane", "Zinédine Zidane"))

    def test_title_may_say_more(self):
        self.assertTrue(is_about("Arc de Triomphe", "Arc de triomphe de l'Étoile"))
        self.assertTrue(is_about("chat roux", "Roux (robe de chat)"))

    def test_article_merely_related(self):
        self.assertFalse(is_about("coucher de soleil sur la mer", "Le Coucher du soleil"))
        self.assertFalse(is_about("Daft Punk", "Discovery (album)"))

    def test_a_redirect_counts_as_a_title(self):
        self.assertTrue(is_about("Mont Everest", "Everest", "Mont Everest", "Chomolungma"))
        self.assertFalse(is_about("Mont Everest", "Everest", "Chomolungma"))

    def test_empty_query(self):
        self.assertFalse(is_about("", "Tour Eiffel"))


class TestShowImage(unittest.IsolatedAsyncioTestCase):
    """Asked from the web app, a picture shows there; on the Nest Hub only when the request names it. The
    satellite's go to the screen, as before (AD-069)."""

    PICTURE = Picture("https://upload.wikimedia.org/eiffel.jpg", "image/jpeg", "Tour Eiffel", from_article=True)

    def setUp(self):
        self.client = make_screen_client()
        self.server = make_server()
        self.server.ha_client = self.client
        patcher = patch("voice_server.find_image", AsyncMock(return_value=self.PICTURE))
        self.find = patcher.start()
        self.addCleanup(patcher.stop)

    async def show(self, args: dict, browser: str | None = "phone42") -> tuple[dict, str]:
        """show_image asked by a browser of the app, or by the satellite (None): its log entry and result."""
        self.server.new_request(browser)
        call = {"function": "show_image", "args": args}
        return call, await self.server.execute_function("show_image", args, call)

    def cast(self) -> list[str]:
        return [c.args[2] for c in self.client.call_service.call_args_list if c.args[1] == "play_media"]

    def test_offered_without_a_screen_or_home_assistant(self):
        for client in (make_client(), None):
            self.assertIn("show_image", {t["name"] for t in get_tool_definitions(client)})

    async def test_the_app_shows_it_itself(self):
        call, result = await self.show({"query": "tour Eiffel"})
        self.assertTrue(result.startswith("Image affichée sur l'écran de ce téléphone, dans l'application (celui de la "
                                          "maison seulement si on le nomme) : l'image de l'article Wikipédia"), result)
        # A shortcut shows it without the model's reminder (AD-120)
        self.assertTrue(result.shown.startswith("Image affichée sur l'écran de ce téléphone, dans l'application : "
                                                "l'image de l'article Wikipédia"), result.shown)
        self.assertEqual(call["image"], {"url": self.PICTURE.url, "caption": "Tour Eiffel"})
        self.assertEqual(self.cast(), [])

    async def test_the_app_names_the_screen(self):
        for room in ("écran", "sur l'écran", "Living Room", "Google Home"):
            self.client.call_service.reset_mock()
            call, result = await self.show({"query": "tour Eiffel", "room": room})
            self.assertEqual(self.cast(), ["media_player.google_home"], room)
            self.assertTrue(result.startswith("Image affichée sur Google Home"), room)
            self.assertIn("image", call)  # in the app too, as what the screen shows

    async def test_a_picture_ha_refuses_is_not_said_shown(self):
        self.client.call_service.return_value = "Erreur lors du contrôle de Google Home"
        _, result = await self.show({"query": "tour Eiffel"}, browser=None)
        self.assertEqual(result, "Rien n'a été fait : Google Home n'a pas affiché l'image")

    async def test_a_room_the_screen_is_not_in(self):
        """« L'écran du salon » at Paris, whose Google Home is in the « Living Room »: the home's screen."""
        await self.show({"query": "tour Eiffel", "room": "salon"})
        self.assertEqual(self.cast(), ["media_player.google_home"])

    async def test_the_satellite_casts_it_as_before(self):
        _, result = await self.show({"query": "tour Eiffel"}, browser=None)
        self.assertEqual(self.cast(), ["media_player.google_home"])
        self.assertTrue(result.startswith("Image affichée sur Google Home"))

    async def test_no_screen_at_the_satellites_home(self):
        self.client.screens = []
        _, result = await self.show({"query": "tour Eiffel"}, browser=None)
        self.assertEqual(result, "Aucun écran ici")
        self.find.assert_not_awaited()


# ---------------------------------------------------------------------------
# Tests: pictures made up (AD-145)
# ---------------------------------------------------------------------------


class TestDrawImage(unittest.IsolatedAsyncioTestCase):
    """The reply does not wait for the picture, which shows where show_image's would, once drawn. sd-cli is a script
    that writes its prompt as the picture."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "bin").mkdir()
        self.sd_cli('while [ "$1" != -p ]; do shift; done; prompt="$2"\n'
                    'while [ "$1" != -o ]; do shift; done; printf %s "$prompt" > "$2"')  # fmt: skip
        self.client = make_screen_client()
        self.server = make_server({"SITES": "paris", "HOUSEHOLDS": "voisins", "VOISINS_SITES": "brest"})
        self.server.ha_client = self.client
        self.server.site.http_base_url = "http://192.168.1.189:8889/tts/"
        self.painter = Painter(self.folder, "GPU-1")
        self.free = self.painter._free_mib = AsyncMock(return_value=16000)
        for household in self.server.households:
            household.drawings = Drawings(self.folder / f"drawings-{household.name}", self.painter)
            household.exchange_log = MagicMock()

    def sd_cli(self, script: str) -> None:
        path = self.folder / "bin/sd-cli"
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)

    async def draw(self, args: dict, browser: str | None = "phone42", said: str = "Dessine.") -> tuple[dict, str]:
        self.server.new_request(browser)
        self.server._said = said
        call = {"function": "draw_image", "args": args}
        return call, await self.server.execute_function("draw_image", args, call)

    def drawn(self, call: dict) -> Path | None:
        return self.server.drawings.path(call["drawing"].removeprefix("api/drawings/"))

    async def shown(self) -> list[str]:
        """What the screen was given, once every drawing is done."""
        await asyncio.gather(*self.server._background_tasks)
        return [c.kwargs["media_content_id"] for c in self.client.call_service.call_args_list if c.args[1] == "play_media"]

    def test_offered_with_a_card_and_sd_cli(self):
        def offered():
            self.server.calendar_client = self.server.spotify = None
            return "draw_image" in {t["name"] for t in self.server._tools(drawing=True)}

        self.assertTrue(offered())
        self.server.drawings.painter = Painter(self.folder, "")
        self.assertFalse(offered())
        self.server.drawings.painter = Painter(self.folder / "elsewhere", "GPU-1")
        self.assertFalse(offered())

    async def test_offered_to_a_request_that_may_ask_for_one(self):
        """In every prompt, it moved « ferme les volets » (AD-148); after a drawing, any request may be about it."""
        self.server.calendar_client = self.server.spotify = None
        self.server._keep_llm_loaded = lambda: None

        async def offered(text: str) -> bool:
            self.server.new_request("phone42")
            with patch("llm.chat_completion", AsyncMock(return_value={"role": "assistant", "content": "Oui ?"})) as chat:
                await self.server.process_with_llm(None, text)
            return "draw_image" in {tool["name"] for tool in chat.await_args.args[4]}

        self.assertFalse(await offered("Ajoute-lui un chapeau."))
        self.assertTrue(await offered("Dessine-moi un chat."))
        await self.draw({"english_prompt": "a cat"})
        self.assertTrue(await offered("Ajoute-lui un chapeau."))
        await self.shown()

    def test_what_may_ask_for_one(self):
        for asks in ("Dessine-moi un dragon.", "Tu peux redessiner le chat ?", "Fais-moi un coloriage de château.",
                     "Génère une photo d'un chat sur la Lune.", "Invente une image de robot.", "Fais-moi une image de dragon.",
                     "Un dessin à colorier", "Peins-moi un bateau."):  # fmt: skip
            self.assertTrue(drawings.asks_a_drawing(asks), asks)
        for not_one in ("Ferme les volets.", "Montre-moi des photos de Zoé.", "Crée un rappel pour demain.", "Montre-moi un okapi.",
                        "Trouve une photo de Zoé qui se brosse les dents.", "Il fait combien dehors ?", "Fais voir les photos de la plage."):  # fmt: skip
            self.assertFalse(drawings.asks_a_drawing(not_one), not_one)

    async def test_the_app_gets_it_once_drawn(self):
        call, result = await self.draw({"english_prompt": "A green dragon."})
        self.assertEqual(result, "Dessin commencé : il s'affichera tout seul sur l'écran de ce téléphone, dans l'application "
                                 "(celui de la maison seulement si on le nomme) dans une quinzaine de secondes")
        self.assertRegex(call["drawing"], r"^api/drawings/[0-9a-f]{32}\.jpg$")
        # Asked for before it is drawn, as the page does
        http = await app_client(self, self.server)
        picture = await http.get(f"/{call['drawing']}")
        self.assertEqual((picture.status, picture.content_type), (200, "image/jpeg"))
        self.assertEqual(await picture.text(), f"A green dragon. {drawings.STYLES['dessin']}")
        self.assertEqual((await http.get(f"/api/drawings/{'0' * 32}.jpg")).status, 404)
        self.assertEqual(await self.shown(), [])

    async def test_the_satellite_has_it_cast_once_drawn(self):
        call, result = await self.draw({"english_prompt": "a cat"}, browser=None, said="Un coloriage de chat.")
        self.assertEqual(result, "Dessin commencé : il s'affichera tout seul sur Google Home dans une quinzaine de secondes")
        self.client.call_service.assert_not_awaited()
        [url] = await self.shown()
        # Under /tts/, which the Paris relay forwards
        self.assertEqual(url, f"http://192.168.1.189:8889/tts/drawings/{self.drawn(call).name}")
        self.assertIn("coloring page", self.drawn(call).read_text())

    async def test_the_app_shows_goes_to_the_screen(self):
        """« Mets-le sur l'écran »: that one, not another."""
        for again in ({"english_prompt": "a cat"}, {}):
            app, _ = await self.draw({"english_prompt": "a cat"})
            screen, _ = await self.draw({**again, "room": "écran"})
            self.assertEqual(screen["drawing"], app["drawing"])
        # Asked again there: another
        another, _ = await self.draw({"english_prompt": "a cat", "room": "écran"})
        self.assertNotEqual(another["drawing"], app["drawing"])
        self.assertEqual(len(await self.shown()), 3)

    async def test_changed_it_keeps_its_seed(self):
        """« Ajoute-lui un chapeau »: much the same picture; « un autre », another."""
        self.painter._run = AsyncMock(side_effect=lambda prompt, seed, path: path.write_text(prompt))
        for prompt in ("a cat", "a cat with a hat", "a cat with a hat"):
            await self.draw({"english_prompt": prompt})
        await self.shown()
        cat, hat, other = (call.args[1] for call in self.painter._run.await_args_list)
        self.assertEqual(cat, hat)
        self.assertNotEqual(hat, other)

    async def test_a_failure_is_told(self):
        self.sd_cli("echo out of memory; exit 1")
        self.server.devices["paris"] = api = MagicMock()
        self.server.text_to_speech_stream = MagicMock(return_value="http://tts/1.flac")
        self.server._announce = AsyncMock()
        with self.assertLogs("drawings", "ERROR") as logs:
            call, _ = await self.draw({"english_prompt": "a cat"}, browser=None)
            self.assertEqual(await self.shown(), [])
        self.assertIn("out of memory", logs.output[0])
        self.assertEqual((call["failed"], call["result"]), (True, "Rien n'a été fait : le dessin a échoué"))
        self.assertNotIn("drawing", call)
        self.server.exchange_log.changed.assert_called_once_with()  # the page reads the entry again
        self.server._announce.assert_awaited_once()
        self.assertIs(self.server._announce.await_args.args[0], api)
        self.assertIsNone(self.server.conversation.drawing)  # nothing to put on a screen
        # From the app, the page alone says so
        with self.assertLogs("drawings", "ERROR"):
            await self.draw({"english_prompt": "a cat"})
            await self.shown()
        self.server._announce.assert_awaited_once()

    async def test_too_long_is_a_failure(self):
        self.sd_cli("exec sleep 30")
        with patch("drawings._TIMEOUT", 0.1), self.assertLogs("drawings", "ERROR") as logs:
            call, _ = await self.draw({"english_prompt": "a cat"})
            await self.shown()
        self.assertIn("nothing after", logs.output[0])
        self.assertTrue(call["failed"])
        self.assertEqual(self.painter.begun, {})

    async def test_refused(self):
        from voice_server import _NOTHING_DONE

        async def refused(args: dict) -> str:
            call, result = await self.draw(args)
            self.assertNotIn("drawing", call)
            self.assertRegex(result, _NOTHING_DONE)
            return result

        self.assertIn("que faut-il dessiner", await refused({}))
        with self.assertLogs("drawings", "WARNING"):
            self.assertIn("pour des enfants", await refused({"english_prompt": "A naked woman on a beach"}))
        self.free.return_value = 4000
        with self.assertLogs("drawings", "WARNING"):
            self.assertIn("occupée", await refused({"english_prompt": "a cat"}))
        self.painter.begun = dict.fromkeys("abc")
        self.assertIn("déjà 3 dessins en cours", await refused({"english_prompt": "a cat"}))

    async def test_the_card_is_not_asked_while_one_is_drawn(self):
        """What the first takes is what the second will have."""
        await self.draw({"english_prompt": "a cat"})
        self.free.return_value = 4000
        _, result = await self.draw({"english_prompt": "a dog"})
        self.assertTrue(result.startswith("Dessin commencé"), result)
        await self.shown()

    async def test_a_rounds_calls_count_together(self):
        self.server.new_request("phone42")
        results = await asyncio.gather(*(
            self.server.execute_function("draw_image", {"english_prompt": f"cat {n}"}, {}) for n in range(5)
        ))  # fmt: skip
        self.assertEqual(sum(result.startswith("Dessin commencé") for result in results), 3)
        await self.shown()

    async def test_forgotten_with_the_conversation(self):
        await self.draw({"english_prompt": "a cat"})
        await self.shown()
        conversation = self.server.conversation
        conversation.id, conversation.last_time = None, time.time()  # a new wake word, the history still there
        self.server._continue(conversation)
        self.assertIsNotNone(conversation.drawing)
        conversation.last_time = 0
        self.server._continue(conversation)
        self.assertIsNone(conversation.drawing)

    async def test_no_screen_at_the_satellites_home(self):
        self.client.screens = []
        _, result = await self.draw({"english_prompt": "a cat"}, browser=None)
        self.assertEqual(result, "Aucun écran ici")

    async def test_served_by_its_name_on_the_lan_by_its_household_in_the_app(self):
        call, _ = await self.draw({"english_prompt": "<lora:x:1> a cat"})
        await self.shown()
        name = call["drawing"].removeprefix("api/drawings/")
        self.assertNotIn("<", self.server.drawings.path(name).read_text())  # sd-cli's syntax
        self.assertIsNone(self.server.households[1].drawings.path(name))
        app = web.Application()
        app.router.add_get(r"/tts/drawings/{name:[0-9a-f]{32}\.jpg}", self.server._serve_drawing)
        async with TestClient(TestServer(app)) as http:
            self.assertEqual((await http.get(f"/tts/drawings/{name}")).status, 200)
            self.assertEqual((await http.get(f"/tts/drawings/{'0' * 32}.jpg")).status, 404)

    async def test_in_the_style_the_request_says(self):
        """Then in the last one's, until another is said; one the description says is kept."""
        for request, prompt, style in (
            ("Génère une photo d'un chat.", "A cat", "photo"),
            ("Ajoute-lui un chapeau.", "A cat with a hat", "photo"),
            ("Fais-moi un dessin à colorier.", "A castle", "coloriage"),
            ("Dessine un chat qui prend une photo.", "A cat taking a photo", "dessin"),
            ("Dessine un chat façon manga.", "A cat in manga style", "autre"),
            ("Avec un chapeau.", "A cat with a hat in manga style", "autre"),
        ):
            call, _ = await self.draw({"english_prompt": prompt}, said=request)
            await self.shown()
            self.assertEqual(self.drawn(call).read_text(), f"{prompt}. {drawings.STYLES[style]}".removesuffix(". "), request)

    async def test_kept_90_days(self):
        call, _ = await self.draw({"english_prompt": "a cat"})
        await self.shown()
        old = self.drawn(call)
        os.utime(old, (time.time() - 91 * 86400,) * 2)
        await self.draw({"english_prompt": "a dog"})
        await self.shown()
        self.assertFalse(old.exists())

    def test_said_drawn_with_no_call(self):
        for reply in ("Je te dessine un dragon !", "C'est parti, je vais dessiner un chat.", "J'ai dessiné un chat."):
            self.assertTrue(claims_completed_action(reply), reply)
        self.assertFalse(claims_completed_action("Tu veux que je dessine un chat ?"))


# ---------------------------------------------------------------------------
# Tests: the family's photos from Immich (AD-112)
# ---------------------------------------------------------------------------


def asset(asset_id: str, taken: str, city: str = "") -> dict:
    return {"id": asset_id, "localDateTime": f"{taken}T10:00:00.000Z", "exifInfo": {"city": city or None}}


MARKERS = [
    {"id": "a1", "lat": 47.5, "lon": -2.8, "city": "Sarzeau", "state": "Brittany", "country": "France"},
    {"id": "a2", "lat": 48.6, "lon": -2.8, "city": "Binic", "state": "Brittany", "country": "France"},
    {"id": "a3", "lat": 52.4, "lon": 4.9, "city": "Amsterdam", "state": "North Holland", "country": "The Netherlands"},
    {"id": "a4", "lat": 45.51, "lon": 6.68, "city": "Belle-Plagne", "state": "Auvergne-Rhône-Alpes", "country": "France"},
    {"id": "a5", "lat": 45.55, "lon": 6.65, "city": "Aime", "state": "Auvergne-Rhône-Alpes", "country": "France"},
    {"id": "a6", "lat": 44.2, "lon": -1.2, "city": "Mimizan", "state": "New Aquitaine", "country": "France"},
    {"id": "a7", "lat": 48.86, "lon": 2.35, "city": "Paris", "state": "Île-de-France", "country": "France"},
    {"id": "a8", "lat": 48.86, "lon": 2.38, "city": "Paris 11 Popincourt", "state": "Île-de-France", "country": "France"},
]


class FakeImmich(Immich):
    """Immich's answers, its requests kept: smart search finds `smart`, random search `drawn`."""

    def __init__(self):
        super().__init__("http://immich", "key")
        self.requests = []
        self.people = [{"id": "p-zoe", "name": "Zoé"}, {"id": "p-zoe-m", "name": "Zoé Martin"}, {"id": "p-x", "name": ""}]
        self.smart = [asset("s1", "2020-08-05", "Sarzeau"), asset("s2", "2013-07-30", "Binic")]
        self.drawn = [asset("r1", "2023-07-23", "Mimizan")]

    async def _call(self, session, path, body=None, **params):
        self.requests.append((path, body))
        if path == "/api/map/markers":
            return MARKERS
        if path == "/api/people":
            return {"people": self.people}
        if path == "/api/search/smart":
            return {"assets": {"items": self.smart}}
        return self.drawn

    def searched(self) -> list[dict]:
        return [body for path, body in self.requests if path.startswith("/api/search/")]


class TestPhotos(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.immich = FakeImmich()
        patcher = patch("photos.osm_place", AsyncMock(return_value=None))
        self.nominatim = patcher.start()
        self.addCleanup(patcher.stop)

    def test_periods(self):
        """As said, on 20 November 2026: the model put « l'été dernier » in 2025, whatever its tool said."""
        today = date(2026, 11, 20)
        for said, first, last in [
            ("l'été dernier", "2026-06-21", "2026-09-22"),
            ("l'été 2024", "2024-06-21", "2024-09-22"),
            ("l'été de l'année dernière", "2025-06-21", "2025-09-22"),
            ("Noël dernier", "2025-12-20", "2026-01-03"),
            ("Noël 2024", "2024-12-20", "2025-01-03"),
            ("l'hiver 2024", "2023-12-21", "2024-03-19"),  # its ski holidays, in February
            ("l'hiver dernier", "2025-12-21", "2026-03-19"),
            ("Pâques 2025", "2025-04-18", "2025-04-21"),
            ("en 2019", "2019-01-01", "2019-12-31"),
            ("de 2018 à 2020", "2018-01-01", "2020-12-31"),
            ("il y a deux ans", "2024-01-01", "2024-12-31"),
            ("juillet 2023", "2023-07-01", "2023-07-31"),
            ("en décembre", "2025-12-01", "2025-12-31"),  # the latest begun
            ("août dernier", "2026-08-01", "2026-08-31"),
            ("le 1er mai 2025", "2025-05-01", "2025-05-01"),
            ("le mois dernier", "2026-10-01", "2026-10-31"),
            ("la semaine dernière", "2026-11-09", "2026-11-15"),
            ("hier", "2026-11-19", "2026-11-19"),
            ("le week-end dernier", "2026-11-14", "2026-11-15"),
            ("les années 90", "1990-01-01", "1999-12-31"),
            ("les grandes vacances il y a douze ans", "2014-07-01", "2014-08-31"),
            ("la Toussaint", "2026-10-18", "2026-11-03"),
            ("avant-hier", "2026-11-18", "2026-11-18"),
            ("le week-end de Pâques 2024", "2024-03-29", "2024-04-01"),
            ("la semaine de Noël 2024", "2024-12-20", "2025-01-03"),
            ("il y a une semaine", "2026-11-09", "2026-11-15"),
            ("il y a trois mois", "2026-08-01", "2026-08-31"),
            ("les trois derniers mois", "2026-08-01", "2026-11-20"),
            ("depuis 2020", "2020-01-01", "2026-11-20"),
            ("juillet et août 2024", "2024-07-01", "2024-08-31"),
            ("2024-07-14", "2024-07-14", "2024-07-14"),
        ]:
            self.assertEqual(period(said, today), (date.fromisoformat(first), date.fromisoformat(last)), said)
        for said in ("les vacances", "le 31 février 2024", "avant 2015"):
            self.assertIsNone(period(said, today), said)

    def test_summary(self):
        at = lambda d, city="": Photo("x", datetime.fromisoformat(d), city)
        self.assertEqual(summary([at("2020-08-05", "Sarzeau")]), "prises le 5 août 2020, à Sarzeau")
        self.assertEqual(summary([at("2020-08-05"), at("2020-08-09")]), "prises en août 2020")
        self.assertEqual(summary([at("2013-07-30", "Binic"), at("2020-08-05", "Sarzeau")]), "prises de 2013 à 2020, à Binic, Sarzeau")
        # By what they show, the closest first, whatever their dates, and not said to show it (AD-140)
        self.assertEqual(summary([at("2020-08-05"), at("2013-07-30"), at("2016-01-01")], "plage"),
                         f"prises de 2013 à 2020, les plus ressemblantes à « plage » d'abord{photos.UNSEEN}")

    async def test_what_they_show_by_smart_search_the_closest_first(self):
        """Not in the order taken: the photo asked for came 16th of 20, after two minutes (AD-140)."""
        found = await self.immich.find(query="plage", when="de 2013 à 2020")
        self.assertEqual([p.id for p in found], ["s1", "s2"])
        self.assertEqual(found[0].caption, "5 août 2020 · Sarzeau")
        [body] = self.immich.searched()
        self.assertEqual((body["query"], body["language"], body["type"]), ("plage", "fr", "IMAGE"))
        # Until the end of its last day
        self.assertEqual((body["takenAfter"], body["takenBefore"]), ("2013-01-01T00:00:00.000Z", "2021-01-01T00:00:00.000Z"))

    async def test_a_period_not_understood(self):
        result = await self.immich.find(when="les vacances")
        self.assertTrue(result.startswith("Aucune photo : période non comprise, « les vacances »"), result)
        self.assertEqual(self.immich.searched(), [])

    async def test_no_description_draws_at_random_in_the_order_taken(self):
        self.immich.drawn = [asset("r1", "2023-07-23", "Mimizan"), asset("r2", "2019-07-23", "Mimizan")]
        found = await self.immich.find(place="Mimizan")
        self.assertEqual([p.id for p in found], ["r2", "r1"])
        self.assertEqual(self.immich.searched(), [{"type": "IMAGE", "withExif": True, "city": "Mimizan", "size": photos.COUNT}])
        self.nominatim.assert_not_awaited()  # Immich's own name

    async def test_others_than_those_shown(self):
        found = await self.immich.find(query="plage", exclude={"s1"})
        self.assertEqual([p.id for p in found], ["s2"])
        self.assertEqual(self.immich.searched()[0]["size"], photos.COUNT + 1)

    async def test_people_by_name(self):
        await self.immich.find(people=["Zoé"])
        self.assertEqual(self.immich.searched()[0]["personIds"], ["p-zoe"])  # not Zoé Martin
        await self.immich.find(people=["zoe martin"])
        self.assertEqual(self.immich.searched()[1]["personIds"], ["p-zoe-m"])

    async def test_a_face_with_no_name(self):
        result = await self.immich.find(people=["Zoé", "Charlie"])
        self.assertEqual(result, "Aucune personne nommée Charlie dans les photos : son visage n'y a pas de nom")
        self.assertEqual(self.immich.searched(), [])

    async def places(self, place: str, osm: dict | None = None) -> list[dict]:
        self.nominatim.return_value = osm
        return await self.immich._places(None, place)

    async def test_a_region_as_immich_names_it(self):
        osm = {"namedetails": {"name": "Bretagne", "name:en": "Brittany", "name:br": "Breizh"}, "boundingbox": ["46", "49", "-5", "-1"]}
        self.assertEqual(await self.places("Bretagne", osm), [{"state": "Brittany"}])

    async def test_a_name_held_in_immichs(self):
        osm = {"namedetails": {"name": "Nederland", "name:en": "Netherlands"}, "boundingbox": ["-90", "90", "-180", "180"]}
        self.assertEqual(await self.places("Pays-Bas", osm), [{"country": "The Netherlands"}])

    async def test_a_resort_by_the_cities_within_it(self):
        osm = {"namedetails": {"name": "Paradiski"}, "boundingbox": ["45.4", "45.6", "6.6", "6.8"]}
        self.assertCountEqual(await self.places("Paradiski", osm), [{"city": "Aime"}, {"city": "Belle-Plagne"}])

    async def test_a_name_immich_holds(self):
        self.assertEqual(await self.places("La Plagne"), [{"city": "Belle-Plagne"}])
        self.assertCountEqual(await self.places("Paris"), [{"city": "Paris"}, {"city": "Paris 11 Popincourt"}])
        self.nominatim.assert_not_awaited()

    async def test_a_large_place_immich_does_not_name(self):
        osm = {"namedetails": {"name": "Occitanie"}, "boundingbox": ["42", "45", "-1", "5"]}
        self.assertEqual(await self.places("Occitanie", osm), [])
        self.assertEqual(await self.immich.find(place="Occitanie"), "Aucune photo prise à Occitanie")

    async def test_without_openstreetmap(self):
        self.assertEqual(await self.places("Tataouine"), [])

    async def test_immich_down(self):
        self.immich._call = AsyncMock(side_effect=aiohttp.ClientConnectionError())
        self.assertEqual(await self.immich.find(query="plage"), "Erreur : la photothèque ne répond pas")

    async def test_tokens(self):
        token = self.immich.token("s1")
        self.assertEqual(self.immich.asset_of(token), "s1")
        self.assertIsNone(self.immich.asset_of("guessed"))
        with patch("photos.time.monotonic", return_value=time.monotonic() + photos.TOKEN_SECONDS + 1):
            self.assertIsNone(self.immich.asset_of(token))

    def test_the_key_goes_to_immich_alone(self):
        self.assertNotIn("x-api-key", {k.lower() for k in photos._HEADERS})


class TestSlideshow(unittest.IsolatedAsyncioTestCase):
    PHOTOS = [Photo(str(i), datetime(2020, 1, 1 + i), "") for i in range(3)]

    def setUp(self):
        self.shown, self.ended = [], asyncio.Event()

    def start(self, seconds: float, taken_at: str = "") -> Slideshow:
        async def show(photo, shown):
            if photo.id == taken_at:
                return None  # the screen shows something else
            self.shown.append(photo.id)
            return f"url-{photo.id}"

        async def end():
            self.ended.set()

        patcher = patch("photos.SECONDS", seconds)
        patcher.start()
        self.addCleanup(patcher.stop)
        return Slideshow("media_player.screen", self.PHOTOS, show, end)

    async def test_each_in_turn_then_the_screen_let_go(self):
        show = self.start(0.01)
        await asyncio.wait_for(self.ended.wait(), 1)
        self.assertEqual(self.shown, ["0", "1", "2"])
        await asyncio.sleep(0)
        self.assertFalse(show.running)

    async def test_next_previous_and_a_pause(self):
        show = self.start(60)
        await asyncio.sleep(0)
        self.assertTrue(show.move(1))
        await asyncio.sleep(0.01)
        self.assertTrue(show.move(-1))
        await asyncio.sleep(0.01)
        self.assertFalse(show.move(-1))
        show.pause(True)
        await asyncio.sleep(0.01)
        show.pause(False)
        await asyncio.sleep(0.01)
        self.assertEqual(self.shown, ["0", "1", "0"])  # not shown again on resuming
        show.stop()
        await asyncio.sleep(0)
        self.assertFalse(show.running)
        self.assertFalse(self.ended.is_set())

    async def test_a_screen_given_something_else_is_left_to_it(self):
        show = self.start(0.01, taken_at="1")
        await asyncio.sleep(0.05)
        self.assertEqual(self.shown, ["0"])
        self.assertFalse(show.running)
        self.assertFalse(self.ended.is_set())  # not stopped: what plays there now plays on


class TestShowPhotos(unittest.IsolatedAsyncioTestCase):
    """Asked from the app, the photos show there; from the satellite or naming the screen, a slideshow there."""

    def setUp(self):
        self.client = make_screen_client()
        self.server = make_server()
        self.server.ha_client = self.client
        self.server.site.http_base_url = "http://192.168.1.189:8889/tts/"
        self.server.immich = FakeImmich()
        self.server.calendar_client = self.server.spotify = None
        self.server._keep_llm_loaded = lambda: None
        patcher = patch("photos.SECONDS", 60)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        if show := self.server.site.slideshow:
            show.stop()

    async def run_call(self, function: str, args: dict, browser: str | None = "phone42") -> tuple[dict, str]:
        self.server.new_request(browser)
        call = {"function": function, "args": args}
        return call, await self.server.execute_function(function, args, call)

    def casts(self) -> list[tuple[str, dict]]:
        return [(c.args[2], c.kwargs) for c in self.client.call_service.call_args_list if c.args[1] == "play_media"]

    def test_offered_with_immich_alone(self):
        self.assertIn("show_photos", {t["name"] for t in self.server._tools()})
        self.server.immich = None
        self.assertNotIn("show_photos", {t["name"] for t in self.server._tools()})

    async def test_the_app_shows_them_itself(self):
        call, result = await self.run_call("show_photos", {"query": "plage"})
        # Where they are, and the screen that shows them when named (AD-114)
        self.assertEqual(result, "Photos affichées sur l'écran de ce téléphone, dans l'application (celui de la maison "
                                 "seulement si on le nomme) : 2, prises de 2013 à 2020, à Sarzeau, Binic, les plus "
                                 "ressemblantes à « plage » d'abord (tu ne les vois pas : dis seulement que ce sont les "
                                 "plus ressemblantes)")
        self.assertEqual(result.shown, "Photos affichées sur l'écran de ce téléphone, dans l'application : 2, prises de 2013 "
                                       "à 2020, à Sarzeau, Binic, les plus ressemblantes à « plage » d'abord")  # what a shortcut shows (AD-120)
        self.assertEqual(call["photos"][0], {"url": "api/photos/s1", "caption": "5 août 2020 · Sarzeau"})
        self.assertEqual(self.casts(), [])
        # « d'autres »: none of those
        _, result = await self.run_call("show_photos", {"query": "plage"})
        self.assertEqual(result, "Aucune photo trouvée")

    def test_the_prompt_names_the_screen(self):
        """Paris's Nest Hub is « Google Home », which the model said had no screen (AD-114)."""
        self.assertIn("écran: Google Home", self.client.get_entity_list_for_prompt())

    async def screen_after_app(self, again: dict) -> tuple[dict, str]:
        """« Affiche-les sur le Google Home » after the app showed the beach's photos: its call and result."""
        await self.run_call("show_photos", {"query": "plage"})
        return await self.run_call("show_photos", {**again, "room": "Google Home"})

    async def test_the_app_shows_go_to_the_screen_by_the_same_search(self):
        """Those the app shows, not others (AD-114); then « d'autres » there: others, as ever."""
        call, result = await self.screen_after_app({"query": "plage"})
        self.assertTrue(result.startswith("Diaporama de 2 photos sur Google Home"), result)
        self.assertEqual(call["photos"][0]["url"], "api/photos/s1")
        _, result = await self.run_call("show_photos", {"query": "plage", "room": "Google Home"})
        self.assertEqual(result, "Aucune photo trouvée")

    async def test_the_app_shows_go_to_the_screen_by_no_search(self):
        call, result = await self.screen_after_app({})
        self.assertTrue(result.startswith("Diaporama de 2 photos sur Google Home"), result)
        self.assertIn("les plus ressemblantes à « plage » d'abord", result)  # the app's search
        self.assertNotIn(photos.UNSEEN, result.shown)
        self.assertEqual(call["photos"][0]["url"], "api/photos/s1")

    async def test_another_search_on_the_screen_is_searched(self):
        await self.screen_after_app({"query": "neige"})
        self.assertEqual([body["query"] for body in self.server.immich.searched()], ["plage", "neige"])

    async def test_the_satellite_starts_a_slideshow_on_the_screen(self):
        call, result = await self.run_call("show_photos", {"query": "plage"}, browser=None)
        self.assertTrue(result.startswith("Diaporama de 2 photos sur Google Home"), result)
        self.assertIn("photos", call)
        await asyncio.sleep(0)
        [(screen, cast)] = self.casts()
        self.assertEqual(screen, "media_player.google_home")
        # Under /tts/, which the Paris relay forwards, by a token that names its photo
        token = re.fullmatch(r"http://192\.168\.1\.189:8889/tts/photos/([\w-]+)\.jpg", cast["media_content_id"])[1]
        self.assertEqual(self.server.immich.asset_of(token), "s1")
        self.assertEqual(cast["extra"], {"metadata": {"metadataType": 4, "title": "5 août 2020 · Sarzeau"}})

        # « Hey Google » took the screen: nothing more cast there
        self.client.get_entity_state = AsyncMock(return_value={"attributes": {"media_content_id": "http://youtube"}})
        self.assertIsNone(await self.server._cast_photo(self.server.site, screen, self.server.site.slideshow.photos[1], cast["media_content_id"]))
        self.client.get_entity_state = AsyncMock(return_value={"attributes": {"media_content_id": cast["media_content_id"]}})
        _, result = await self.run_call("slideshow", {"action": "next"}, browser=None)
        self.assertEqual(result, "Photo 2 sur 2 : 30 juillet 2013 · Binic")
        _, result = await self.run_call("slideshow", {"action": "next"}, browser=None)
        self.assertEqual(result, "Aucune photo après celle-ci")
        _, result = await self.run_call("slideshow", {"action": "stop"}, browser=None)
        self.assertEqual(result, "Diaporama arrêté")
        self.assertIsNone(self.server.site.slideshow)
        self.assertEqual(self.client.call_service.call_args.args[:3], ("media_player", "media_stop", "media_player.google_home"))
        _, result = await self.run_call("slideshow", {"action": "next"}, browser=None)
        self.assertEqual(result, "Aucun diaporama en cours")

    async def test_said_in_the_context(self):
        await self.run_call("show_photos", {}, browser=None)
        self.server.new_request(None)
        with patch("llm.chat_completion", AsyncMock(return_value={"role": "assistant", "content": "Laquelle ?"})) as chat:
            await self.server.process_with_llm(None, "suivante")
        [context] = [m["content"] for m in chat.await_args.args[3] if m["content"].startswith("Date et heure")]
        self.assertIn("Diaporama de photos en cours sur Google Home : photo 1 sur 1.", context)

    async def test_something_else_on_the_screen_ends_it(self):
        await self.run_call("show_photos", {"query": "plage"}, browser=None)
        show = self.server.site.slideshow
        await self.server._media_play_url(("ha", "media_player.google_home"), "http://radio/fip.mp3")
        await asyncio.sleep(0)
        self.assertFalse(show.running)
        self.assertIsNone(self.server.site.slideshow)

    async def test_no_screen_at_the_satellites_home(self):
        self.client.screens = []
        _, result = await self.run_call("show_photos", {"query": "plage"}, browser=None)
        self.assertEqual(result, "Aucun écran ici")
        self.assertEqual(self.server.immich.requests, [])

    async def test_served_by_token_on_the_lan_by_id_in_the_app(self):
        immich = self.server.immich
        immich.response = AsyncMock(return_value=web.Response(body=b"jpeg", content_type="image/jpeg"))
        app = web.Application()
        app.router.add_get(r"/tts/photos/{token:[\w-]+}.jpg", self.server._serve_photo)
        async with TestClient(TestServer(app)) as http:
            self.assertEqual((await http.get(f"/tts/photos/{immich.token('s1')}.jpg")).status, 200)
            self.assertEqual((await http.get("/tts/photos/guessed.jpg")).status, 404)
        immich.response.assert_awaited_once_with("s1")


# ---------------------------------------------------------------------------
# Tests: opening hours of places
# ---------------------------------------------------------------------------

PARIS = (48.8477, 2.2964)
PARIS_TZ = ZoneInfo("Europe/Paris")


def paris_time(*args):
    return datetime(*args, tzinfo=PARIS_TZ)


class TestOpeningHours(unittest.TestCase):
    def test_closed_on_sunday(self):
        """The request that asked for it: Altermundi, rue du Commerce, on Sunday 2026-10-11 at 09:07."""
        place = week("Mo-Sa 10:00-19:30", PARIS, PARIS_TZ, "FR", paris_time(2026, 10, 11, 9, 7))
        self.assertEqual(place["maintenant"], "fermé, ouvre demain à 10:00")
        self.assertEqual(
            list(place["horaires"].items())[:3],
            [
                ("aujourd'hui (dimanche 11 octobre)", "fermé"),
                ("demain (lundi 12 octobre)", "10:00-19:30"),
                ("mardi 13 octobre", "10:00-19:30"),
            ],
        )
        self.assertEqual(len(place["horaires"]), 7)

    def test_open_now(self):
        place = week("Mo-Sa 10:00-19:30", PARIS, PARIS_TZ, "FR", paris_time(2026, 10, 12, 12, 0))
        self.assertEqual(place["maintenant"], "ouvert jusqu'à 19:30")

    def test_lunch_break(self):
        place = week("Mo-Fr 09:00-12:00,14:00-18:00", PARIS, PARIS_TZ, "FR", paris_time(2026, 10, 12, 12, 30))
        self.assertEqual(place["horaires"]["aujourd'hui (lundi 12 octobre)"], "09:00-12:00, 14:00-18:00")
        self.assertEqual(place["maintenant"], "fermé, ouvre à 14:00")

    def test_always_open(self):
        place = week("24/7", PARIS, PARIS_TZ, "FR", paris_time(2026, 10, 11, 3, 0))
        self.assertEqual(place["maintenant"], "ouvert")
        self.assertEqual(set(place["horaires"].values()), {"ouvert toute la journée"})

    def test_past_midnight(self):
        place = week("Fr 18:00-02:00", PARIS, PARIS_TZ, "FR", paris_time(2026, 10, 16, 23, 0))
        self.assertEqual(place["maintenant"], "ouvert jusqu'à demain 02:00")
        self.assertEqual(place["horaires"]["aujourd'hui (vendredi 16 octobre)"], "18:00-24:00")
        self.assertEqual(place["horaires"]["demain (samedi 17 octobre)"], "00:00-02:00")

    def test_public_holiday(self):
        """11 November in France."""
        place = week("Mo-Sa 10:00-19:30; PH off", PARIS, PARIS_TZ, "FR", paris_time(2026, 11, 10, 20, 0))
        self.assertEqual(place["horaires"]["demain (mercredi 11 novembre)"], "fermé")
        self.assertEqual(place["maintenant"], "fermé, ouvre jeudi 12 novembre à 10:00")

    def test_comment(self):
        place = week('Mo-Fr 09:00-18:00 "sur rendez-vous"', PARIS, PARIS_TZ, "FR", paris_time(2026, 10, 12, 10, 0))
        self.assertEqual(place["horaires"]["aujourd'hui (lundi 12 octobre)"], "09:00-18:00 (sur rendez-vous)")
        self.assertEqual(place["maintenant"], "ouvert jusqu'à 18:00 (sur rendez-vous)")

    def test_country_without_holidays(self):
        place = week("Mo-Sa 10:00-19:30; PH off", PARIS, PARIS_TZ, "RW", paris_time(2026, 11, 10, 20, 0))
        self.assertEqual(place["horaires"]["demain (mercredi 11 novembre)"], "10:00-19:30")

    def test_unreadable(self):
        with self.assertRaises(ParserError):
            week("sur rendez-vous", PARIS, PARIS_TZ, "FR")

    def test_offered_without_home_assistant(self):
        self.assertIn("find_place", {t["name"] for t in get_tool_definitions(None)})


# ---------------------------------------------------------------------------
# Tests: format_state_for_speech
# ---------------------------------------------------------------------------


class TestResolveStation(unittest.TestCase):
    def test_names_and_aliases(self):
        from voice_server import _resolve_station

        self.assertEqual(_resolve_station("France Inter")[0], "France Inter")
        self.assertEqual(_resolve_station("Rire & Chansons")[0], "Rire et Chansons")
        self.assertEqual(_resolve_station("la radio RTL")[0], "RTL")
        self.assertEqual(_resolve_station("France Bleu")[0], "ici Paris")
        self.assertEqual(_resolve_station("france inter sur FM")[0], "France Inter")

    def test_unknown_or_ambiguous(self):
        from voice_server import _resolve_station

        for name in ("", "la radio", "musique classique", "Radio Nova", "France", "RTL 2", "FIP Reggae"):
            self.assertIsNone(_resolve_station(name), name)

    def test_the_web_radios(self):
        """Asked by Ivan's parents on 2026-12-13: « Classique Plus » played Radio Classique, « Classic Izzy » ici
        Paris."""
        from voice_server import _resolve_station

        for name, station in {
            "Classique Plus": "France Musique Classique Plus",
            "Classic Plus": "France Musique Classique Plus",
            "Classique Plus de France Musique": "France Musique Classique Plus",
            "la webradio Classique Plus depuis Radio France": "France Musique Classique Plus",
            "Classic Izzy": "France Musique Classique Easy",
            "Classic Easy par Radio France": "France Musique Classique Easy",
            "France Musique Baroque": "France Musique La Baroque",
            "baroque": "France Musique La Baroque",
            "la musique de films": "France Musique Musiques de Films",
            "piano": "France Musique Piano Zen",
            "France Musique Jazz": "France Musique La Jazz",
            "musique 3": "Musiq3",
            "Musiq'3": "Musiq3",
            "Musiq3 Baroque": "Musiq3 Baroque",
            "Top du Classique": "Musiq3 Top du Classique",
            # What was there keeps its name
            "jazz": "TSF Jazz",
            "classique": "Radio Classique",
            "Radio Classic": "Radio Classique",
            "musique": "France Musique",
            "france musique": "France Musique",
            "inter": "France Inter",
            "Europe1": "Europe 1",
            "N.R.J.": "NRJ",
            "la radio France Info": "France Info",
        }.items():
            self.assertEqual((_resolve_station(name) or [None])[0], station, name)

    def test_each_station_by_its_own_name(self):
        from voice_server import _STATIONS, _resolve_station

        for display, url, _ in _STATIONS:
            self.assertEqual(_resolve_station(display), (display, url))


class TestSpeakerLeftOn(unittest.TestCase):
    STREAM = "http://192.168.1.189:8889/spotify/stream.mp3"
    FIP = "http://icecast.radiofrance.fr/fip-midfi.mp3"

    @staticmethod
    def player(state, content_id):
        return {"state": state, "attributes": {"media_content_id": content_id}}

    def test_finds_the_speaker_left_on_a_known_url(self):
        from voice_server import _speaker_left_on

        entities = {
            "media_player.google_home": self.player("paused", "https://thumb.wikimedia.org/okapi.jpg"),
            "media_player.sonos_paris": self.player("paused", self.STREAM),
            "light.salon": {"state": "on", "attributes": {}},
        }
        found = _speaker_left_on(entities, {self.STREAM, self.FIP})
        self.assertEqual(found, ("media_player.sonos_paris", self.STREAM))

    def test_none_when_stopped_or_elsewhere(self):
        from voice_server import _speaker_left_on

        entities = {
            "media_player.a": self.player("idle", self.STREAM),
            "media_player.b": self.player("playing", "http://example.com/podcast.mp3"),
        }
        self.assertIsNone(_speaker_left_on(entities, {self.STREAM, self.FIP}))


class TestMatchPlaylist(unittest.TestCase):
    PLAYLISTS = [{"name": n, "uri": n} for n in ("Matin tranquille ☀️", "Soirée", "Endormissement Zoé et Charlie")]

    def test_spoken_names(self):
        from spotify import match_playlist

        self.assertEqual(match_playlist(self.PLAYLISTS, "ma playlist du matin")["name"], "Matin tranquille ☀️")
        self.assertEqual(match_playlist(self.PLAYLISTS, "soirée")["name"], "Soirée")
        self.assertEqual(match_playlist(self.PLAYLISTS, "endormissement")["name"], "Endormissement Zoé et Charlie")

    def test_no_match(self):
        from spotify import match_playlist

        for query in ("", "ma playlist", "jazz"):
            self.assertIsNone(match_playlist(self.PLAYLISTS, query), query)


class TestSpotifySearchRanking(unittest.TestCase):
    """Paris, 2026-10-11: « le prélude n° 2 de Bach en do mineur » played the prelude in C
    major three times, Spotify's first result."""

    @staticmethod
    def track(name, artist, album="", uri=""):
        artists = [artist] if isinstance(artist, str) else artist
        return {
            "name": name, "artists": [{"name": a} for a in artists], "album": {"name": album},
            "uri": uri or f"spotify:track:{name}",
        }  # fmt: skip

    def test_number_and_key_pick_the_piece(self):
        from spotify import best_match

        results = [
            self.track("Prélude en Do Majeur (BWV 846)", "Johann Sebastian Bach"),
            self.track("Sur un prélude de Bach", "Maurane"),
            self.track("Prelude In C Minor, BWV 999", "Johann Sebastian Bach"),
            self.track(
                "Prelude & Fugue in C Minor (Well-Tempered Clavier, Book I, No. 2), BWV 847: I. Prelude",
                "Johann Sebastian Bach",
            ),
        ]
        for query in ("Prélude numéro 2 de Bach en Do mineur (C minor)", "prélude n°2 de Bach en do mineur"):
            self.assertIn("BWV 847", best_match(query, results)["name"], query)

    def test_spotify_order_among_equals(self):
        from spotify import best_match

        results = [
            self.track("Get Lucky (feat. Pharrell Williams and Nile Rodgers)", "Daft Punk"),
            self.track("Get Lucky", "L.E.J"),
        ]
        self.assertEqual(best_match("Get Lucky", results)["artists"][0]["name"], "Daft Punk")

    def test_keys_in_three_languages(self):
        from ha_client import fold
        from spotify import _keys

        for text, key in (
            ("en do mineur", "c minor"), ("C Minor", "c minor"), ("c-Moll", "c minor"),
            ("fa dièse mineur", "f# minor"), ("F-sharp minor", "f# minor"), ("fis-Moll", "f# minor"),
            ("si bémol majeur", "bb major"), ("B flat major", "bb major"), ("B-Dur", "bb major"),
            ("h-Moll", "b minor"), ("Es-Dur", "eb major"),
        ):  # fmt: skip
            self.assertEqual(_keys(fold(text)), [key], text)
        self.assertEqual(_keys(fold("la majeure partie")), [])

    def test_search_variant(self):
        from spotify import search_variant

        self.assertEqual(search_variant("Prélude numéro 2 de Bach en Do mineur (C minor)"), "prelude 2 bach c minor")
        self.assertEqual(search_variant("Prélude numéro 2 de Bach"), "prelude 2 bach")
        for query in ("Get Lucky Daft Punk", "Get Lucky de Daft Punk", "Symphony 5 Beethoven"):
            self.assertIsNone(search_variant(query), query)

    def test_a_number_said_in_words(self):
        """Charras, 2026-10-29: Parakeet wrote « le prélude numéro deux de Bach », and Maurane's « Sur un
        prélude de Bach » played: « deux » was no number, so no search as the catalog writes it, and a tie."""
        from spotify import best_match, search_variant

        self.assertEqual(search_variant("prélude numéro deux de Bach"), "prelude 2 bach")
        self.assertEqual(search_variant("Prélude numéro un de Bach"), "prelude 1 bach")
        results = [
            self.track("Sur un prélude de Bach", "Maurane"),
            self.track("Prelude No. 2 in C Minor, BWV 847", "Johann Sebastian Bach"),
        ]
        self.assertIn("BWV 847", best_match("prélude numéro deux de Bach", results)["name"])
        self.assertEqual(best_match("Sur un prélude de Bach", results)["artists"][0]["name"], "Maurane")
        self.assertIsNone(search_variant("Les deux amis"))

    # What Spotify found on 2026-10-30 for « Prélude numéro 2 de Bach », Book 2 first, and for « bach prelude 2 »
    BOOK_2 = "Bach, JS: Well-Tempered Clavier, Book 2, Prelude and Fugue No. 23 in B Major, BWV 892: I. Prelude"
    GOULD = "Prelude & Fugue No. 2 in C Minor, BWV 847: Prelude"

    def test_the_number_asked_is_the_pieces_own(self):
        """« Book 2 » matched « numéro 2 », and Bach's 23rd prelude tied his second (2026-10-30)."""
        from spotify import best_match

        for book_2 in (self.BOOK_2, "The Well-Tempered Clavier, Book 2: Prelude in C Major, BWV 870"):
            results = [self.track(book_2, "Johann Sebastian Bach"), self.track(self.GOULD, "Johann Sebastian Bach")]
            self.assertEqual(best_match("Prélude numéro 2 de Bach", results)["name"], self.GOULD, book_2)
        nocturnes = [
            self.track("Chopin: Nocturne No. 20 in C-Sharp Minor, Op. Posth.", "Frédéric Chopin"),
            self.track("Nocturne No. 2 in E-Flat Major, Op. 9 No. 2", "Frédéric Chopin"),
        ]
        self.assertIn("Op. 9", best_match("Nocturne numéro deux de Chopin", nocturnes)["name"])
        # A title that tells no number of its own: the number is a word like the others
        symphonies = [self.track("Symphonie fantastique", "Hector Berlioz"), self.track("5ème symphonie", "Beethoven")]
        self.assertEqual(best_match("Symphonie numéro 5 de Beethoven", symphonies)["name"], "5ème symphonie")

    def test_own_numbers(self):
        from ha_client import fold
        from spotify import _own_numbers

        for title, numbers in (
            (self.BOOK_2, {"23"}), ("24 Préludes, Op. 28: No. 4, Largo", {"4"}), ("Prélude n°2", {"2"}),
            ("Gymnopédie 1", {"1"}), ("5ème symphonie", {"5"}), ("Impromptu D. 899 No. 3", {"3"}),
            ("The Well-Tempered Clavier, Book 2: Prelude in C Major, BWV 870", set()), ("Sonata K. 545", set()),
        ):  # fmt: skip
            self.assertEqual(_own_numbers(fold(title)), numbers, title)

    def test_liked_piece(self):
        """The model's queries for the liked tracks, 2026-10-03 to 2026-10-29, and others."""
        from spotify import liked_piece

        for query in (
            "mes favoris", "vos titres likés", "mes coups de cœur", "liked", "celui dans mes titres préférés",
            "tous mes titres likés", "mes titres likés en aléatoire", "mes favoris Spotify", "musique likée",
            "les titres que j'ai likés", "dernières chansons", "dernières chansons likées", "mes derniers likes",
            "les titres likés les plus récents", "les derniers titres que j'ai likés",
        ):  # fmt: skip
            self.assertIsNone(liked_piece(query), query)
        for query, piece in (
            ("prélude numéro deux de Bach Glengould", "prelude numero deux de bach glengould"),
            ("Glenn Gould dans mes titres likés", "glenn gould"),
        ):
            self.assertEqual(liked_piece(query), piece)

    def test_composer_first(self):
        from spotify import composer_first, search_variant

        for query, searched in (
            ("le prélude numéro deux de Bach", "bach prelude 2"),
            ("Prélude numéro 2 de Bach en Do mineur", "bach prelude 2 c minor"),
            ("Concerto pour piano numéro 21 de Mozart", "mozart concerto piano 21"),
            ("Get Lucky de Daft Punk", None), ("Symphony 5 Beethoven", None), ("Prélude numéro 2", None),
        ):  # fmt: skip
            self.assertEqual(composer_first(query, search_variant(query)), searched, query)

    def test_a_liked_track_among_equals(self):
        """« J'ai mis ce morceau précis dans mes titres likés » (2026-10-30)."""
        from spotify import best_match

        olafsson = self.track("Prelude & Fugue No. 2 in C Minor, BWV 847: I. Prelude", "Johann Sebastian Bach")
        gould = self.track(self.GOULD, "Johann Sebastian Bach")
        query = "Prélude numéro 2 de Bach"
        self.assertEqual(best_match(query, [olafsson, gould])["name"], olafsson["name"])  # Spotify's order
        self.assertEqual(best_match(query, [olafsson, gould], frozenset({gould["uri"]}))["name"], self.GOULD)
        book_2 = self.track(self.BOOK_2, "Johann Sebastian Bach")
        self.assertEqual(best_match(query, [book_2, gould], frozenset({book_2["uri"]}))["name"], self.GOULD)

    def test_the_artist_most_results_credit_among_equals(self):
        """« Clair de lune de Debussy » found an upload by « Johann Debussy », first of five equals (2026-10-30)."""
        from spotify import best_match

        def results(found):  # two share a name
            return [self.track(*result, uri=f"spotify:track:{i}") for i, result in enumerate(found)]

        # What Spotify found that day, in its order
        clair_de_lune = results([
            ("Clair de Lune", ["Johann Debussy"], "Clair de Lune"),
            ("Clair de Lune, L. 32", ["Claude Debussy", "Martin Jones"],
             "Debussy: Clair De Lune and Other Piano Favourites"),
            ("Clair de Lune", ["Claude Debussy", "Czech Symphony Orchestra", "Michaela Rózsa Růžičková"],
             "Suite bergamasque, L. 75: III. Clair de lune"),
            ("Debussy: Suite bergamasque, CD 82, L. 75: III. Clair de lune", ["Claude Debussy", "Aldo Ciccolini"],
             "Focus on the Piano - An Essential Classical Stopover"),
            ("La ronde des légumes", ["Isabelle Gaboriau", "Les amis de tous les enfants du monde", "Éric Bessot"],
             "20 chansons et comptines pour les petits, Vol. 3"),
            ("Debussy: Suite bergamasque, CD 82, L. 75: III. Clair de lune (Arr. Kaiser-Lindemann for Cello Ensemble)",
             ["Claude Debussy", "Die 12 Cellisten der Berliner Philharmoniker"],
             "Focus on the Cello - An Essential Classical Stopover"),
            ("Crois en toi", ["Jok'air"], "Jok'Chirac"),
            ("Girl In The Orchestra", ["HONNE"], "OUCH"),
            ("Quand Paris s'éteint - Live", ["Jean-Louis Aubert"], "Concert privé M6"),
            ("Quand Paris s'éteint", ["Jean-Louis Aubert"], "Comme On A Dit"),
        ])  # fmt: skip
        query = "Clair de lune de Debussy"
        self.assertEqual(best_match(query, clair_de_lune)["name"], "Clair de Lune, L. 32")  # first of the four
        self.assertEqual(best_match(query, clair_de_lune, frozenset({"spotify:track:0"}))["uri"], "spotify:track:0")
        imagine = results([
            ("Imagine", ["John Lennon Experience"], "Imagine - Remembering Lennon 40th Anniversary"),
            ("Imagine - Remastered 2010", ["John Lennon"], "Imagine"),
            ("Imagine - Ultimate Mix", ["John Lennon"], "GIMME SOME TRUTH. (Deluxe)"),
            ("Imagine de John Lennon", ["Louisy Joseph"], "La Saison des Amours"),
        ])  # fmt: skip
        self.assertEqual(best_match("Imagine de John Lennon", imagine)["name"], "Imagine - Remastered 2010")
        # An artist found credits no artist: Spotify's order
        artists = [
            {"name": "Daft Punk", "uri": "spotify:artist:a"},
            {"name": "Daft Punk Tribute", "uri": "spotify:artist:b"},
        ]
        self.assertEqual(best_match("Daft Punk", artists)["name"], "Daft Punk")


class TestSpotifyStreamRead(unittest.TestCase):
    """The FIFO is read in whole stereo frames: a split frame would garble the rest of the stream."""

    def test_whole_frames_only(self):
        import os
        import tempfile

        from spotify import SpotifyStream

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pcm")
            os.mkfifo(path)
            stream = SpotifyStream(path)
            self.assertEqual(stream._read(), b"")  # no writer yet
            writer = os.open(path, os.O_WRONLY)
            try:
                os.write(writer, bytes(range(10)))
                self.assertEqual(stream._read(), bytes(range(8)))
                os.write(writer, bytes(range(10, 12)))
                self.assertEqual(stream._read(), bytes(range(8, 12)))
                self.assertEqual(stream._read(), b"")  # writer attached, nothing to read
            finally:
                os.close(writer)
                os.close(stream._fd)


class TestSpotifyHeadStart(unittest.IsolatedAsyncioTestCase):
    """The living room's Google Home, sent the stream at real-time pace, played 1 s of it, stalled, and played
    again 20 s later; given 6 s at once, it never stalled (2026-10-31, AD-091)."""

    def stream(self):
        """A stream whose FIFO always has music, encoded as it is read."""
        from spotify import _BYTES_PER_SECOND, _MP3_BYTES_PER_SECOND, SpotifyStream

        stream = SpotifyStream("/nonexistent")
        self.music = True
        stream._read = lambda size=4: bytes(size) if self.music else b""

        async def encode(pcm):
            stream.position += len(pcm) / _BYTES_PER_SECOND
            stream._keep(bytes(int(len(pcm) / _BYTES_PER_SECOND * _MP3_BYTES_PER_SECOND)))

        stream._encode = encode
        return stream

    async def ticks(self, stream, seconds, start=0.0):
        """The stream run that long from `start`, tick by tick; the time it ended."""
        from spotify import _TICK

        now = start
        for _ in range(round(seconds / _TICK)):
            now += _TICK
            await stream._tick(now, _TICK)
        return now

    async def test_new_music_waits_at_its_start_for_its_speaker(self):
        from spotify import _MP3_BYTES_PER_SECOND

        import time

        stream = self.stream()
        stream.restart()
        await stream._tick(time.monotonic(), 0.05)
        self.assertTrue(stream._hurry)  # the rest of the head start read at once
        self.assertFalse(stream._filled.is_set())
        now = await self.ticks(stream, 3, time.monotonic())
        self.assertTrue(stream._filled.is_set())  # its speaker may be loaded
        self.assertEqual(stream.heard, 0)  # nobody plays it yet
        self.assertAlmostEqual(stream.position, 12.55, delta=0.1)  # 10 s at once, then real time
        self.assertAlmostEqual(len(stream._backlog), 12.55 * _MP3_BYTES_PER_SECOND, delta=100)  # all of it, for it
        stream.listeners, stream._joined_at = {object()}, now  # its speaker joins
        await self.ticks(stream, 1, now)
        self.assertAlmostEqual(stream.heard, 1, delta=0.1)
        self.assertAlmostEqual(stream.position - stream.heard, 12.55, delta=0.1)

    async def test_what_was_read_of_the_old_music_is_dropped(self):
        stream = self.stream()
        stream.listeners = {object()}
        await self.ticks(stream, 2)
        stream.switch()
        position = stream.position
        await self.ticks(stream, 1)
        self.assertEqual((stream.position, stream.heard, len(stream._backlog)), (position, position, 0))

    async def test_silence_when_go_librespot_sends_nothing(self):
        from spotify import _FLOOR, _HEAD_START

        stream = self.stream()
        stream.listeners = {object()}
        await self.ticks(stream, 1)
        self.music = False  # paused from the phone
        await self.ticks(stream, _HEAD_START)
        self.assertAlmostEqual(stream.position - stream.heard, _FLOOR, delta=0.1)  # the music played out, then 2 s
        start = stream._silences[0][0]
        self.assertAlmostEqual(stream.silence(0, stream.position), stream.position - start)


class TestFormatState(unittest.TestCase):
    def setUp(self):
        self.client = make_client()

    def test_light_on_with_brightness(self):
        state = {
            "state": "on",
            "attributes": {"friendly_name": "Plafonnier", "brightness": 128},
        }
        r = self.client.format_state_for_speech("light.plafonnier_invites", state)
        self.assertIn("allumé", r)
        self.assertIn("50", r)

    def test_light_off(self):
        state = {
            "state": "off",
            "attributes": {"friendly_name": "Plafonnier"},
        }
        r = self.client.format_state_for_speech("light.plafonnier_invites", state)
        self.assertIn("éteint", r)

    def test_cover_open(self):
        state = {
            "state": "open",
            "attributes": {"friendly_name": "Volet"},
        }
        r = self.client.format_state_for_speech("cover.volet_charlie", state)
        self.assertIn("ouvert", r)


# ---------------------------------------------------------------------------
# Tests: TimerManager
# ---------------------------------------------------------------------------


class TestTimerManager(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from timer import TimerManager

        self.manager = TimerManager()
        self.events = []

    async def _on_event(self, event_type, timer):
        self.events.append((event_type, timer.id, timer.seconds_left, timer.is_active))

    async def test_start_timer(self):
        timer = self.manager.start_timer(10, "test", self._on_event)
        self.assertEqual(timer.total_seconds, 10)
        self.assertEqual(timer.name, "test")
        self.assertTrue(timer.is_active)
        # Wait for STARTED event
        await asyncio.sleep(0.05)
        self.assertTrue(any(e[0].value == 0 for e in self.events))  # STARTED = 0
        self.manager.cancel_all()

    async def test_cancel_timer_by_id(self):
        timer = self.manager.start_timer(60, "pâtes", self._on_event)
        await asyncio.sleep(0.05)
        self.assertIs(self.manager.cancel_timer(timer.id), timer)
        self.assertEqual(len(self.manager.get_timers()), 0)
        self.assertIsNone(self.manager.cancel_timer(timer.id))

    async def test_the_only_timer_whatever_its_name(self):
        """When there's only one timer, a spoken cancel means it even if the name doesn't match."""
        timer = self.manager.start_timer(60, None, self._on_event)
        self.assertEqual(self.manager.matching("whatever"), [timer])
        self.assertEqual(self.manager.matching(None), [timer])
        self.manager.cancel_all()
        self.assertEqual(self.manager.matching("nope"), [])

    async def test_timer_finishes(self):
        self.manager.start_timer(1, None, self._on_event)
        # Wait for timer to finish (1s + margin)
        await asyncio.sleep(1.3)
        finished_events = [e for e in self.events if e[0].value == 3]  # FINISHED = 3
        self.assertEqual(len(finished_events), 1)
        self.assertEqual(len(self.manager.get_timers()), 0)

    async def test_get_timers(self):
        self.manager.start_timer(60, "a", self._on_event)
        self.manager.start_timer(30, "b", self._on_event)
        timers = self.manager.get_timers()
        self.assertEqual(len(timers), 2)
        # Sorted by fire_at (b fires first since it's shorter)
        self.assertEqual(timers[0].name, "b")
        self.manager.cancel_all()

    async def test_seconds_left(self):
        timer = self.manager.start_timer(60, None, self._on_event)
        await asyncio.sleep(0.05)
        self.assertGreater(timer.seconds_left, 55)
        self.assertLessEqual(timer.seconds_left, 60)
        self.manager.cancel_all()


# ---------------------------------------------------------------------------
# Tests: timer.parse_time
# ---------------------------------------------------------------------------


class TestParseTime(unittest.TestCase):
    def test_hhmm_colon(self):
        from timer import parse_time

        self.assertEqual(parse_time("07:00"), (7, 0))
        self.assertEqual(parse_time("14:30"), (14, 30))

    def test_french_h_format(self):
        from timer import parse_time

        self.assertEqual(parse_time("7h"), (7, 0))
        self.assertEqual(parse_time("7h30"), (7, 30))
        self.assertEqual(parse_time("14h00"), (14, 0))

    def test_invalid(self):
        from timer import parse_time

        with self.assertRaises(ValueError):
            parse_time("abc")


# ---------------------------------------------------------------------------
# Tests: format_timers_for_prompt
# ---------------------------------------------------------------------------


class TestFormatTimersForPrompt(unittest.TestCase):
    def test_empty(self):
        from timer import format_timers_for_prompt

        self.assertEqual(format_timers_for_prompt([]), "")

    def test_with_timers(self):
        import time

        from timer import Timer, format_timers_for_prompt

        timers = [
            Timer(id="abc", name="pâtes", total_seconds=300, fire_at=time.time() + 192),
        ]
        result = format_timers_for_prompt(timers)
        self.assertIn("Minuteurs", result)
        self.assertIn("pâtes", result)
        self.assertIn("min", result)


# ---------------------------------------------------------------------------
# Tests: _format_duration (voice_server)
# ---------------------------------------------------------------------------


class TestFormatDuration(unittest.TestCase):
    def test_seconds(self):
        from voice_server import _format_duration

        self.assertEqual(_format_duration(30), "30 secondes")
        self.assertEqual(_format_duration(1), "1 seconde")

    def test_minutes(self):
        from voice_server import _format_duration

        self.assertEqual(_format_duration(60), "1 minute")
        self.assertEqual(_format_duration(300), "5 minutes")
        self.assertEqual(_format_duration(90), "1 minute 30s")

    def test_hours(self):
        from voice_server import _format_duration

        self.assertEqual(_format_duration(3600), "1 heure")
        self.assertEqual(_format_duration(7200), "2 heures")
        self.assertEqual(_format_duration(5400), "1h30")


class TestSpellTimes(unittest.TestCase):
    def test_clock_times(self):
        from tts import spell_times

        self.assertEqual(spell_times("Il est actuellement 17h34."), "Il est actuellement 17 heures 34.")
        self.assertEqual(spell_times("Réveil à 7h, pas 07:05"), "Réveil à 7 heures, pas 7 heures 5")
        self.assertEqual(spell_times("Rendez-vous à 12h00"), "Rendez-vous à 12 heures")

    def test_feminine_and_singular(self):
        from tts import spell_times

        self.assertEqual(spell_times("1h21"), "une heure vingt et une")
        self.assertEqual(spell_times("21h"), "vingt et une heures")
        self.assertEqual(spell_times("0h30"), "0 heure 30")

    def test_leaves_other_text_alone(self):
        from tts import spell_times

        for text in ("Score 3 : 2", "4h2o", "25h", "17:34:12", "2026"):
            self.assertEqual(spell_times(text), text)


# ---------------------------------------------------------------------------
# Tests: calendar_client helpers
# ---------------------------------------------------------------------------


class TestCalendarFormatEvent(unittest.TestCase):
    def test_timed_event(self):
        from calendar_client import _format_event

        item = {
            "summary": "Dentiste",
            "start": {"dateTime": "2026-03-25T14:30:00+01:00"},
            "end": {"dateTime": "2026-03-25T15:30:00+01:00"},
        }
        result = _format_event(item)
        self.assertEqual(result, {"title": "Dentiste", "date": "2026-03-25", "heure": "de 14:30 à 15:30"})

    def test_its_hours_in_one_piece(self):
        """« start » and « end » apart, a flight's start was said as when it arrives (2026-12-14, AD-133)."""
        from calendar_client import _format_event

        flight = {"summary": "Vol", "start": {"dateTime": "2027-01-01T22:55:00+01:00"},
                  "end": {"dateTime": "2027-01-02T06:15:00+01:00"}}  # fmt: skip
        self.assertEqual(_format_event(flight)["heure"], "de 22:55 à 2027-01-02 06:15")
        self.assertEqual(_format_event({**flight, "end": {}})["heure"], "22:55")

    def test_all_day_event(self):
        from calendar_client import _format_event

        item = {
            "summary": "Vacances",
            "start": {"date": "2026-04-01"},
            "end": {"date": "2026-04-08"},
        }
        result = _format_event(item)
        self.assertEqual(result["title"], "Vacances")
        self.assertEqual(result["start"], "toute la journée")
        self.assertEqual(result["date"], "2026-04-01")
        self.assertEqual(result["end"], "2026-04-07")  # the last day: all-day events end the day after
        one_day = _format_event({"summary": "Férié", "start": {"date": "2026-05-01"}, "end": {"date": "2026-05-02"}})
        self.assertNotIn("end", one_day)

    def test_no_title(self):
        from calendar_client import _format_event

        item = {
            "start": {"dateTime": "2026-03-25T10:00:00+01:00"},
            "end": {"dateTime": "2026-03-25T11:00:00+01:00"},
        }
        result = _format_event(item)
        self.assertEqual(result["title"], "(sans titre)")


class TestDaysAhead(unittest.IsolatedAsyncioTestCase):
    """On 29 December, « demain » was 1 January: the model is given the dates, when a request names a day (AD-148)."""

    def test_over_the_year_end(self):
        self.assertEqual(days_ahead(date(2026, 12, 29)),
                         "Jours à venir : demain, mercredi 2026-12-30, jeudi 2026-12-31, vendredi 2027-01-01, samedi 2027-01-02, "
                         "dimanche 2027-01-03, lundi 2027-01-04, mardi 2027-01-05.")  # fmt: skip

    def test_what_names_a_day(self):
        for said in ("Rappelle-moi demain d'acheter du pain", "Mets le dentiste mardi à 10h", "ce week-end", "la semaine prochaine",
                     "Il y a quoi à l'agenda ?", "Décale-le au lendemain", "dans trois jours"):  # fmt: skip
            self.assertTrue(names_a_day(said), said)
        for said in ("Ferme les volets", "Bonjour", "Mets France Inter", "Quelle heure est-il ?"):
            self.assertFalse(names_a_day(said), said)

    def test_the_week_ends_hour(self):
        server = make_server()
        for said, start, kept in (
            ("Rappelle-moi ce week-end de tondre", "2027-01-02", "2027-01-02 week-end"),
            ("Rappelle-moi ce week-end de tondre", "2027-01-02 15:00", "2027-01-02 15:00"),
            ("Rappelle-moi samedi de tondre", "2027-01-02", "2027-01-02"),
        ):
            server.new_request(None)
            server._said = said
            _, arguments = server._as_asked("create_event", {"start_datetime": start})
            self.assertEqual(arguments["start_datetime"], kept)

    async def test_told_to_a_request_that_names_one(self):
        server = make_server()
        server.ha_client, server.calendar_client = make_client(), MagicMock()
        server._keep_llm_loaded = lambda: None

        async def told(text: str) -> bool:
            with patch("llm.chat_completion", AsyncMock(return_value={"role": "assistant", "content": "Quand ?"})) as chat:
                await server.process_with_llm(None, text)
            return any("Jours à venir" in message.get("content", "") for message in chat.await_args.args[3])

        self.assertTrue(await told("Mets un rappel pour demain"))
        self.assertFalse(await told("Ferme les volets"))
        # « Plutôt à 9h », after an event
        call = {"id": "1", "function": {"name": "create_event", "arguments": "{}"}}
        server.conversation.history = [{"role": "user", "content": "…"}, {"role": "assistant", "tool_calls": [call]},
                                       {"role": "tool", "tool_call_id": "1", "content": "ok"}]  # fmt: skip
        server.conversation.last_time = time.time()
        self.assertTrue(await told("Plutôt à 9h"))


class TestCalendarFormatDate(unittest.TestCase):
    def test_format_date_fr(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        from calendar_client import _format_date_fr

        TZ = ZoneInfo("Europe/Paris")

        dt = datetime(2026, 3, 25, tzinfo=TZ)  # Wednesday
        self.assertEqual(_format_date_fr(dt), "mercredi 25 mars 2026")

    def test_format_datetime_fr(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        from calendar_client import _format_datetime_fr

        TZ = ZoneInfo("Europe/Paris")

        dt = datetime(2026, 3, 25, 14, 30, tzinfo=TZ)
        self.assertEqual(_format_datetime_fr(dt), "mercredi 25 mars 2026 à 14:30")


class TestCalendarQueryValidation(unittest.IsolatedAsyncioTestCase):
    async def test_query_without_service(self):
        import json

        from calendar_client import CalendarClient

        client = CalendarClient.__new__(CalendarClient)
        client._service = None
        result = await client.query_events("not-a-date")
        data = json.loads(result)
        self.assertEqual(data["error"], "Agenda non disponible")

    async def test_create_without_service(self):
        import json

        from calendar_client import CalendarClient

        client = CalendarClient.__new__(CalendarClient)
        client._service = None
        result = await client.create_event("Test", "bad-datetime")
        data = json.loads(result)
        self.assertEqual(data["error"], "Agenda non disponible")

    async def test_service_unavailable_valid_date(self):
        import json

        from calendar_client import CalendarClient

        client = CalendarClient.__new__(CalendarClient)
        client._service = None
        result = await client.query_events("2026-03-25")
        data = json.loads(result)
        self.assertEqual(data["error"], "Agenda non disponible")

    def calendar(self):
        """« l'horaire du train des enfants samedi » searched « enfants »; the train is « PARIS EST - STRASBOURG »."""
        from calendar_client import CalendarClient

        client = CalendarClient.__new__(CalendarClient)
        client._service = object()
        client._lock = asyncio.Lock()
        train = {"summary": "PARIS EST - STRASBOURG", "start": {"dateTime": "2026-10-17T10:25:00+02:00"}}
        client._list_events = lambda _min, _max, search: {"items": [] if search else [train]}
        return client

    async def test_a_day_picked_is_read_whole(self):
        data = json.loads(await self.calendar().query_events("2026-10-17", search="enfants"))
        self.assertEqual([e["title"] for e in data["events"]], ["PARIS EST - STRASBOURG"])

    async def test_a_period_searched_in_vain_is_read_whole(self):
        data = json.loads(await self.calendar().query_events("2026-10-17", "2026-10-18", search="train"))
        self.assertEqual([e["title"] for e in data["events"]], ["PARIS EST - STRASBOURG"])
        self.assertIn("train", data["note"])


class TestCalendarEvents(unittest.IsolatedAsyncioTestCase):
    """An event changed where it is, never created again; with its place's address (AD-072)."""

    def setUp(self):
        from calendar_client import CalendarClient

        os.environ.setdefault("TZ", "Europe/Paris")
        self.client = client = CalendarClient.__new__(CalendarClient)
        client._service, client._lock = object(), asyncio.Lock()

        def event(id_, title, start, end):
            return {"id": id_, "summary": title, "start": {"dateTime": f"2026-10-20T{start}:00+02:00"},
                    "end": {"dateTime": f"2026-10-20T{end}:00+02:00"}}  # fmt: skip

        self.items = [
            event("a", "Déjeuner avec Clémence", "13:00", "14:00"),
            event("b", "Dîner avec Paul", "20:00", "22:00"),
        ]
        client._list_events = lambda _min, _max, search: {"items": self.items}
        self.patched = []
        client._patch_event = lambda id_, body: self.patched.append((id_, body)) or {
            **next(i for i in self.items if i["id"] == id_), **body}  # fmt: skip
        client._insert_event = lambda body: {**body, "id": "new"}
        self.deleted = []
        client._delete_event = self.deleted.append

    async def test_deleted_when_the_words_name_one(self):
        """« Oui supprime cet événement » had no tool: update_event, « Rien à modifier », and a promise (AD-133)."""
        data = json.loads(await self.client.delete_event("le dîner avec Paul", "2026-10-20"))
        self.assertEqual((self.deleted, data["status"], data["title"]), (["b"], "deleted", "Dîner avec Paul"))
        data = json.loads(await self.client.update_event("Dîner avec Paul", "2026-10-20"))
        self.assertIn("delete_event", data["error"])

    async def test_none_deleted_when_they_name_several_or_none(self):
        self.items.append({**self.items[1], "id": "c", "summary": "Dîner avec Paul et Marc"})
        for named, error in (("dîner", "plusieurs événements"), ("Cours de piano", "aucun événement"), ("", "aucun")):
            data = json.loads(await self.client.delete_event(named, "2026-10-20"))
            self.assertIn(error, data["error"], named)
            self.assertTrue(data["error"].startswith("Rien n'a été fait"))
        self.assertIn("Date invalide", json.loads(await self.client.delete_event("dîner", "demain"))["error"])
        self.assertEqual(self.deleted, [])

    async def test_the_title_asked_before_one_just_made(self):
        for id_, title in (("zoe", "Cours de piano de Zoé"), ("charlie", "Cours de piano de Charlie")):
            self.items.append({**self.items[0], "id": id_, "summary": title})
        await self.client.delete_event("Cours de piano de Charlie", "2026-10-20", made=["zoe"])
        self.assertEqual(self.deleted, ["charlie"])
        await self.client.delete_event("le cours de piano", "2026-10-20", made=["zoe"])  # as well named: its own
        self.assertEqual(self.deleted, ["charlie", "zoe"])

    async def test_deleted_only_when_every_word_is_its_title_s(self):
        """« Cours de piano de Charlie » deleted Zoé's, alone that day (AD-147); a change still takes most words."""
        self.items[:] = [{**self.items[0], "id": "zoe", "summary": "Cours de piano de Zoé"}]
        for named in ("Cours de piano de Charlie", "le cours de piano de 9h", "Cours de violon de Zoé"):
            error = json.loads(await self.client.delete_event(named, "2026-10-20"))["error"]
            self.assertTrue(error.startswith("Rien n'a été fait"), named)
            self.assertIn("Cours de piano de Zoé", error)  # what was found, said
        self.assertEqual(self.deleted, [])
        await self.client.update_event("Cours de piano de Charlie", "2026-10-20", location="Ici")
        self.assertEqual(len(self.patched), 1)

    async def test_deleted_however_it_is_said(self):
        for title, *said in (
            ("Cours de piano de Zoé", "le cours de piano de Zoé", "mon cours de piano", "le piano", "les cours de piano"),
            ("Anniversaire Émilie", "l'anniversaire d'Émilie", "l'anniversaire d’Emilie de mardi prochain"),
            ("Dentiste", "mon rendez-vous chez le dentiste", "le rdv dentiste du 20 octobre", "Dentiste demain"),
            ("Vacances scolaire vendredi midi", "les vacances scolaires", "Vacances scolaire vendredi midi"),
            ("RDV Dr. Martin", "le rendez-vous avec le Dr Martin"), ("Déjeuner avec Paul", "notre déjeuner avec Paul"),
        ):  # fmt: skip
            for named in said:
                self.items[:] = [{**self.items[0], "id": "x", "summary": title}]
                self.deleted.clear()
                await self.client.delete_event(named, "2026-10-20")
                self.assertEqual(self.deleted, ["x"], named)

    async def test_whole_days_moved_stay_so(self):
        self.items.append({"id": "ski", "summary": "Vacances au ski", "start": {"date": "2026-10-20"},
                           "end": {"date": "2026-10-28"}})  # fmt: skip
        data = json.loads(await self.client.update_event("Vacances au ski", "2026-10-20", start_datetime="2027-02-27"))
        self.assertEqual(self.patched, [("ski", {"start": {"date": "2027-02-27"}, "end": {"date": "2027-03-07"}})])
        self.assertEqual((data["start"], data["end"]), ("toute la journée", "2027-03-06"))
        self.assertNotIn("9h", data["note"])

    async def test_cet_evenement_is_the_one_this_conversation_made(self):
        made = []
        await self.client.create_event("Mariage", "2026-10-20 15:15", made=made)
        self.items.append({**self.items[0], "id": "new", "summary": "Mariage"})
        await self.client.delete_event("cet événement", "2026-10-20", made=made)
        self.assertEqual((self.deleted, made), (["new"], []))

    async def test_its_place_set_where_it_is(self):
        data = json.loads(await self.client.update_event("le déjeuner avec Clémence", "2026-10-20", location="Ici"))
        self.assertEqual(self.patched, [("a", {"location": "Ici"})])
        self.assertEqual((data["status"], data["location"]), ("updated", "Ici"))

    async def test_moved_it_keeps_its_length(self):
        await self.client.update_event("Dîner avec Paul", "2026-10-20", start_datetime="2026-10-20 21:00")
        _, body = self.patched[0]
        self.assertEqual((body["start"]["dateTime"], body["end"]["dateTime"]),
                         ("2026-10-20T21:00:00+02:00", "2026-10-20T23:00:00+02:00"))  # fmt: skip

    async def test_not_another_event_sharing_a_word(self):
        """« Dîner avec Paul » shares « avec » with « Déjeuner avec Clémence »: not enough to be it."""
        data = json.loads(await self.client.update_event("Déjeuner avec Marc", "2026-10-20", location="Ici"))
        self.assertTrue(data["error"].startswith("Rien n'a été fait : aucun événement"))
        self.assertIn("Dîner avec Paul (de 20:00 à 22:00)", data["error"])
        self.assertEqual(self.patched, [])

    async def test_the_one_this_conversation_made(self):
        """Two of the same name that day: the conversation's own; and « ce rendez-vous », however named."""
        made = []
        await self.client.create_event("Déjeuner avec Clémence", "2026-10-20 13:00", made=made)
        self.assertEqual(made, ["new"])
        self.items.append({**self.items[0], "id": "new"})
        await self.client.update_event("Déjeuner avec Clémence", "2026-10-20", location="Ici", made=made)
        await self.client.update_event("rendez-vous", "2026-10-20", location="Là", made=made)
        self.assertEqual([id_ for id_, _ in self.patched], ["new", "new"])
        data = json.loads(await self.client.update_event("Déjeuner avec Clémence", "2026-10-20", location="Ici"))
        self.assertIn("plusieurs événements", data["error"])
        # Another event named, which is not there: not the one the conversation made
        data = json.loads(await self.client.update_event("Cours de piano", "2026-10-20", location="Ici", made=made))
        self.assertIn("aucun événement", data["error"])
        self.assertEqual(len(self.patched), 2)

    async def test_an_address_or_someones_home_not_searched(self):
        from places import address_of

        with patch("places._search", AsyncMock(side_effect=AssertionError("searched"))):
            for said in ("12 rue Cler", "rue Cler", "chez Clémence", ""):
                self.assertIsNone(await address_of(said), said)

    def test_a_moment_has_its_hour(self):
        """« Un rappel pour demain matin » had its hour asked three times over (2026-12-16, AD-139)."""
        from calendar_client import _start

        def start(said, now="2026-12-17 22:40"):  # a Thursday
            return f"{_start(said, datetime.fromisoformat(now)):%Y-%m-%d %H:%M}"

        for said, when in {
            "2026-12-18 10:30": "2026-12-18 10:30", "2026-12-18 matin": "2026-12-18 08:00", "2026-12-18 midi": "2026-12-18 12:00",
            "2026-12-18 après-midi": "2026-12-18 14:00", "2026-12-18 Soir": "2026-12-18 19:00", "2026-12-18": "2026-12-18 09:00",
            # The week-end, from the Friday the model writes as from today
            "2026-12-18 week-end": "2026-12-19 10:00", "week-end": "2026-12-19 10:00", "2026-12-26 week-end": "2026-12-26 10:00",
        }.items():  # fmt: skip
            self.assertEqual(start(said), when, said)
        # Today's, its hour gone: soon. A day gone by stays it
        self.assertEqual(start("2026-12-17 soir"), "2026-12-17 23:30")
        self.assertEqual(start("soir", "2026-12-17 20:10"), "2026-12-17 21:00")
        self.assertEqual(start("2026-12-17 soir", "2026-12-17 15:00"), "2026-12-17 19:00")
        self.assertEqual(start("2026-12-16 matin"), "2026-12-16 08:00")
        # Saturday's hour gone: Sunday; Sunday's: the next Saturday
        self.assertEqual(start("week-end", "2026-12-19 15:00"), "2026-12-20 10:00")
        self.assertEqual(start("week-end", "2026-12-20 15:00"), "2026-12-26 10:00")
        for said in ("", "demain", "2026-12-18 fin de journée", "2026-13-40 matin", "2026-12-18 25:00"):
            with self.assertRaises(ValueError, msg=said):
                start(said)

    async def test_a_reminder_is_notified_at_its_hour(self):
        """The calendar notifies 30 minutes ahead: right for the dentist, not for « rappelle-moi à 8h » (AD-139)."""
        bodies = []
        self.client._insert_event = lambda body: bodies.append(body) or {**body, "id": "new"}
        create, at_its_hour = self.client.create_event, {"useDefault": False, "overrides": [{"method": "popup", "minutes": 0}]}
        data = json.loads(await create("Plombier", "2100-12-18 matin", reminder=True))
        self.assertEqual(bodies[-1]["reminders"], at_its_hour)
        self.assertTrue(data["note"].endswith("samedi 18 décembre à 8h"), data["note"])
        await create("Dentiste", "2100-12-18 10:00")
        self.assertNotIn("reminders", bodies[-1])
        data = json.loads(await create("Plombier", "2026-12-01 08:00", reminder=True))  # it would never be notified
        self.assertIn("déjà passé", data["error"])
        self.assertEqual(len(bodies), 2)

    def test_an_appointment_with_a_reminder_is_no_reminder(self):
        server = make_server()
        server.new_request("phone42")
        args = {"title": "Dentiste", "start_datetime": "2026-12-22 10:00", "reminder": True}
        for said, reminder in (("Ajoute le dentiste mardi à 10h avec un rappel", False), ("Rappelle-moi le dentiste mardi", True)):
            server._said = said
            self.assertEqual(server._as_asked("create_event", args), ("create_event", {**args, "reminder": reminder}))

    async def test_moved_its_hour_is_to_be_said(self):
        data = json.loads(await self.client.update_event("Dîner avec Paul", "2026-10-20", start_datetime="2026-10-20 soir"))
        self.assertIn("T19:00:00", self.patched[0][1]["start"]["dateTime"])
        self.assertTrue(data["note"].endswith("à 19h"), data["note"])
        self.assertNotIn("note", json.loads(await self.client.update_event("Dîner avec Paul", "2026-10-20", title="Dîner")))
        # Its day alone: it keeps its hour
        await self.client.update_event("Dîner avec Paul", "2026-10-20", start_datetime="2026-10-22")
        self.assertIn("2026-10-22T20:00:00", self.patched[-1][1]["start"]["dateTime"])

    async def test_nothing_to_change(self):
        data = json.loads(await self.client.update_event("Dîner avec Paul", "2026-10-20"))
        self.assertIn("Rien à modifier", data["error"])

    def test_a_date_given_another_weekday_is_said_back(self):
        """« le samedi 1er janvier », a Friday: the answer said « samedi » (2026-12-14, AD-133)."""
        from calendar_client import _weekday_slip

        day = datetime(2027, 1, 1)
        for said in ("On arrive à quelle heure le samedi 1er janvier à Paris ?", "le samedi premier", "Samedi 1 janvier"):
            self.assertEqual(_weekday_slip(said, day), "Le 1er janvier 2027 est un vendredi, pas un samedi : dis-le dans ta réponse")
        for said in ("le vendredi 1er janvier", "le 1er janvier", "samedi prochain", "le samedi 2 janvier", ""):
            self.assertIsNone(_weekday_slip(said, day), said)

    async def test_a_query_says_the_slip(self):
        data = json.loads(await self.client.query_events("2027-01-01", said="le samedi 1er janvier"))
        self.assertIn("est un vendredi, pas un samedi", data["note"])
        self.assertNotIn("note", json.loads(await self.client.query_events("2027-01-01")))

    def test_a_remark_asks_for_no_event(self):
        from calendar_client import asks_event

        for said in (
            "Ajoute un déjeuner avec Paul demain à 13h", "Note qu'on a rendez-vous chez le dentiste mardi à 10h",
            "Mets le spectacle de danse samedi à 15h", "Rappelle-moi demain à 10h que la tour Eiffel fait 330 mètres",
            "Tu peux rajouter le dentiste mardi ?", "Le dentiste mardi à 10h dans l'agenda", "N'oublie pas le dentiste mardi",
        ):  # fmt: skip
            self.assertTrue(asks_event(said, []), said)
        remarks = ("On est marries à 15h15.", "Donc on rentre le vendredi.", "Ah oui, on a le dentiste mardi à 10h.", "Oui.")
        for said in remarks:
            self.assertFalse(asks_event(said, []), said)

        def exchange(reply, *calls):
            made = [{"function": {"name": name, "arguments": "{}"}} for name in calls]
            return [{"role": "user", "content": "…"}, {"role": "assistant", "content": "", "tool_calls": made},
                    {"role": "assistant", "content": reply}]  # fmt: skip

        # « et un dîner à 20h » after an event made, « oui » to the offer; not after the calendar read
        self.assertTrue(asks_event("Et un dîner à 20h.", exchange("C'est fait.", "create_event")))
        self.assertTrue(asks_event("Oui.", exchange("C'est noté. Veux-tu que je l'ajoute à ton agenda ?")))
        self.assertFalse(asks_event("On est marries à 15h15.", exchange("Vous arrivez à 15h15.", "query_calendar")))

    async def test_an_event_nobody_asked_for_is_refused(self):
        """A remark heard as « on est marries à 15h15 » made an event named « Mariage » (2026-12-14, AD-133)."""
        server = make_server()
        server.calendar_client, server.ha_client = MagicMock(), None
        server.calendar_client.create_event = AsyncMock(return_value="{}")
        server.new_request("phone42")
        args = {"title": "Mariage", "start_datetime": "2027-01-01 15:15"}
        server._event_asked = False
        self.assertTrue((await server.execute_function("create_event", args)).startswith("Rien n'a été fait"))
        server.calendar_client.create_event.assert_not_awaited()
        server._event_asked = True
        await server.execute_function("create_event", args)
        server.calendar_client.create_event.assert_awaited_once()

    async def test_the_place_said_kept_as_its_address(self):
        server = make_server()
        server.calendar_client, server.ha_client = MagicMock(), None
        server.calendar_client.create_event = AsyncMock(return_value="{}")
        server.new_request("phone42")
        args = {"title": "Déjeuner", "start_datetime": "2026-10-20 13:00", "location": "bistrot Le Récepteur"}
        address = "Le Récepteur, 3 Avenue Théophile Gautier, 75016 Paris"
        for found, kept in ((address, address), (None, "bistrot Le Récepteur")):
            with patch("voice_server.address_of", AsyncMock(return_value=found)):
                await server.execute_function("create_event", args)
            self.assertEqual(server.calendar_client.create_event.await_args.kwargs["location"], kept)
        self.assertIs(server.calendar_client.create_event.await_args.kwargs["made"], server.conversation.events)


# ---------------------------------------------------------------------------
# Tests: several sites from one server
# ---------------------------------------------------------------------------


def sites_of(env: dict) -> list:
    (household,) = load_households(env)
    return household.sites


class TestSites(unittest.TestCase):
    def test_single_site_from_unprefixed_settings(self):
        (site,) = sites_of({"ESP_HOST": "10.0.0.5", "HA_URL": "http://ha:8123", "HA_TOKEN": "t"})
        self.assertEqual(
            (site.name, site.esp_host, site.esp_port, site.ha_url), ("", "10.0.0.5", 6053, "http://ha:8123")
        )

    def test_named_sites(self):
        paris, charras = sites_of(
            {
                "SITES": "Paris, charras",
                "ESP_NOISE_PSK": "shared-key",
                "WAKE_WORDS": "okay_nabu, hey_jarvis",
                "CHARRAS_WAKE_WORDS": "hey_mycroft",
                "PARIS_ESP_HOST": "127.0.0.1",
                "PARIS_ESP_PORT": "16053",
                "PARIS_HA_URL": "http://127.0.0.1:18123",
                "PARIS_TTS_BASE_URL": "http://192.168.1.189:8889/tts/",
                "CHARRAS_ESP_HOST": "home-assistant-voice-09d3f1.local",
                "CHARRAS_HA_URL": "http://localhost:8123",
                "HA_TOKEN": "an unprefixed token must not leak into a named site",
            }
        )
        self.assertEqual(
            (paris.name, paris.esp_port, paris.tts_base_url), ("paris", 16053, "http://192.168.1.189:8889/tts/")
        )
        self.assertEqual(
            (charras.esp_host, charras.esp_port, charras.tts_base_url), ("home-assistant-voice-09d3f1.local", 6053, "")
        )
        self.assertEqual({paris.esp_noise_psk, charras.esp_noise_psk}, {"shared-key"})
        self.assertEqual((paris.wake_words, charras.wake_words), (["okay_nabu", "hey_jarvis"], ["hey_mycroft"]))
        self.assertEqual((paris.ha_token, charras.ha_token), ("", ""))


class TestSiteNames(unittest.TestCase):
    def test_names_must_be_env_prefixes_and_unique(self):
        for sites in ("paris-nord", "paris,paris"):
            with self.assertRaises(ValueError):
                load_households({"SITES": sites})

    def test_empty_port_is_the_default(self):
        (site,) = sites_of({"ESP_PORT": ""})
        self.assertEqual(site.esp_port, 6053)


class TestWakeWords(unittest.IsolatedAsyncioTestCase):
    async def set_wake_words(self, wanted, active):
        server = make_server({"WAKE_WORDS": wanted})
        api = MagicMock()
        api.get_voice_assistant_configuration = AsyncMock(
            return_value=VoiceAssistantConfigurationResponse(
                available_wake_words=[
                    VoiceAssistantWakeWord(id=id, wake_word=phrase, trained_languages=["en"])
                    for id, phrase in (("okay_nabu", "Okay Nabu"), ("hey_jarvis", "Hey Jarvis"))
                ],
                active_wake_words=active,
                max_active_wake_words=1,  # what ESPHome always reports
            )
        )
        api.set_voice_assistant_configuration = AsyncMock()
        await server._set_wake_words(api, server.site)
        return api.set_voice_assistant_configuration

    async def test_activates_the_known_ones(self):
        set_config = await self.set_wake_words("okay_nabu,hey_mycroft,hey_jarvis", ["hey_jarvis"])
        set_config.assert_awaited_once_with(["okay_nabu", "hey_jarvis"])

    async def test_leaves_the_satellite_alone_when_already_active_or_unset(self):
        for wanted in ("hey_jarvis,okay_nabu", ""):
            set_config = await self.set_wake_words(wanted, ["okay_nabu", "hey_jarvis"])
            set_config.assert_not_awaited()


class TestSiteAtAddress(unittest.IsolatedAsyncioTestCase):
    """A phone on a home's Wi-Fi reaches Funnel from that home's internet address."""

    async def asyncSetUp(self):
        self.paris, self.charras = sites_of(
            {"SITES": "paris,charras", "PARIS_PUBLIC_HOST": "paris.box", "CHARRAS_PUBLIC_HOST": "charras.box"}
        )
        boxes = {
            "paris.box": ["82.67.150.147", "2a01:e0a:906:cc70::1"],
            "charras.box": ["88.172.28.24", "2a01:e0a:b07:610::1"],
        }

        async def getaddrinfo(host, port):
            return [(None, None, None, "", (address, 0)) for address in boxes[host]]

        patcher = patch.object(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_the_box_address_or_its_ipv6_network(self):
        sites = [self.paris, self.charras]
        for address, site in (
            ("82.67.150.147", self.paris),
            ("::ffff:88.172.28.24", self.charras),
            ("2a01:e0a:b07:610:5c1e:2ff:fe00:1", self.charras),
            ("2a01:e0a:906:cc70:1234::9", self.paris),
            ("2a01:e0a:906:cc71::9", None),
            ("176.58.90.1", None),
            ("not an address", None),
        ):
            self.assertIs(await site_at_address(sites, address), site, address)

    async def test_no_public_host_never_matches(self):
        (site,) = sites_of({})
        self.assertIsNone(await site_at_address([site], "88.172.28.24"))


class TestServerSites(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.server = make_server({"SITES": "paris,charras"})
        self.paris, self.charras = self.server.sites

    def test_state_is_per_site(self):
        server = self.server
        server.conversation.history.append({"role": "user", "content": "allume le salon"})
        server.conversation.shown_images.add("https://example.org/a.jpg")
        server.site = self.charras
        self.assertEqual((server.conversation.history, server.conversation.shown_images), ([], set()))
        server.site = self.paris
        self.assertEqual(len(server.conversation.history), 1)

    async def test_two_satellites_heard_at_once(self):
        """Each home's request has a state of its own: « Ok Nabu » at Charras while Paris speaks got an error."""
        server = self.server
        server.monitor_recording_timeout = AsyncMock()
        for site in (self.paris, self.charras):
            with server._serving(site):
                self.assertEqual(await server.handle_voice_assistant_start(site, "", 0, None, "Ok Nabu"), 0)
                server.speech = MagicMock(ended=True)  # the VAD left out
        for site, audio in ((self.paris, b"paris"), (self.charras, b"charras"), (self.paris, b" encore")):
            with server._serving(site):
                await server.handle_voice_assistant_audio(site, audio)
        self.assertEqual((self.paris.voice.audio_buffer, self.charras.voice.audio_buffer), (b"paris encore", b"charras"))
        with server._serving(self.charras):
            await server.handle_voice_assistant_stop(self.charras, abort=True)
        self.assertEqual((self.paris.voice.is_recording, self.charras.voice.is_recording), (True, False))
        self.assertTrue(server._voice_busy)

    async def test_a_web_request_leaves_the_voice_site_alone(self):
        async def web_request():
            self.server.site = self.charras  # what read_text does for {"site": "charras"}
            return self.server.site

        self.server.is_recording = True  # someone speaks in Paris
        self.assertIs(await asyncio.create_task(web_request()), self.charras)
        self.assertIs(self.server.site, self.paris)

    def test_device_is_this_sites_satellite(self):
        satellite = object()
        self.server.devices = {"charras": satellite}
        self.assertIsNone(self.server.device)
        self.server.site = self.charras
        self.assertIs(self.server.device, satellite)

    def media_state(self, state):
        from aioesphomeapi import MediaPlayerEntityState

        self.server.device_media_keys = {"paris": 7}
        self.server._on_satellite_state(self.paris, MediaPlayerEntityState(key=7, state=state))

    def test_satellite_playing_ignores_announcements(self):
        from aioesphomeapi import MediaPlayerState

        self.server.device_media_states = {}
        self.media_state(MediaPlayerState.PLAYING)
        self.media_state(MediaPlayerState.ANNOUNCING)  # a reply over the music, which resumes after
        self.assertTrue(self.server._satellite_plays())
        self.media_state(MediaPlayerState.IDLE)
        self.assertFalse(self.server._satellite_plays())

    async def test_no_follow_up_while_the_satellite_plays(self):
        """2026-10-10, 23:13: a reply with follow-up over the satellite's own music, then a reboot."""
        server = self.server
        server.device_media_states = {"paris": 2}  # MediaPlayerState.PLAYING
        server._end_conversation = server._no_followup = False
        server.text_to_speech_stream = MagicMock(return_value="http://x/tts/a.flac")
        server._announce = AsyncMock()
        await server.text_to_speech(MagicMock(), "Première phrase. Deuxième phrase.")
        server._announce.assert_awaited_once()  # one announcement, not split
        self.assertFalse(server._announce.await_args.kwargs["follow_up"])

    async def test_a_reply_is_one_announcement(self):
        """ESPHome 2026.6 stopped its mixer under a second sentence that began right after a short first."""
        server = self.server
        server._end_conversation = server._no_followup = False
        server.text_to_speech_stream = MagicMock(return_value="http://x/tts/a.flac")
        server._announce = AsyncMock()
        await server.text_to_speech(MagicMock(), "C'était bien la tour Eiffel ! C'est un monument de Paris.")
        server._announce.assert_awaited_once()
        self.assertTrue(server._announce.await_args.kwargs["follow_up"])

    async def test_a_reply_first_clears_the_announcement_queue(self):
        """ESPHome 2026.6: an announcement that failed to play stays first in the queue, the next wait."""
        server = self.server
        server.device_media_keys["paris"] = 7
        server.tts_dir = Path("/nonexistent")
        server._end_conversation = server._no_followup = False
        server.text_to_speech_stream = MagicMock(return_value="http://x/tts/a.flac")
        api = MagicMock()
        api.send_voice_assistant_announcement_await_response = AsyncMock(
            side_effect=lambda **kwargs: api.media_player_command.assert_called_once_with(
                7, command=MediaPlayerCommand.STOP, announcement=True
            )
        )
        await server.text_to_speech(api, "Une phrase.")
        api.send_voice_assistant_announcement_await_response.assert_awaited_once()

    async def test_wait_phrase_only_when_the_llm_takes_long(self):
        """« Un petit instant. » past the delay; nothing for a quick reply, nor once it is there (AD-079)."""
        server = self.server
        server.text_to_speech_file = AsyncMock(return_value="http://x/tts/wait.flac")
        play = AsyncMock()
        with patch("voice_server._WAIT_PHRASE_AFTER", 0.05):
            async with server._wait_phrase(play):
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.1)  # past the delay: cancelled with the reply
            play.assert_not_awaited()
            async with server._wait_phrase(play):
                await asyncio.sleep(0.1)
        play.assert_awaited_once_with("http://x/tts/wait.flac")
        server.text_to_speech_file.assert_awaited_once_with("Un petit instant.")
        async with server._wait_phrase(None):  # a typed request
            pass

    async def test_wait_phrase_on_the_satellite_keeps_its_run(self):
        """Through its player: an announcement would end the run, the satellite idle until the reply (AD-079).
        The reply waits for the phrase's end, told by the player, which its queue's STOP would cut."""
        from aioesphomeapi import MediaPlayerState

        server = self.server
        server.new_request()
        server.device_media_keys["paris"] = 7
        server._audio_seconds = MagicMock(return_value=1)
        server._end_conversation = server._no_followup = False
        server.text_to_speech_stream = MagicMock(return_value="http://x/tts/a.flac")
        api = MagicMock()
        await server._say_wait_phrase(api, "http://x/tts/wait.flac")
        api.media_player_command.assert_called_once_with(7, media_url="http://x/tts/wait.flac", announcement=True)
        api.send_voice_assistant_announcement_await_response.assert_not_called()
        api.send_voice_assistant_event.assert_not_called()  # still thinking
        server._announce = AsyncMock()
        reply = asyncio.create_task(server.text_to_speech(api, "C'est fait."))
        await asyncio.sleep(0.05)
        self.media_state(MediaPlayerState.IDLE)  # not yet announced: not its end
        self.media_state(MediaPlayerState.ANNOUNCING)
        await asyncio.sleep(0.05)
        server._announce.assert_not_awaited()
        self.media_state(MediaPlayerState.IDLE)
        await asyncio.wait_for(reply, 1)  # well before its 4 s at the latest
        server._announce.assert_awaited_once()
        self.assertEqual(server._wait_phrases, {})

    async def test_a_wait_phrase_never_announced_holds_the_reply_so_long(self):
        server = self.server
        server.new_request()
        server.device_media_keys["paris"] = 7
        server._audio_seconds = MagicMock(return_value=-2.9)  # at the latest 0.1 s from now
        server._end_conversation = server._no_followup = False
        server.text_to_speech_stream = MagicMock(return_value="http://x/tts/a.flac")
        server._announce = AsyncMock()
        await server._say_wait_phrase(MagicMock(), "http://x/tts/wait.flac")
        await asyncio.wait_for(server.text_to_speech(MagicMock(), "C'est fait."), 1)
        server._announce.assert_awaited_once()

    async def test_announcement_timeout_is_caught(self):
        from aioesphomeapi.core import TimeoutAPIError

        api = MagicMock()
        api.send_voice_assistant_announcement_await_response = AsyncMock(side_effect=TimeoutAPIError("late"))
        self.server.tts_dir = Path("/nonexistent")
        await self.server._announce(api, "http://x/tts/a.flac", "C'est fait.", follow_up=True)  # logged, not raised

    async def test_timer_event_goes_to_its_sites_satellite(self):
        from timer import Timer

        paris_esp, charras_esp = MagicMock(), MagicMock()
        self.server.devices = {"paris": paris_esp, "charras": charras_esp}
        self.server.site = self.charras  # the timer was set in Paris, Charras is served now
        timer = Timer(id="t1", name=None, total_seconds=60, fire_at=0)
        updated = VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_UPDATED
        await self.server._handle_timer_event(self.paris, updated, timer)
        paris_esp.send_voice_assistant_timer_event.assert_called_once()
        charras_esp.send_voice_assistant_timer_event.assert_not_called()


class _FakeLLM:
    """An OpenAI-compatible server answering chat_completion's requests from a list, recording each payload."""

    def __init__(self, replies):
        self.replies, self.payloads = list(replies), []

    def __call__(self, *args, **kwargs):  # stands for aiohttp.ClientSession()
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, json, **kwargs):
        self.payloads.append(dict(json))
        finish, tokens, content, calls = self.replies.pop(0)
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = [{"id": "c1", "function": {"name": n, "arguments": "{}"}} for n in calls]
        body = {"choices": [{"finish_reason": finish, "message": message}], "usage": {"completion_tokens": tokens}}
        response = MagicMock(status=200)
        response.json = AsyncMock(return_value=body)
        response.__aenter__ = AsyncMock(return_value=response)
        response.__aexit__ = AsyncMock(return_value=False)
        return response


class TestLengthRetry(unittest.IsolatedAsyncioTestCase):
    """gemma4 hits its budget by looping past its answer, not by reasoning (AD-080)."""

    async def complete(self, *replies):
        self.llm = _FakeLLM(replies)
        with patch("llm.aiohttp.ClientSession", self.llm):
            return await llm.chat_completion("http://llm", "", "gemma", [{"role": "user", "content": "Merci."}])

    async def test_nothing_said_samples_again_warmer_at_the_same_budget(self):
        """2026-10-24: 500, 1000, 2000 tokens of nothing, 67 s, an empty reply."""
        message = await self.complete(("length", 200, "", []), ("stop", 20, "Avec plaisir !", ["end_conversation"]))
        self.assertEqual(message["content"], "Avec plaisir !")
        self.assertEqual([p["max_tokens"] for p in self.llm.payloads], [200, 200])
        self.assertEqual([p["temperature"] for p in self.llm.payloads], [0.3, 0.7])

    async def test_a_few_words_then_a_loop_are_kept(self):
        message = await self.complete(("length", 200, "Bonne nuit, faites de beaux rêves. \n", []))
        self.assertEqual(message["content"], "Bonne nuit, faites de beaux rêves.")
        self.assertEqual(len(self.llm.payloads), 1)

    async def test_a_call_then_a_loop_is_kept(self):
        message = await self.complete(("length", 200, "", ["end_conversation"]))
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "end_conversation")
        self.assertEqual(len(self.llm.payloads), 1)

    async def test_several_calls_cut_short_get_more_room_once(self):
        """Six events asked, four made: the batch was cut at 200 tokens, not looping (2026-12-11, AD-126)."""
        cut, whole = ("length", 200, "", ["create_event"] * 4), ("tool_calls", 300, "", ["create_event"] * 6)
        message = await self.complete(cut, whole)
        self.assertEqual(len(message["tool_calls"]), 6)
        self.assertEqual([p["max_tokens"] for p in self.llm.payloads], [200, 400])
        message = await self.complete(cut, ("length", 400, "", ["create_event"] * 8))
        self.assertEqual(len(message["tool_calls"]), 8)  # kept: a loop, or as many as 400 tokens hold
        self.assertEqual(len(self.llm.payloads), 2)

    async def test_a_long_answer_cut_short_gets_more_room(self):
        message = await self.complete(("length", 200, "mot " * 200, []), ("stop", 300, "Une longue histoire.", []))
        self.assertEqual(message["content"], "Une longue histoire.")
        self.assertEqual([p["max_tokens"] for p in self.llm.payloads], [200, 400])

    async def test_three_loops_give_up(self):
        message = await self.complete(*[("length", 200, "", [])] * 3)
        self.assertEqual(message["content"], "")
        self.assertEqual(len(self.llm.payloads), 3)


class TestLLMLoop(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.server = make_server()
        self.server.calendar_client = self.server.spotify = None
        self.server._keep_llm_loaded = lambda: None
        self.server.execute_function = AsyncMock(return_value="Il fait 18 degrés")
        call = {"id": "c1", "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'}}
        self.replies = [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "assistant", "content": "18 degrés."},
        ]

    async def ask(self, dry_run=False, text="quel temps fait-il ?"):
        with patch("llm.chat_completion", AsyncMock(side_effect=list(self.replies))) as self.completion:
            return await self.server.process_with_llm(None, text, dry_run=dry_run)

    async def test_a_call_again_is_not_run_again_but_a_cancel(self):
        """show_image ran 3 times (2026-10-11); but each cancel cancels another timer: « supprime les rappels »
        cancelled one of six, the next three calls given its result (2026-12-11, AD-126). Within a round, each
        call runs: which ones did was down to the first having finished before the next started."""
        for name, runs in (("get_weather", 2), ("cancel_timer", 3)):  # the twins of a round both run
            def call(n, name=name):
                return {"id": f"c{n}", "function": {"name": name, "arguments": '{"label": "Rappel"}'}}

            self.replies = [
                {"role": "assistant", "content": "", "tool_calls": [call(1), call(2)]},
                {"role": "assistant", "content": "", "tool_calls": [call(3)]},
                {"role": "assistant", "content": "D'accord."},
            ]
            self.server.execute_function.reset_mock()
            self.server.new_request()
            await self.ask(text="supprime les rappels")
            self.assertEqual(self.server.execute_function.await_count, runs, name)

    async def test_a_promise_after_a_call_that_failed_is_challenged(self):
        """update_event had nothing to change, and the reply was « je vais essayer de le retirer de votre agenda
        tout de suite »: the turn ended there (2026-12-14, AD-133). Challenged once, while a round of calls is
        left for what it gets; a promise that comes back, or made after the last round, is left out of the reply."""
        self.server.execute_function = AsyncMock(return_value="Erreur: la météo ne répond pas")
        promise = {"role": "assistant", "content": "Désolé, ça n'a pas marché. Je vais réessayer tout de suite."}

        def call(n):
            return {"id": f"c{n}", "function": {"name": "get_weather", "arguments": json.dumps({"location": f"Ville {n}"})}}

        rounds = [{"role": "assistant", "content": "", "tool_calls": [call(n)]} for n in range(3)]
        self.replies = [*rounds[:2], promise, rounds[2], {"role": "assistant", "content": "La météo ne répond pas."}]
        self.assertEqual(await self.ask(), "La météo ne répond pas.")
        told = [m["content"] for m in self.completion.await_args.args[3] if m["role"] == "system"]
        self.assertIn("rien de plus ne sera fait", told[-1])
        self.assertEqual(self.server.execute_function.await_count, 3)  # the call the challenge got ran
        for replies in ([rounds[0], promise, promise], [*rounds, promise]):
            self.replies = replies
            self.assertEqual(await self.ask(), "Désolé, ça n'a pas marché.")
            self.assertEqual(self.completion.await_count, len(replies))
        # A call that worked: what the reply says is to come is the model's own way of saying it is done
        self.server.execute_function = AsyncMock(return_value="Il fait 18 degrés")
        self.replies = [rounds[0], promise]
        self.assertEqual(await self.ask(), promise["content"])

    async def test_a_change_claimed_after_reads_alone_is_challenged(self):
        """The calendar read, two lessons found, « c'est fait, j'ai annulé les deux cours », none deleted (AD-133)."""
        read = self.replies[0]
        claim = {"role": "assistant", "content": "C'est fait, j'ai annulé les deux cours de piano."}
        self.replies = [read, claim, {"role": "assistant", "content": "Lequel des deux ?"}]
        self.assertEqual(await self.ask(text="annule le cours de piano"), "Lequel des deux ?")
        self.assertIn("que lire", self.completion.await_args_list[-1].args[3][-1]["content"])
        self.replies = [read, claim, claim]
        self.assertEqual(await self.ask(text="annule le cours de piano"), "Désolé, je n'ai pas réussi à faire ça.")
        # What a read backs: its answer, a check
        for said in ("Voilà, il fait 18 degrés.", "J'ai vérifié, il fait 18 degrés."):
            self.replies = [read, {"role": "assistant", "content": said}]
            self.assertEqual(await self.ask(), said)

    async def test_history_keeps_the_calls(self):
        """With only « request → C'est fait », gemma answered repeats from history, calling nothing."""
        self.assertEqual(await self.ask(), "18 degrés.")
        roles = [m["role"] for m in self.server.conversation.history]
        self.assertEqual(roles, ["user", "assistant", "tool", "assistant"])
        self.assertIn("tool_calls", self.server.conversation.history[1])

    async def test_what_changes_is_read_again(self):
        """Told only once a reading is in the history: a first request's prompt is left as it was (AD-132)."""
        from voice_server import _READ_AGAIN

        self.server.new_request()
        for told in (False, True):
            await self.ask()
            prompt = "\n".join(m.get("content") or "" for m in self.completion.await_args_list[0].args[3])
            self.assertEqual(_READ_AGAIN in prompt, told)

    async def test_each_device_its_own_conversation(self):
        """The kitchen's riddles are not the phone's context, nor one phone's another's (AD-061)."""
        for client in (None, "phone1", None):
            self.server.new_request(client)
            await self.ask(text=f"question de {client}")
        heard = [m["content"] for m in self.completion.await_args_list[0].args[3] if m["role"] == "user"]
        self.assertEqual(heard, ["question de None", "question de None"])  # the satellite's own, again
        self.server.new_request("phone1")
        self.assertEqual(self.server.conversation.history[0]["content"], "question de phone1")
        self.server.new_request("phone2")
        self.assertEqual(self.server.conversation.history, [])

    async def test_a_reply_said_again_is_no_unbacked_claim(self):
        """« tu peux me redonner ta réponse ? » got « Désolé, je n'ai pas réussi à faire ça » (2026-11-15 14:06)."""
        done = "C'est fait, j'ai allumé la lumière de la salle à manger."
        call = {"id": "c1", "function": {"name": "turn_on", "arguments": '{"entity": "Salle à manger"}'}}
        self.replies = [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "assistant", "content": done}]
        self.assertEqual(await self.ask(text="allume la salle à manger"), done)
        self.replies = [{"role": "assistant", "content": done}]
        self.assertEqual(await self.ask(text="tu peux me redonner ta réponse ?"), done)
        self.assertEqual(self.completion.await_count, 1)  # not challenged
        self.assertEqual(self.server.conversation.history[-1]["content"], done)

    async def test_what_was_done_told_when_asked_is_no_unbacked_claim(self):
        """« Qu'est-ce que tu as fait ? », « j'ai modifié ton rendez-vous », true (AD-147); false with nothing done."""
        call = {"id": "c1", "function": {"name": "update_event", "arguments": '{"event": "Dentiste"}'}}
        said = {"role": "assistant", "content": "J'ai modifié le rendez-vous chez le dentiste."}
        for result, challenges in (('{"status": "updated"}', 0), ('{"error": "Rien n\'a été fait"}', 1)):
            self.server.conversation.history = [
                {"role": "user", "content": "Décale le dentiste."},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": result},
                {"role": "assistant", "content": "Voilà pour le dentiste."},
            ]
            self.server.conversation.last_time = time.time()  # not expired
            self.replies = [dict(said), {"role": "assistant", "content": "Rien n'a changé."}]
            reply = await self.ask(text="Qu'est-ce que tu as fait ?")
            self.assertEqual(self.completion.await_count, 1 + challenges)
            self.assertEqual(reply, "Rien n'a changé." if challenges else said["content"])

    async def test_a_radio_said_stopped_with_no_call_is_challenged(self):
        call = {"id": "c1", "function": {"name": "stop_media", "arguments": "{}"}}
        self.replies = [
            {"role": "assistant", "content": "C'est bon, j'ai arrêté la radio."},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "assistant", "content": "J'ai arrêté la radio."},
        ]
        await self.ask(text="Arrête la radio.")
        self.assertEqual([c["function"] for c in self.server._last_tool_calls], ["stop_media"])

    async def test_dry_run_leaves_the_conversation_alone(self):
        """A test's « C'est fait » (never run) in the family's history made a real request call nothing (AD-047)."""
        live = self.server.conversation
        request = {"role": "user", "content": "allume le salon"}
        live.history, live.id, live.last_time, live.shown_images = [request], 1000, 1.0, {"a.jpg"}
        await self.ask(dry_run=True)
        # Neither read, nor kept alive, expired or renumbered
        self.assertNotIn(request, self.completion.await_args_list[0].args[3])
        self.assertEqual((live.history, live.id, live.last_time, live.shown_images), ([request], 1000, 1.0, {"a.jpg"}))
        self.assertEqual(len(self.server.site.tests.history), 4)  # a conversation of its own, for tests
        self.server.execute_function.assert_not_awaited()

    async def test_whole_house_only_when_said(self):
        """Dry runs too, so that a test shows what the request would do (AD-058)."""
        self.server.ha_client = make_client()
        sweep = {"name": "close_cover", "arguments": '{"entity": "volets", "room": "partout"}'}
        self.replies[0]["tool_calls"][0]["function"] = sweep
        for text, result in (("ferme les volets", "quelle pièce"), ("ferme tous les volets", "OK")):
            self.server.new_request()
            await self.ask(dry_run=True, text=text)
            self.assertIn(result, self.server._last_tool_calls[0]["result"])

    async def test_dry_run_says_the_devices_a_call_reaches(self):
        """« OK » did not say that `Douche, Lavabo` reached one light of two (AD-125); a call refused reaches none."""
        self.server.ha_client = make_client()
        for room, devices in (("Chambre Charlie", ["light.plafonnier_charlie"]), ("partout", None)):
            off = {"name": "turn_off", "arguments": json.dumps({"entity": "Plafonnier", "room": room})}
            self.replies[0]["tool_calls"][0]["function"] = off
            self.server.new_request()
            await self.ask(dry_run=True, text="éteins le plafonnier")
            self.assertEqual(self.server._last_tool_calls[0].get("devices"), devices, room)

    async def test_heating_on_is_auto(self):
        """« allume le chauffage » set Confort 10 of 10 as the prompt grew (AD-082); a mode said is kept."""
        for text, mode, expected in (
            ("allume le chauffage", "Confort", "Auto"),
            ("Est-ce que tu peux activer le chauffage dans la maison Achara ?", "Réduit", "Auto"),
            ("mets le chauffage en confort", "Confort", "Confort"),
            ("allume le chauffage en réduit", "Réduit", "Réduit"),
            ("coupe le chauffage", "Off", "Off"),
        ):
            heating = {"name": "set_heating", "arguments": json.dumps({"entity": "chauffage", "mode": mode})}
            self.replies[0]["tool_calls"][0]["function"] = heating
            self.server.new_request()
            await self.ask(dry_run=True, text=text)
            self.assertEqual(self.server._last_tool_calls[0]["args"]["mode"], expected, text)
            self.assertEqual(json.loads(heating["arguments"])["mode"], expected, text)  # the history's call, as run

    async def test_a_position_not_asked_is_all_the_way(self):
        """« Ouvre le volet au niveau de la table à manger » set it to 50 %, 10 of 10 (AD-099); an amount said is
        kept."""
        for text, expected in (
            ("Ouvre le volet au niveau de la table à manger.", ("open_cover", {"entity": "Volet salle à manger"})),
            ("ferme le volet au niveau du canapé", ("close_cover", {"entity": "Volet salle à manger"})),
            ("ouvre le volet à moitié", ("set_cover_position", {"entity": "Volet salle à manger", "position": 50})),
        ):
            position = {"name": "set_cover_position", "arguments": '{"entity": "Volet salle à manger", "position": 50}'}
            self.replies[0]["tool_calls"][0]["function"] = position
            self.server.new_request()
            await self.ask(dry_run=True, text=text)
            call = self.server._last_tool_calls[0]
            self.assertEqual((call["function"], call["args"]), expected, text)
            self.assertEqual((position["name"], json.loads(position["arguments"])), expected, text)  # the history's

    async def test_a_speaker_the_home_lacks_too(self):
        """« la Sonos » heard « la sous-douce » (2026-10-21): replayed, the model must be told what it was told."""
        self.server.ha_client = make_client()
        radio = {"name": "play_radio", "arguments": '{"station": "fip", "room": "sous-douce"}'}
        self.replies[0]["tool_calls"][0]["function"] = radio
        self.server.new_request()
        await self.ask(dry_run=True, text="Mets FIP sur la sous-douce")
        self.assertEqual(self.server._last_tool_calls[0]["result"], "Aucune enceinte trouvée pour sous-douce")

    async def test_a_wake_word_has_the_request_s_prompt_read(self):
        """2026-10-20 at 7:36, Ollama had let gemma go for ddmr's OCR: 11.9 s before the first call returned
        (AD-073)."""
        del self.server.warm_llm  # make_server's stub
        await self.ask()  # a conversation goes on
        with patch("llm.warm_up", AsyncMock()) as warm_up:
            await self.server.handle_voice_assistant_start(self.server.site, "", 1, None, "Okay Nabu")
            await asyncio.gather(*self.server._pending_service_calls)
        await self.ask()
        _, _, warmed, tools = warm_up.await_args.args
        _, _, _, asked, asked_tools = self.completion.await_args_list[0].args
        self.assertEqual(len(warmed), 6)  # the system turn, the first exchange, a request
        self.assertEqual(warmed[:-1], asked[:5])  # as the request reads them
        self.assertEqual(tools, asked_tools)

    async def test_a_follow_up_warms_nothing(self):
        """The model has just answered: what the follow-up reads is in its cache."""
        self.server._followup_by[self.server.devices.get(self.server.site.name)] = time.time() + 3
        await self.server.handle_voice_assistant_start(self.server.site, "", 1, None, None)
        self.server.warm_llm.assert_not_called()

    async def test_malformed_arguments_do_not_fail_the_request(self):
        self.replies[0]["tool_calls"][0]["function"]["arguments"] = "{not json"
        self.assertEqual(await self.ask(), "18 degrés.")

    async def test_concurrent_requests_keep_their_own_calls(self):
        async def request(name):
            self.server.new_request()
            self.server._last_tool_calls.append(name)
            await asyncio.sleep(0)
            return list(self.server._last_tool_calls)

        self.assertEqual(await asyncio.gather(request("a"), request("b")), [["a"], ["b"]])


class TestSpotifyTarget(unittest.IsolatedAsyncioTestCase):
    async def test_a_speaker_that_never_joins_is_not_said_playing(self):
        server = make_server()
        server.ha_client = make_client()
        from spotify import Music

        server.spotify = MagicMock()
        server.spotify.find = AsyncMock(return_value=Music("spotify:artist:x", "Daft Punk", {}))
        server.spotify.play = AsyncMock()
        server._resolve_media_target = lambda room: ("ha", "media_player.google_home")
        server.spotify.pause = AsyncMock()
        server._point_at_spotify = AsyncMock(return_value=False)
        result = await server._execute_music_function("play_music", {"query": "Daft Punk", "kind": "artist"})
        self.assertIn("ne répond pas", result)
        server.spotify.play.assert_awaited()  # first, so that its speaker gets its head start (AD-091)
        server.spotify.pause.assert_awaited()  # and not left playing to nobody

    async def test_a_failed_search_does_not_blame_the_speaker(self):
        from spotify import SpotifySearchError
        from voice_server import _NOTHING_DONE

        server = make_server()
        server.ha_client = make_client()
        server.spotify = MagicMock()
        server.spotify.find = AsyncMock(side_effect=SpotifySearchError("GET search: TimeoutError"))
        server._resolve_media_target = lambda room: ("ha", "media_player.sonos_paris")
        server._offline_reply = AsyncMock(return_value=None)
        server._point_at_spotify = AsyncMock()
        result = await server._execute_music_function("play_music", {"query": "Prélude 2 de Bach", "room": "Sonos"})
        self.assertEqual(result, "La recherche Spotify ne répond pas")  # not the speaker
        self.assertTrue(_NOTHING_DONE.search(result))  # the page shows it failed
        server._point_at_spotify.assert_not_awaited()


class TestSpotifyWebRetry(unittest.IsolatedAsyncioTestCase):
    """2026-10-20: a search timed out after 10 s, and took 0.74 s when the request was said again."""

    FOUND = {"tracks": {"items": [{"uri": "spotify:track:x"}]}}

    def spotify(self, *answers):
        from spotify import Spotify

        self.enterContext(patch.multiple("spotify", CLIENT_ID="id", CLIENT_SECRET="secret"))
        spotify = Spotify()
        spotify._app_token, spotify._app_token_expiry = "token", float("inf")
        spotify._request = AsyncMock(side_effect=answers)
        return spotify

    async def test_a_network_failure_is_tried_again(self):
        from spotify import SpotifyError

        spotify = self.spotify(SpotifyError("GET search: TimeoutError"), (200, self.FOUND))
        self.assertEqual(await spotify._search("Prélude 2 de Bach", "track"), [{"uri": "spotify:track:x"}])
        self.assertEqual(spotify._request.await_count, 2)

    async def test_twice_is_a_search_error(self):
        from spotify import SpotifyError, SpotifySearchError

        spotify = self.spotify(SpotifyError("GET search: TimeoutError"), SpotifyError("GET search: TimeoutError"))
        with self.assertRaises(SpotifySearchError):
            await spotify._search("Prélude 2 de Bach", "track")

    async def test_a_server_error_is_tried_again(self):
        """2026-12-04 13:11: « le prélude numéro 2 de Bach » failed on Spotify's HTTP 503; searched 30 s later, found."""
        spotify = self.spotify((503, None), (200, self.FOUND))
        self.assertEqual(await spotify._search("Prélude 2 de Bach", "track"), [{"uri": "spotify:track:x"}])
        self.assertEqual(spotify._request.await_count, 2)

    async def test_a_server_error_twice_is_a_search_error(self):
        from spotify import SpotifySearchError

        spotify = self.spotify((503, None), (503, None))
        with self.assertRaises(SpotifySearchError):
            await spotify._search("Prélude 2 de Bach", "track")

    async def test_an_http_error_is_not_tried_again(self):
        from spotify import SpotifySearchError

        spotify = self.spotify((401, None))
        with self.assertRaises(SpotifySearchError):
            await spotify._search("Prélude 2 de Bach", "track")
        self.assertEqual(spotify._request.await_count, 1)


class TestSpotifyFind(unittest.IsolatedAsyncioTestCase):
    """« Prélude numéro 2 de Bach »: three searches, and the account's liked tracks among equals (2026-10-30); « celui
    de Glengould, dans mes titres préférés » played the whole collection (2026-10-29)."""

    GOULD = {"name": TestSpotifySearchRanking.GOULD, "uri": "spotify:track:gould",
             "artists": [{"name": "Johann Sebastian Bach"}, {"name": "Glenn Gould"}], "album": {"name": ""}}
    OLAFSSON = {**GOULD, "uri": "spotify:track:olafsson"}
    OLAFSSON["artists"] = [GOULD["artists"][0], {"name": "Víkingur Ólafsson"}]

    COLLECTION = "spotify:user:ivan:collection"

    def spotify(self, liked=frozenset()):
        """go-librespot, with these liked tracks or failing so, and Spotify's search as on 2026-10-30."""
        from spotify import Spotify

        async def api(method, path, **kwargs):
            if path == "/status":
                return {"username": "ivan"}
            if isinstance(liked, Exception):
                raise liked
            return {"items": [{"uri": uri, "liked": uri in liked} for uri in kwargs["params"]["uris"].split(",")]}

        spotify = Spotify()
        spotify._search_token = AsyncMock()
        results = {"bach prelude 2": [self.OLAFSSON, self.GOULD]}
        spotify._search = AsyncMock(side_effect=lambda query, kind: results.get(query, []))
        spotify._api = AsyncMock(side_effect=api)
        return spotify

    async def test_the_liked_recording(self):
        spotify = self.spotify({"spotify:track:gould"})
        found = await spotify.find("Prélude numéro deux de Bach", "track")
        self.assertEqual(found.uri, "spotify:track:gould")
        searched = [c.args[0] for c in spotify._search.call_args_list]
        self.assertEqual(searched, ["Prélude numéro deux de Bach", "prelude 2 bach", "bach prelude 2"])
        self.assertEqual(spotify._api.call_args.args, ("GET", "/library/liked"))
        liked = spotify._api.call_args.kwargs["params"]
        self.assertEqual(liked, {"uris": "spotify:track:olafsson,spotify:track:gould"})

    async def test_go_librespot_unable_to_tell(self):
        from spotify import SpotifyError

        spotify = self.spotify(SpotifyError("go-librespot /library/liked: HTTP 500"))
        self.assertEqual((await spotify.find("Prélude numéro deux de Bach", "track")).uri, "spotify:track:olafsson")

    async def test_the_other_searches_only_help(self):
        from spotify import SpotifySearchError

        def search(query, kind):
            if query != "Prélude numéro deux de Bach" or failing == "all":
                raise SpotifySearchError("GET search: TimeoutError")
            return [self.GOULD]

        spotify = self.spotify()
        spotify._search.side_effect = search
        failing = "the others"
        self.assertEqual((await spotify.find("Prélude numéro deux de Bach", "track")).uri, "spotify:track:gould")
        failing = "all"
        with self.assertRaises(SpotifySearchError):
            await spotify.find("Prélude numéro deux de Bach", "track")

    async def test_the_whole_collection(self):
        spotify = self.spotify()
        found = await spotify.find("mes favoris", "liked")
        self.assertEqual((found.uri, found.description, found.start_at), (self.COLLECTION, "vos titres likés", ""))
        spotify._search.assert_not_awaited()

    async def test_a_track_among_the_liked_then_the_collection(self):
        found = await self.spotify({"spotify:track:gould"}).find("prélude numéro deux de Bach", "liked")
        self.assertEqual((found.uri, found.start_at), (self.COLLECTION, "spotify:track:gould"))  # not Ólafsson's
        self.assertIn("Glenn Gould", found.description)
        self.assertEqual(found.note, "dans vos titres likés, qui suivent")

    async def test_a_track_not_among_the_liked(self):
        found = await self.spotify().find("prélude numéro deux de Bach", "liked")
        self.assertEqual((found.uri, found.start_at), ("spotify:track:olafsson", ""))
        self.assertEqual(found.note, "qui n'est pas dans vos titres likés")

    async def test_go_librespot_unable_to_tell_whether_it_is_liked(self):
        from spotify import SpotifyError

        found = await self.spotify(SpotifyError("go-librespot /library/liked: HTTP 500")).find(
            "prélude numéro deux de Bach", "liked"
        )
        self.assertEqual((found.uri, found.note), ("spotify:track:olafsson", ""))  # nothing said of the liked ones

    async def test_nothing_found_plays_nothing(self):
        self.assertIsNone(await self.spotify().find("Gymnopédie de Satie dans mes favoris", "liked"))

    async def test_the_newest_liked_are_the_collection(self):
        """« Les dernières chansons que j'ai likées » searched « dernières chansons »: Jean Bertola (2026-11-23).
        The collection starts with the last track liked."""
        spotify = self.spotify()
        for query in ("dernières chansons", "dernières chansons likées"):
            self.assertEqual((await spotify.find(query, "liked")).uri, self.COLLECTION, query)
        spotify._search.assert_not_awaited()

    async def test_an_artist_misheard(self):
        """« Asaf Avidan » came out of Parakeet as « Azaf à Bidan », which Spotify found as Azwan Ibrahim, and as one
        word as Asaf Avidan (2026-11-23)."""

        def artist(name):
            return {"name": name, "uri": f"spotify:artist:{name}", "images": []}

        found = {
            "Azaf à Bidan": [artist(name) for name in ("Azwan Ibrahim", "ibiidris", "Ibn Bashiir", "Ziad Ashraf")],
            "azafabidan": [artist(name) for name in ("Asaf Avidan", "Azwan Ibrahim", "Azam Ali")],
            "Daft Punk": [artist("Daft Punk"), artist("Daft Punk (Guy-Manuel de Homem-Christo)")],
            "daftpunk": [artist("Daft Punk"), artist("Daft Junk")],
            "Bach": [artist("Johann Sebastian Bach"), artist("Pierre Bachelet")],
        }
        spotify = self.spotify()
        spotify._search.side_effect = lambda query, kind: found.get(query, [])
        for query, name in (
            ("Azaf à Bidan", "Asaf Avidan"), ("Daft Punk", "Daft Punk"), ("Bach", "Johann Sebastian Bach"),
        ):  # fmt: skip
            self.assertEqual((await spotify.find(query, "artist")).description, name, query)
        searched = [c.args[0] for c in spotify._search.call_args_list]
        self.assertEqual(searched, ["Azaf à Bidan", "azafabidan", "Daft Punk", "daftpunk", "Bach"])  # one word: once


class TestSpotifyHeard(unittest.IsolatedAsyncioTestCase):
    """go-librespot plays a head start ahead of the speakers (AD-091): at a track's end, it is on the next one."""

    BEFORE = {"uri": "spotify:track:before", "name": "Before", "artist_names": ["Glenn Gould"]}
    PRELUDE = {"uri": "spotify:track:prelude", "name": "Prelude", "artist_names": ["Glenn Gould"]}
    FUGUE = {"uri": "spotify:track:fugue", "name": "Fugue", "artist_names": ["Glenn Gould"]}

    def setUp(self):
        """The prelude marked at 0 on the stream, the fugue at 90: go-librespot plays the fugue."""
        from spotify import Spotify

        self.spotify = Spotify()
        self.spotify._events = True
        self.queue, self.index, self.paused = [self.BEFORE, self.PRELUDE, self.FUGUE, self.BEFORE], 2, False
        self.calls = []
        self.spotify._api = AsyncMock(side_effect=self.api)
        self.at(0)
        self.spotify._on_event({"type": "metadata", "data": {**self.PRELUDE, "position": 0}})
        self.at(90)
        self.spotify._on_event({"type": "metadata", "data": {**self.FUGUE, "position": 0}})

    def at(self, position, heard=None):
        self.spotify.stream.position = position
        self.spotify.stream.heard = position if heard is None else heard

    async def api(self, method, path, json=None, **kwargs):
        """go-librespot over the queue, its events said as it would."""
        if path == "/status":
            return {"track": self.queue[self.index], "paused": self.paused}
        self.calls.append((path, json))
        track = self.queue[self.index]
        match path:
            case "/player/next" | "/player/prev":
                self.index += 1 if path == "/player/next" else -1
                event = {"type": "metadata", "data": {**self.queue[self.index], "position": 0}}
            case "/player/seek":
                event = {"type": "seek", "data": {"uri": track["uri"], **json}}
            case _:
                self.paused = path == "/player/pause"
                event = {"type": "paused" if self.paused else "playing"}
        self.spotify._on_event(event)

    async def test_the_track_heard_at_another_s_end(self):
        self.at(95, heard=85)
        self.assertEqual(await self.spotify.playing(), "« Prelude » de Glenn Gould")
        self.at(105, heard=95)
        self.assertEqual(await self.spotify.playing(), "« Fugue » de Glenn Gould")

    async def test_next_at_a_track_s_end_starts_the_one_after_it(self):
        self.at(95, heard=85)
        await self.spotify.control("next")
        self.assertEqual(self.calls, [("/player/seek", {"position": 0})])

    async def test_next(self):
        self.at(110, heard=100)
        await self.spotify.control("next")
        self.assertEqual(self.calls, [("/player/next", None)])

    async def test_previous_starts_the_track_again_past_its_first_seconds(self):
        self.at(110, heard=100)
        await self.spotify.control("previous")
        self.assertEqual(self.calls, [("/player/seek", {"position": 0})])

    async def test_previous_in_its_first_seconds(self):
        """go-librespot's own would start it again: it is 10 s further."""
        self.at(102, heard=92)
        await self.spotify.control("previous")
        self.assertEqual(self.calls, [("/player/seek", {"position": 0}), ("/player/prev", None)])
        self.assertEqual(self.queue[self.index], self.PRELUDE)

    async def test_previous_at_a_track_s_end_starts_it_again(self):
        self.at(95, heard=85)
        await self.spotify.control("previous")
        self.assertEqual(self.calls, [("/player/seek", {"position": 0}), ("/player/prev", None)])

    async def test_paused_where_the_speakers_were(self):
        self.at(110, heard=100)
        await self.spotify.control("pause")
        self.assertEqual(self.calls, [("/player/pause", None), ("/player/seek", {"position": 10000})])
        paused = "En cours sur Spotify : « Fugue » de Glenn Gould (en pause)"
        self.assertEqual(await self.spotify.now_playing(), paused)
        await self.spotify.control("resume")
        self.assertEqual(self.calls[2:], [("/player/resume", None)])

    async def test_paused_at_the_end_of_a_track(self):
        self.at(95, heard=85)
        await self.spotify.control("pause")
        back = [("/player/seek", {"position": 0}), ("/player/prev", None), ("/player/seek", {"position": 85000})]
        self.assertEqual(self.calls, [("/player/pause", None)] + back)
        paused = "En cours sur Spotify : « Prelude » de Glenn Gould (en pause)"
        self.assertEqual(await self.spotify.now_playing(), paused)

    async def test_the_silence_added_is_not_the_track_s(self):
        """go-librespot paused from the phone a minute, then resumed: the stream sent silence meanwhile."""
        self.spotify.stream._silences.append([100.0, 160.0])
        self.at(175, heard=165)
        await self.spotify.control("pause")
        self.assertEqual(self.calls[1:], [("/player/seek", {"position": 15000})])

    async def test_the_stream_starts_again_at_the_new_music(self):
        self.at(110, heard=100)
        await self.spotify.control("next")
        self.assertEqual((self.spotify.stream.heard, len(self.spotify.stream._backlog)), (110, 0))
        self.assertIsNotNone(self.spotify.stream._held_until)  # for its speaker

    async def test_without_events_go_librespot_s_track(self):
        self.spotify._events = False
        self.at(95, heard=85)
        self.assertEqual(await self.spotify.playing(), "« Fugue » de Glenn Gould")
        await self.spotify.control("next")
        self.assertEqual(self.calls, [("/player/next", None)])


class SpotifySpeakers:
    """A Paris server with its satellite, the Sonos and the Google Home, and a stream they all join."""

    SATELLITE = ("esp", "")
    SONOS = ("ha", "media_player.sonos_paris")
    GOOGLE_HOME = ("ha", "media_player.google_home")

    def setUp(self):
        self.server = make_server()
        self.server.site.ha_client = make_client()
        self.server.site.ha_client.call_service = AsyncMock(return_value="ok")
        self.satellite = MagicMock()
        self.server.devices = {"": self.satellite}
        self.server.device_media_keys = {"": 1}
        # Joined, and no listener counted: the Sonos's first connection already closed
        stream = MagicMock(listeners=set(), wait_for_join=AsyncMock(return_value=True), head_start=AsyncMock())
        self.server.spotify = MagicMock(stream=stream, now_metadata=AsyncMock(return_value={"title": "Get Lucky"}))

    def add_speakers(self):
        """The Sonos, in no room, and the Google Home of the living room."""
        for (_, eid), name, area in ((self.SONOS, "Sonos", ""), (self.GOOGLE_HOME, "Google Home", "Living Room")):
            info = {"friendly_name": name, "domain": "media_player", "area_name": area, "attributes": {}}
            self.server.ha_client.entities[eid] = info

    async def stops(self):
        await asyncio.gather(*self.server._pending_service_calls)
        satellite = [c for c in self.satellite.media_player_command.call_args_list if "command" in c.kwargs]
        ha = [c.args[2] for c in self.server.site.ha_client.call_service.call_args_list if c.args[1] == "media_stop"]
        return len(satellite), ha


class TestSpotifyControlSpeaker(SpotifySpeakers, unittest.IsolatedAsyncioTestCase):
    """The speaker holds a head start of what it plays (AD-091): paused with go-librespot, loaded again when it
    changes what it plays."""

    async def asyncSetUp(self):
        self.server.spotify.stream.listeners = {object()}
        self.server.spotify.control = AsyncMock(return_value="ok")
        self.server._point_at_spotify = AsyncMock(return_value=True)
        self.server._spotify_at = (self.server.site, self.GOOGLE_HOME)

    async def test_pause(self):
        await self.server._spotify_control("pause")
        call_service = self.server.site.ha_client.call_service
        call_service.assert_awaited_with("media_player", "media_pause", self.GOOGLE_HOME[1])
        self.server._point_at_spotify.assert_not_awaited()

    async def test_next(self):
        await self.server._spotify_control("next")
        self.server._point_at_spotify.assert_awaited_with(self.GOOGLE_HOME, None, reload=True)


class TestSpotifyMoves(SpotifySpeakers, unittest.IsolatedAsyncioTestCase):
    """Paris: the music moved from the satellite to the Sonos went on, on the satellite too."""

    async def test_the_previous_speaker_stops(self):
        await self.server._point_at_spotify(self.SATELLITE)
        await self.server._point_at_spotify(self.SONOS)
        self.assertEqual(await self.stops(), (1, []))
        self.assertEqual(self.server._spotify_at[1], self.SONOS)

    async def test_a_radio_since_is_left_playing(self):
        await self.server._point_at_spotify(self.SONOS)
        await self.server._media_play_url(self.SONOS, "https://icecast.radiofrance.fr/fip-midfi.mp3")
        await self.server._point_at_spotify(self.GOOGLE_HOME)
        self.assertEqual(await self.stops(), (0, []))


class TestMoveMedia(SpotifySpeakers, unittest.IsolatedAsyncioTestCase):
    """« Passe le son sur la Sonos », France Inter on the Google Home: music_control started Spotify on the Sonos,
    the radio going on (2026-10-14, AD-063)."""

    URL = "https://icecast.radiofrance.fr/franceinter-midfi.mp3"

    def setUp(self):
        super().setUp()
        ha = self.server.ha_client
        for eid, name in (("media_player.sonos_paris", "Sonos Paris"), ("media_player.google_home", "Google Home")):
            ha.entities[eid] = {"friendly_name": name, "domain": "media_player", "area_name": "", "attributes": {}}
        ha.reachable = AsyncMock(side_effect=lambda ids: ids)
        ha.get_entity_state = AsyncMock(return_value={"state": "playing", "attributes": {"media_content_id": self.URL}})
        self.server.new_request()

    async def move(self):
        await self.server.execute_function("play_radio", {"station": "france inter", "room": "Google Home"})
        return await self.server.execute_function("move_media", {"room": "sonos"})

    async def test_the_radio_moves_and_the_previous_speaker_stops(self):
        self.assertEqual(await self.move(), "France Inter passée de Google Home à Sonos Paris")
        calls = self.server.ha_client.call_service.call_args_list
        self.assertEqual([(c.args[2], c.kwargs["media_content_id"]) for c in calls if c.args[1] == "play_media"][-1],
                         ("media_player.sonos_paris", self.URL))  # fmt: skip
        self.assertEqual(await self.stops(), (0, ["media_player.google_home"]))
        self.assertEqual(self.server.site.radio[0], self.SONOS)
        self.assertIn("Radio lancée sur Sonos Paris : France Inter", await self.server._music_for_prompt())

    async def test_the_same_station_asked_elsewhere_moves_too(self):
        await self.server.execute_function("play_radio", {"station": "france inter", "room": "Google Home"})
        result = await self.server.execute_function("play_radio", {"station": "France Inter", "room": "sonos"})
        self.assertEqual(result, "France Inter passée de Google Home à Sonos Paris")
        self.assertEqual(await self.stops(), (0, ["media_player.google_home"]))

    async def test_a_radio_stopped_since_is_not_brought_back(self):
        self.server.ha_client.get_entity_state.return_value = {"state": "idle", "attributes": {}}
        self.assertIn("Rien n'a été fait", await self.move())
        self.assertEqual(await self.stops(), (0, []))

    async def test_a_radio_that_does_not_start_is_not_said_playing(self):
        """AD-137: Strasbourg's Cast group did not answer within 10 s, and the reply said « en cours de lecture »."""
        ha = self.server.ha_client
        ha.call_service = AsyncMock(return_value="Impossible de contacter Home Assistant")
        ha.get_entity_state.return_value = {"state": "off", "attributes": {}}
        args = {"station": "france inter", "room": "Google Home"}
        result = await self.server.execute_function("play_radio", args)
        self.assertEqual(result, "Rien n'a été fait : Google Home n'a pas lancé la lecture")
        self.assertIsNone(self.server.site.radio)
        # Started all the same, HA's answer late: said playing
        ha.get_entity_state.return_value = {"state": "playing", "attributes": {"media_content_id": self.URL}}
        self.assertEqual(await self.server.execute_function("play_radio", args), "France Inter en cours de lecture")
        # Moved to a speaker that does not start: the radio stays where it plays
        ha.get_entity_state.side_effect = [{"state": "playing", "attributes": {"media_content_id": self.URL}},
                                           {"state": "off", "attributes": {}}]  # fmt: skip
        self.assertEqual(await self.server.execute_function("move_media", {"room": "sonos"}),
                         "Rien n'a été fait : Sonos Paris n'a pas lancé la lecture")  # fmt: skip
        self.assertEqual(self.server.site.radio[0], ("ha", "media_player.google_home"))


class TestStopMedia(SpotifySpeakers, unittest.IsolatedAsyncioTestCase):
    """Paris, 2026-10-21: « Stop. », France Inter on the Sonos, stopped the Google Home, which HA refused
    (500), and the reply said « C'est fait, j'ai arrêté la lecture »."""

    def setUp(self):
        super().setUp()
        self.add_speakers()
        self.server.ha_client.reachable = AsyncMock(side_effect=lambda ids: ids)
        self.server.new_request()

    async def test_a_stop_ha_refuses_is_not_said_done(self):
        from voice_server import _NOTHING_DONE

        self.server.ha_client.call_service.return_value = "Erreur lors du contrôle de Google Home"
        result = await self.server.execute_function("stop_media", {"room": "Google Home"})
        self.assertEqual(result, "Erreur lors du contrôle de Google Home")
        self.assertTrue(_NOTHING_DONE.search(result))  # the page shows it failed

    async def test_a_volume_ha_refuses_is_not_said_set(self):
        self.server.ha_client.call_service.return_value = "Impossible de contacter Home Assistant"
        for tool, args in (("set_volume", {"level": 30}), ("change_volume", {"direction": "up"}),
                           ("change_volume", {"direction": "down"})):  # fmt: skip
            result = await self.server.execute_function(tool, {"room": "Google Home", **args})
            self.assertEqual(result, "Impossible de contacter Home Assistant", (tool, args))

    async def test_stop_everywhere_stops_the_speaker_playing(self):
        await self.server.execute_function("play_radio", {"station": "france inter", "room": "Sonos"})
        self.server._last_media_target = None  # not the last speaker used: the one the radio plays on
        result = await self.server.execute_function("stop_media", {"room": "partout"})
        self.assertEqual(result, "Lecture arrêtée")
        self.assertEqual(await self.stops(), (0, ["media_player.sonos_paris"]))
        self.assertIsNone(self.server.site.radio)


class TestUnknownSpeaker(SpotifySpeakers, unittest.IsolatedAsyncioTestCase):
    """Paris, 2026-10-21: « la Sonos » heard « la sous-douce »; the result named no speaker, the model offered
    « une autre enceinte », and the answer, heard « Luís Sunus », was not understood. France Inter came at the
    fourth request."""

    def setUp(self):
        super().setUp()
        self.add_speakers()
        self.server.new_request()

    async def test_the_result_names_the_home_s_speakers(self):
        from voice_server import _NOTHING_DONE

        result = await self.server.execute_function("play_radio", {"station": "france inter", "room": "sous-douce"})
        self.assertTrue(result.startswith("Aucune enceinte trouvée pour sous-douce. "), result)
        self.assertIn(": Sonos, Google Home (Living Room), ici (l'enceinte de l'appareil vocal).", result)
        self.assertTrue(_NOTHING_DONE.search(result))  # the page shows it failed
        self.server.ha_client.call_service.assert_not_called()
        self.satellite.media_player_command.assert_not_called()

    def test_only_a_speaker_named_is_checked(self):
        for function, args, fails in (
            ("play_radio", {"station": "fip", "room": "sous-douce"}, True),
            ("music_control", {"action": "resume", "room": "sous-douce"}, True),
            ("play_radio", {"station": "fip", "room": "Sonos"}, False),
            ("play_radio", {"station": "fip"}, False),
            ("set_volume", {"level": 30, "room": "ici"}, False),
            ("stop_media", {"room": "partout"}, False),  # what plays, wherever
            ("music_control", {"action": "pause", "room": "sous-douce"}, False),  # Spotify's one queue
        ):
            self.assertEqual(self.server._unknown_speaker(function, args) is not None, fails, (function, args))


class TestOnlyDestination(SpotifySpeakers, unittest.IsolatedAsyncioTestCase):
    """Paris, 2026-11-07: Bach on the satellite, the Sonos offline, « Mets le son sur la Google Home » heard « la
    boule de l'homme ». The model asked « la Google Home ou la Sonos ? », and the satellite, playing, did not listen
    for the answer: the wake word and the whole request again (AD-095)."""

    MOVE = {"room": "boule de l'homme"}

    def setUp(self):
        super().setUp()
        self.add_speakers()
        self.server.ha_client.entities[self.SONOS[1]]["state"] = "unavailable"
        self.server._spotify_at = (self.server.site, self.SATELLITE)
        self.server.spotify.stream.listeners = {object()}
        self.server._point_at_spotify = AsyncMock(return_value=True)
        self.server.new_request()

    async def test_the_music_goes_to_the_one_speaker_it_can_go_to(self):
        self.assertIsNone(self.server._unknown_speaker("move_media", self.MOVE))
        result = await self.server.execute_function("move_media", self.MOVE)
        self.assertEqual(result, "Aucune enceinte ne s'appelle boule de l'homme : Google Home, la seule autre qui "
                                 "répond. Musique Spotify passée de l'enceinte de l'appareil vocal à Google Home")
        self.server._point_at_spotify.assert_awaited_once_with(self.GOOGLE_HOME)

    def test_with_two_the_question_names_them_but_the_one_it_plays_on(self):
        self.server.ha_client.entities[self.SONOS[1]]["state"] = "idle"
        result = self.server._unknown_speaker("move_media", self.MOVE)
        self.assertIn(": Sonos, Google Home (Living Room). ", result)  # not « ici »

    async def test_moved_to_one_offline_the_others_named_with_the_one_it_plays_on(self):
        self.server.ha_client._render_template = AsyncMock(return_value=None)  # HA reads it offline still
        result = await self.server.execute_function("move_media", {"room": "Sonos"})
        self.assertTrue(result.startswith("Sonos ne répond pas (hors ligne). Enceintes qui répondent : Google Home "
                                          "(Living Room), ici (l'enceinte de l'appareil vocal). "), result)  # fmt: skip

    def test_an_offline_speaker_is_not_offered(self):
        result = self.server._unknown_speaker("play_radio", {"station": "fip", **self.MOVE})
        self.assertIn(": Google Home (Living Room), ici (l'enceinte de l'appareil vocal). ", result)

    def test_nothing_playing_nothing_moves(self):
        self.server._spotify_at = None
        self.assertIsNotNone(self.server._unknown_speaker("move_media", self.MOVE))


class TestSpotifyOnScreen(SpotifySpeakers, unittest.IsolatedAsyncioTestCase):
    """The Nest Hub showed « Default Media Receiver » and « Live » over the music."""

    METADATA = {"metadataType": 3, "title": "Prelude No. 2 in C minor, BWV 847"}

    def setUp(self):
        super().setUp()
        self.server.site.ha_client.screens = ["media_player.google_home"]
        self.server.spotify.stream.listeners = {object()}

    def loads(self):
        calls = self.server.site.ha_client.call_service.call_args_list
        return [(c.args[2], c.kwargs.get("extra")) for c in calls if c.args[1] == "play_media"]

    async def test_new_music_shows_on_the_screen_already_playing_the_stream(self):
        await self.server._point_at_spotify(self.GOOGLE_HOME, self.METADATA)
        await self.server._point_at_spotify(self.GOOGLE_HOME, self.METADATA)
        extra = {"metadata": self.METADATA}
        self.assertEqual(self.loads(), [("media_player.google_home", extra)] * 2)

    async def test_music_moved_to_the_screen_shows_the_track_playing(self):
        await self.server._point_at_spotify(self.GOOGLE_HOME)
        self.assertEqual(self.loads(), [("media_player.google_home", {"metadata": {"title": "Get Lucky"}})])

    async def test_a_speaker_without_screen_gets_no_metadata_nor_reload(self):
        await self.server._point_at_spotify(self.SONOS, self.METADATA)
        await self.server._point_at_spotify(self.SONOS, self.METADATA)
        self.assertEqual(self.loads(), [("media_player.sonos_paris", None)])


class TestSpotifyAskedForPrompt(SpotifySpeakers, unittest.IsolatedAsyncioTestCase):
    """The prelude over, Spotify went on to a concerto it chose; the turn that asked for the prelude had left the
    history, and « remets le prélude numéro deux » found another pianist's (2026-10-26, AD-087)."""

    PRELUDE = "« Prelude & Fugue No. 2 in C Minor, BWV 847: Prelude » de Johann Sebastian Bach, Glenn Gould"
    CONCERTO = "« Concerto for Four Pianos in A Minor, BWV 1065 » de Johann Sebastian Bach"

    async def asyncSetUp(self):
        from spotify import Music

        self.server.spotify.play = AsyncMock()
        self.server.spotify.stream.listeners = {object()}
        await self.play(Music("spotify:track:x", self.PRELUDE, {}))

    async def play(self, found, kind="track"):
        """On the satellite, as it has no room; what play_music says."""
        self.server.spotify.find = AsyncMock(return_value=found)
        return await self.server.execute_function("play_music", {"query": "Prélude 2 de Bach", "kind": kind})

    async def prompt_playing(self, track):
        self.server.spotify.playing = AsyncMock(return_value=track)
        return await self.server._music_for_prompt()

    async def test_the_track_asked_still_playing_is_said_once(self):
        self.assertNotIn("demandée", await self.prompt_playing(self.PRELUDE))

    async def test_the_track_asked_is_said_once_spotify_went_on(self):
        prompt = await self.prompt_playing(self.CONCERTO)
        self.assertIn(f"Dernière musique demandée : {self.PRELUDE} (pour la remettre", prompt)

    async def test_a_track_among_the_liked(self):
        """Started in the collection, which goes on after it (AD-090)."""
        from spotify import Music

        collection = TestSpotifyFind.COLLECTION
        liked = Music(collection, self.PRELUDE, {}, "spotify:track:x", "dans vos titres likés")
        result = await self.play(liked, "liked")
        self.assertEqual(result, f"Lecture sur Spotify : {self.PRELUDE}, dans vos titres likés")
        self.server.spotify.play.assert_awaited_with(collection, shuffle=False, start_at="spotify:track:x")
        prompt = await self.prompt_playing(self.CONCERTO)
        self.assertIn(f"Dernière musique demandée : {self.PRELUDE} (pour la remettre", prompt)

    async def test_an_artist_asked_is_not_said_at_each_of_its_tracks(self):
        from spotify import Music

        await self.play(Music("spotify:artist:x", "Johann Sebastian Bach", {}))
        self.assertNotIn("demandée", await self.prompt_playing(self.CONCERTO))


class SpeakersAtHome:
    """A server whose home has SPEAKERS (entity_id, name, state, area id, area), HA answering no read: the
    refresh's states hold."""

    SPEAKERS = ()

    def setUp(self):
        self.client = make_client()
        for eid, name, state, area_id, area in self.SPEAKERS:
            self.client.entities[eid] = {
                "friendly_name": name, "domain": "media_player", "state": state,
                "attributes": {}, "area_id": area_id, "area_name": area,
            }  # fmt: skip
            if area_id:
                self.client.areas[area_id] = area
        self.client.call_service = AsyncMock(return_value="ok")
        self.client._render_template = AsyncMock(return_value=None)
        self.server = make_server()
        self.server.ha_client = self.client


class TestOfflineDevices(SpeakersAtHome, unittest.IsolatedAsyncioTestCase):
    """Paris, one morning: the Sonos Roam asleep, left out of the devices, so « la radio sur
    Sonos » became room « Living Room » and played on the Google Home."""

    SPEAKERS = (
        ("media_player.google_home", "Google Home", "idle", "living_room", "Living Room"),
        ("media_player.sonos_paris", "Sonos Paris", "unavailable", None, ""),
    )

    def test_listed_for_the_llm(self):
        self.assertIn("Sonos Paris", self.client.get_entity_list_for_prompt())

    async def test_said_offline_not_played_elsewhere(self):
        result = await self.server.execute_function("play_radio", {"room": "Sonos", "station": "fip"})
        answering = (
            "Enceintes qui répondent : Google Home (Living Room). "
            "Ne lance rien sur une autre sans demander : propose-en une par son nom"
        )
        self.assertEqual(result, f"Sonos Paris ne répond pas (hors ligne). {answering}")
        # A shortcut's reply: which answer, without the model's instruction (AD-120)
        self.assertEqual(result.shown, "Sonos Paris ne répond pas (hors ligne). Enceintes qui répondent : Google Home "
                                       "(Living Room)")
        self.client.call_service.assert_not_awaited()

    async def test_woken_up_since_the_refresh(self):
        self.client._render_template.return_value = "media_player.sonos_paris idle\n"
        await self.server.execute_function("play_radio", {"room": "Sonos Paris", "station": "fip"})
        self.assertEqual(self.client.call_service.await_args.args[2], "media_player.sonos_paris")

    async def test_actions_skip_the_offline_ones(self):
        zoe = self.client.entities["light.plafonnier_zoe"]
        self.client.entities["light.plafonnier_zoe"] = {**zoe, "state": "unavailable"}
        result = await self.server.execute_function("turn_on", {"entity": "plafonnier", "room": "Chambre Zoé"})
        self.assertEqual(result, "Plafonnier Chambre Zoé ne répond pas (hors ligne)")
        self.server._whole_house = True  # « éteins tout »
        await self.server.execute_function("turn_off", {"entity": "lumières", "room": "tout"})
        called = {call.args[2] for call in self.client.call_service.call_args_list}
        self.assertNotIn("light.plafonnier_zoe", called)
        self.assertIn("light.plafonnier_charlie", called)

    def test_many_offline_counted(self):
        velux = [f"cover.velux_{i}" for i in range(18)]
        self.assertEqual(self.client.offline_reply(velux), "18 appareils ne répondent pas (hors ligne)")


class TestTwoSonos(SpeakersAtHome, unittest.IsolatedAsyncioTestCase):
    """Charras, 2026-10-26: « la Sonos » is two, and the model chose the Terrasse's, off. Told only « Sonos Move
    ne répond pas », it asked for that one again once the Cuisine's answered, and took the Google Home, « off »,
    for one that could not play: the music reached a Sonos five requests later."""

    SPEAKERS = (
        ("media_player.sonos_move", "Sonos Move", "unavailable", "terrasse", "Terrasse"),
        ("media_player.sonos_move_2", "Sonos Move 2", "idle", "cuisine", "Cuisine"),
        ("media_player.living_room_speaker", "Living Room speaker", "off", "salon", "Salon"),
        ("media_player.dining_room_display", "Dining room Display", "idle", None, ""),
        ("media_player.home_mini_zoe", "Home mini Zoé", "unavailable", None, ""),
    )
    ANSWERING = (
        "Enceintes qui répondent : Sonos Move 2 (Cuisine), Living Room speaker (Salon), Dining room Display. "
        "Ne lance rien sur une autre sans demander : propose-en une par son nom"
    )

    def setUp(self):
        super().setUp()
        self.server.spotify = MagicMock()
        self.server._point_at_spotify = AsyncMock(return_value=True)
        self.server.new_request()

    async def test_the_speakers_that_answer_named(self):
        args = {"kind": "track", "query": "Prélude numéro 2 de Bach", "room": "Terrasse"}
        result = await self.server.execute_function("play_music", args)
        self.assertEqual(result, f"Sonos Move ne répond pas (hors ligne). {self.ANSWERING}")
        self.server._point_at_spotify.assert_not_awaited()
        result = await self.server.execute_function("play_radio", {"room": "Terrasse", "station": "fip"})
        self.assertEqual(result, f"Sonos Move ne répond pas (hors ligne). {self.ANSWERING}")

    async def test_back_online_since_the_refresh(self):
        self.client.entities["media_player.sonos_move_2"]["state"] = "unavailable"
        self.client._render_template.return_value = "media_player.sonos_move_2 idle\n"
        result = await self.server.execute_function("move_media", {"room": "Terrasse"})
        self.assertEqual(result, f"Sonos Move ne répond pas (hors ligne). {self.ANSWERING}")

    async def test_none_listed_for_a_stop(self):
        result = await self.server.execute_function("stop_media", {"room": "Terrasse"})
        self.assertEqual(result, "Sonos Move ne répond pas (hors ligne)")

    async def test_the_sonos_that_answers(self):
        await self.server.execute_function("play_radio", {"room": "Sonos", "station": "fip"})
        self.assertEqual(self.client.call_service.await_args.args[2], "media_player.sonos_move_2")

    def test_a_room_or_its_exact_name_is_kept(self):
        for said in ("Terrasse", "Sonos Move"):
            self.assertEqual(self.server._resolve_media_target(said), ("ha", "media_player.sonos_move"), said)

    def test_the_one_that_answers_read_too(self):
        """« Y'a pas une sonos qui est joignable ? »"""
        eid = self.client.resolve_entity("Sonos", domain_hints=["media_player"])
        self.assertEqual(eid, "media_player.sonos_move_2")

    def test_only_those_that_answer_named_when_none_matches(self):
        result = self.server._no_speaker("sous-douce")
        self.assertIn(": Sonos Move 2 (Cuisine), Living Room speaker (Salon), Dining room Display.", result)

    def test_a_speaker_playing_nothing_can_play(self):
        for state, said in (("off", "ne joue rien, disponible"), ("idle", "ne joue rien, disponible"),
                            ("playing", "est en lecture"), ("paused", "est en pause")):  # fmt: skip
            data = {"state": state, "attributes": {"friendly_name": "Living Room speaker"}}
            spoken = self.client.format_state_for_speech("media_player.living_room_speaker", data)
            self.assertEqual(spoken, f"Living Room speaker {said}")


class TestDucking(unittest.IsolatedAsyncioTestCase):
    """Paris: next to the radio on the Google Home, the request came out as « mettre la boutique »."""

    def setUp(self):
        self.volumes = {"media_player.google_home": 0.42}
        client = MagicMock()
        client.playing_volumes = AsyncMock(side_effect=lambda: dict(self.volumes))

        async def set_volume(domain, service, eid, volume_level):
            self.volumes[eid] = volume_level

        client.call_service = AsyncMock(side_effect=set_volume)
        client.set_volumes = lambda volumes: HAClient.set_volumes(client, volumes)
        self.server = make_server()
        self.server.recording_task = None
        self.server.site.ha_client = client

    async def wake(self, wake_word="Hey Jarvis"):
        await self.server.handle_voice_assistant_start(self.server.site, "", 1, None, wake_word)

    async def settle(self):
        await asyncio.gather(*self.server._pending_service_calls)

    async def test_down_while_listening_back_once_heard(self):
        await self.wake()
        await self.settle()
        self.assertEqual(self.volumes, {"media_player.google_home": 0.08})
        self.server._end_recording()
        await self.settle()
        self.assertEqual(self.volumes, {"media_player.google_home": 0.42})

    async def test_a_follow_up_reads_the_volume_back_up(self):
        await self.wake()
        self.server._end_recording()
        await self.wake(wake_word=None)  # the follow-up, before the volume is back
        self.server._end_recording()
        await self.settle()
        self.assertEqual(self.volumes, {"media_player.google_home": 0.42})


class TestFollowUp(unittest.IsolatedAsyncioTestCase):
    async def test_the_start_after_a_follow_up_reply_is_the_follow_up(self):
        """ESPHome 2026.6 sends the last wake word again on a follow-up's START."""
        server = make_server()
        server.recording_task = None
        api = server.devices[server.site.name] = MagicMock()
        api.send_voice_assistant_announcement_await_response = AsyncMock()
        server.tts_dir = Path("/nonexistent")
        await server._announce(api, "http://x/tts/a.flac", "C'est fait.", follow_up=True)
        await server.handle_voice_assistant_start(server.site, "", 1, None, "Okay Nabu")
        self.assertTrue(server.is_followup)
        self.assertEqual(server.speech.skip, FOLLOW_UP_SKIP)  # the reply's echo (AD-141)
        server._end_recording()
        await server.handle_voice_assistant_start(server.site, "", 1, None, "Okay Nabu")
        self.assertFalse(server.is_followup)  # the next wake word, not a follow-up
        self.assertEqual(server.speech.skip, 0)

    async def test_a_start_with_no_wake_word_and_no_reply_before_is_a_request(self):
        """The Voice PE's button starts a run without a wake word: on 2026-11-19 at 18:25:02, five hours after the
        last request, « Tu peux fermer les volets de la chambre des enfants » was taken for a follow-up."""
        server = make_server()
        server.recording_task = None
        server.devices[server.site.name] = MagicMock()
        await server.handle_voice_assistant_start(server.site, "", 1, None, None)
        self.assertFalse(server.is_followup)
        server.warm_llm.assert_called_once()


class TestReplyStream(unittest.IsolatedAsyncioTestCase):
    """A reply served to the satellite while Phonon makes it (AD-104)."""

    class Phonon:
        sample_rate = 24000

        @contextlib.contextmanager
        def stream(self, text):
            yield iter(np.sin(np.arange(n) / 10).astype(np.float32) * 0.3 for n in (1920, 1920, 24000))

    async def asyncSetUp(self):
        from tts import PhononTTS

        self.tts = PhononTTS()
        self.tts.engine = self.Phonon()
        app = web.Application()
        app.router.add_get("/tts/stream/{name}", self.tts.handle_stream)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_an_ffmpeg_that_cannot_start_ends_the_stream(self):
        self.tts._ffmpeg = AsyncMock(side_effect=OSError("no memory"))
        url = self.tts.stream("Bonjour", "http://x/tts/")
        self.assertEqual(await asyncio.wait_for(self.fetch(url), 2), b"")

    async def fetch(self, url: str) -> bytes:
        response = await self.client.get(url.removeprefix("http://x"))
        self.assertEqual((response.status, response.headers["X-Accel-Buffering"]), (200, "no"))  # the Paris relay
        return await response.read()

    async def test_served_as_made_then_whole_to_a_late_fetch(self):
        with self.assertLogs("tts") as logs:
            url = self.tts.stream("**Il est** 15h21.", "http://x/tts/")
            data = await self.fetch(url)
        self.assertIn("Synthesizing: 'Il est 15 heures vingt et une.", "\n".join(logs.output))
        self.assertEqual(data[:4], b"fLaC")
        self.assertEqual(await self.fetch(url), data)  # fetched again, or late: from its start
        self.assertEqual((await self.client.head(url.removeprefix("http://x"))).status, 200)

    async def test_a_file_for_the_web_app(self):
        with tempfile.TemporaryDirectory() as tmp:
            url = await self.tts.synthesize_to_file("Bonjour.", Path(tmp), "http://x/tts/")
            self.assertEqual((Path(tmp) / url.removeprefix("http://x/tts/")).read_bytes()[:4], b"fLaC")

    async def test_unknown_stream(self):
        self.assertEqual((await self.client.get("/tts/stream/tts_1_x.flac")).status, 404)

    async def test_a_failed_synthesis_ends_the_stream(self):
        self.tts.engine.stream = MagicMock(side_effect=RuntimeError("Phonon"))
        with self.assertLogs("tts", "ERROR"):
            data = await self.fetch(self.tts.stream("Bonjour.", "http://x/tts/"))
        self.assertLess(len(data), 100)  # ffmpeg's header at most
        with self.assertRaises(RuntimeError):
            await self.tts.synthesize_to_file("Bonjour.", Path("/nonexistent"), "")

    def test_heard_when_the_satellite_begins_to_play(self):
        """The Voice PE says PLAYING, not ANNOUNCING, for a voice assistant's announcement."""
        from aioesphomeapi import MediaPlayerEntityState, MediaPlayerState

        server = make_server()
        server.device_media_keys = {"": 7}
        since = time.time()
        self.assertIsNone(server._heard_after(since))
        for state in (MediaPlayerState.PLAYING, MediaPlayerState.ANNOUNCING):
            server._on_satellite_state(server.site, MediaPlayerEntityState(key=7, state=state))
        heard = server._heard_after(since)
        self.assertGreaterEqual(heard, 0)
        server._on_satellite_state(server.site, MediaPlayerEntityState(key=7, state=MediaPlayerState.IDLE))
        self.assertEqual(server._heard_after(since), heard)  # its start, not its end

    async def test_say_from_this_machine_only(self):
        server = make_server()
        server.say = AsyncMock(return_value={"stream": True, "ready": 0.0, "heard": 0.3, "end": 2.7})
        client = await app_client(self, server, phone=False)
        response = await client.post("/api/say", json={"text": "Essai.", "stream": True})
        self.assertEqual((await response.json())["heard"], 0.3)
        server.say.assert_awaited_once_with("Essai.", True)
        with patch("web_ui.from_this_machine", return_value=False):  # a phone
            self.assertEqual((await client.post("/api/say", json={"text": "Essai."})).status, 403)


class TestVADFrames(unittest.IsolatedAsyncioTestCase):
    async def test_a_frame_may_span_chunks(self):
        """ESPHome 2026.6 sends chunks of no fixed size: a 32 ms frame may arrive in two."""
        server = make_server()
        server.is_recording, server.audio_buffer = True, bytearray()
        server.speech = SpeechEnd()
        server.speech.vad = MagicMock()
        server.speech.vad.process.return_value = 0.9
        for _ in range(6):
            await server.handle_voice_assistant_audio(server.site, bytes(700))
        self.assertEqual(server.speech.vad.process.call_count, 4)  # 4200 bytes: four frames of 1024
        self.assertTrue(server.speech.heard)

    @staticmethod
    def scored(scores: list[float], skip: int = 0) -> SpeechEnd:
        """A SpeechEnd whose VAD scores its frames so, in turn."""
        speech = SpeechEnd(skip)
        speech.vad = MagicMock()
        speech.vad.process.side_effect = scores
        return speech

    def test_a_second_of_silence_after_speech_ends_it(self):
        speech = self.scored([0.1] + [0.9] * 4 + [0.2] * 31)
        self.assertFalse(speech.read(bytes(FRAME_BYTES * 35)))  # silence, speech, 30 silent frames
        self.assertTrue(speech.heard)
        self.assertTrue(speech.read(bytes(FRAME_BYTES * 36)))
        self.assertTrue(speech.read(bytes(FRAME_BYTES * 40)))  # ended: no more frames read
        self.assertEqual(speech.vad.process.call_count, 36)

    def test_a_burst_too_short_is_not_speech(self):
        """On 2026-11-04 a noise of about one frame, in a follow-up, was transcribed « Yeah. » and answered
        aloud: a burst under 4 frames is forgotten after a second of silence, and the wait for speech goes on."""
        speech = self.scored([0.9] * 3 + [0.2] * 31 + [0.9] * 4)
        self.assertFalse(speech.read(bytes(FRAME_BYTES * 34)))  # 3 frames, then a second of silence
        self.assertFalse(speech.heard)
        self.assertFalse(speech.read(bytes(FRAME_BYTES * 37)))
        self.assertFalse(speech.heard)  # the 3 earlier frames no longer count
        speech.read(bytes(FRAME_BYTES * 38))
        self.assertTrue(speech.heard)

    def test_frames_of_a_burst_need_not_follow_each_other(self):
        """A short word whose frames Silero scores unevenly is still speech."""
        speech = self.scored([0.9, 0.2, 0.9, 0.9, 0.3, 0.9])
        speech.read(bytes(FRAME_BYTES * 6))
        self.assertTrue(speech.heard)

    def test_unfinished(self):
        """The five transcripts of 2026-10-11 to 2026-11-23 that stop mid-sentence, and requests that don't (AD-116)."""
        from vad import unfinished

        for said in (
            "J'ai pas envie de", "Et donc tu vois, il y a un L à la...", "Aucune avant. Mais...",
            "Je t'explique où il s'agit de", "Alors après peut-être que c'était à cause du", "Mets la chanson de…",
        ):  # fmt: skip
            self.assertTrue(unfinished(said), said)
        for said in (
            "Monte le son.", "Mets-le.", "Tu en veux une ?", "Allume la lumière du salon.", "Qu'est-ce qu'il y a",
            "Je suis là", "", None,
        ):  # fmt: skip
            self.assertFalse(unfinished(said), said)

    async def test_unfinished_speech_ends_after_three_seconds_of_silence(self):
        """Nothing said after the pause: what was said is the request, not transcribed again."""
        speech = self.scored([0.9] * 4 + [0.2] * 94)
        transcribe = AsyncMock(return_value=("Il s'agit de", 0.07))
        self.assertTrue(speech.read(bytes(FRAME_BYTES * 35)))  # a second of silence
        self.assertFalse(await speech.finished(b"", transcribe))
        self.assertFalse(speech.read(bytes(FRAME_BYTES * 97)))  # 93 silent frames
        self.assertTrue(speech.read(bytes(FRAME_BYTES * 98)))
        self.assertTrue(await speech.finished(b"", transcribe))  # this pause listened through
        self.assertEqual((speech.transcribed, transcribe.await_count), (("Il s'agit de", 0.07), 1))

    async def test_unfinished_speech_said_on_ends_after_a_second_again(self):
        speech = self.scored([0.9] * 4 + [0.2] * 41 + [0.9] * 4 + [0.2] * 31)
        transcribe = AsyncMock(side_effect=[("Il s'agit de", 0.07), ("Il s'agit de la", 0.08)])
        self.assertTrue(speech.read(bytes(FRAME_BYTES * 35)))
        self.assertFalse(await speech.finished(b"", transcribe))
        self.assertFalse(speech.read(bytes(FRAME_BYTES * 79)))  # 10 more silent, 4 of speech, 30 silent
        self.assertTrue(speech.read(bytes(FRAME_BYTES * 80)))
        self.assertFalse(await speech.finished(b"", transcribe))  # a new pause: mid-sentence again
        self.assertIsNone(speech.transcribed)

    async def test_a_finished_request_ends_at_a_second(self):
        speech = self.scored([0.9] * 4 + [0.2] * 31)
        self.assertTrue(speech.read(bytes(FRAME_BYTES * 35)))
        self.assertTrue(await speech.finished(b"", AsyncMock(return_value=("Allume la cuisine.", 0.07))))
        self.assertEqual(speech.transcribed, ("Allume la cuisine.", 0.07))
        self.assertTrue(await self.scored([]).finished(b"", AsyncMock(return_value=None)))  # Parakeet failed

    async def test_an_answer_said_at_once_keeps_the_follow_ups_first_half_second(self):
        """2026-12-16 at 09:42, « À quelle heure souhaites-tu que je te rappelle… ? »: Ivan's answer, said at once, was
        all in the half-second a follow-up does not read for the reply's echo but its last 0.2 s, which Parakeet wrote
        « Yeah. ». Speech under way where the VAD starts reading began in it: the request starts there (AD-141)."""
        skipped = b"\x01" * FOLLOW_UP_SKIP
        for scores, start in (
            ([0.9] * 4 + [0.2] * 31, 0),  # speech from the first frame read
            ([0.2] + [0.9] * 4 + [0.2] * 31, 0),  # Silero's state starting fresh
            ([0.2] * 3 + [0.9] * 4 + [0.2] * 31, FOLLOW_UP_SKIP),  # an answer begun after it
        ):
            with self.subTest(scores=scores[:4]):
                audio = skipped + b"\x02" * FRAME_BYTES * len(scores)
                server = make_server()
                server.is_recording = True
                server.devices[server.site.name] = MagicMock()
                server.speech = self.scored(scores, FOLLOW_UP_SKIP)
                server.stt = MagicMock(transcribe=AsyncMock(return_value="Huit heures."))
                server.process_voice_pipeline = AsyncMock()
                for chunk in range(0, len(audio), 700):
                    await server.handle_voice_assistant_audio(server.site, audio[chunk : chunk + 700])
                self.assertEqual(server.speech.vad.process.call_count, len(scores))  # the half-second not read
                self.assertEqual(server.stt.transcribe.await_args.args[0], audio[start:])
                self.assertEqual(server.process_voice_pipeline.await_args.args[1], audio[start:])
        audio = skipped + bytes(FRAME_BYTES * 35)
        speech = self.scored([0.9] * 2 + [0.2] * 33, FOLLOW_UP_SKIP)  # a click, no speech
        speech.read(audio)
        self.assertEqual(speech.request(audio), audio[FOLLOW_UP_SKIP:])

    async def test_the_satellite_listens_on_after_unfinished_speech(self):
        """« Je t'explique, il s'agit de… » was cut after a second of silence, Ivan looking for a name (2026-11-23).
        Transcribed at each end of speech: the pipeline gets the last transcript, not a third run of Parakeet."""
        server = make_server()
        server.is_recording, server.audio_buffer = True, bytearray()
        server.devices[server.site.name] = MagicMock()
        server.speech = self.scored([0.9] * 4 + [0.2] * 41 + [0.9] * 4 + [0.2] * 31)
        said = ["Je t'explique, il s'agit de", "Je t'explique, il s'agit de Asaf Avidan."]
        server.stt = MagicMock(transcribe=AsyncMock(side_effect=said))
        server.stop_recording = AsyncMock()
        for _ in range(79):
            await server.handle_voice_assistant_audio(server.site, bytes(FRAME_BYTES))
        server.stop_recording.assert_not_awaited()
        await server.handle_voice_assistant_audio(server.site, bytes(FRAME_BYTES))
        server.stop_recording.assert_awaited_once()
        self.assertEqual(server.speech.transcribed[0], said[1])
        self.assertEqual(server.stt.transcribe.await_count, 2)

        server = satellite_server(self, "never asked")
        server.speech.transcribed = (said[1], 0.07)
        await server.process_voice_pipeline(MagicMock(), bytes(4096))
        server.stt.transcribe.assert_not_awaited()
        server.process_with_llm.assert_awaited_once()
        self.assertEqual(server.process_with_llm.call_args.args[1], said[1])

    async def test_each_recording_gets_a_fresh_vad(self):
        """Silero keeps its state between windows: the previous request's must not carry over."""
        server = make_server()
        server.recording_task = None
        await server.handle_voice_assistant_start(server.site, "", 1, None, "Okay Nabu")
        first = server.speech.vad
        server._end_recording()
        await server.handle_voice_assistant_start(server.site, "", 1, None, "Okay Nabu")
        self.assertIsNot(server.speech.vad, first)


def satellite_server(test: unittest.TestCase, transcript: str, heard: bool = True, follow_up: bool = False):
    """A server whose satellite heard (or not) speech that Parakeet writes as `transcript`; no LLM, no TTS."""
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    from web_ui import ExchangeLog

    server = make_server()
    server.exchange_log = ExchangeLog(Path(tmp.name) / "exchanges.json")
    server.recordings = Recordings(Path(tmp.name) / "recordings", days=90)
    server.stt = MagicMock(transcribe=AsyncMock(return_value=transcript))
    server.process_with_llm = AsyncMock()
    server.text_to_speech = AsyncMock()
    server.speech = MagicMock(heard=heard, transcribed=None, spoken=2.0, request=bytes)
    server.is_followup = follow_up
    return server


class TestFollowUpLanguage(unittest.IsolatedAsyncioTestCase):
    """A follow-up in another language than its conversation's is the room talking, not a request (AD-093)."""

    def test_a_follow_up_in_another_language_is_no_request(self):
        server = make_server()
        self.assertTrue(server.conversation.is_request("Ferme les volets dans la chambre des enfants.", follow_up=False))
        self.assertFalse(server.conversation.is_request("De volta lá, você sabe.", follow_up=True))
        self.assertFalse(server.conversation.is_request("So we'll have the whole West on that one.", follow_up=True))
        self.assertTrue(server.conversation.is_request("Et dans la salle de jeux ?", follow_up=True))

    def test_short_words_fasttext_is_unsure_of_go_through(self):
        """Judged Italian at 0.65, English at 0.82…: below 0.9, a follow-up is the conversation's."""
        server = make_server()
        server.conversation.is_request("Ferme les volets.", follow_up=False)
        for said in ("Merci.", "Vas-y.", "Non.", "Stop.", "La cuisine.", "Okay."):
            self.assertTrue(server.conversation.is_request(said, follow_up=True), said)

    def test_a_conversation_in_english_keeps_its_follow_ups(self):
        server = make_server()
        self.assertTrue(server.conversation.is_request("Turn off the lights in the living room.", follow_up=False))
        self.assertEqual(server.conversation.language, "en")
        self.assertTrue(server.conversation.is_request("That's all, thank you.", follow_up=True))
        self.assertTrue(server.conversation.is_request("Ferme les volets dans la chambre de Zoé.", follow_up=True))
        self.assertFalse(server.conversation.is_request("De volta lá, você sabe.", follow_up=True))

    def test_a_follow_up_in_french_is_always_a_request(self):
        """Over Asaf Avidan's songs a request came out « That's what you want to do. », and the follow-up « Chanson
        suivante. » was cut as the room talking (2026-11-23, AD-119). Another language stays cut."""
        conversation = make_server().conversation
        conversation.is_request("That's what you want to do.", follow_up=False)
        self.assertTrue(conversation.is_request("Chanson suivante.", follow_up=True))
        self.assertFalse(conversation.is_request("De volta lá, você sabe.", follow_up=True))

    def test_a_request_of_a_language_unsure_leaves_the_conversation_french(self):
        """On 2026-11-07 a request after the wake word came out « Помалый души. », Russian at 0.67: had it set
        the conversation's language, the next follow-up, « Arrête la musique. », would have gone unheard."""
        server = make_server()
        server.conversation.language = "en"  # from an earlier request
        self.assertTrue(server.conversation.is_request("Помалый души.", follow_up=False))
        self.assertEqual(server.conversation.language, "fr")
        self.assertTrue(server.conversation.is_request("Arrête la musique.", follow_up=True))

    async def test_the_satellite_ends_such_a_follow_up_quietly(self):
        server = satellite_server(self, "She should be some team.", follow_up=True)
        api = MagicMock()
        await server.process_voice_pipeline(api, bytes(4096))
        server.process_with_llm.assert_not_awaited()
        api.send_voice_assistant_event.assert_called_once_with(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        self.assertEqual(server.exchange_log.entries[-1]["response"], "[Autre langue]")

    async def test_speech_that_gets_no_answer_leaves_the_satellite_idle(self):
        """The follow-up « We're not. », transcribed at the end of speech (AD-116), got STT_VAD_END and RUN_END 1 ms
        later, which the ESP ignored: thinking, LEDs blinking, until restarted (2026-11-23). No STT_VAD_END for
        speech that gets no answer, nor for speech written as nothing, asked again at once (AD-094)."""
        for transcript, follow_up in (("We're not.", True), ("", False)):
            with self.subTest(transcript, follow_up=follow_up):
                server = satellite_server(self, "", follow_up=follow_up)
                server.speech.transcribed = (transcript, 0.05)
                server.is_recording, server.audio_buffer = True, bytearray(4096)
                api = MagicMock()
                await server.stop_recording(api, "VAD silence")
                events = [c.args[0] for c in api.send_voice_assistant_event.call_args_list]
                self.assertNotIn(VoiceAssistantEventType.VOICE_ASSISTANT_STT_VAD_END, events)

    async def test_an_llm_down_leaves_the_satellite_idle(self):
        """Ollama refusing the connection fails within ms: its RUN_END waits until the ESP can take it (AD-036)."""
        server = satellite_server(self, "")
        server.speech.transcribed = ("Allume la cuisine.", 0.05)
        server.process_with_llm = AsyncMock(return_value=None)
        server.is_recording, server.audio_buffer = True, bytearray(4096)
        sent = {}
        api = MagicMock()
        api.send_voice_assistant_event.side_effect = lambda event, _: sent.setdefault(event, time.monotonic())
        await server.stop_recording(api, "VAD silence")
        thinking = sent[VoiceAssistantEventType.VOICE_ASSISTANT_STT_VAD_END]
        self.assertGreaterEqual(sent[VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END] - thinking, 0.1)


class TestOtherVoice(unittest.IsolatedAsyncioTestCase):
    """A satellite's follow-up in another voice than its conversation's request may be the room talking: the model
    is told, and what it finds was not for it gets no reply (AD-134). Paris, 2026-12-14: a remark to someone else,
    written « On est marries à 15h15. », became a wedding in the calendar."""

    IVAN, EMILIE = np.array([1.0, 0.0]), np.array([0.2, 0.98])
    END = {"id": "c1", "function": {"name": "end_conversation", "arguments": "{}"}}

    def test_fbank_is_kaldis_shape_its_mean_taken_off(self):
        noise = np.random.default_rng(0).standard_normal(voiceprint.RATE).astype(np.float32)
        features = voiceprint.fbank(noise)
        self.assertEqual(features.shape, (98, 80))  # 1 s: 25 ms frames every 10 ms, whole ones only
        self.assertLess(abs(features.mean(axis=0)).max(), 1e-4)

    def test_a_tone_falls_in_the_mel_bin_nearest(self):
        """1 kHz, the FFT's bin 32 (1000 × 512 / 16000), is mel 1000: the 28th triangle of 80 between 20 Hz and 8 kHz,
        centred on mel 1002."""
        self.assertEqual(int(np.argmax(voiceprint._FILTERS[32])), 27)

    def test_no_voice_without_the_model_or_under_half_a_second(self):
        voiceprints = voiceprint.Voiceprints()
        self.assertIsNone(voiceprints.embed(bytes(64000)))
        voiceprints.session = MagicMock()
        self.assertIsNone(voiceprints.embed(bytes(8000)))
        voiceprints.session.run.assert_not_called()

    async def test_no_voice_told_on_a_word(self):
        """« Yeah. », the last 0.2 s of Ivan's answer, was 0.36 like his request: told another voice, left unanswered
        (2026-12-16, AD-141)."""
        server = make_server()
        server.conversation.voiceprint = self.IVAN
        server.voiceprints.embed = MagicMock(return_value=self.EMILIE)
        self.assertIsNone(await server._hear_voice(bytes(40000), 0.22, follow_up=True))
        server.voiceprints.embed.assert_not_called()
        self.assertEqual(await server._hear_voice(bytes(40000), 0.5, follow_up=True), 0.2)

    def test_the_request_after_a_wake_word_gives_the_conversation_its_voice(self):
        conversation = sites.Conversation()
        self.assertIsNone(conversation.heard(self.IVAN, follow_up=False))
        self.assertEqual(conversation.heard(self.IVAN, follow_up=True), 1.0)
        self.assertEqual(conversation.heard(self.EMILIE, follow_up=True), 0.2)
        self.assertIs(conversation.voiceprint, self.IVAN)  # a follow-up's is not the conversation's
        conversation.heard(self.EMILIE, follow_up=False)
        self.assertIs(conversation.voiceprint, self.EMILIE)

    def test_a_voice_unknown_is_like_none(self):
        """A request too short to tell, or asked again (AD-094): the first follow-up heard is the conversation's voice,
        as it is its language. A follow-up too short leaves it."""
        conversation = sites.Conversation()
        self.assertIsNone(conversation.heard(None, follow_up=False))
        self.assertIsNone(conversation.heard(self.EMILIE, follow_up=True))
        self.assertIs(conversation.voiceprint, self.EMILIE)
        self.assertIsNone(conversation.heard(None, follow_up=True))
        self.assertIs(conversation.voiceprint, self.EMILIE)

    async def test_the_model_failing_leaves_the_voice_unknown(self):
        server = make_server()
        server.new_request()
        server.conversation.voiceprint = self.IVAN
        server.voiceprints.embed = MagicMock(side_effect=RuntimeError("onnx"))
        with self.assertLogs(level="ERROR"):
            self.assertIsNone(await server._hear_voice(b"", 2.0, follow_up=True))
        self.assertIs(server.conversation.voiceprint, self.IVAN)

    async def ask(self, server, reply: dict):
        """The model's reply to « On est marries à 15h15. », and the prompt it read."""
        server.calendar_client = server.spotify = None
        server._keep_llm_loaded = lambda: None
        server.execute_function = AsyncMock(return_value="Conversation terminée")
        with patch("llm.chat_completion", AsyncMock(return_value=reply)) as completion:
            said = await server.process_with_llm(None, "On est marries à 15h15.")
        return said, "\n".join(m.get("content") or "" for m in completion.await_args_list[0].args[3])

    async def test_the_model_is_told_of_another_voice_and_may_say_nothing(self):
        from voice_server import _ANOTHER_VOICE, OTHER_VOICE

        server = make_server()
        server.new_request()
        before = [{"role": "user", "content": "On arrive à quelle heure ?"}, {"role": "assistant", "content": "À 10h55."}]
        server.conversation.history, server.conversation.last_time = list(before), time.time()
        server._other_voice = True
        reply, prompt = await self.ask(server, {"role": "assistant", "content": "", "tool_calls": [self.END]})
        self.assertEqual(reply, OTHER_VOICE)
        self.assertIn(_ANOTHER_VOICE, prompt)
        server.execute_function.assert_not_awaited()  # the conversation is not over for whoever asked
        self.assertEqual(server.conversation.history, before)

    async def test_another_voices_event_nobody_asked_for_is_the_rooms_talk(self):
        """The model, told, still made « Mariage » of the remark when the calendar had held nothing that day."""
        from voice_server import OTHER_VOICE

        wedding = {"id": "c1", "function": {"name": "create_event", "arguments": '{"title": "Mariage"}'}}
        for asked, expected in ((False, OTHER_VOICE), (True, "C'est noté.")):
            with self.subTest(asked=asked):
                server = make_server()
                server.new_request()
                server._other_voice = True
                replies = [{"role": "assistant", "content": "", "tool_calls": [wedding]},
                           {"role": "assistant", "content": "C'est noté."}]  # fmt: skip
                server.calendar_client = server.spotify = None
                server._keep_llm_loaded = lambda: None
                server.execute_function = AsyncMock(return_value="created")
                with patch("voice_server.asks_event", return_value=asked):
                    with patch("llm.chat_completion", AsyncMock(side_effect=replies)):
                        self.assertEqual(await server.process_with_llm(None, "On est marries à 15h15."), expected)

    async def test_the_same_voice_is_told_nothing_and_its_goodbye_is_one(self):
        from voice_server import _ANOTHER_VOICE

        server = make_server()
        server.new_request()
        goodbye = {"role": "assistant", "content": "Bonne nuit !", "tool_calls": [self.END]}
        reply, prompt = await self.ask(server, goodbye)
        self.assertEqual(reply, "Bonne nuit !")
        self.assertNotIn(_ANOTHER_VOICE, prompt)

    async def test_another_voice_asking_is_answered(self):
        """« Cherche une chambre bleue, toute bleue. », a child after a parent's request (2026-12-12)."""
        server = make_server()
        server.new_request()
        server._other_voice = True
        reply, _ = await self.ask(server, {"role": "assistant", "content": "Sur quel écran ?"})
        self.assertEqual(reply, "Sur quel écran ?")
        self.assertEqual(server.conversation.history[-1]["content"], "Sur quel écran ?")

    async def test_the_satellite_says_nothing_and_goes_idle(self):
        from voice_server import OTHER_VOICE

        server = satellite_server(self, "De toute façon sur le volet beaucoup, je sais pas.", follow_up=True)
        server.conversation.voiceprint = self.IVAN
        server.voiceprints.embed = MagicMock(return_value=self.EMILIE)
        server.process_with_llm = AsyncMock(side_effect=lambda *_: OTHER_VOICE if server._other_voice else "Pardon ?")
        sent = {}
        api = MagicMock()
        api.send_voice_assistant_event.side_effect = lambda event, _: sent.setdefault(event, time.monotonic())
        await server.process_voice_pipeline(api, bytes(4096))
        server.text_to_speech.assert_not_awaited()
        thinking = sent[VoiceAssistantEventType.VOICE_ASSISTANT_STT_VAD_END]
        self.assertGreaterEqual(sent[VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END] - thinking, 0.1)  # AD-036
        self.assertNotIn(VoiceAssistantEventType.VOICE_ASSISTANT_ERROR, sent)
        self.assertEqual(server.exchange_log.entries[-1]["response"], "[Autre voix]")
        described = json.loads(next(server.recordings.directory.glob("*/*.json")).read_text())
        self.assertEqual(described["voice"], 0.2)

    async def test_the_same_voice_and_a_wake_word_are_told_nothing(self):
        for follow_up in (True, False):
            with self.subTest(follow_up=follow_up):
                server = satellite_server(self, "On arrive à quelle heure ?", follow_up=follow_up)
                server.conversation.voiceprint = self.EMILIE if follow_up else None
                server.voiceprints.embed = MagicMock(return_value=self.EMILIE)
                server.process_with_llm = AsyncMock(return_value="À 15h15.")
                server.text_to_speech = AsyncMock(return_value={"heard": 0.3, "play": 2.0})
                await server.process_voice_pipeline(MagicMock(), bytes(4096))
                self.assertIs(server.conversation.voiceprint, self.EMILIE)
                self.assertFalse(server._other_voice)


class TestAskedAgain(unittest.IsolatedAsyncioTestCase):
    """Speech after the wake word that Parakeet writes as nothing is asked again, then listened for (AD-094)."""

    async def test_speech_written_as_nothing_is_asked_again(self):
        server = satellite_server(self, "")
        api = MagicMock()
        await server.process_voice_pipeline(api, bytes(4096))
        server.process_with_llm.assert_not_awaited()
        server.text_to_speech.assert_awaited_once_with(api, "Je n'ai pas compris, tu peux répéter ?")
        self.assertEqual(server.exchange_log.entries[-1]["response"], "[Rien compris]")

    async def test_no_speech_after_the_wake_word_stays_silent(self):
        """A wake word heard in a quiet room, or the TV's: nobody to ask (AD-036)."""
        server = satellite_server(self, "", heard=False)
        api = MagicMock()
        await server.process_voice_pipeline(api, bytes(4096))
        server.text_to_speech.assert_not_awaited()
        server.stt.transcribe.assert_not_awaited()
        self.assertEqual(api.send_voice_assistant_event.call_args_list[0].args[0], VoiceAssistantEventType.VOICE_ASSISTANT_ERROR)

    async def test_nothing_heard_in_a_follow_up_ends_it_quietly(self):
        server = satellite_server(self, "", follow_up=True)
        api = MagicMock()
        await server.process_voice_pipeline(api, bytes(4096))
        server.text_to_speech.assert_not_awaited()
        api.send_voice_assistant_event.assert_called_once_with(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})

    async def test_the_request_asked_again_sets_the_conversation_language(self):
        """After an English conversation, the French request asked again is no other language's follow-up."""
        server = satellite_server(self, "")
        server.conversation.language = "en"
        await server.process_voice_pipeline(MagicMock(), bytes(4096))
        self.assertTrue(server.conversation.is_request("Verrouille la porte d'entrée.", follow_up=True))
        self.assertEqual(server.conversation.language, "fr")


class LoudnessVAD:
    """Silero as a level meter: a frame is speech when its RMS reaches 500."""

    def __init__(self, _rate):
        pass

    @staticmethod
    def process(frame) -> float:
        return 0.9 if sum(x * x for x in frame) / len(frame) >= (500 / 32768) ** 2 else 0.1


def tone(rms: float, seconds: float) -> bytes:
    """A 440 Hz tone at that RMS, 16 kHz 16-bit mono."""
    t = np.arange(int(16000 * seconds)) / 16000
    return (np.sin(2 * np.pi * 440 * t) * rms * np.sqrt(2)).astype(np.int16).tobytes()


class TestQuietMicrophone(unittest.IsolatedAsyncioTestCase):
    """A satellite's microphone stuck low (AD-113): on 2026-11-20 two requests at a tenth of their usual level,
    which Parakeet wrote right, got the red LED; a restart of the satellite gave its level back."""

    def setUp(self):
        patcher = patch("vad.SileroVAD", LoudnessVAD)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_wake_sound_is_left_out_of_the_level(self):
        self.assertEqual(level(tone(20000, 0.5) + tone(80, 2)), 80)
        self.assertEqual(level(tone(20000, 0.4)), 0)

    def test_speech_too_quiet_for_the_vad_is_heard_amplified(self):
        speech = SpeechEnd()
        recording = tone(20, 1.5) + tone(80, 2) + tone(20, 4.5)  # the room, the request
        speech.read(recording)
        self.assertFalse(speech.heard)
        self.assertEqual(quiet_speech(recording), 80)

    def test_a_quiet_room_is_no_speech(self):
        self.assertIsNone(quiet_speech(tone(20, 8)))  # 200 amplified: under the VAD's 500

    def test_a_recording_as_loud_as_a_request_is_not_amplified(self):
        """The room after a false wake, at 345 or more: the VAD's verdict stands."""
        self.assertIsNone(quiet_speech(tone(300, 8)))

    def test_a_phone_request_is_amplified_up_to_its_own_level(self):
        """AD-143: Paris, 2026-12-18 at 22:00, « Ferme le volet de ma chambre. » at 399 into the phone, the VAD
        hearing it only amplified; a satellite's room is as loud."""
        recording = tone(20, 1.5) + tone(400, 1.5) + tone(20, 4.5)
        self.assertIsNone(quiet_speech(recording))
        self.assertEqual(quiet_speech(recording, APP_QUIET_LEVEL), 400)
        self.assertIsNone(quiet_speech(tone(1000, 8), APP_QUIET_LEVEL))

    async def test_the_request_is_answered_and_the_satellite_restarted(self):
        server = satellite_server(self, "Tu peux fermer la porte de l'appart.")
        server.speech = SpeechEnd()
        server.process_with_llm = AsyncMock(return_value="C'est fait.")
        server.text_to_speech = AsyncMock(return_value={"heard": 0.3, "play": 1.0})
        server._restart_satellite = AsyncMock()
        server.is_recording, server.audio_buffer = True, bytearray(tone(20, 0.5) + tone(80, 3) + tone(20, 4.5))
        server.audio_channel_1 = bytearray(tone(1000, 8))
        api = MagicMock()
        await server.stop_recording(api, "no speech")
        events = [c.args[0] for c in api.send_voice_assistant_event.call_args_list]
        self.assertEqual(events[0], VoiceAssistantEventType.VOICE_ASSISTANT_STT_VAD_END)  # thinking, not red
        server.stt.transcribe.assert_awaited_once()
        server._restart_satellite.assert_called_once_with(server.site)
        entry = server.exchange_log.entries[-1]
        self.assertEqual(entry["response"], "C'est fait.")
        details = json.loads(server.recordings.path(entry["audio"]).with_suffix(".json").read_text())
        self.assertEqual(details["quiet_mic"], 80)
        with wave.open(str(server.recordings.path(entry["audio"]).with_suffix(".ch1.wav"))) as channel_1:
            self.assertEqual(channel_1.getnframes(), 8 * 16000)

    async def test_a_follow_up_is_not_amplified(self):
        """After a reply, the satellite hears the room: quiet, it ends the conversation as before."""
        server = satellite_server(self, "", follow_up=True)
        server.speech = SpeechEnd()
        server._restart_satellite = AsyncMock()
        server.is_recording, server.audio_buffer = True, bytearray(tone(80, 5))
        await server.stop_recording(MagicMock(), "no speech")
        server.stt.transcribe.assert_not_awaited()
        server._restart_satellite.assert_not_awaited()

    async def test_the_restart_waits_for_the_satellite_to_be_idle(self):
        server = make_server()
        api = MagicMock()
        server.devices[server.site.name], server.device_restart_keys[server.site.name] = api, 7
        server._playing.add(server.site.name)  # its reply, or music
        with patch("voice_server._SATELLITE_IDLE_POLL", 0.01):
            restart = asyncio.create_task(server._restart_satellite(server.site))
            await asyncio.sleep(0.05)
            api.button_command.assert_not_called()
            server._playing.clear()
            await restart
        api.button_command.assert_called_once_with(7)

    async def test_once_an_hour_at_most(self):
        """A cover over the microphone is no state a restart clears."""
        server = make_server()
        api = MagicMock()
        server.devices[server.site.name], server.device_restart_keys[server.site.name] = api, 7
        await server._restart_satellite(server.site)
        await server._restart_satellite(server.site)
        api.button_command.assert_called_once_with(7)


class TestTimers(unittest.IsolatedAsyncioTestCase):
    async def test_which_a_spoken_cancel_means(self):
        """By name, plural or not, by hour, all of them; several unnamed is a question (AD-126)."""
        from timer import TimerManager

        manager = TimerManager()
        self.addCleanup(manager.cancel_all)
        for hour in ("10:00", "14:00", "18:00") * 2:
            manager.start_alarm(hour, "Rappel", AsyncMock())
        pasta = manager.start_timer(300, "pâtes", AsyncMock())

        def times(timers):
            return [t.target_time for t in timers]

        self.assertEqual(manager.matching("pâtes"), [pasta])
        self.assertEqual(manager.matching("pates"), [pasta])  # accents, as Parakeet may write it
        self.assertEqual(len(manager.matching("rappels", every=True)), 6)
        self.assertEqual(len(manager.matching("Rappel")), 1)  # « annule le rappel »: the first to ring
        self.assertEqual(times(manager.matching("Rappel", "14h", every=True)), ["14:00", "14:00"])
        self.assertEqual(manager.matching(None, "15:00"), [])
        self.assertEqual(manager.matching(None, "14:00"), [])  # two at 14:00: which one?
        self.assertEqual(manager.matching("minuteur"), [])  # a name none has, seven timers: which one?
        self.assertEqual(len(manager.matching("minuteurs", every=True)), 7)
        self.assertEqual(len(manager.matching(None, "pas une heure", every=True)), 7)
        # An action, by the hour the prompt gives it (AD-135)
        action = manager.start_timer(3600, "éteindre Clim", AsyncMock(), action={"call": {}, "request": {}})
        self.assertIn(action, manager.matching(None, datetime.fromtimestamp(action.fire_at).strftime("%H:%M"), every=True))

    async def test_a_cancel_says_what_is_left(self):
        """« J'ai annulé toutes les alarmes restantes » was said with three still set (2026-12-11, AD-126)."""
        server = make_server()
        self.addCleanup(server.timer_manager.cancel_all)
        server.new_request(None)
        for hour in ("10:00", "14:00") * 2:
            await server.execute_function("set_alarm", {"time": hour, "label": "Rappel"})
        said = await server.execute_function("cancel_timer", {"label": "Rappel", "time": "10:00"})
        self.assertRegex(said, r'^Annulé : l\'alarme "Rappel" de (aujourd\'hui|demain) \(\w+ \d+ \w+\) à 10:00\. Encore en cours : ')
        self.assertEqual(said.count("Rappel"), 4)  # one cancelled, three left
        said = await server.execute_function("cancel_timer", {"label": "rappels", "all": True})
        self.assertTrue(said.endswith("Plus aucun minuteur ni alarme."), said)
        self.assertEqual(server.timer_manager.get_timers(), [])
        self.assertEqual(await server.execute_function("cancel_timer", {"all": "true"}), "Aucun timer actif")

    async def test_an_alarm_says_its_day(self):
        """« dimanche à 10h » was an alarm for tomorrow, told « programmée pour 10:00 » (2026-12-11, AD-126)."""
        from timer import Timer
        from voice_server import _alarm_day

        friday = datetime(2026, 12, 11, 18, 46)
        timer = Timer(id="a", name=None, total_seconds=60, fire_at=(friday + timedelta(hours=16)).timestamp())
        with patch("voice_server.datetime.date", wraps=date) as day:
            day.today.return_value = friday.date()
            self.assertEqual(_alarm_day(timer), "demain (samedi 12 décembre)")
        server = make_server()
        self.addCleanup(server.timer_manager.cancel_all)
        server.new_request(None)
        said = await server.execute_function("set_alarm", {"time": "7h30"})
        self.assertRegex(said, r"^Alarme programmée pour (aujourd'hui|demain) \(\w+ \d+ \w+\) à 07:30$")


class TestTimersSurviveARestart(unittest.IsolatedAsyncioTestCase):
    """Saved at each change, armed again at start: a deploy or charras's reboot at 4:06 dropped them (AD-127)."""

    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "timers.json"
        self.server = self.restarted()

    def restarted(self):
        """A server started anew, its timers file the same."""
        server = make_server({"SITES": "paris,charras", "PARIS_ESP_HOST": "voice.local"})
        server.household.directory = self.path.parent
        server._keep_timers(server.household)
        for site in server.sites:
            self.addCleanup(site.timer_manager.cancel_all)
        server.push = MagicMock(send=AsyncMock(return_value=True))
        server._announce_timer_finished = AsyncMock()
        return server

    def saved(self):
        return json.loads(self.path.read_text())

    async def test_saved_at_each_change_and_armed_again(self):
        server = self.server
        server.new_request("phone42")
        await server.execute_function("set_alarm", {"time": "7h", "label": "réveil"})
        await server.execute_function("set_timer", {"duration_minutes": 5, "label": "pâtes"})
        self.assertEqual([t["name"] for t in self.saved()["paris"]], ["réveil", "pâtes"])
        self.assertEqual(self.saved()["charras"], [])
        await server.execute_function("cancel_timer", {"label": "pâtes"})
        self.assertEqual([t["name"] for t in self.saved()["paris"]], ["réveil"])
        (alarm,) = server.timer_manager.get_timers("phone42")

        again = self.restarted()
        again._restore_timers()
        (restored,) = again.site_named("paris").timer_manager.get_timers("phone42")
        kept = (restored.id, restored.fire_at, restored.target_time, restored.client)
        self.assertEqual(kept, (alarm.id, alarm.fire_at, "07:00", "phone42"))
        self.assertTrue(restored.is_alarm and restored.satellite)
        self.assertEqual(again.site_named("charras").timer_manager.get_timers(), [])

    async def test_due_during_the_restart_rings_once_its_satellite_is_back(self):
        """The 4:06 reboot took a minute: an alarm due then rings at start, on the satellite once connected."""
        now = time.time()
        due = {"id": "a1", "name": "réveil", "total_seconds": 3600, "fire_at": now - 60, "is_alarm": True,
               "target_time": "07:00", "client": "phone42", "satellite": True}  # fmt: skip
        too_late = {**due, "id": "a2", "fire_at": now - 3600}
        self.path.write_text(json.dumps({"paris": [due, too_late]}))
        server = self.server
        with self.assertLogs(level="WARNING") as logs:
            server._restore_timers()
        self.assertIn("due 60 min ago: dropped", "\n".join(logs.output))
        self.assertEqual(self.saved()["paris"], [{**due, "is_active": True, "action": None}])
        await asyncio.sleep(0.05)
        server.push.send.assert_awaited_once()  # the phone at once
        server._announce_timer_finished.assert_not_awaited()  # the satellite not connected yet
        self.assertEqual(self.saved()["paris"], [])  # rung: not again at the next start
        esp = MagicMock()
        server.devices["paris"] = esp
        server._satellite_up["paris"].set()  # as on_connect does
        await asyncio.sleep(0)
        ring = "Il est 07:00, c'est l'heure : réveil !"
        server._announce_timer_finished.assert_awaited_once_with(esp, ring, server.sites[0])

    async def test_nothing_saved_or_unreadable(self):
        self.server._restore_timers()  # no file: nothing
        self.path.write_text("{")
        with self.assertLogs(level="WARNING"):
            self.server._restore_timers()
        self.assertEqual(self.server.timer_manager.get_timers(), [])


class FakePushService:
    """aiohttp.ClientSession as push.py uses it, answering every post with `status`."""

    def __init__(self, status=201):
        self.status, self.posts = status, []

    def __call__(self, **kwargs):  # the session
        return self

    async def __aenter__(self):  # the session, then the response
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, data, headers):
        self.posts.append((url, data, headers))
        return self

    async def text(self):
        return "push service says no"


def browser_keys() -> tuple:
    """A browser's push keys: its private key, and its subscription as PushSubscription.toJSON() gives it."""
    from cryptography.hazmat.primitives.asymmetric import ec

    from push import _point, b64

    key, auth = ec.generate_private_key(ec.SECP256R1()), os.urandom(16)
    subscription = {"endpoint": "https://push.example.net/abc", "keys": {"p256dh": b64(_point(key)), "auth": b64(auth)}}
    return key, auth, subscription


class TestWebPush(unittest.TestCase):
    """The pushes a timer set from a phone rings with (AD-070)."""

    def test_encrypted_as_rfc_8291s_example(self):
        from cryptography.hazmat.primitives.asymmetric import ec

        from push import encrypt, unb64

        sender = ec.derive_private_key(
            int.from_bytes(unb64("yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw"), "big"), ec.SECP256R1()
        )
        body = encrypt(
            b"When I grow up, I want to be a watermelon",
            unb64("BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4"),
            unb64("BTBZMqHH6r4Tts7J_aSIgg"),
            salt=unb64("DGv6ra1nlYgDCS1FRnbzlw"),
            sender=sender,
        )
        expected = (
            "DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27ml"
            "mlMoZIIgDll6e3vCYLocInmYWAmS6TlzAC8wEqKK6PBru3jl7A_yl95bQpu6cVPT"
            "pK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNWQexSgSxsj_Qulcy4a-fN"
        )
        self.assertEqual(body, unb64(expected))

    def test_vapid_signed_with_the_key_the_browser_subscribed_with(self):
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

        from push import unb64, vapid

        key = ec.generate_private_key(ec.SECP256R1())
        header = vapid(key, "https://fcm.googleapis.com/fcm/send/abc", "https://charras.example.ts.net")
        token, public = header.removeprefix("vapid t=").split(", k=")
        signed, signature = token.rsplit(".", 1)
        raw = unb64(signature)
        der = encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big"))
        verifying = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), unb64(public))
        verifying.verify(der, signed.encode(), ec.ECDSA(hashes.SHA256()))  # raises if not
        self.assertEqual(verifying.public_numbers(), key.public_key().public_numbers())
        claims = json.loads(unb64(signed.split(".")[1]))
        self.assertEqual((claims["aud"], claims["sub"]), ("https://fcm.googleapis.com", "https://charras.example.ts.net"))
        self.assertLess(claims["exp"], datetime.now().timestamp() + 24 * 3600)  # the most push services take

    def test_key_and_subscriptions_kept(self):
        from push import Push

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "push.json"
            push = Push(path)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            subscription = browser_keys()[2]
            self.assertTrue(push.subscribe("phone42", subscription, "https://charras.example.ts.net"))
            self.assertFalse(push.subscribe("phone43", {**subscription, "endpoint": "http://lan/x"}, None))
            self.assertFalse(push.subscribe("phone43", {"endpoint": "https://push.example.net/x"}, None))
            again = Push(path)
            self.assertEqual(again.public_key, push.public_key)
            self.assertEqual(list(again.subscriptions), ["phone42"])
            again.unsubscribe("phone42")
            self.assertEqual(Push(path).subscriptions, {})
            path.write_text("{not json")
            self.assertNotEqual(Push(path).public_key, push.public_key)  # anew; browsers subscribe again

    def test_sent_readable_by_the_browser_alone(self):
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF

        from push import Push, _point

        browser, auth, subscription = browser_keys()
        service = FakePushService()
        with tempfile.TemporaryDirectory() as tmp, patch("push.aiohttp.ClientSession", service):
            push = Push(Path(tmp) / "push.json")
            push.subscribe("phone42", subscription, "https://charras.example.ts.net")
            message = {"title": "Minuteur", "body": "Le timer pâtes est terminé !", "tag": "t1"}
            self.assertTrue(asyncio.run(push.send("phone42", message)))
            self.assertFalse(asyncio.run(push.send("phone43", message)))  # not subscribed
        ((url, body, headers),) = service.posts
        self.assertEqual(url, "https://push.example.net/abc")
        self.assertEqual((headers["Content-Encoding"], headers["Urgency"]), ("aes128gcm", "high"))
        self.assertTrue(headers["Authorization"].endswith(f"k={push.public_key}"))
        # Read as the browser does (RFC 8291 §3.4)
        salt, sender = body[:16], body[21:86]
        shared = browser.exchange(ec.ECDH(), ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), sender))
        ikm = HKDF(hashes.SHA256(), 32, auth, b"WebPush: info\x00" + _point(browser) + sender).derive(shared)
        key = HKDF(hashes.SHA256(), 16, salt, b"Content-Encoding: aes128gcm\x00").derive(ikm)
        nonce = HKDF(hashes.SHA256(), 12, salt, b"Content-Encoding: nonce\x00").derive(ikm)
        plain = AESGCM(key).decrypt(nonce, body[86:], None)
        self.assertEqual(json.loads(plain[:-1]), message)

    def test_a_subscription_gone_is_forgotten(self):
        from push import Push

        with tempfile.TemporaryDirectory() as tmp:
            push = Push(Path(tmp) / "push.json")
            push.subscribe("phone42", browser_keys()[2], None)
            with patch("push.aiohttp.ClientSession", FakePushService(403)):
                self.assertFalse(asyncio.run(push.send("phone42", {"body": "…"})))
            self.assertIn("phone42", push.subscriptions)  # refused: kept, maybe the service's error
            with patch("push.aiohttp.ClientSession", FakePushService(410)):
                self.assertFalse(asyncio.run(push.send("phone42", {"body": "…"})))
            self.assertEqual(push.subscriptions, {})


class TestTimersOnThePhone(unittest.IsolatedAsyncioTestCase):
    """A timer set from the web app rings on the phone that set it; on the satellite too, unless that
    phone is away from the home, through Funnel from another internet connection (AD-070)."""

    HOME, ELSEWHERE = "82.67.150.147", "176.58.90.1"

    async def asyncSetUp(self):
        from aioesphomeapi import VoiceAssistantTimerEventType as Event

        self.Event = Event
        server = self.server = make_server({
            "SITES": "paris,charras", "PARIS_PUBLIC_HOST": "paris.box", "WEB_UI_KEY": "s3cret",
        })  # fmt: skip
        self.paris = server.sites[0]

        async def getaddrinfo(host, port):
            return [(None, None, None, "", (self.HOME, 0))]

        patcher = patch.object(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.esp = MagicMock()
        server.devices = {"paris": self.esp}
        server.push = MagicMock(send=AsyncMock(return_value=True))
        server.text_to_speech_stream = MagicMock(return_value="http://192.168.1.10:8888/tts/timer.flac")
        server._announce = AsyncMock()
        self.addCleanup(self.paris.timer_manager.cancel_all)

    async def set_timer(self, client=None, address=None):
        self.server.new_request(client, address)
        await self.server.execute_function("set_timer", {"duration_minutes": 5, "label": "pâtes"})
        await asyncio.sleep(0)  # STARTED
        (timer,) = self.paris.timer_manager.get_timers(client)
        return timer

    async def finish(self, timer):
        await self.server._handle_timer_event(self.paris, self.Event.VOICE_ASSISTANT_TIMER_FINISHED, timer)
        await asyncio.gather(*self.server._pending_service_calls)

    async def test_from_the_satellite_it_rings_there_alone(self):
        timer = await self.set_timer()
        self.assertEqual((timer.client, timer.satellite), (None, True))
        await self.finish(timer)
        self.server._announce.assert_awaited_once()
        self.server.push.send.assert_not_awaited()

    async def test_from_a_phone_at_home_both_ring(self):
        timer = await self.set_timer("phone42", self.HOME)
        self.assertEqual((timer.client, timer.satellite), ("phone42", True))
        started = self.esp.send_voice_assistant_timer_event.call_args[0][0]
        self.assertEqual(started, self.Event.VOICE_ASSISTANT_TIMER_STARTED)
        await self.finish(timer)
        self.server._announce.assert_awaited_once()
        self.server.push.send.assert_awaited_once_with(
            "phone42", {"title": "Minuteur", "body": "Le timer pâtes est terminé !", "tag": timer.id}
        )

    async def test_on_the_tailnet_where_it_is_cannot_be_told(self):
        self.assertTrue((await self.set_timer("phone42")).satellite)

    async def test_from_a_phone_away_the_satellite_knows_nothing_of_it(self):
        timer = await self.set_timer("phone42", self.ELSEWHERE)
        self.assertFalse(timer.satellite)
        self.assertIsNotNone(await self.server.cancel_timer(timer.id))
        timer = await self.set_timer("phone42", self.ELSEWHERE)
        await self.finish(timer)
        self.esp.send_voice_assistant_timer_event.assert_not_called()  # no countdown, no cancel, no ring
        self.server._announce.assert_not_awaited()
        self.server.push.send.assert_awaited_once()

    async def test_a_phone_away_has_its_timers_to_itself(self):
        timer = await self.set_timer("phone42", self.ELSEWHERE)
        for client in (None, "phone43"):  # the satellite, another phone of the home
            self.server.new_request(client)
            self.assertEqual(self.paris.timer_manager.get_timers(client), [])
            self.assertEqual(await self.server.execute_function("cancel_timer", {}), "Aucun timer actif")
        self.server.new_request("phone42")
        self.assertEqual(self.paris.timer_manager.get_timers("phone42"), [timer])
        self.assertTrue((await self.server.execute_function("cancel_timer", {})).startswith("Annulé"))

    async def test_an_alarm_says_its_time(self):
        self.server.new_request("phone42", self.ELSEWHERE)
        await self.server.execute_function("set_alarm", {"time": "7h30"})
        (alarm,) = self.paris.timer_manager.get_timers("phone42")
        await self.finish(alarm)
        self.server.push.send.assert_awaited_once_with(
            "phone42", {"title": "Alarme", "body": "Il est 07:30, c'est l'heure !", "tag": alarm.id}
        )


class TestWhenLater(unittest.TestCase):
    """When a deferred action is due, as the model writes it (AD-135)."""

    def test_in_and_at(self):
        from timer import seconds_until

        for said, seconds in (("dans 10 min", 600), ("dans 10 minutes", 600), ("10", 600), ("dans 1 h 30", 5400),
                              ("dans 1h30", 5400), ("dans une heure", 3600), ("dans 2 heures", 7200)):  # fmt: skip
            self.assertEqual(seconds_until(said), seconds, said)
        with patch("timer.datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 12, 14, 18, 30)
            with patch("timer.time.time", return_value=datetime(2026, 12, 14, 18, 30).timestamp()):
                for said, seconds in (("à 19:00", 1800), ("19h", 1800), ("à 9 h 30", 15 * 3600), ("18h", 23.5 * 3600)):
                    self.assertEqual(seconds_until(said), seconds, said)
        for said in ("demain", "0", "dans 25 h", ""):
            with self.assertRaises(ValueError):
                seconds_until(said)


class TestDeferredActions(unittest.IsolatedAsyncioTestCase):
    """« Éteins la clim des combles dans 10 minutes » was a timer that only rang, the model saying it would turn it
    off (Strasbourg, 2026-12-14): the call itself, kept in a timer, runs when due (AD-135)."""

    def setUp(self):
        from aioesphomeapi import VoiceAssistantTimerEventType as Event
        from web_ui import ExchangeLog

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.finished = Event.VOICE_ASSISTANT_TIMER_FINISHED
        server = self.server = make_server({})
        server.exchange_log = ExchangeLog(Path(tmp.name) / "exchanges.json")
        server.push = MagicMock(send=AsyncMock(return_value=True))
        self.client = server.ha_client = make_client()
        self.client.areas = {"salon": "Salon", "combles": "Combles"}
        self.client.entities = {
            eid: {"friendly_name": name, "domain": eid.split(".")[0], "state": "heat", "area_id": room.lower(),
                  "area_name": room, "attributes": {"hvac_modes": ["off", "heat"]}}
            for eid, name, room in (("climate.rdc", "Clim RDC", "Salon"), ("climate.combles", "Clim combles", "Combles"))
        }  # fmt: skip
        self.client.get_entity_state = AsyncMock(return_value={"state": "heat", "attributes": {"hvac_modes": ["off", "heat"]}})
        self.client._post_service = AsyncMock(return_value=(200, None))
        self.esp = server.devices[server.site.name] = MagicMock()
        self.addCleanup(server.timer_manager.cancel_all)

    async def defer(self, args, client="phone42", said="Éteins la clim des combles dans 10 minutes"):
        self.server.new_request(client)
        self.server._said = said
        return await self.server.execute_function("turn_off", args)

    async def test_kept_then_run_when_due(self):
        from timer import format_timers_for_prompt

        said = await self.defer({"entity": "clim combles", "later": "dans 10 min"})
        self.assertRegex(said, r"^Prévu pour (aujourd'hui|demain) \(\w+ \d+ \w+\) à \d\d:\d\d, dans 10 minutes : éteindre Clim combles\. "
                         r"Rien n'est fait d'ici là\.$")
        self.client._post_service.assert_not_awaited()
        (timer,) = self.server.timer_manager.get_timers()  # the satellite's requests see it, and may cancel it
        self.assertIn("action « éteindre Clim combles » prévue à", format_timers_for_prompt([timer]))
        await asyncio.sleep(0)  # STARTED
        self.esp.send_voice_assistant_timer_event.assert_not_called()  # no countdown on the ring, no ring

        self.server.new_request(None)  # another request meanwhile: the action keeps its own
        self.server._said = "Allume la lampe"
        await self.server._handle_timer_event(self.server.site, self.finished, timer)
        self.assertEqual(self.client._post_service.await_args.args[:2], ("climate", "turn_off"))
        entry = self.server.exchange_log.entries[-1]
        self.assertEqual((entry["source"], entry["client"]), ("later", "phone42"))
        self.assertRegex(entry["input"], r"^Prévu à \d\d:\d\d : éteindre Clim combles$")
        self.assertEqual(entry["tool_calls"][0]["args"], {"entity": "clim combles"})
        (client, message), _ = self.server.push.send.await_args
        self.assertEqual((client, message["tag"]), ("phone42", timer.id))
        self.esp.send_voice_assistant_timer_event.assert_not_called()

    async def test_nothing_kept_for_what_cannot_be(self):
        self.assertEqual(await self.defer({"entity": "four", "later": "dans 10 min"}), "Rien n'a été fait : « four » non trouvé")
        said = await self.defer({"entity": "clim combles", "later": "demain"})
        self.assertTrue(said.startswith("Rien n'a été fait : quand, plus tard ?"), said)
        self.assertEqual(self.server.timer_manager.get_timers("phone42"), [])

    async def test_no_shortcut_sets_it_again(self):
        from voice_server import _redoable

        self.assertFalse(_redoable("turn_off", {"entity": "clim combles", "later": "dans 10 min"}))
        self.assertTrue(_redoable("turn_off", {"entity": "clim combles"}))

    async def test_survives_a_restart(self):
        from timer import Timer, saved

        await self.defer({"entity": "clim combles", "later": "à 7h"})
        (timer,) = self.server.timer_manager.get_timers()
        again = Timer(**json.loads(json.dumps(saved(timer))))
        self.assertEqual(again.action, timer.action)
        self.assertEqual(again.action["request"]["said"], "Éteins la clim des combles dans 10 minutes")
        self.server.new_request(None)
        await self.server._handle_timer_event(self.server.site, self.finished, again)
        self.assertEqual(self.client._post_service.await_args.args[:2], ("climate", "turn_off"))


class TestTimersOnThePhoneRoutes(unittest.IsolatedAsyncioTestCase):
    """Away from home is through Funnel from another connection than the home's (AD-070); the page learns
    which timers are its own, and subscribes to their pushes."""

    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        from push import Push

        server = self.server = make_server({
            "SITES": "paris,charras", "PARIS_PUBLIC_HOST": "paris.box", "WEB_UI_KEY": "s3cret",
        })  # fmt: skip
        server.push = Push(Path(tmp.name) / "push.json")
        server.spotify = None
        self.paris = server.sites[0]
        self.addCleanup(self.paris.timer_manager.cancel_all)
        self.asked = []

        async def answer(text, source, timings, speak):
            self.asked.append((server._client, server._address))
            return {"response": "OK"}

        server.answer = answer

        async def getaddrinfo(host, port):
            return [(None, None, None, "", ("82.67.150.147", 0))]

        patcher = patch.object(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
        patcher.start()
        self.addCleanup(patcher.stop)
        app = web.Application()
        setup_routes(app, server)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def send(self, headers=None):
        body = {"text": "minuteur 5 minutes", "site": "paris", "client": "phone42"}
        response = await self.client.post("/api/send", json=body, headers=headers or {})
        self.assertEqual(response.status, 200)
        return self.asked[-1]

    async def test_where_a_request_comes_from_through_funnel(self):
        funnel = {"Tailscale-Funnel-Request": "?1", "Cookie": f"{KEY_COOKIE}=s3cret"}
        # The last address is the proxy's: any before it, the client wrote
        forwarded = {**funnel, "X-Forwarded-For": "82.67.150.147, 176.58.90.1"}
        self.assertEqual(await self.send(forwarded), ("phone42", "176.58.90.1"))
        self.assertEqual(await self.send(), ("phone42", None))  # the tailnet: where, unknown

    async def test_the_page_knows_its_own_timers(self):
        self.server.new_request("phone42")
        await self.server.execute_function("set_timer", {"duration_minutes": 5})
        self.server.new_request(None)
        await self.server.execute_function("set_timer", {"duration_minutes": 10})
        self.server.new_request("phone42", "176.58.90.1")  # away: its own alone
        await self.server.execute_function("set_timer", {"duration_minutes": 15})
        response = await self.client.get("/api/state?site=paris&client=phone42")
        self.assertEqual([t["mine"] for t in (await response.json())["timers"]], [True, False, True])
        response = await self.client.get("/api/state?site=paris")
        self.assertEqual([t["mine"] for t in (await response.json())["timers"]], [False, False])

    async def test_a_page_knows_when_it_is_stale(self):
        """The page carries its version, which /api/state gives: one shown since before a deploy reloads (AD-114)."""
        page = await (await self.client.get("/")).text()
        version = (await (await self.client.get("/api/state?site=paris")).json())["app"]
        self.assertRegex(version, r"^[0-9a-f]{12}$")
        self.assertIn(f"const APP_VERSION = '{version}';", page)

    async def test_subscribed_and_unsubscribed(self):
        response = await self.client.get("/api/push")
        self.assertEqual((await response.json())["key"], self.server.push.public_key)
        subscription = browser_keys()[2]
        origin = {"Origin": "https://charras.example.ts.net"}
        body = {"client": "phone42", "subscription": subscription}
        response = await self.client.post("/api/push", json=body, headers=origin)
        self.assertEqual(response.status, 200)
        self.assertEqual(self.server.push.subscriptions["phone42"]["subject"], "https://charras.example.ts.net")
        bad = await self.client.post("/api/push", json={"client": "phone42", "subscription": {"endpoint": "x"}})
        self.assertEqual(bad.status, 400)
        response = await self.client.post("/api/push", json={"client": "phone42", "subscription": None})
        self.assertEqual((response.status, self.server.push.subscriptions), (200, {}))


# ---------------------------------------------------------------------------
# Tests: recordings of voice requests
# ---------------------------------------------------------------------------


class TestRecordings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "recordings"

    def test_wav_and_details_side_by_side(self):
        rec = Recordings(self.dir, days=90)
        self.assertEqual(os.stat(self.dir).st_mode & 0o777, 0o700)
        name = rec.save(b"\x00\x01" * 16000)  # one second
        rec.describe(name, {"transcript": "ferme les volets", "vad_speech": True})
        with wave.open(str(rec.path(name))) as wav:
            self.assertEqual((wav.getframerate(), wav.getnframes()), (16000, 16000))
        details = json.loads(rec.path(name).with_suffix(".json").read_text())
        self.assertEqual(details["transcript"], "ferme les volets")

    def test_old_days_deleted(self):
        rec = Recordings(self.dir, days=90)
        old = self.dir / (date.today() - timedelta(days=91)).isoformat()
        kept = self.dir / (date.today() - timedelta(days=89)).isoformat()
        old.mkdir()
        kept.mkdir()
        rec.save(b"\x00\x00" * 160)
        self.assertFalse(old.exists())
        self.assertTrue(kept.exists())

    def test_off(self):
        rec = Recordings(self.dir, days=0)
        self.assertIsNone(rec.save(b"\x00\x00"))
        rec.describe(None, {"transcript": "x"})
        self.assertFalse(self.dir.exists())


class TestWebUIAccess(unittest.TestCase):
    def test_this_machine_and_tailnet_only(self):
        for remote in ("127.0.0.1", "::1", "100.72.204.126"):
            self.assertTrue(is_trusted_client(remote), remote)
        for remote in ("192.168.1.42", "82.67.150.147", None, "garbage"):
            self.assertFalse(is_trusted_client(remote), remote)

    def test_from_this_machine(self):
        """Loopback, unless Funnel's proxy forwards it: a development session's request, a test (AD-100)."""

        def asked(remote, headers=None):
            return from_this_machine(make_mocked_request("POST", "/api/send", headers=headers).clone(remote=remote))

        self.assertTrue(asked("127.0.0.1") and asked("::1"))
        self.assertFalse(asked("127.0.0.1", {"X-Forwarded-For": "82.67.150.147", "Tailscale-Funnel-Request": "?1"}))
        for remote in ("100.72.204.126", "192.168.1.42", None):
            self.assertFalse(asked(remote), remote)


async def run_middleware(middleware, request):
    """The response a middleware gives, or the HTTP error it raises, in front of a handler saying ok."""

    async def handler(request):
        return web.Response(text="ok")

    try:
        return await middleware(request, handler)
    except web.HTTPException as e:
        return e


class TestWebUIThroughFunnel(unittest.IsolatedAsyncioTestCase):
    """Funnel's proxy forwards the internet from loopback: only the key lets it in."""

    async def call(self, path, headers=None, remote="127.0.0.1", key="s3cret"):
        request = make_mocked_request("GET", path, headers=headers).clone(remote=remote)
        return await run_middleware(access_control(make_server({"WEB_UI_KEY": key})), request)

    async def test_direct_requests_as_before(self):
        self.assertEqual((await self.call("/api/exchanges")).status, 200)
        self.assertEqual((await self.call("/api/exchanges", remote="192.168.1.42")).status, 403)
        self.assertEqual((await self.call("/tts/reply.wav", remote="192.168.1.42")).status, 200)

    async def test_funnel_needs_the_key(self):
        funnel = {"X-Forwarded-For": "82.67.150.147", "Tailscale-Funnel-Request": "?1"}
        for path in ("/", "/api/exchanges", "/tts/reply.wav", "/health"):
            self.assertEqual((await self.call(path, funnel)).status, 401, path)
        self.assertEqual((await self.call("/?k=wrong", funnel)).status, 401)
        self.assertEqual((await self.call("/?k=s3cret", funnel, key="")).status, 401)
        self.assertEqual((await self.call("/manifest.webmanifest", funnel)).status, 200)
        self.assertEqual((await self.call("/static/icon-512.png", funnel)).status, 200)
        self.assertEqual((await self.call("/", {**funnel, "Cookie": f"{KEY_COOKIE}=s3cret"})).status, 200)

    async def test_key_link_drops_a_cookie_scoped_by_the_browser(self):
        response = await self.call("/?k=s3cret", {"X-Forwarded-For": "82.67.150.147"})
        self.assertEqual(response.status, 302)
        self.assertEqual(response.headers["Location"], "./")
        cookie = response.cookies[KEY_COOKIE]
        self.assertEqual(cookie.value, "s3cret")
        self.assertTrue(cookie["secure"] and cookie["httponly"])
        self.assertNotIn("Path=", cookie.OutputString())


class TestAirConditioners(unittest.IsolatedAsyncioTestCase):
    """Strasbourg's: on, off, a mode, a temperature (AD-130)."""

    MODES = ["off", "heat", "cool", "auto", "dry", "fan_only"]

    def setUp(self):
        self.server = make_server({})
        self.client = self.server.ha_client = make_client()
        self.client.areas = {"salon": "Salon", "combles": "Combles"}
        self.client.entities = {
            eid: {"friendly_name": name, "domain": eid.split(".")[0], "state": "off", "area_id": room.lower(),
                  "area_name": room, "attributes": attributes}
            for eid, name, room, attributes in (
                ("climate.rdc", "Clim RDC", "Salon", {"hvac_modes": self.MODES}),
                ("climate.combles", "Clim combles", "Combles", {"hvac_modes": self.MODES}),
                ("light.lampe", "Lampe", "Salon", {}),
            )
        }  # fmt: skip
        self.state = {"state": "off", "attributes": {"hvac_modes": self.MODES, "min_temp": 10, "max_temp": 31,
                                                     "temperature": 19.5, "current_temperature": 18}}  # fmt: skip
        self.kept, self.sent = "heat", []
        self.client.get_entity_state = AsyncMock(side_effect=lambda *args, **kwargs: json.loads(json.dumps(self.state)))
        self.client._post_service = AsyncMock(side_effect=self.post)

    async def post(self, domain, service, payload, answer=False):
        self.sent.append((service, {key: value for key, value in payload.items() if key != "entity_id"}))
        self.state["state"] = {"turn_on": self.kept, "turn_off": "off"}.get(
            service, payload.get("hvac_mode", self.state["state"])
        )
        return 200, None

    async def test_the_orders_and_what_is_said(self):
        for start, kept, args, sent, said in (
            ("off", "heat", {}, [("turn_on", {})], "Clim combles en marche, en mode chaud, consigne à 19,5 degrés"),
            ("heat", "heat", {}, [], "Clim combles déjà en marche, en mode chaud, consigne à 19,5 degrés"),
            # Its set_temperature alone leaves it off
            ("off", "cool", {"temperature": 22.0}, [("turn_on", {}), ("set_temperature", {"temperature": 22.0})],
             "Clim combles en marche, en mode froid, consigne à 22 degrés"),
            ("off", "heat", {"mode": "froid", "temperature": 22.0},
             [("set_hvac_mode", {"hvac_mode": "cool"}), ("set_temperature", {"temperature": 22.0})],
             "Clim combles en marche, en mode froid, consigne à 22 degrés"),
            ("heat", "heat", {"mode": "ventilation"}, [("set_hvac_mode", {"hvac_mode": "fan_only"})],
             "Clim combles en marche, en mode ventilation"),
            ("heat", "heat", {"mode": "chaud"}, [], "Clim combles déjà en marche, en mode chaud, consigne à 19,5 degrés"),
            ("cool", "cool", {"on": False}, [("turn_off", {})], "Clim combles à l'arrêt"),
            ("off", "cool", {"on": False}, [], "Clim combles déjà à l'arrêt"),
            ("off", "heat", {"temperature": 5.0}, [], "Rien n'a été fait : Clim combles se règle entre 10 et 31 degrés"),
        ):  # fmt: skip
            self.state["state"], self.kept = start, kept
            self.sent.clear()
            result = await self.client.climate("climate.combles", **args)
            self.assertEqual((self.sent, getattr(result, "shown", result)), (sent, said), args)

    async def test_offline_since_the_last_refresh(self):
        self.state["state"] = "unavailable"
        for args in ({}, {"on": False}, {"temperature": 22.0}, {"mode": "chaud"}):
            result = await self.client.climate("climate.combles", **args)
            self.assertEqual((self.sent, result), ([], "Clim combles ne répond pas (hors ligne)"), args)

    async def test_a_mode_it_has_not(self):
        self.client.entities["climate.combles"]["attributes"]["hvac_modes"] = ["off", "heat"]
        result = await self.client.climate("climate.combles", mode="froid")
        self.assertEqual(result, "Rien n'a été fait : Clim combles n'a pas de mode froid (chaud)")
        self.assertEqual(self.sent, [])

    async def test_the_kept_mode_is_asked_of_the_reply_only_when_known(self):
        self.assertIn("Dis aussi son mode", await self.client.climate("climate.combles"))
        self.state["state"], self.kept = "off", "off"  # HA not told yet
        result = await self.client.climate("climate.combles")
        self.assertEqual(result, "Clim combles en marche, consigne à 19,5 degrés")

    async def test_an_order_home_assistant_refuses_is_said(self):
        self.client._post_service = AsyncMock(return_value=(500, None))
        for start, args in (("off", {}), ("heat", {"on": False}), ("heat", {"temperature": 20.0})):
            self.state["state"] = start
            result = await self.client.climate("climate.combles", **args)
            self.assertEqual(result, "Erreur lors du contrôle de Clim combles", args)

    def test_its_state_says_whether_it_runs(self):
        said = self.client.format_state_for_speech("climate.combles", self.state)
        self.assertEqual(said, "Clim combles à l'arrêt. Il y fait 18 degrés")

    def test_reached_when_the_request_or_the_exchange_before_speaks_of_it(self):
        from ha_client import names_the_climate

        about = [{"role": "user", "content": "Allume la clim"}, {"role": "assistant", "content": "Laquelle ?"}]
        for said, history, reached in (
            ("Éteins la clim des combles", [], True), ("Coupe le chauffage des combles", [], True),
            ("Éteins tout", [], False), ("Éteins tout", about, False), ("Éteins les combles", about, False),
            ("Celle des combles", about, True), ("Finalement, éteins-la", about, True), ("Éteins-la", [], False),
            (None, [], True),  # a shortcut's call, which names it
        ):  # fmt: skip
            self.server._said, self.server.conversation.history = said, history
            self.server._climate_before = names_the_climate(self.server.conversation.last_exchange)
            found = self.server._devices_reached("turn_off", {"entity": "Clim combles", "room": "Combles"})
            self.assertEqual(found, ["climate.combles"] if reached else [], (said, history))

    def test_one_of_several_unsaid_is_asked(self):
        def calls(*names, tool="turn_on"):
            return [{"function": {"name": tool, "arguments": json.dumps({"entity": name})}} for name in names]

        both = calls("Clim RDC", "Clim combles")
        for said, round_calls, unsaid in (
            ("Allume la clim", both, True), ("Allume les clims", both, False), ("Allume toute la clim", both, False),
            ("Mets la clim à 22", calls("Clim RDC", tool="set_temperature"), True),
            ("Mets la clim à 22 degrés en mode froid, s'il te plaît", calls("Clim RDC", tool="set_temperature"), True),
            ("Mets la clim du bas à 22", calls("Clim RDC", tool="set_temperature"), False),
            ("Mets la clim à 22 dans le salon", calls("Clim RDC", tool="set_temperature"), False),
            ("En haut, mets la clim à 22", calls("Clim combles", tool="set_temperature"), False),
            ("Éteins la clim", calls("Clim RDC", "Clim combles", tool="turn_off"), False),
            ("Allume la lampe", calls("Lampe"), False),
        ):  # fmt: skip
            self.server._said = said
            self.assertEqual(self.server._climate_unsaid(round_calls), unsaid, said)

    def test_a_sweep_leaves_them(self):
        found = self.client.resolve_all_entities("tout", "toute la maison", ["light", "climate"])
        self.assertEqual(found, ["light.lampe"])
        self.assertEqual(len(self.client.resolve_all_entities("clims", "partout", ["light", "climate"])), 2)

    def test_the_tool_has_a_mode_where_there_are_some(self):
        from llm import get_tool_definitions

        def tool(modes):
            tools = get_tool_definitions(self.client, climate_modes=modes)
            return next(tool for tool in tools if tool["name"] == "set_temperature")["parameters"]

        self.assertEqual(self.client.climate_modes(), ["chaud", "froid", "auto", "déshumidification", "ventilation"])
        self.assertEqual(tool(["chaud", "froid"])["properties"]["mode"]["enum"], ["chaud", "froid"])
        self.assertEqual(tool(["chaud", "froid"])["required"], ["entity"])
        self.assertNotIn("mode", tool(())["properties"])


class TestIgnoredDevices(unittest.IsolatedAsyncioTestCase):
    """What a household's config.local.json leaves to HA's own pages (`ignored`, AD-129)."""

    async def test_left_out_for_that_household_alone(self):
        states = [
            {"entity_id": eid, "state": "off", "attributes": {"friendly_name": name}}
            for eid, name in (
                ("switch.echo_cuisine_ne_pas_deranger", "Echo cuisine Ne pas déranger"),
                ("media_player.cuisine_echo_dot", "Echo Dot cuisine"),
                ("media_player.jbl_500", "JBL 500"), ("switch.chargeur_prise", "Chargeur Prise"),
            )
        ]  # fmt: skip
        everything = {state["entity_id"] for state in states}
        for config, left_out in (
            ({"ignored": ["switch.*_ne_pas_deranger", "media_player.cuisine_echo_dot"]},
             {"switch.echo_cuisine_ne_pas_deranger", "media_player.cuisine_echo_dot"}),
            ({}, set()),
        ):  # fmt: skip
            client = make_client()
            client.config, client._session = config, MagicMock()
            response = MagicMock(status=200, json=AsyncMock(return_value=states))
            client._session.get.return_value.__aenter__.return_value = response
            client._fetch_areas, client._fetch_entity_areas = AsyncMock(), AsyncMock(return_value={})
            client._fetch_hidden, client._fetch_screens = AsyncMock(return_value=set()), AsyncMock(return_value=[])
            client._loaded = AsyncMock(return_value=False)
            await client.refresh_entities()
            self.assertEqual(set(client.entities), everything - left_out)


class TestHouseholds(unittest.TestCase):
    """Who owns which home, read from the environment at start (AD-128)."""

    ENV = {"SITES": "paris,charras", "WEB_UI_KEY": "ours", "HOUSEHOLDS": "voisins", "VOISINS_SITES": "strasbourg"}

    def test_the_first_is_as_before(self):
        (household,) = load_households({"SITES": "paris,charras", "WEB_UI_KEY": "ours"})
        self.assertEqual([site.name for site in household.sites], ["paris", "charras"])
        self.assertEqual((household.name, household.web_ui_key), ("", "ours"))
        self.assertEqual(household.directory, Path(sites.__file__).parent)

    def test_another_gets_its_own_and_nothing_of_the_first(self):
        shared = {"ESP_PASSWORD": "pw", "ESP_NOISE_PSK": "psk", "WAKE_WORDS": "okay_nabu", "ESP_PORT": "6054"}
        ours, theirs = load_households({**self.ENV, **shared, "VOISINS_WEB_UI_KEY": "theirs"})
        (strasbourg,) = theirs.sites
        self.assertIs(strasbourg.household, theirs)
        self.assertEqual((theirs.web_ui_key, theirs.config), ("theirs", {}))
        self.assertEqual(theirs.directory, ours.directory / "households" / "voisins")
        self.assertEqual(ours.sites[0].esp_noise_psk, "psk")
        self.assertEqual((strasbourg.esp_password, strasbourg.esp_noise_psk, strasbourg.wake_words), ("", "", []))

    def test_no_key_lets_nobody_in(self):
        self.assertEqual(load_households(self.ENV)[1].web_ui_key, "")

    def test_refused_at_start(self):
        for wrong in (
            {"VOISINS_SITES": "charras"}, {"VOISINS_SITES": ""}, {"VOISINS_WEB_UI_KEY": "ours"}, {"SITES": ""},
            {"HOUSEHOLDS": "voisins,voisins"}, {"HOUSEHOLDS": "../voisins"},
        ):  # fmt: skip
            with self.assertRaises(ValueError, msg=wrong) as raised:
                load_households({**self.ENV, **wrong})
            self.assertNotIn("ours", str(raised.exception))  # a key is a secret


KEYS = {"ours": "k-ours", "theirs": "k-theirs"}


def two_households(test) -> tuple:
    """A server of two households: Paris and Charras, with everything, and Strasbourg, with a home alone. Each has its
    files in a folder of its own, and its devices."""
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    server = make_server({
        "SITES": "paris,charras", "WEB_UI_KEY": KEYS["ours"], "HOUSEHOLDS": "voisins", "VOISINS_SITES": "strasbourg",
        "VOISINS_WEB_UI_KEY": KEYS["theirs"], "STRASBOURG_HA_URL": "http://ha-strasbourg.ts.net",
        "PARIS_PUBLIC_HOST": "paris.box", "STRASBOURG_PUBLIC_HOST": "strasbourg.box",
    })  # fmt: skip
    ours, theirs = server.households
    for household, config in (
        (ours, {"family": [{"name": "Nora", "role": "child"}], "room_groups": {"enfants": ["Chambre Nora"]}}),
        (theirs, {"family": [{"name": "Jeanne", "role": "parent"}], "only_by_name": ["switch.prise_cuisine"]}),
    ):
        household.directory = Path(tmp.name) / (household.name or "first")
        household.config = config
        household.directory.mkdir()
        server._open_files(household)
    devices = {
        "paris": {"lock.paris": ("Porte palière", "locked", "Entrée"), "light.paris": ("Lustre", "off", "Salon")},
        "charras": {"lock.charras": ("Porte d'entrée", "locked", ""), "cover.charras": ("Volet grenier", "open", "Grenier")},
        "strasbourg": {
            "lock.strasbourg": ("Porte du jardin", "locked", ""), "light.cuisine": ("Plafonnier", "off", "Cuisine"),
            "switch.prise_cuisine": ("Prise cuisine", "off", "Cuisine"),
        },
    }  # fmt: skip
    for site in server.every_site:
        client = site.ha_client = make_client()
        client.config, client.home_name = site.household.config, site.name
        client.areas = {room.lower(): room for _, _, room in devices[site.name].values() if room}
        client.entities = {
            eid: {"friendly_name": name, "domain": eid.split(".")[0], "state": state, "attributes": {},
                  "area_id": room.lower() or None, "area_name": room}
            for eid, (name, state, room) in devices[site.name].items()
        }  # fmt: skip
        for method in ("call_service", "unlock", "disarm", "open_building_door"):
            setattr(client, method, AsyncMock(return_value="C'est fait"))
        client.get_entity_state = AsyncMock(return_value={"state": "locked", "attributes": {}})
        test.addCleanup(site.timer_manager.cancel_all)
    ours.spotify, ours.calendar_client, ours.immich = MagicMock(), MagicMock(), FakeImmich()
    return server, *server.every_site


def ha_calls(site) -> list:
    """What a home's Home Assistant was asked, reads too."""
    client = site.ha_client
    methods = (client.call_service, client.unlock, client.disarm, client.open_building_door, client.get_entity_state)
    return [call for method in methods for call in method.await_args_list]


class TestNothingCrossesHouseholds(unittest.IsolatedAsyncioTestCase):
    """A request of one household that tries to reach the other's homes, accounts or words (AD-128)."""

    def setUp(self):
        self.server, self.paris, self.charras, self.strasbourg = two_households(self)

    async def ask(self, site, function: str, args: dict, browser: str = "phone42", said: str = None):
        """A call as the model made it, for a request at `site`."""
        self.server.site = site
        self.server.new_request(browser)
        self.server._said = said
        call = {"function": function, "args": args}
        call["result"] = await self.server.execute_function(function, args, call)
        await asyncio.gather(*self.server._pending_service_calls)
        return call

    async def test_a_home_made_up_is_refused(self):
        """Every tool that takes `home`, and those whose schema has none: the model invents arguments."""
        for at, named in ((self.strasbourg, "charras"), (self.strasbourg, " Paris "), (self.paris, "strasbourg"),
                          (self.paris, "nulle-part")):  # fmt: skip
            for function, args in (
                ("lock", {"entity": "porte"}), ("unlock", {"entity": "porte"}), ("get_state", {"entity": "porte"}),
                ("get_sensor", {"query": "température"}), ("arm_alarm", {"mode": "absence"}), ("disarm_alarm", {}),
                ("set_heating", {"mode": "Confort"}), ("vacuum", {"action": "start"}), ("open_building_door", {}),
                ("turn_on", {"entity": "lumières", "room": "Salon"}), ("close_cover", {"entity": "volets"}),
            ):  # fmt: skip
                call = await self.ask(at, function, {**args, "home": named})
                self.assertIn("inconnue ici", call["result"], (function, named))
                self.assertNotIn("confirm", call)
        for site in self.server.every_site:
            self.assertEqual(ha_calls(site), [], site.name)
        self.assertEqual(self.server._offers, {})

    async def test_a_home_said_in_the_words_is_refused(self):
        for function, args in (
            ("lock", {"entity": "porte d'entrée de Charras"}), ("get_state", {"entity": "porte", "room": "Paris"}),
            ("get_sensor", {"query": "température Charras"}), ("turn_off", {"entity": "lumières", "room": "Paris"}),
        ):  # fmt: skip
            call = await self.ask(self.strasbourg, function, args)
            self.assertIn("inconnue ici", call["result"], function)
        self.assertEqual([ha_calls(site) for site in self.server.every_site], [[], [], []])

    async def test_the_words_that_refuse_name_no_home(self):
        for function, args in (("lock", {"entity": "porte", "home": "charras"}), ("open_building_door", {}),
                               ("vacuum", {"action": "start"}), ("set_heating", {"mode": "Auto"}),
                               ("disarm_alarm", {}), ("get_state", {"entity": "volet grenier"})):  # fmt: skip
            result = (await self.ask(self.strasbourg, function, args))["result"]
            for name in ("paris", "charras", "grenier (", "Nora"):
                self.assertNotIn(name.lower(), result.lower().replace("volet grenier", ""), function)
        for site in (self.paris, self.charras):
            self.assertEqual(ha_calls(site), [])

    async def test_a_device_only_the_other_household_has(self):
        for at, entity in ((self.strasbourg, "Volet grenier"), (self.paris, "Porte du jardin")):
            for function in ("get_state", "lock", "close_cover", "turn_off"):
                await self.ask(at, function, {"entity": entity, "room": "Grenier"})
                await self.ask(at, function, {"entity": entity})
        self.assertNotIn("light", [call.args[0] for site in self.server.every_site for call in ha_calls(site)])
        reached = {str(call) for call in ha_calls(self.charras)}
        self.assertEqual(reached, set())  # Paris's own requests never named Charras

    async def test_the_first_household_reaches_both_its_homes(self):
        call = await self.ask(self.paris, "lock", {"entity": "porte", "home": "charras"})
        self.assertEqual(call["result"], "C'est fait (Charras)")
        self.assertEqual(self.charras.ha_client.call_service.await_args.args[-1], "lock.charras")
        call = await self.ask(self.charras, "unlock", {"entity": "porte de Paris"})
        self.assertEqual(call["confirm"]["target"], "Porte palière · Paris")

    async def test_at_refuses_whatever_resolved_the_home(self):
        self.server.site = self.strasbourg

        async def work():
            self.fail("run at another household's home")

        with self.assertRaises(PermissionError):
            await self.server._at(self.paris, work())
        self.assertIs(self.server.site, self.strasbourg)

    async def test_a_button_of_the_other_household(self):
        """The same browser id on both sides: one is chosen by the page, so can be forged."""
        offer = (await self.ask(self.paris, "unlock", {"entity": "porte"}))["confirm"]["id"]
        self.server.site = self.strasbourg
        self.server.new_request("phone42")
        self.assertIsNone(await self.server.confirm(offer))
        self.paris.ha_client.unlock.assert_not_awaited()
        self.server.site = self.charras
        self.assertIsNotNone(await self.server.confirm(offer))  # its own household's, from either home
        self.paris.ha_client.unlock.assert_awaited_once()

    async def test_shortcuts(self):
        calls = [{"function": "lock", "args": {"entity": "porte", "home": "charras"}}]
        self.server.site = self.strasbourg
        self.server.new_request("phone42")
        self.assertEqual(await self.server.in_effect([calls]), [False])
        reply = await self.server.redo(calls, "Ferme la porte de Charras")
        self.assertIn("inconnue ici", reply["response"])
        self.assertIsNone(await self.server.redo([{"function": "play_music", "args": {"query": "bach"}}], "Bach"))
        self.assertEqual([ha_calls(site) for site in self.server.every_site], [[], [], []])

    def test_prompt_and_tools(self):
        """Nothing of one household in what the other's model reads."""
        read = {}
        for site in self.server.every_site:
            self.server.site = site
            tools = self.server._tools()
            read[site.name] = fold(self.server._system_prompt() + json.dumps(tools, ensure_ascii=False))
            names = {tool["name"] for tool in tools}
            accounts = {"play_music", "music_control", "query_calendar", "create_event", "show_photos"}
            self.assertEqual(accounts & names, set() if site is self.strasbourg else accounts, site.name)
        for secret in ("charras", "nora", "porte paliere", "lustre", "grenier", '"paris"'):
            self.assertNotIn(secret, read["strasbourg"])
        for secret in ("strasbourg", "jeanne", "porte du jardin", "prise cuisine"):
            self.assertNotIn(secret, read["paris"] + read["charras"])
        self.assertIn("jeanne", read["strasbourg"])
        self.assertIn("nora", read["paris"])
        self.assertIn('"paris", "charras"', read["paris"])  # the `home` parameter's, its own

    def test_a_home_alone_is_offered_no_other(self):
        self.server.site = self.strasbourg
        self.assertNotIn('"home"', json.dumps(self.server._tools()))

    async def test_accounts_are_the_first_household_s(self):
        self.server.site = self.strasbourg
        for account in ("spotify", "immich", "calendar_client"):
            self.assertIsNone(getattr(self.server, account), account)
        for function, args in (
            ("play_music", {"query": "Bach"}), ("music_control", {"action": "pause"}), ("show_photos", {"query": "mer"}),
            ("query_calendar", {"start_date": "2026-12-12"}),
            ("create_event", {"title": "Dentiste", "start_datetime": "2026-12-14 10:00"}),
        ):  # fmt: skip
            with contextlib.suppress(AttributeError):  # never offered, hence never run: still nothing reached
                await self.ask(self.strasbourg, function, args)
        ours = self.server.households[0]
        self.assertEqual((ours.spotify.mock_calls, ours.calendar_client.mock_calls, ours.immich.requests), ([], [], []))

    async def test_conversations(self):
        self.server.site = self.paris
        self.server.new_request("phone42")
        self.server.conversation.history.append({"role": "user", "content": "le code est 1234"})
        self.server.site = self.strasbourg
        self.assertEqual(self.server.conversation.history, [])

    async def test_timers(self):
        await self.ask(self.paris, "set_timer", {"duration_minutes": 5, "label": "pâtes"})
        self.server.site = self.strasbourg
        self.assertEqual(self.server.timer_manager.get_timers("phone42"), [])
        (timer,) = self.paris.timer_manager.timers.values()
        self.assertFalse(await self.server.cancel_timer(timer.id))
        await self.ask(self.strasbourg, "set_timer", {"duration_minutes": 9, "label": "gratin"})
        ours, theirs = ((each.directory / "timers.json").read_text() for each in self.server.households)
        self.assertEqual(self.server.households[1].directory.stat().st_mode & 0o777, 0o700)
        self.assertEqual(("pâtes" in ours, "gratin" in ours), (True, False))
        self.assertEqual(("pâtes" in theirs, "gratin" in theirs), (False, True))

    async def test_a_timer_rings_on_its_household_s_browsers(self):
        ours, theirs = self.server.households
        ours.push, theirs.push = MagicMock(send=AsyncMock()), MagicMock(send=AsyncMock())
        await self.ask(self.strasbourg, "set_timer", {"duration_minutes": 5})
        (timer,) = self.strasbourg.timer_manager.timers.values()
        timer.satellite = False
        self.server.site = self.paris  # whatever the task serves
        finished = VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_FINISHED
        await self.server._handle_timer_event(self.strasbourg, finished, timer)
        await asyncio.gather(*self.server._pending_service_calls)
        theirs.push.send.assert_awaited_once()
        ours.push.send.assert_not_awaited()

    async def test_the_heater_s_plug(self):
        """Never by a request for the room or the home; by its own name, yes; off, as anything else."""
        plug = "switch.prise_cuisine"

        async def reached(function, args, said):
            self.strasbourg.ha_client.call_service.reset_mock()
            await self.ask(self.strasbourg, function, args, said=said)
            return [call.args[2] for call in self.strasbourg.ha_client.call_service.await_args_list]

        for args, said in (
            ({"entity": "cuisine"}, "allume la cuisine"), ({"entity": "lumières", "room": "Cuisine"}, "allume la cuisine"),
            ({"entity": "Prise cuisine"}, "allume la cuisine"), ({"entity": "prises", "room": "Cuisine"}, "allume tout"),
            ({"entity": "prise", "room": "partout"}, "allume toute la maison"),
            ({"entity": "Prise cuisine", "room": "Cuisine"}, "allume tout dans la cuisine"),
        ):  # fmt: skip
            self.assertNotIn(plug, await reached("turn_on", args, said), said)
        self.assertEqual(await reached("turn_on", {"entity": "Prise cuisine"}, "allume la prise de la cuisine"), [plug])
        self.assertEqual(await reached("turn_on", {"entity": "Prise cuisine"}, None), [plug])  # its own shortcut
        self.assertEqual(await reached("turn_off", {"entity": "Prise cuisine"}, "éteins la cuisine"), [plug])

    async def test_log_lines_name_the_other_household(self):
        """What the nightly review leaves out."""
        from voice_server import _LogFormat

        record = logging.LogRecord("llm", logging.INFO, "", 0, "un\ndeux", None, None)
        self.server.new_request()
        self.server.site = self.paris
        self.assertEqual(_LogFormat("%(message)s").format(record), "un\ndeux")
        self.server.site = self.strasbourg
        self.assertEqual(_LogFormat("%(message)s").format(record), "[household voisins] un\n[household voisins] deux")

    def test_no_key_in_the_log(self):
        from voice_server import _LogFormat

        record = logging.LogRecord("aiohttp", logging.INFO, "", 0, '"GET /?k=s3cret&a=1 HTTP/1.1" 302', None, None)
        self.assertEqual(_LogFormat("%(message)s").format(record), '"GET /?k=…&a=1 HTTP/1.1" 302')

    async def test_their_home_assistant_down_holds_nothing_back(self):
        """The server starts with the first household's homes connected; the other's are served once they answer."""
        answered, tried = asyncio.Event(), []

        async def connect(site):
            tried.append((site.name, self.server.site.name))
            if site is self.strasbourg:
                await answered.wait()

        with patch.object(self.server, "_connect_ha", connect), patch.object(self.server, "_recover_media_target") as after:
            await asyncio.wait_for(self.server.init_ha_clients(), 1)
            await asyncio.sleep(0)
            self.assertEqual({name for name, _ in tried}, {"paris", "charras", "strasbourg"})
            self.assertIn(("strasbourg", "strasbourg"), tried)  # its log lines its own
            after.assert_not_called()
            answered.set()
            await asyncio.gather(*self.server._background_tasks)
            after.assert_called_once_with(self.strasbourg)

    def test_recordings(self):
        """The other household's voices: not kept, unless its own setting says how long."""
        _, theirs = self.server.households
        self.assertIsNone(theirs.recordings.save(b"\0" * 3200))
        self.assertFalse((theirs.directory / "recordings").exists())
        theirs.config = {"recordings_days": 7}
        self.server._open_files(theirs)
        self.assertTrue((theirs.directory / "recordings" / theirs.recordings.save(b"\0" * 3200)).is_file())
        self.assertEqual(theirs.recordings.days, 7)


class TestNightlyReviewOfHouseholds(unittest.TestCase):
    """Another household is read by the nightly review only if its own settings say so (AD-128)."""

    def test_only_those_that_agreed(self):
        with tempfile.TemporaryDirectory() as tmp, patch("review.collect.LIVE", Path(tmp)):
            for name, config in (("amis", '{"nightly_review": true}'), ("voisins", "{}"), ("autres", "unreadable"),
                                 ("cousins", '{"nightly_review": "true"}')):  # fmt: skip
                (Path(tmp) / "households" / name).mkdir(parents=True)
                (Path(tmp) / "households" / name / "config.local.json").write_text(config)
            households = reviewed()
        self.assertEqual(list(households), ["", "amis"])
        for line, read in (
            ('2026-12-12 - INFO - LLM input: "bonjour"', True), ("[household amis] 2026-12-12 - INFO - Réponse", True),
            ("[household voisins] 2026-12-12 - INFO - Réponse", False),
        ):  # fmt: skip
            self.assertEqual(of_reviewed(line, households), read, line)


class TestRoutesOfTheKeysHousehold(unittest.IsolatedAsyncioTestCase):
    """Each route through Funnel, with one household's key then the other's (AD-128)."""

    async def asyncSetUp(self):
        self.server, self.paris, self.charras, self.strasbourg = two_households(self)
        self.server.llm_config = ("", "gemma", "http://llm")
        self.server.stt = self.server.tts = None
        self.server.households[0].spotify = None
        self.asked = []

        async def answer(text, source, timings, speak):
            self.asked.append(self.server.site.name)
            return {"response": "OK"}

        self.server.answer = answer

        async def getaddrinfo(host, port):
            address = {"paris.box": "82.67.150.147", "strasbourg.box": "90.1.2.3", "ha-strasbourg.ts.net": "100.90.0.7"}
            return [(None, None, None, "", (address[host], 0))]

        self.enterContext(patch.object(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo))
        self.client = await app_client(self, self.server, phone=False)

    def funnel(self, whose: str, address: str = "176.58.90.1") -> dict:
        return {"Tailscale-Funnel-Request": "?1", "X-Forwarded-For": address, "Cookie": f"{KEY_COOKIE}={KEYS[whose]}"}

    async def get(self, path: str, whose: str, **headers):
        return await self.client.get(path, headers={**self.funnel(whose), **headers})

    async def post(self, path: str, whose: str, body: dict):
        return await self.client.post(path, json=body, headers=self.funnel(whose))

    async def test_no_route_serves_a_home_of_the_other_key(self):
        bodies = {
            "/api/send": {"text": "bonjour"}, "/test": {"text": "bonjour"}, "/api/dry-run": {"text": "bonjour"},
            "/api/redo": {"label": "x", "calls": [{"function": "lock", "args": {"entity": "porte"}}]},
            "/api/confirm": {"offer": "x"}, "/api/in-effect": {"shortcuts": []}, "/api/timers/cancel": {"id": "x"},
            "/api/reset-conversation": {},
        }  # fmt: skip
        for whose, foreign in (("theirs", ("paris", "charras", "Paris ")), ("ours", ("strasbourg",))):
            for name in foreign:
                for path, body in bodies.items():
                    response = await self.post(path, whose, {**body, "site": name, "client": "phone42"})
                    self.assertEqual(response.status, 404, (path, name))
                self.assertEqual((await self.get(f"/api/state?site={name}", whose)).status, 404)
                self.assertEqual((await self.get(f"/api/listen?site={name}", whose)).status, 404)
        self.assertEqual(self.asked, [])
        self.assertEqual([ha_calls(site) for site in self.server.every_site], [[], [], []])

    async def test_a_request_that_names_no_home_is_served_at_the_key_s(self):
        for whose, at in (("theirs", "strasbourg"), ("ours", "paris")):
            self.assertEqual((await self.post("/api/send", whose, {"text": "bonjour"})).status, 200)
            self.assertEqual(self.asked.pop(), at)
            sites = await (await self.get("/api/sites", whose)).json()
            self.assertEqual(sites["sites"], ["strasbourg"] if whose == "theirs" else ["paris", "charras"])
            self.assertIsNone(sites["here"])

    async def test_the_internet_address_of_the_other_s_home(self):
        """A guest at Paris with the neighbour's app: still the neighbour's home."""
        for whose, address, here in (("theirs", "82.67.150.147", None), ("ours", "82.67.150.147", "paris"),
                                     ("theirs", "90.1.2.3", "strasbourg"), ("ours", "90.1.2.3", None)):  # fmt: skip
            response = await self.client.get("/api/sites", headers=self.funnel(whose, address))
            self.assertEqual((await response.json())["here"], here)

    async def test_history(self):
        for site, text in ((self.paris, "secret à nous"), (self.strasbourg, "secret à eux")):
            self.server.site = site
            self.server.exchange_log.add("web", text, text, "OK", site=site.name)
        pages = {whose: str(await (await self.get("/api/exchanges", whose)).json()) for whose in KEYS}
        self.assertEqual(("à nous" in pages["ours"], "à eux" in pages["ours"]), (True, False))
        self.assertEqual(("à nous" in pages["theirs"], "à eux" in pages["theirs"]), (False, True))
        etag = (await self.get("/api/exchanges", "ours")).headers["ETag"]
        self.assertEqual((await self.get("/api/exchanges", "theirs", **{"If-None-Match": etag})).status, 200)

    async def test_recordings_and_photos(self):
        recording = self.server.households[0].recordings.save(b"\0" * 3200)
        self.assertEqual((await self.get(f"/recordings/{recording}", "ours")).status, 200)
        self.assertEqual((await self.get(f"/recordings/{recording}", "theirs")).status, 404)
        immich = self.server.households[0].immich
        immich.response = AsyncMock(side_effect=lambda *_: web.Response(text="photo"))
        photo = "/api/photos/01234567-89ab-cdef-0123-456789abcdef"
        self.assertEqual((await self.get(photo, "ours")).status, 200)
        self.assertEqual((await self.get(photo, "theirs")).status, 404)
        immich.response.assert_awaited_once()

    async def test_timers_and_confirm(self):
        self.server.site = self.paris
        self.server.new_request("phone42")
        await self.server.execute_function("set_timer", {"duration_minutes": 5})
        (timer,) = self.paris.timer_manager.timers.values()
        state = await (await self.get("/api/state?client=phone42", "theirs")).json()
        self.assertEqual((state["timers"], state["music"]), ([], None))
        self.assertEqual((await self.post("/api/timers/cancel", "theirs", {"id": timer.id})).status, 404)
        call = {"function": "unlock", "args": {"entity": "porte"}}
        await self.server.execute_function("unlock", call["args"], call)
        body = {"offer": call["confirm"]["id"], "client": "phone42"}
        self.assertEqual((await self.post("/api/confirm", "theirs", body)).status, 410)
        self.paris.ha_client.unlock.assert_not_awaited()
        self.assertEqual((await self.post("/api/confirm", "ours", body)).status, 200)

    async def test_push(self):
        keys = {whose: (await (await self.get("/api/push", whose)).json())["key"] for whose in KEYS}
        self.assertNotEqual(keys["ours"], keys["theirs"])
        ours, theirs = self.server.households
        ours.push, theirs.push = MagicMock(), MagicMock()
        await self.post("/api/push", "theirs", {"client": "phone42", "subscription": None})
        theirs.push.unsubscribe.assert_called_once_with("phone42")
        ours.push.unsubscribe.assert_not_called()

    async def test_music(self):
        spotify = self.server.households[0].spotify = MagicMock(now_for_app=AsyncMock(return_value={"title": "Bach"}))
        spotify.pause = AsyncMock()
        self.server._spotify_at = self.paris, ("ha", "media_player.paris")
        await self.post("/api/music", "theirs", {"action": "pause"})
        spotify.pause.assert_not_awaited()
        for route in (self.server._serve_spotify, self.server._serve_photo):
            self.server.site = self.strasbourg
            with self.assertRaises(web.HTTPNotFound):
                await route(MagicMock())
        self.assertIsNone((await (await self.get("/api/state", "theirs")).json())["music"])

    async def test_health_and_this_machine_s_routes(self):
        health = await (await self.get("/health", "theirs")).json()
        self.assertEqual(list(health["sites"]), ["strasbourg"])
        self.assertFalse(health["components"]["calendar"]["ready"])
        self.assertEqual(list((await (await self.get("/health", "ours")).json())["sites"]), ["paris", "charras"])
        everyone = await (await self.client.get("/health")).json()  # from this machine: the nightly restart asks
        self.assertEqual(list(everyone["sites"]), ["paris", "charras", "strasbourg"])
        for whose in KEYS:
            self.assertEqual((await self.get("/api/snapshot", whose)).status, 403)
            self.assertEqual((await self.post("/api/say", whose, {"text": "bonjour"})).status, 403)

    async def test_this_machine_tests_either(self):
        """A development session's curl, the first household's unless it names another's home."""
        await self.client.post("/api/send", json={"text": "bonjour"})
        await self.client.post("/api/send", json={"text": "bonjour", "site": "strasbourg"})
        self.assertEqual(self.asked, ["paris", "strasbourg"])
        config = (await (await self.client.get("/api/snapshot?site=strasbourg")).json())["config"]
        self.assertEqual(config["family"][0]["name"], "Jeanne")
        snapshot = await (await self.client.get("/api/snapshot")).json()
        self.assertEqual([home["name"] for home in snapshot["sites"]], ["paris", "charras"])

    async def test_a_link_opened_on_a_phone_that_had_the_other(self):
        response = await self.client.get(f"/?k={KEYS['theirs']}", headers=self.funnel("ours"), allow_redirects=False)
        self.assertEqual((response.status, response.cookies[KEY_COOKIE].value), (302, KEYS["theirs"]))
        again = await self.client.get(f"/?k={KEYS['ours']}", headers=self.funnel("ours"), allow_redirects=False)
        self.assertEqual(again.status, 200)
        wrong = await self.client.get("/?k=wrong", headers=self.funnel("ours"), allow_redirects=False)
        self.assertEqual((wrong.status, KEY_COOKIE in wrong.cookies), (200, False))

    async def direct(self, path: str, remote: str) -> int:
        request = make_mocked_request("GET", path).clone(remote=remote)
        return (await run_middleware(access_control(self.server), request)).status

    async def test_their_home_assistant_on_the_tailnet_gets_replies_alone(self):
        for path, theirs, ours in (("/tts/a.flac", 200, 200), ("/api/exchanges", 403, 200), ("/health", 403, 200),
                                   ("/", 403, 200), ("/spotify/stream.mp3", 403, 200)):  # fmt: skip
            self.assertEqual(await self.direct(path, "100.90.0.7"), theirs, path)
            self.assertEqual(await self.direct(path, "100.72.204.126"), ours, path)

    async def test_their_home_assistant_s_name_unresolved(self):
        with patch("web_ui.is_another_s_box", side_effect=OSError("no such name")):
            self.assertEqual(await self.direct("/api/exchanges", "100.90.0.7"), 403)
            self.assertEqual(await self.direct("/tts/a.flac", "100.90.0.7"), 200)
            self.assertEqual(await self.direct("/api/exchanges", "127.0.0.1"), 200)


class TestWebUICrossSite(unittest.IsolatedAsyncioTestCase):
    """Pages of other sites in a browser on the tailnet: no simple POSTs, no rebound names (AD-056)."""

    async def call(self, path, headers=None, method="GET"):
        return await run_middleware(cross_site_guard, make_mocked_request(method, path, headers=headers))

    async def test_our_names_only(self):
        for host in (
            "localhost:8888",
            "127.0.0.1:8888",
            "[::1]:8888",
            "100.72.204.126:8888",
            f"{socket.gethostname().split('.')[0]}:8888",
            "charras-server.tailcef78d.ts.net",
        ):
            self.assertEqual((await self.call("/api/exchanges", {"Host": host})).status, 200, host)
        self.assertEqual((await self.call("/api/exchanges")).status, 200)  # no Host: no browser
        for host in ("evil.example:8888", "charras-server.evil.example", "x:y:z"):
            self.assertEqual((await self.call("/api/exchanges", {"Host": host})).status, 421, host)
        self.assertEqual((await self.call("/tts/reply.flac", {"Host": "relay.example:8889"})).status, 200)
        self.assertEqual((await self.call("/health", {"Host": "evil.example:8888"})).status, 421)

    async def test_posts_take_json_only(self):
        for content_type in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data", None):
            headers = {"Content-Type": content_type} if content_type else {}
            self.assertEqual((await self.call("/api/send", headers, "POST")).status, 415, content_type)
        json_utf8 = {"Content-Type": "application/json; charset=utf-8"}
        self.assertEqual((await self.call("/api/send", json_utf8, "POST")).status, 200)

    async def test_through_the_routes(self):
        app = web.Application()
        setup_routes(app, make_server())
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/api/dry-run", data='{"text": "ouvre le portail"}')
            self.assertEqual(response.status, 415)
            response = await client.post("/api/dry-run", data="{", headers={"Content-Type": "application/json"})
            self.assertEqual((response.status, await response.json()), (400, {"error": "invalid JSON"}))
            self.assertEqual((await client.post("/api/reset-conversation", json={})).status, 200)

    async def test_the_snapshot_this_machine_only(self):
        """The homes' devices and the family, for test_scenarios.py: not through Funnel, which arrives from
        loopback too, even with the key."""
        server = make_server({"WEB_UI_KEY": "s3cret"})
        server.site.ha_client = make_client()
        app = web.Application()
        setup_routes(app, server)
        async with TestClient(TestServer(app)) as client:
            snapshot = await (await client.get("/api/snapshot")).json()
            self.assertIn("light.plafonnier_zoe", snapshot["sites"][0]["entities"])
            self.assertIn("config", snapshot)
            funnel = {"Tailscale-Funnel-Request": "?1", "Cookie": f"{KEY_COOKIE}=s3cret"}
            self.assertEqual((await client.get("/api/snapshot", headers=funnel)).status, 403)


class FakeSpeech:
    """Speech heard in the first chunk, ended by the third."""

    def __init__(self):
        self.heard, self.transcribed = False, None

    def read(self, recording):
        self.heard = True
        return len(recording) >= 3 * 2048

    async def finished(self, recording, transcribe):
        self.transcribed = await transcribe(recording)
        return True

    def request(self, recording):
        return bytes(recording)


class TestWebApp(unittest.IsolatedAsyncioTestCase):
    """The app as a satellite: its microphone through a WebSocket, the reply for the phone to play (AD-059)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        from web_ui import ExchangeLog

        server = self.server = make_server()
        server.spotify = None
        server.exchange_log = ExchangeLog(Path(tmp.name) / "exchanges.json")
        server.recordings = Recordings(Path(tmp.name) / "recordings", days=90)
        server.stt = MagicMock(transcribe=AsyncMock(return_value="ferme les volets"))
        server.text_to_speech_file = AsyncMock(return_value="http://192.168.1.10:8888/tts/reply_1.flac")

        async def chunks(text):
            yield b"\x00\x00" * 4

        server.tts = MagicMock(sample_rate=24000, chunks=chunks)

        async def process_with_llm(api, text, dry_run=False):
            server._last_tool_calls = [{"function": "close_cover", "args": {"entity": "volets"}, "result": "OK"}]
            return "C'est fait."

        server.process_with_llm = process_with_llm

    async def client(self, phone: bool = True):
        return await app_client(self, self.server, phone)

    async def test_speech_heard_answered_and_logged(self):
        client = await self.client()
        with patch("web_ui.SpeechEnd", FakeSpeech):
            ws = await client.ws_connect("/api/listen?client=phone42")
            for _ in range(3):
                await ws.send_bytes(bytes(2048))
            messages = [await ws.receive_json() for _ in range(4)]
        self.assertEqual([m["type"] for m in messages], ["speech", "heard", "transcript", "reply"])
        self.assertEqual(messages[2]["text"], "ferme les volets")
        reply = messages[3]
        self.assertEqual((reply["response"], reply["rate"]), ("C'est fait.", 24000))
        self.assertTrue(reply["follow_up"])
        entry = self.server.exchange_log.entries[-1]
        self.assertEqual(entry["client"], "phone42")  # its own conversation, for the page (AD-060)
        self.assertEqual(
            (entry["source"], entry["input"], entry["tool_calls"][0]["function"]),
            ("app", "ferme les volets", "close_cover"),
        )
        self.server.stt.transcribe.assert_awaited_once_with(bytes(3 * 2048))
        with wave.open(str(self.server.recordings.path(entry["audio"]))) as recording:
            self.assertEqual(recording.getnframes(), 3 * 1024)

    async def test_the_speech_follows_the_reply(self):
        """The reply's PCM in binary messages of 160 ms at most as Phonon makes it, then the socket's close; no file
        (AD-105)."""

        async def chunks(text):
            for pcm in (b"\x01\x00" * 4, b"\x02\x00" * 10000):  # 80 µs, then 0.42 s: 160 ms is 7680 bytes
                yield pcm

        self.server.tts = MagicMock(sample_rate=24000, chunks=chunks)
        client = await self.client()
        with patch("web_ui.SpeechEnd", FakeSpeech):
            ws = await client.ws_connect("/api/listen")
            for _ in range(3):
                await ws.send_bytes(bytes(2048))
            messages = [await ws.receive_json() for _ in range(4)]
            speech = [await ws.receive_bytes() for _ in range(4)]
            self.assertEqual((await ws.receive()).type, aiohttp.WSMsgType.CLOSE)
        reply = messages[3]
        self.assertEqual((reply["response"], reply["rate"], "audio" in reply), ("C'est fait.", 24000, False))
        self.assertEqual([len(pcm) for pcm in speech], [8, 7680, 7680, 4640])
        self.assertEqual(b"".join(speech), b"\x01\x00" * 4 + b"\x02\x00" * 10000)
        self.server.text_to_speech_file.assert_not_awaited()

    async def test_a_slow_reply_says_wait_first(self):
        """« Un petit instant. » for the page to play while the LLM works on (AD-079)."""
        reply = self.server.process_with_llm

        async def slow(*args, **kwargs):
            await asyncio.sleep(0.1)
            return await reply(*args, **kwargs)

        self.server.process_with_llm = slow
        client = await self.client()
        with patch("web_ui.SpeechEnd", FakeSpeech), patch("voice_server._WAIT_PHRASE_AFTER", 0.05):
            ws = await client.ws_connect("/api/listen")
            for _ in range(3):
                await ws.send_bytes(bytes(2048))
            messages = [await ws.receive_json() for _ in range(5)]
        self.assertEqual([m["type"] for m in messages], ["speech", "heard", "transcript", "wait", "reply"])
        self.assertEqual(messages[3]["audio"], "tts/reply_1.flac")
        self.server.text_to_speech_file.assert_any_await("Un petit instant.")

    async def test_held_the_end_of_speech_waits_for_the_release(self):
        """A pause, then a child's question: held, it is the release that ends the request (AD-062)."""
        client = await self.client()
        with patch("web_ui.SpeechEnd", FakeSpeech):  # speech ended by the third chunk
            ws = await client.ws_connect("/api/listen")
            await ws.send_str("hold")
            for _ in range(5):
                await ws.send_bytes(bytes(2048))
            self.assertEqual(await ws.receive_json(), {"type": "speech"})
            await ws.send_str("end")
            self.assertEqual(await ws.receive_json(), {"type": "heard"})
            await ws.receive_json()  # the transcript
        self.server.stt.transcribe.assert_awaited_once_with(bytes(5 * 2048))

    async def test_unfinished_speech_is_listened_to_on(self):
        """As the satellite's (AD-116): « Mets la chanson de… » heard on until the name, transcribed at each end."""
        scores = [0.9] * 4 + [0.2] * 41 + [0.9] * 4 + [0.2] * 31
        self.server.stt.transcribe.side_effect = ["Mets la chanson de", "Mets la chanson de Asaf Avidan."]
        client = await self.client()
        with patch("web_ui.SpeechEnd", lambda: TestVADFrames.scored(scores)):
            ws = await client.ws_connect("/api/listen")
            for _ in range(80):
                await ws.send_bytes(bytes(FRAME_BYTES))
            messages = [await ws.receive_json() for _ in range(4)]
        self.assertEqual(messages[2], {"type": "transcript", "text": "Mets la chanson de Asaf Avidan."})
        ends = [len(c.args[0]) // FRAME_BYTES for c in self.server.stt.transcribe.await_args_list]
        self.assertEqual(ends, [35, 80])

    async def test_speech_too_quiet_for_the_vad_is_heard_amplified(self):
        """AD-138: Strasbourg's iPhone, « Je n'ai rien entendu » half the time; the recording described in the log,
        and speech too quiet for the VAD heard amplified, as the satellite's (AD-113), up to a phone's own level
        (AD-143). Not in a follow-up."""
        client = await self.client()
        with (
            patch("voice_server.quiet_speech", return_value=54) as quiet,
            self.assertLogs("web_ui", "WARNING") as logs,
        ):
            ws = await client.ws_connect("/api/listen")
            await ws.send_bytes(bytes(32000))  # a second
            await ws.send_str("end")
            messages = [await ws.receive_json() for _ in range(3)]
        self.assertEqual(quiet.call_args.args[1:], (APP_QUIET_LEVEL,))
        self.assertEqual([m["type"] for m in messages], ["heard", "transcript", "reply"])
        self.assertEqual(messages[1]["text"], "ferme les volets")
        self.assertIn("App recording: 1.0 s, first audio after 0.0 s, ended by the page, level 0, no speech", logs.output[0])
        with patch("voice_server.quiet_speech", return_value=54):
            ws = await client.ws_connect("/api/listen?follow_up=1")
            await ws.send_bytes(bytes(2048))
            await ws.send_str("end")
            self.assertEqual([await ws.receive_json() for _ in range(2)][1], {"type": "transcript", "text": ""})
        self.server.stt.transcribe.assert_awaited_once()

    async def test_a_microphone_that_sends_nothing_is_told(self):
        """AD-142: back from the background, Strasbourg's iPhone sent no audio at all; the page says so."""
        client = await self.client()
        with self.assertLogs("web_ui", "WARNING") as logs:
            ws = await client.ws_connect("/api/listen")
            await ws.send_str("no audio")
            await ws.receive_json()
        self.assertIn("App recording: 0.0 s, first audio after 0.0 s, ended by the page, no audio, level 0", logs.output[0])

    async def test_a_follow_up_nobody_spoke_in_ends_quietly(self):
        client = await self.client()
        ws = await client.ws_connect("/api/listen?follow_up=1")
        await ws.send_bytes(bytes(2048))  # silence
        await ws.send_str("end")
        messages = [await ws.receive_json() for _ in range(2)]
        self.assertEqual(messages, [{"type": "heard"}, {"type": "transcript", "text": ""}])
        self.server.stt.transcribe.assert_not_awaited()
        self.assertEqual(self.server.exchange_log.entries, [])

    async def test_a_follow_up_in_another_language_ends_quietly(self):
        """On 2026-11-04 a « Chut ! Chut ! » came out « She should be some team. » in a follow-up, and got an
        apology aloud: in another language than the conversation's, it is no request (AD-093)."""
        self.server.stt.transcribe.return_value = "She should be some team."
        self.server.process_with_llm = AsyncMock()
        client = await self.client()
        with patch("web_ui.SpeechEnd", FakeSpeech):
            ws = await client.ws_connect("/api/listen?follow_up=1&client=phone42")
            for _ in range(3):
                await ws.send_bytes(bytes(2048))
            messages = [await ws.receive_json() for _ in range(3)]
        self.assertEqual(messages[1:], [{"type": "heard"}, {"type": "transcript", "text": ""}])  # the page ends it
        self.server.process_with_llm.assert_not_awaited()
        entry = self.server.exchange_log.entries[-1]
        self.assertEqual((entry["input"], entry["response"]), ("She should be some team.", "[Autre langue]"))

    async def test_pages_of_other_sites_refused(self):
        client = await self.client()
        with self.assertRaises(aiohttp.WSServerHandshakeError) as refused:
            await client.ws_connect("/api/listen", headers={"Origin": "https://evil.example"})
        self.assertEqual(refused.exception.status, 403)
        host = f"http://{client.host}:{client.port}"
        await (await client.ws_connect("/api/listen", headers={"Origin": host})).close()

    async def test_tool_results_saying_nothing_was_done(self):
        from voice_server import _NOTHING_DONE

        for result in (
            "Appareil volets non trouvé",
            "Google Home ne répond pas (hors ligne)",
            "Plafonnier, Volet ne répondent pas (hors ligne)",
            "Rien n'a été fait : la demande ne dit pas dans quelle pièce. Demande laquelle.",
            "Rien n'a été fait : aucune enceinte dite",
            "Station Radio Truc inconnue",
            "Erreur: arguments illisibles",
        ):
            self.assertTrue(_NOTHING_DONE.search(result), result)
        for result in ("Volets chambre de Zoé en cours de fermeture", "Timer de 5 minutes lancé", "OK"):
            self.assertFalse(_NOTHING_DONE.search(result), result)

    async def test_a_goodbye_ends_the_conversation_at_the_next_request(self):
        conversation = self.server.site.conversation
        conversation.history, conversation.id, conversation.last_time = [{"role": "user"}], 42, 1e12
        self.server.new_request()
        await self.server.execute_function("end_conversation", {})
        self.assertEqual((conversation.id, conversation.last_time), (42, 0))  # its id kept for the log

    async def test_typed_request_without_spoken_reply(self):
        client = await self.client()
        reply = await (await client.post("/api/send", json={"text": "ferme les volets", "client": "<b>"})).json()
        self.assertEqual((reply["response"], reply["tts_url"]), ("C'est fait.", None))
        self.server.text_to_speech_file.assert_not_awaited()
        entry = self.server.exchange_log.entries[-1]
        self.assertEqual((entry["source"], entry["client"]), ("web", None))  # not an id a browser makes

    async def test_a_request_from_this_machine_is_a_test(self):
        """On 2026-11-08, a session setting up Paris's lights sent 13 requests through /api/send to see which light
        went out: the nightly review counted them as the family's typed requests, and they ran in the satellite's
        conversation (AD-100)."""
        server = self.server
        heard = {}

        async def process_with_llm(api, text, dry_run=False):
            heard["conversation"] = server.conversation
            server._last_tool_calls = []
            return "C'est fait."

        server.process_with_llm = process_with_llm
        client = await self.client(phone=False)
        await client.post("/api/send", json={"text": "éteins la lumière du balcon", "client": "claude-test"})
        self.assertIs(heard["conversation"], server.site.tests)
        self.assertEqual(server.exchange_log.entries[-1]["source"], "test")

    async def test_a_shortcut_runs_its_calls_again_without_the_model(self):
        """A shortcut said and sent again « Femme les volets… », as misheard; now it runs what was done (AD-065)."""
        server = self.server
        server.ha_client, server.calendar_client, server.spotify = make_client(), None, MagicMock()
        server.execute_function = AsyncMock(return_value="Volets Chambre Zoé en cours de fermeture")
        server.process_with_llm = AsyncMock()
        client = await self.client()
        calls = [{"function": "close_cover", "args": {"entity": "volets", "room": "Chambre Zoé"}}]
        label = "Fermer · volets · Chambre Zoé"
        body = {"calls": calls, "label": label, "client": "phone42"}
        reply = await (await client.post("/api/redo", json=body)).json()
        self.assertEqual(reply["response"], "Volets Chambre Zoé en cours de fermeture")
        server.execute_function.assert_awaited_once()
        self.assertEqual(server.execute_function.await_args.args[:2], ("close_cover", calls[0]["args"]))
        server.process_with_llm.assert_not_awaited()
        entry = server.exchange_log.entries[-1]
        self.assertEqual((entry["source"], entry["input"], entry["client"]), ("shortcut", label, "phone42"))
        self.assertTrue(entry["tool_calls"][0]["redo"])  # the page learns shortcuts from it
        # Reads need the model to put them into words; a made-up function runs nowhere
        current = {"function": "music_control", "args": {"action": "current"}}
        for bad in ([{"function": "get_weather", "args": {}}], [current], [{"function": "unlock", "args": {}}], []):
            response = await client.post("/api/redo", json={"calls": bad, "label": "x"})
            self.assertEqual(response.status, 400, bad)
        self.assertEqual(server.execute_function.await_count, 1)
        server.execute_function.return_value = "Appareil volets non trouvé"
        await client.post("/api/redo", json={"calls": calls, "label": label})
        self.assertTrue(server.exchange_log.entries[-1]["tool_calls"][0]["failed"])

    async def test_shortcuts_in_effect_by_the_devices_state(self):
        """The shutters open, whoever opened them, are not offered to open (AD-066)."""
        server = self.server
        server.ha_client, server.calendar_client = make_client(), None
        states = {eid: {"state": info["state"], "attributes": {}} for eid, info in FAKE_ENTITIES.items()}
        server.ha_client.get_entity_state = AsyncMock(side_effect=states.get)
        client = await self.client()

        def shortcut(function, **args):
            return [{"function": function, "args": args}]

        shortcuts = [
            shortcut("open_cover", entity="volets", room="Chambre Zoé"),  # open
            shortcut("close_cover", entity="volets", room="Chambre Zoé"),
            shortcut("close_cover", entity="volets", room="partout"),  # one of four closed
            shortcut("set_timer", duration_minutes=10),  # an event: offered every time
            "close_cover",
        ]
        with self.assertNoLogs("ha_client", level="INFO"):  # asked every few seconds
            reply = await (await client.post("/api/in-effect", json={"shortcuts": shortcuts})).json()
        self.assertEqual(reply["in_effect"], [True, False, False, False, False])
        read = [call.args[0] for call in server.ha_client.get_entity_state.await_args_list]
        self.assertEqual(sorted(read), sorted(set(read)))  # each device once

    async def test_a_move_in_effect_as_move_media_sees_it(self):
        """Spotify on the Sonos, France Inter on the Google Home: « passe le son sur la Sonos » moves nothing."""
        server = self.server
        sonos, google = ("ha", "media_player.sonos"), ("ha", "media_player.google_home")
        server.spotify = MagicMock(stream=MagicMock(listeners=1))
        server._spotify_at = (server.site, sonos)
        server.site.radio = (google, "France Inter", "http://inter")
        server._resolve_media_target = lambda room: sonos if room == "Sonos" else google
        state = AsyncMock(return_value={"state": "playing", "attributes": {"media_content_id": "http://inter"}})
        self.assertTrue(await server._call_in_effect("move_media", {"room": "Sonos"}, state))
        self.assertFalse(await server._call_in_effect("move_media", {"room": "Google Home"}, state))

    def test_device_states_in_effect(self):
        from voice_server import _device_in_effect

        for function, args, value, attributes, expected in (
            ("open_cover", {}, "open", {"current_position": 100}, True),
            ("open_cover", {}, "open", {"current_position": 40}, False),  # half open: « ouvre » still acts
            ("open_cover", {}, "opening", {}, True),
            ("close_cover", {}, "open", {}, False),
            ("set_cover_position", {"position": 50}, "open", {"current_position": 50}, True),
            ("turn_on", {"brightness": 50}, "on", {"brightness": 128}, True),
            ("turn_on", {"brightness": 50}, "on", {"brightness": 255}, False),
            ("turn_on", {}, "unavailable", {}, False),
            ("turn_off", {}, "standby", {}, True),  # a speaker
            ("set_temperature", {"temperature": "20"}, "heat", {"temperature": 20.0}, True),
            ("set_temperature", {"temperature": 20}, "off", {"temperature": 20.0}, False),  # off, it keeps its setpoint
            ("set_temperature", {"mode": "froid"}, "cool", {"temperature": 20.0}, True),
            ("set_temperature", {"mode": "froid", "temperature": 20}, "heat", {"temperature": 20.0}, False),
            ("lock", {}, "unlocked", {}, False),
        ):
            state = {"state": value, "attributes": attributes}
            self.assertEqual(_device_in_effect(function, args, state), expected, (function, args, value))

    async def test_exchanges_unchanged_answer_304(self):
        client = await self.client()
        first = await client.get("/api/exchanges")
        etag = first.headers["ETag"]
        self.assertEqual((await client.get("/api/exchanges", headers={"If-None-Match": etag})).status, 304)
        self.server.exchange_log.add("web", "x", "x", "y")
        self.assertEqual((await client.get("/api/exchanges", headers={"If-None-Match": etag})).status, 200)

    async def test_timers_shown_and_cancelled_by_id(self):
        client = await self.client()
        manager = self.server.site.timer_manager
        pasta = manager.start_timer(600, "pâtes", AsyncMock())
        manager.start_alarm("7:00", None, AsyncMock())
        state = await (await client.get("/api/state")).json()
        self.assertEqual([(t["name"], t["alarm"]) for t in state["timers"]], [("pâtes", None), (None, "07:00")])
        self.assertIsNone(state["music"])
        self.assertEqual((await client.post("/api/timers/cancel", json={"id": pasta.id})).status, 200)
        # An id it does not know: not the only timer left, as a spoken « annule le minuteur » would
        self.assertEqual((await client.post("/api/timers/cancel", json={"id": pasta.id})).status, 404)
        self.assertEqual(len(manager.get_timers()), 1)
        manager.cancel_all()


class TestModelsOnTheCPU(unittest.IsolatedAsyncioTestCase):
    """CUDA failing at load (the card full): the model on the CPU, said so, and CUDA tried again (AD-055)."""

    ERROR = "CUDA failure 100: no CUDA-capable device is detected"

    def build(self, gpu):
        if gpu:  # ONNX Runtime's Fail is no RuntimeError
            raise Exception(self.ERROR)
        return "on the CPU"

    @staticmethod
    def runs(model):
        pass

    @staticmethod
    def stale_error(model):
        raise Exception("CUDA error cudaErrorMemoryAllocation:out of memory")

    def test_load(self):
        import onnx_gpu

        with patch.object(onnx_gpu, "has_cuda", return_value=True):
            self.assertEqual(onnx_gpu.load(lambda gpu: gpu, self.runs, "STT"), True)
            with self.assertLogs("onnx_gpu", "ERROR") as logs:
                self.assertEqual(onnx_gpu.load(self.build, self.runs, "STT"), "on the CPU")
            self.assertIn(self.ERROR, logs.output[0])
            self.assertEqual(onnx_gpu.load(lambda gpu: gpu or "on the CPU", self.stale_error, "STT"), "on the CPU")
        with patch.object(onnx_gpu, "has_cuda", return_value=False), self.assertLogs("onnx_gpu", "ERROR") as logs:
            self.assertEqual(onnx_gpu.load(self.build, self.runs, "STT"), "on the CPU")  # the CPU build
        self.assertIn("no CUDA", logs.output[0])

    def test_retry(self):
        import onnx_gpu

        self.assertIsNone(onnx_gpu.retry(self.build, self.runs, "STT"))
        self.assertIsNone(onnx_gpu.retry(lambda gpu: gpu, self.stale_error, "STT"))
        self.assertTrue(onnx_gpu.retry(lambda gpu: gpu, self.runs, "STT"))

    async def test_tried_again_between_requests_until_back(self):
        server = make_server()
        server.stt = MagicMock(device="cpu")
        server._pipeline_running = True
        attempts = 0

        async def retry_gpu():
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                server.stt.device = "cuda"

        server.stt.retry_gpu = retry_gpu
        with patch("voice_server._GPU_RETRY_SECONDS", 0), patch("onnx_gpu.has_cuda", return_value=True):
            task = asyncio.create_task(server._back_to_gpu())
            await asyncio.sleep(0.05)
            self.assertEqual(attempts, 0)  # not during a request
            server._pipeline_running = False
            await asyncio.wait_for(task, 1)
        self.assertEqual(attempts, 2)

    async def test_health(self):
        server = make_server()
        server.llm_config = ("", "gemma4:12b-8k", "http://localhost:11434/v1/chat/completions")
        server.calendar_client = None
        server.sites[0].ha_client = make_client()
        server.stt = MagicMock(model=object(), device="cpu")
        server.tts = MagicMock(engine=object())
        app = web.Application()
        setup_routes(app, server)
        async with TestClient(TestServer(app)) as client:
            # The STT on the CPU, CUDA lost or the CPU build of onnxruntime
            response = await client.get("/health")
            body = await response.json()
            self.assertEqual((response.status, body["status"]), (200, "degraded"))
            self.assertEqual(body["components"]["stt"]["device"], "cpu")
            server.stt.device = "cuda"  # the TTS on the CPU, as always (AD-103)
            self.assertEqual((await (await client.get("/health")).json())["status"], "ok")
            self.assertEqual((body["timers"], body["next_timer"]), (0, None))
            # When the next one rings, which the nightly review holds a restart back for, the others saved (AD-127)
            server.new_request(None)
            for minutes in (60, 5):
                await server.execute_function("set_timer", {"duration_minutes": minutes})
            self.addCleanup(server.timer_manager.cancel_all)
            body = await (await client.get("/health")).json()
            self.assertEqual((body["timers"], body["next_timer"] // 60), (2, 4))


class TestModelKeptLoaded(unittest.IsolatedAsyncioTestCase):
    """After charras restarted, Ollama had no model until a request loaded it: 9.5 and 14.5 s of « Un petit
    instant. » (AD-101)."""

    async def test_ollama_has(self):
        loaded = [{"name": "gemma4:12b-8k", "model": "gemma4:12b-8k"}, {"name": "qwen:latest", "model": "qwen:latest"}]

        async def ps(request):
            return web.json_response({"models": loaded})

        app = web.Application()
        app.router.add_get("/api/ps", ps)
        async with TestServer(app) as ollama:
            url = str(ollama.make_url("/api/ps"))
            self.assertIs(await llm.ollama_has(url, "gemma4:12b-8k"), True)
            self.assertIs(await llm.ollama_has(url, "qwen"), True)  # Ollama's tag by default
            self.assertIs(await llm.ollama_has(url, "gemma4:12b"), False)
            loaded.clear()
            self.assertIs(await llm.ollama_has(url, "gemma4:12b-8k"), False)
            self.assertIsNone(await llm.ollama_has(str(ollama.make_url("/elsewhere")), "gemma4:12b-8k"))
        self.assertIsNone(await llm.ollama_has(url, "gemma4:12b-8k"))  # Ollama not started yet

    async def test_loaded_again_between_requests_once_gone(self):
        server = make_server()
        server._warm_up = AsyncMock()
        server._keep_llm_loaded = MagicMock()
        server._pipeline_running = True
        answers = iter([None, True, False])  # not answering, loaded, gone
        checked = asyncio.Event()

        async def ollama_has(url, model):
            self.assertEqual((url, model), ("http://localhost:11434/api/ps", "gemma4:12b-8k"))
            if (answer := next(answers, ...)) is ...:
                checked.set()
                await asyncio.Event().wait()
            return answer

        with (
            patch("voice_server._LLM_CHECK_SECONDS", 0),
            patch("voice_server.LLM_URL", "http://localhost:11434/v1/chat/completions"),
            patch("voice_server.LLM_MODEL", "gemma4:12b-8k"),
            patch("llm.ollama_has", ollama_has),
        ):
            task = asyncio.create_task(server._keep_llm_resident())
            await asyncio.sleep(0.05)
            self.assertFalse(checked.is_set())  # not during a request
            server._pipeline_running = False
            await asyncio.wait_for(checked.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        server._warm_up.assert_awaited_once()
        server._keep_llm_loaded.assert_called_once()

    async def test_not_for_a_cloud_model(self):
        server = make_server()
        with patch("voice_server.LLM_API_KEY", "sk-test"), patch("voice_server.LLM_MODEL", "gpt-5.4-nano"):
            await asyncio.wait_for(server._keep_llm_resident(), 1)


class TestNightlyTests(unittest.TestCase):
    """The nightly review's test step (AD-085): each turn's passes out of 3 against the nights before. Flagged when
    two are lost, or the last one; an unstable turn only once its fall has held two nights."""

    KEY = "AD-001 a case · a request"

    def flagged(self, *nights, unstable=()):
        """One turn's passes night after night (None: a night that did not run it): what compare flags it with."""
        *earlier, tonight = [{} if passes is None else {self.KEY: passes} for passes in nights]
        regressed, new = compare(earlier, tonight, set(unstable))
        self.assertEqual(new, {} if any(earlier) else tonight)
        return regressed.get(self.KEY)

    def test_two_lost_or_the_last_one(self):
        for nights in ((3, 1), (3, 0), (2, 0), (1, 0)):
            self.assertEqual(self.flagged(*nights), list(nights))
        for nights in ((3, 2), (2, 1), (0, 0), (1, 3), (3, 3)):
            self.assertIsNone(self.flagged(*nights), nights)

    def test_against_the_last_night_that_ran_it(self):
        self.assertEqual(self.flagged(3, None, 1), [3, 1])  # its file failed that night
        self.assertIsNone(self.flagged(3, 1, 1))  # flagged once, the night it fell

    def test_new_turn(self):
        self.assertIsNone(self.flagged(None, 0))
        self.assertIsNone(self.flagged(0))  # a first night: everything is new

    def test_unstable_after_two_nights(self):
        for unstable in ({"AD-001 a case"}, {self.KEY}):  # the case, or that turn
            self.assertIsNone(self.flagged(3, 1, unstable=unstable))
            self.assertIsNone(self.flagged(3, 1, 3, unstable=unstable))
            self.assertEqual(self.flagged(3, 1, 1, unstable=unstable), [3, 1, 1])
            self.assertEqual(self.flagged(2, 0, 0, unstable=unstable), [2, 0, 0])
            self.assertIsNone(self.flagged(3, 1, 1, 1, unstable=unstable))  # once
            self.assertIsNone(self.flagged(0, 0, 0, unstable=unstable))
        self.assertEqual(self.flagged(3, 1, unstable={"AD-001 another case"}), [3, 1])

    def test_unstable_names_a_case_or_a_turn(self):
        """A case renamed would lose its mark."""
        from test_hard_cases import CASES
        from test_scenarios import SCENARIOS

        cases = CASES + SCENARIOS
        names = {case[0] for case in cases} | {f"{case[0]} · {turn[0]}" for case in cases for turn in case[-1]}
        self.assertLessEqual(UNSTABLE, names)

    def test_scores_of_the_runs(self):
        """From the lines a test's -o option writes: each turn's passes, the model, its first failure."""
        turn = {"model": "gemma4:12b-8k", "case": "AD-001 a case", "text": "a request", "expect": "lock"}
        runs = [{**turn, "pass": True}, {**turn, "pass": False, "calls": [], "response": "Non"},
                {**turn, "pass": False, "error": "TimeoutError: timed out"},
                {**turn, "case": None, "scenario": "AD-002 a scenario", "pass": True}]
        scores, model, failures = scores_of(runs)
        self.assertEqual(scores, {self.KEY: 1, "AD-002 a scenario · a request": 1})
        self.assertEqual((model, failures), ("gemma4:12b-8k", {self.KEY: runs[1]}))

    def test_the_email_reads_a_failure_line_by_line(self):
        """Read on a phone: one line each, the calls' arguments as the model gave them, the reply cut on a word."""
        turn = {"expect": "lock", "calls": [["lock", {"entity": "Porte", "room": "Entrée"}, "Fait"]],
                "response": "mot " * 60}
        expected, calls, response = failure(turn)
        self.assertEqual((expected, calls), ("Attendu : lock", "Obtenu : lock(entity=Porte, room=Entrée)"))
        self.assertTrue(response.endswith("mot… »"), response)
        self.assertEqual(failure({"error": "TimeoutError"}), ["Erreur : TimeoutError"])

    def test_the_new_turns_in_a_line(self):
        """Their decisions, and only the turns not passed every run."""
        new = {"AD-106 the vacuum · Lance-le.": 3, "AD-106 the vacuum · Arrête-le.": 3, "AD-107 a room · Cuisine.": 3}
        self.assertEqual(new_turns(new), "**Nouveaux** : 3 tours (AD-106, AD-107), tous réussis 3 fois sur 3.")
        self.assertEqual(new_turns({**new, "AD-107 a room · Salon.": 1}),
                         "**Nouveaux** : 4 tours (AD-106, AD-107), 3 réussis 3 fois sur 3, sauf :\n\n"
                         "- AD-107 a room · Salon. : 1/3")

    def test_journal_without_dry_runs(self):
        """Their lines are not the family's: the server tags each, a traceback's too, and the next review's journal
        leaves them out."""
        from voice_server import _current_request, _LogFormat, _Request

        try:
            raise TimeoutError("timed out")
        except TimeoutError:
            record = logging.LogRecord("llm", logging.ERROR, "", 0, "LLM error", (), sys.exc_info())

        def lines(**request):
            _current_request.set(_Request(**request))
            return _LogFormat("%(levelname)s - %(message)s").format(record).split("\n")

        family, dry_runs, tests = (
            contextvars.copy_context().run(lines, **request) for request in ({}, {"dry_run": True}, {"test": True})
        )
        self.assertEqual((family[0], family[-1]), ("ERROR - LLM error", "TimeoutError: timed out"))
        self.assertEqual(dry_runs, [f"[dry run] {line}" for line in family])
        self.assertEqual(tests, [f"[test] {line}" for line in family])  # from this machine (AD-100)
        self.assertEqual([any(noise in line for noise in NOISE) for line in family], [False] * len(family))
        for test in (dry_runs, tests):
            self.assertEqual([any(noise in line for noise in NOISE) for line in test], [True] * len(test))

    def test_interactions_without_tests(self):
        """A development session's requests from this machine are not the family's (AD-100)."""
        with tempfile.TemporaryDirectory() as tmp:
            day = "2026-11-08"
            log = [{"timestamp": f"{day}T14:18:35+01:00", "source": "test", "input": "Éteins la lumière du balcon"},
                   {"timestamp": f"{day}T21:16:02+01:00", "source": "app", "input": "Éteins la terrasse"}]
            (Path(tmp) / "exchanges.json").write_text(json.dumps(log))
            self.assertEqual([entry["input"] for entry in interactions(day, Path(tmp))], ["Éteins la terrasse"])


class TestNightlyList(unittest.TestCase):
    """What the night puts in Ivan's list « À traiter » (AD-124): a proposal keeps its key from one night to the
    next, a regression stays while its turn is down, and a night that did not look at a part leaves it alone."""

    KEY = "AD-001 a case · a request"

    def setUp(self):
        self.calls = []

        def a_traiter(*args, data=None):
            self.calls.append((args, data))
            return ""

        patcher = patch.object(nightly, "a_traiter", side_effect=a_traiter)
        patcher.start()
        self.addCleanup(patcher.stop)

    def proposal(self, title, **more):
        return {"title": title, "facts": ["14:06 : un fait"], "cause": "La cause.", "leads": ["Une piste."],
                "brief": "Le détail.", **more}

    def synced(self, prefix):
        return [data for (args, data) in self.calls if args[:2] == ("synchro", prefix)]

    def test_a_proposal_taken_up_keeps_its_key(self):
        with tempfile.TemporaryDirectory() as out:
            proposals = [self.proposal("« Les volets du séjour » : un seul fermé", id="volets-du-sejour"),
                         self.proposal("Volets du séjour, encore", id="inventee"),
                         self.proposal("Volets du séjour, encore", id="inventee"), self.proposal("« ? »")]
            nightly.write_briefs("2026-12-06", Path(out), proposals, {"volets-du-sejour": {}})
            self.assertEqual([p["id"] for p in proposals],  # an id Claude made up is not taken
                             ["volets-du-sejour", "volets-du-sejour-encore", "volets-du-sejour-encore-2", "2026-12-06-4"])
            brief = Path(proposals[0]["fiche"])
            self.assertEqual(brief, Path(out) / "proposals/1-les-volets-du-sejour-un-seul-ferme.md")
            self.assertIn("Le détail.", brief.read_text())

    def test_proposals_opened_or_settled_one_by_one(self):
        """Never a synchro: the earlier proposals not given again tonight stay open."""
        review = {"proposals": [{**self.proposal("Reprise"), "id": "reprise", "fiche": "/f.md"}],
                  "resolved": [{"id": "reglee", "why": "fait par abc1234"}]}
        told = nightly.sync_proposals(review)
        self.assertEqual([args for args, _ in self.calls], [
            ("ouvrir", "voice-assistant/proposition/reprise", "--titre", "Reprise", "--detail",
             "La cause.\n- 14:06 : un fait\n\nPistes :\n- Une piste.", "--claude", "voice-assistant", "/f.md"),
            ("fermer", "voice-assistant/proposition/reglee", "--pourquoi", "la revue de nuit : fait par abc1234")])
        self.assertEqual(told["fermes"], review["resolved"])

    def test_still_down_until_back_up(self):
        held = {self.KEY: {"before": 3, "vu": "2026-12-05T02:40:00+00:00"},
                "AD-002 back · up": {"before": 3, "vu": "2026-12-05T02:40:00+00:00"},
                "AD-003 no longer · tested": {"before": 2, "vu": "2026-12-05T02:40:00+00:00"}}
        scores = {self.KEY: 0, "AD-002 back · up": 2, "AD-004 new · fall": 1}
        down = nightly.still_down(held, scores, {"AD-004 new · fall": [3, 1], self.KEY: [1, 0]}, "now")
        # Still down against the passes it first fell from, and seen since then
        self.assertEqual(down, {self.KEY: held[self.KEY], "AD-004 new · fall": {"before": 3, "vu": "now"}})

    def make_tested(self, ran, regressed, failures=None):
        tested = nightly.Tested(ran=ran, failures=failures or {})
        tested.night = {"commit": "fbd9ad0" * 6, "model": "gemma4:12b-8k", "regressed": regressed}
        return tested

    def test_a_night_without_review_leaves_the_proposals(self):
        with tempfile.TemporaryDirectory() as out:
            regressed = {"test_scenarios.py": {self.KEY: {"before": 3, "vu": "2026-12-07T02:36:00+00:00"}}}
            tested = self.make_tested({"test_scenarios.py": {self.KEY: 1}}, regressed,
                                      {self.KEY: {"expect": "lock", "calls": [], "response": "Non"}})
            with patch.object(nightly, "late", return_value=[]):
                nightly.sync_list("2026-12-06", Path(out), {}, None, nightly.Shipped(), tested, whole_night=True)
            # Not the proposals, nor the test that did not run
            self.assertEqual([args[:2] for args, _ in self.calls], [
                ("synchro", "voice-assistant/regression/test_scenarios"), ("synchro", "voice-assistant/nuit")])
            [subject] = self.synced("voice-assistant/regression/test_scenarios")[0]["sujets"]
            self.assertEqual(subject["cle"], nightly.key_of(self.KEY))
            self.assertEqual(subject["titre"], "Régression : AD-001 a case · « a request »")
            self.assertEqual(subject["detail"].splitlines(), [
                "3/3 → 1/3 passages, depuis les tests du 7/12", "Attendu : lock", "Obtenu : aucun appel",
                "Réponse : « Non »"])
            self.assertEqual(subject["vu"], "2026-12-07T02:36:00+00:00")
            self.assertEqual(self.synced("voice-assistant/nuit")[0]["sujets"], [])  # nothing went wrong
            told = json.loads((Path(out) / "a-traiter.json").read_text())
            self.assertEqual((told["voice-assistant/nuit"]["nom"], told["voice-assistant/nuit"]["attendu_h"]),
                             ("Assistant vocal", 28))

    def test_what_went_wrong_in_the_night(self):
        shipped = nightly.Shipped(["a" * 40 + " Fix it"], warning=True, notes=["⚠️ Pas poussé : conflit avec `main`."])
        tested = nightly.Tested(["Pas lancés : un modèle tourne sur le CPU."])
        subjects = nightly.night_subjects("2026-12-06", Path("/tmp/x"), "Claude n'a pas fini en 40 min.", shipped,
                                          tested, ["fbd9ad0 A commit"])
        by_key = {s["cle"]: s for s in subjects}
        self.assertEqual(set(by_key), {"revue", "corrections", "deploiement", "tests"})
        self.assertEqual(by_key["revue"]["titre"], "La revue de nuit du 6/12 a échoué")
        self.assertIn("- aaaaaaa Fix it", by_key["corrections"]["detail"])
        self.assertTrue(by_key["deploiement"]["detail"].endswith("- fbd9ad0 A commit"))
        self.assertEqual(by_key["tests"]["detail"], "Pas lancés : un modèle tourne sur le CPU.")
        self.assertEqual(nightly.night_subjects("2026-12-06", Path("/tmp/x"), None, nightly.Shipped(),
                                                self.make_tested({"t": {}}, {}), []), [])

    def test_keys_the_list_takes(self):
        """a-traiter's own pattern for a key's segment."""
        segment = re.compile(r"[a-z0-9][a-z0-9_-]*(?:\.[a-z0-9_-]+)*")
        for text in (self.KEY, "« »", "AD-084 the Sonos back online · Bah mets alors sur le Nest Hub Max."):
            self.assertRegex(nightly.key_of(text), segment)
        self.assertNotEqual(*(nightly.key_of(f"AD-084 the Sonos back online · {request}")
                              for request in ("Oui, vas-y.", "Oui, vas-y !")))


class TestCalendarAtStartup(unittest.IsolatedAsyncioTestCase):
    """Google slow to answer holds neither the satellite nor the web app: on 2026-10-20, a startup waited
    2 min 21 s for its token endpoint before serving anything."""

    async def test_startup_does_not_wait_for_google(self):
        import sys

        server = make_server({"ESP_HOST": "voice.local"})
        google = asyncio.Event()
        attempts = 0

        async def init_calendar_client():
            nonlocal attempts
            attempts += 1
            await google.wait()  # Google hangs
            return attempts > 1

        engines = {"stt": MagicMock(), "tts": MagicMock()}
        engines["stt"].ParakeetSTT.return_value.init = AsyncMock()
        engines["tts"].PhononTTS.return_value.init = AsyncMock()
        with (
            patch.dict(sys.modules, engines),
            patch("onnx_gpu.lost_cuda", return_value=False),
            patch.object(server, "init_ha_clients", AsyncMock()),
            patch.object(server, "_keep_ha_fresh", AsyncMock()),
            patch.object(server, "init_calendar_client", init_calendar_client),
            patch.object(server, "init_spotify", AsyncMock()),
            patch.object(server, "start_http_server", AsyncMock()) as start_http_server,
            patch.object(server, "_recover_media_target", MagicMock()),
            patch.object(server, "_restore_timers", MagicMock()),
            patch.object(server, "connect_to_device", AsyncMock()) as connect_to_device,
            patch("voice_server._HA_REFRESH_SECONDS", 0),
        ):
            await asyncio.wait_for(server.start(), 1)
            start_http_server.assert_awaited_once()
            connect_to_device.assert_awaited_once_with(server.sites[0])
            await asyncio.sleep(0)
            self.assertEqual(attempts, 1)  # tried at once, in the background
            google.set()
            await asyncio.wait_for(*server._calendar_tasks, 1)
        self.assertEqual(attempts, 2)  # and again until it answers


class TestNamedWhole(unittest.TestCase):
    """A device's whole name that begins with a kind's word (« Volet Cuisine Évier ») is that device."""

    def setUp(self):
        self.client = make_client()

        def add(eid, name, area):
            self.client.areas[area] = area
            self.client.entities[eid] = {"friendly_name": name, "domain": eid.split(".")[0], "state": "off",
                                         "attributes": {}, "area_id": area, "area_name": area}  # fmt: skip

        add("cover.sink", "Volet Cuisine Évier", "Cuisine")
        add("cover.hob", "Volet Cuisine Plaques", "Cuisine")
        add("switch.bedside", "Lampe de chevet Ivan", "Chambre parents")

    def test_without_a_room(self):
        self.assertEqual(self.client.resolve_all_entities("Volet Cuisine Évier", None, ["cover"]), ["cover.sink"])
        self.assertEqual(
            self.client.resolve_all_entities("Lampe de chevet Ivan", None, ["light", "switch"]), ["switch.bedside"]
        )

    def test_a_kind_and_its_room_still_are(self):
        found = self.client.resolve_all_entities("les volets de la cuisine", None, ["cover"])
        self.assertEqual(set(found), {"cover.sink", "cover.hob"})


class TestConnectWithoutStates(unittest.IsolatedAsyncioTestCase):
    async def test_a_home_assistant_that_gives_no_states_is_not_connected(self):
        """Starting, it answers before its states do: a reload took it, every device « non trouvé » for 5 min."""
        from aiohttp.test_utils import TestServer

        app = web.Application()
        app.router.add_get("/api/", lambda _: asyncio.sleep(0, web.json_response({"message": "API running."})))
        app.router.add_get("/api/config", lambda _: asyncio.sleep(0, web.json_response({})))
        app.router.add_get("/api/states", lambda _: asyncio.sleep(0, web.Response(status=500)))
        async with TestServer(app) as server:
            client = HAClient(str(server.make_url("")).rstrip("/"), "token", "", {})
            self.assertFalse(await client.connect())
            await client.close()


class TestReviewCollect(unittest.TestCase):
    def test_in_the_order_said(self):
        with tempfile.TemporaryDirectory() as tmp:
            day = Path(tmp) / "recordings" / "2026-12-06"
            day.mkdir(parents=True)
            (day / "220000_000.json").write_text('{"transcript": "late"}')
            (Path(tmp) / "exchanges.json").write_text(
                '[{"timestamp": "2026-12-06T08:00:00+01:00", "transcript": "early"}]'
            )
            self.assertEqual([e["transcript"] for e in interactions("2026-12-06", Path(tmp))], ["early", "late"])

    def test_the_journal_of_the_family_s_day(self):
        """charras is on UTC: each night missed the requests between midnight and one."""
        from review.collect import journal

        with patch("review.collect.subprocess.run", return_value=MagicMock(stdout="a line\n")) as run:
            journal("2026-12-06", {""})
        self.assertEqual(run.call_args.kwargs["env"]["TZ"], "Europe/Paris")

    def test_whisper_failing_keeps_the_review_and_no_voice(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "audio").mkdir()
            (out / "audio" / "080000_000.wav").touch()
            (out / "interactions.json").write_text("[]")
            failed = nightly.subprocess.TimeoutExpired("transcrire", 1800)
            with patch.object(nightly, "run", side_effect=[None, failed]), patch.dict(os.environ, {"USER": "x"}):
                self.assertEqual(nightly.collect("2026-12-06", out), [])
            self.assertFalse((out / "audio").exists())


class TestWeather(unittest.IsolatedAsyncioTestCase):
    async def test_the_network_down_is_no_unknown_town(self):
        from weather import get_weather

        with patch("weather.aiohttp.ClientSession.get", side_effect=OSError("unreachable")):
            self.assertIn("API météo indisponible", await get_weather("Paris"))
        with patch("weather._geocode", AsyncMock(return_value=None)):
            self.assertIn("Ville Nulle introuvable", await get_weather("Nulle"))


if __name__ == "__main__":
    unittest.main()
