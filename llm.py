"""LLM integration — chat completion, tool calling."""

import logging
import os
import re
import time
from typing import Optional

import aiohttp

from ha_client import VACUUM_ACTIONS, fold
from vacuum_schedules import SCHEDULE_ACTIONS

logger = logging.getLogger(__name__)

# Reasoning budget for thinking-capable models. Empty = leave the field out.
# Local models default to "none" (see chat_completion); cloud APIs validate this
# field strictly, so there it is only sent when explicitly configured.
REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "")

# Claims of having carried something out, or of being about to, matched on
# accent-stripped lowercase. Deliberately about what the model does: a state report
# ("le volet est fermé") must not match. Every verb also takes its re- form (« je
# rouvre », « j'ai refermé », « je relance »), and a promise counts (« je vais
# essayer de le rouvrir »): a retry after « ça n'a pas marché » is where the
# model answered with no call at all (AD-078). A check is a call too, done or
# promised: « je vais vérifier son état », « j'ai vérifié », and nothing read (AD-082).
# The calendar's verbs too: « je vais le supprimer de l'agenda », and nothing deleted (AD-133).
_DONE = (
    "ouvert|ferm|allum|eteint|regl|lanc|programm|activ|desactiv|mis|baiss|mont(?!r)|verrouill|arm|desarm|renvoy"
    "|supprim|retir|effac|enlev|ajout|annul|dessin"
    # Stopped, moved, changed too (AD-147): « j'ai arrêté la radio », « j'ai déplacé le rendez-vous »
    "|deplac|decal|report|transfer|augment|diminu|deverrouill|envoy"
)
_PRESENT = (
    "deplace|decale|reporte|transfere|augmente|diminue|deverrouille|"
    "ferme|ouvre|allume|eteins|regle|lance|programme|mets|baisse|monte|verrouille|verifie|regarde|controle|renvoie"
    "|supprime|retire|efface|enleve|ajoute|annule|dessine"
)
_LOOK = "verifier|regarder|controler"
_INFINITIVE = (
    "deplacer|decaler|reporter|transferer|augmenter|diminuer|deverrouiller|envoyer|"
    "ouvrir|fermer|allumer|eteindre|regler|lancer|programmer|mettre|baisser|monter|verrouiller|activer|desactiver"
    "|armer|desarmer|renvoyer|supprimer|retirer|effacer|enlever|ajouter|annuler|dessiner"
)
# Verbs that also say something else (« j'arrête mes blagues », « j'ai changé d'avis », « je coupe court », « je reprends
# le vouvoiement ») count only with what this server changes as their object, or a pronoun for it (AD-147)
_THING = (
    r"(?:de |la lecture de )?(?:le |la |les |l'|ton |ta |tes |votre |vos |ce |cet |cette |un |une |tout )+(?:petite? )?(?:"
    r"son|musique|radio|lecture|volume|chanson|morceau|playlist|diaporama|enceinte|station|lumiere|lampe|spot|plafonnier|prise"
    r"|volet|store|chauffage|clim|radiateur|temperature|consigne|thermostat|mode|ventilateur|tele|aspirateur|robot|alarme"
    r"|minuteur|compte a rebours|reveil|rappel|programmation|rendez-vous|rdv|evenement|cours\b|heure|horaire|date|lieu"
    r"|titre|adresse|duree)"
)
_OF_THINGS = "arrete|coupe|stoppe|change|modifie|avance|repris|reduit|interrompu|suspendu"
_THINGS_NOW = "arrete|coupe|stoppe|change|modifie|avance|reprends|reduis|interromps|suspends"
_THINGS_TO_COME = "arreter|couper|stopper|changer|modifier|avancer|reprendre|reduire|interrompre|suspendre"
_ITS = r"(?:le |la |les |l')"
# « J'ai », « j'ai bien », « je l'ai », « je t'ai »; « je l'ai déjà éteinte » tells of before
_HAVE = r"\b(?:j'ai|je (?:te |vous )?(?:l'|les |t'|vous )ai) (?:(?:bien|aussi|donc|encore|egalement|tout) )*"
# What is to come: « je vais le rouvrir », any promised attempt (« je vais essayer de forcer l'ouverture »)
_PROMISE = (
    rf"\bje vais (?:(?:essayer|tenter) (?:de |d'))?(?:(?:le|la|les|lui|leur|te|vous) |l')?(?:re|r)?(?:{_INFINITIVE}|{_LOOK})\b|"
    rf"\bje vais (?:{_ITS}(?:{_THINGS_TO_COME})\b|(?:{_THINGS_TO_COME}) {_THING})|"
    r"\bje vais (?:(?:essayer|tenter) d|reessayer\b)|\bje (?:re)?essaie\b"
)
_ACTION_PROMISE = re.compile(_PROMISE)
# Something changed, not looked at: what a read does not back
_ACTION_DONE = re.compile(
    rf"c'est fait|{_HAVE}(?:re|r)?(?:{_DONE})|{_HAVE}(?:{_OF_THINGS}) {_THING}|"
    rf"\bje (?:te |vous )?(?:l'|les )ai (?:bien )?(?:{_OF_THINGS})e?s?\b|"
    # « Je viens de l'éteindre », « je viens d'arrêter la radio »
    rf"\bje viens (?:de |d')(?:{_ITS}(?:{_THINGS_TO_COME})\b|(?:{_THINGS_TO_COME}) {_THING}|{_ITS}?(?:re|r)?(?:{_INFINITIVE})\b)"
)
_ACTION_COMING = re.compile(
    r"c'est entendu|voila|je m'en occupe|"
    rf"{_HAVE}(?:re|r)?(?:verifi|regard|control)|\bje viens de {_ITS}?(?:{_LOOK})\b|"
    # « j'ajoute », « je l'ajoute à votre agenda » too, and nothing added (AD-133)
    # « Je ne suis pas sûr de ce que tu souhaites que je lance » asks, and was « je n'ai pas réussi » (AD-147)
    rf"(?<!que )(?:\bje |\bj')(?:(?:le|la|les|lui|leur|te|vous) |l')?(?:re|r)?(?:{_PRESENT})\b|"
    rf"(?<!que )\b(?:je |j')(?:{_ITS}(?:{_THINGS_NOW})\b|(?:{_THINGS_NOW}) {_THING})|"
    rf"{_PROMISE}|"
    # An order named as a noun (« je viens de renvoyer l'ordre »): the model rephrases its retries.
    r"\bje (?:viens de |viens d'|vais )?\w+ (?:l'ouverture|la fermeture|l'ordre|la commande)\b|"
    # The sound moved, whatever the verb: « je laisse le son sur la Sonos de la cuisine », the music
    # on the Nest Hub (2026-10-26). By its object, as « laisser » and « passer » say other things
    r"\b(?:je |j'ai |j')(?:vais |bien )?\w+ (?:le son|la musique|la radio) sur\b"
)
# « C'est noté, je te le rappelle demain matin », and no reminder made (AD-139). « Je te rappelle que… » tells
_REMINDER_CLAIM = re.compile(r"\bje (?:(?:te|vous|le|la|les) )*rappelle(?:rai)?\b(?! qu)")
# About what was just done, which a pronoun or « quoi » means; « tu as éteint la lumière du salon ? » may name another
_ASKS_WHAT_WAS_DONE = re.compile(
    r"\bqu(?:'est-ce que|e|oi)\b.*\b(?:tu|vous) (?:as|avez)\b|\bqu'(?:as-tu|avez-vous)\b|"
    r"\b(?:tu as|t'as|as-tu|vous avez|avez-vous) \w+ quoi\b|"
    r"\b(?:tu (?:l'|les )as|(?:l'|les )as-tu|vous (?:l'|les )avez|c'est (?:bien )?fait)\b[^.!]*\?"
)
_NOT_SO = re.compile(r"\b(?:pas|toujours|jamais|rien)\b")
_ASKS_WHEN = re.compile(r"\b(?:heure|quand|jour|moment)\b[^.!?]*\?")


def claims_completed_action(text: str) -> bool:
    """Whether a reply asserts an action, or a device read, was carried out or is about to be.

    Only meaningful when the model called no function at all — in that case the
    claim is false by construction, since nothing was executed. Questions are left
    out: « souhaitez-vous que je lance de la musique ? » offers an action, and
    challenging it once pushed the model into playing music nobody asked for. A reminder that asks when
    (« je te rappelle d'appeler le plombier. À quelle heure ? ») claims nothing: challenged, the model gave
    « Désolé, je n'ai pas réussi » or a reminder at an hour of its own (AD-139).
    """
    said = _asserted(text)
    reminds = _REMINDER_CLAIM.search(said) and not _ASKS_WHEN.search(fold(text))
    return bool(_ACTION_DONE.search(said) or _ACTION_COMING.search(said) or reminds)


def _asserted(text: str) -> str:
    """A reply folded, its questions left out."""
    return re.sub(r"[^.!?]*\?", "", fold(text or "").replace("’", "'"))


def claims_change(text: str) -> bool:
    """Whether a reply says something was changed. After calls that only read, nothing was: the calendar read, two
    lessons found, « c'est fait, j'ai annulé les deux cours de piano », and neither deleted (AD-133)."""
    return bool(_ACTION_DONE.search(_asserted(text)))


def tells_what_was_done(request: str, reply: str) -> bool:
    """Whether a reply only tells what was done before, as it was asked: « qu'est-ce que tu as fait ? », « j'ai modifié
    ton rendez-vous », true of an earlier turn (AD-147). « T'as pas éteint ! » asks for it to be done."""
    asked = _ASKS_WHAT_WAS_DONE.search(request := fold(request or "").replace("’", "'")) and not _NOT_SO.search(request)
    return bool(asked and not _ACTION_COMING.search(_asserted(reply)))


def promises_action(text: str) -> bool:
    """Whether a reply says an action is about to be done or tried. A turn ends with its reply: after a call that
    failed, nothing keeps that promise (« je vais essayer de le retirer de votre agenda tout de suite », AD-133)."""
    return bool(_ACTION_PROMISE.search(_asserted(text)))


def without_promises(text: str) -> str:
    """A reply without the sentences that promise an action."""
    return " ".join(s for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if not promises_action(s))


# Each mode of arm_alarm (ha_client.ALARM_MODES) as a request says it; « partielle » is Somfy's night mode (AD-083)
_ALARM_MODE_WORDS = {
    "absence": "toute la maison, quand personne n'y est (« active l'alarme », « alarme totale »)",
    "nuit": "pendant qu'on dort (« mode nuit », « alarme partielle »)",
    "présence": "partielle, quand on est à la maison",
    "vacances": "pour une longue absence",
}


def get_tool_definitions(
    ha_client,
    calendar_client=None,
    music=False,
    homes=(),
    locks=False,
    heating=(),
    climate_modes=(),
    alarm=(),
    vacuum=False,
    vacuum_rooms=(),
    vacuum_schedules=False,
    building_door=False,
    photos=False,
    drawings=False,
) -> list:
    """Return LLM tool definitions. `homes`: the homes' names, which the door, heating, alarm and vacuum tools,
    get_state and get_sensor may name when there are several (AD-068, AD-071, AD-083, AD-106); `locks`: whether
    some home has a lock; `heating`: the modes of the homes' heating, if some home's can be set (AD-071);
    `climate_modes`: the modes of this home's air conditioners, if it has some (AD-130); `alarm`: the modes the homes'
    alarms can be armed in, if some home has one (AD-083); `vacuum`: whether some home has a robot vacuum (AD-106);
    `vacuum_rooms`: the rooms it knows, if it can clean some only (AD-107);
    `vacuum_schedules`: whether its weekly schedules can be changed from here (AD-108); `building_door`: whether
    some home has a building's street door to open (AD-111); `photos`: whether the family's photos are (AD-112);
    `drawings`: whether pictures can be made up here (AD-145)."""
    # An action for later (AD-135): said in full by turn_on, referred to by the others (AD-115). Not on play_radio, a
    # radio for later being rare and the prompt near its 8K
    when = "Seulement si l'action est pour plus tard : « dans 10 min », « à 19:00 »"
    later = {"later": {"type": "string", "description": when}}
    later_too = {"later": {"type": "string", "description": "Comme pour turn_on"}}

    # Weather is always available (no HA dependency)
    weather_tool = {
        "name": "get_weather",
        "description": "Obtenir la météo actuelle et les prévisions. Par défaut: à la maison.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "Ville (ex: Paris, Angoulême, Lyon). À omettre pour la maison",
                },
            },
            "required": [],
        },
    }

    # Shops and places from OpenStreetMap, always available too. Without it, « est-ce que l'Altermundi
    # de la rue du Commerce est ouvert le dimanche ? » got « je ne peux pas vérifier les horaires »
    # (2026-10-11)
    place_tool = {
        "name": "find_place",
        "description": (
            "Chercher un commerce ou un lieu (magasin, pharmacie, boulangerie, restaurant, musée, "
            "piscine, poste…), les plus proches de la maison d'abord : adresse, horaires de la semaine, "
            "ouvert ou fermé maintenant, téléphone. Ex : « est-ce que l'Altermundi de la rue du Commerce "
            "est ouvert le dimanche ? », « jusqu'à quelle heure la pharmacie est ouverte ? », "
            "« le Monoprix ouvre à quelle heure demain ? »"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Nom ou type du lieu, avec la rue ou la ville si elles sont dites "
                        "(ex : « Altermundi rue du Commerce », « pharmacie », « Monoprix », « Leclerc Angoulême »)"
                    ),
                },
            },
            "required": ["query"],
        },
    }

    # Timer tools are always available (no HA dependency)
    timer_tools = [
        {
            "name": "set_timer",
            # « rappelle-moi dans 20 minutes de… » became an event, 10 times of 10, once events took reminders (AD-126).
            # « Il ne fait que sonner : une action pour plus tard, c'est son outil avec later » made « mets de l'opéra
            # sur la Sonos » a radio, 10 of 10 (AD-135): `later` on turn_on is enough
            "description": "Mettre un minuteur (ex: 5 minutes, 1 heure 30), aussi « rappelle-moi dans 20 minutes »",
            "parameters": {
                "type": "object",
                "properties": {
                    "duration_minutes": {
                        "type": "number",
                        "description": "Durée en minutes (ex: 5, 1.5, 90)",
                    },
                    "label": {
                        "type": "string",
                        "description": "Nom optionnel du timer (ex: pâtes, lessive)",
                    },
                },
                "required": ["duration_minutes"],
            },
        },
        {
            "name": "set_alarm",
            # Within a day: « dimanche à 10h », said on a Friday, rang on Saturday (2026-12-11, AD-126)
            "description": "Mettre une alarme ou un réveil à une heure précise, dans les prochaines 24 heures",
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Heure au format HH:MM (ex: 07:00, 14:30)",
                    },
                    "label": {
                        "type": "string",
                        "description": "Nom optionnel (ex: réveil, sieste)",
                    },
                },
                "required": ["time"],
            },
        },
        {
            "name": "cancel_timer",
            # « supprime les rappels » made one call per round, each cancelling one of six (2026-12-11, AD-126)
            "description": "Annuler un minuteur ou une alarme en cours. Plusieurs (« annule les rappels ») : all=true",
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {
                        "type": "string",
                        "description": "Nom du timer à annuler",
                    },
                    "time": {"type": "string", "description": "Heure de l'alarme, HH:MM, si dite"},
                    "all": {"type": "boolean"},
                },
                "required": [],
            },
        },
    ]

    # Calendar tools (standalone, no HA dependency)
    calendar_tools = []
    if calendar_client:
        # Its address is looked up by the server (AD-072)
        location_param = {
            "type": "string",
            "description": "Lieu, s'il est dit : son nom ou son adresse, tels que dits (ex: Le Récepteur, 3 rue Cler)",
        }
        calendar_tools = [
            {
                "name": "query_calendar",
                "description": (
                    "Consulter l'agenda : rendez-vous, trajets en train ou en avion réservés, vacances ; l'heure "
                    "d'un départ ou d'une arrivée (« on arrive à quelle heure samedi ? »). "
                    "Chercher des événements par date ou mot-clé. "
                    "Dès que la demande couvre une période (« cette semaine », « ce week-end », "
                    "« en août », « dans les prochains jours »), renseigne OBLIGATOIREMENT end_date : "
                    "sans elle la recherche ne couvre que la seule journée start_date."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start_date": {
                            "type": "string",
                            "description": "Date de début au format AAAA-MM-JJ (ex: 2026-03-24)",
                        },
                        "end_date": {
                            "type": "string",
                            "description": (
                                "Date de fin au format AAAA-MM-JJ, incluse. Obligatoire pour toute "
                                "période. Ex. « cette semaine » = aujourd'hui → dimanche qui suit ; "
                                "« ce week-end » = samedi → dimanche. Par défaut : start_date seule."
                            ),
                        },
                        "search": {
                            "type": "string",
                            "description": "Texte à chercher dans les titres (ex: dentiste, école)",
                        },
                    },
                    "required": ["start_date"],
                },
            },
            {
                "name": "create_event",
                # « rajoute sur ce rendez-vous qu'il a lieu au… » made a second event (2026-10-19, AD-072). A
                # reminder was six alarms named « Rappel », which said nothing of it (2026-12-11, AD-126). Called
                # for a remark too, whatever is written here: the server refuses that call (AD-133). « Un rappel
                # pour demain matin » had its hour asked three times over: a moment has one (2026-12-16, AD-139)
                "description": (
                    "Ajouter un nouvel événement à l'agenda. Jamais pour changer un événement déjà dans "
                    "l'agenda : c'est update_event. Aussi pour un rappel à une heure ou un jour (« rappelle-moi "
                    "demain à 10h que… », « un rappel demain matin ») : un appel par date et heure. L'heure "
                    "d'un rappel ne se demande jamais : seulement de quoi, si ce n'est pas dit."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": "Titre de l'événement (ex: Dentiste, Réunion école)",
                        },
                        "start_datetime": {
                            "type": "string",
                            "description": (
                                "Date et heure au format AAAA-MM-JJ HH:MM (ex: 2026-03-25 14:00). Rappel sans heure "
                                "dite : le moment dit à sa place (« 2026-03-25 matin », « 2026-03-25 soir », midi, "
                                "après-midi), « week-end » pour « ce week-end », ou la date seule"
                            ),
                        },
                        "duration_minutes": {
                            "type": "integer",
                            "description": "Durée en minutes. Par défaut: 60",
                        },
                        "reminder": {
                            "type": "boolean",
                            "description": "true pour un rappel (« rappelle-moi de… »), pas pour un rendez-vous",
                        },
                        "location": location_param,
                    },
                    "required": ["title", "start_datetime"],
                },
            },
            {
                "name": "update_event",
                "description": (
                    "Modifier un événement déjà dans l'agenda : son lieu, son heure, sa durée ou son titre "
                    "(« ajoute l'adresse », « il a lieu au… », « décale-le à 14h », « le dentiste de jeudi "
                    "dure deux heures »)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "event": {
                            "type": "string",
                            "description": "Titre de l'événement à modifier, tel quel (ex: Déjeuner avec Paul)",
                        },
                        "date": {
                            "type": "string",
                            "description": "Sa date au format AAAA-MM-JJ, avant modification",
                        },
                        "location": location_param,
                        "start_datetime": {
                            "type": "string",
                            "description": (
                                "Nouvelles date et heure AAAA-MM-JJ HH:MM, ou le moment dit (« 2026-03-25 soir »), "
                                "seulement s'il est déplacé"
                            ),
                        },
                        "duration_minutes": {
                            "type": "integer",
                            "description": "Nouvelle durée en minutes, seulement si elle change",
                        },
                        "title": {"type": "string", "description": "Nouveau titre, seulement s'il est renommé"},
                    },
                    "required": ["event", "date"],
                },
            },
            {
                # A tool of its own, not a flag of update_event: a change can then never delete (AD-133)
                "name": "delete_event",
                "description": (
                    "Supprimer un événement de l'agenda, quand on le demande (« supprime-le », « annule le "
                    "dentiste de jeudi », « enlève ce rendez-vous »). Si plusieurs peuvent être celui-là, "
                    "demande lequel."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "event": {"type": "string", "description": "Titre de l'événement à supprimer, tel quel"},
                        "date": {"type": "string", "description": "Sa date au format AAAA-MM-JJ"},
                    },
                    "required": ["event", "date"],
                },
            },
        ]

    # Media tools: work without HA (default to the current ESP speaker).
    # With HA, the `room` parameter can route to other media_players. Said in full once, by the first of them;
    # the others refer to it: each repeat cost ~50 tokens of a prompt near the model's 8K (AD-115)
    media_room_param = {"type": "string", "description": "Enceinte ou pièce telle que dite, comme pour play_radio"}
    media_tools = [
        {
            "name": "play_radio",
            "description": (
                "Lancer une radio en direct (ex: « mets France Inter », « joue FIP »). "
                "Stations disponibles: France Inter, France Info, France Culture, "
                "France Musique, ici Paris (ex-France Bleu), FIP, Mouv', RTL, Europe 1, RMC, "
                "NRJ, Skyrock, Nostalgie, Chérie FM, Rire et Chansons, "
                "TSF Jazz, Radio Classique, RFI, Musiq3. "
                "Webradios de Radio France : France Musique Classique Easy, Classique Plus, Classique Love, La Baroque, "
                "La Jazz, La Contemporaine, Piano Zen, Ocora, France Musique Opéra, France Musique Concerts, "
                "France Musique Films ; "
                "de Musiq3 (RTBF) : Musiq3 Baroque, Musiq3 Jazz, Musiq3 Top du Classique."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "station": {
                        "type": "string",
                        "description": "Nom de la station, tel que dit (ex: france inter, fip, classic izzy)",
                    },
                    "room": {
                        "type": "string",
                        "description": (
                            "Pièce ou enceinte où jouer le média, telle que dite (ex: « salon », « Google Home »), "
                            "parmi les « médias » de la liste des appareils. À omettre pour l'enceinte de l'appareil "
                            "vocal (« ici », ou aucune pièce dite)."
                        ),
                    },
                },
                "required": ["station"],
            },
        },
        {
            "name": "move_media",
            "description": (
                "Passer le son en cours, radio ou musique, sur une autre enceinte, sans changer ce qui "
                "joue ; l'ancienne s'arrête (ex: « passe le son sur la Sonos », « mets la radio dans le "
                "salon plutôt », « transfère sur la Google Home »)."
            ),
            "parameters": {
                "type": "object",
                "properties": {"room": {"type": "string", "description": "Enceinte ou pièce où passer le son"}},
                "required": ["room"],
            },
        },
        {
            "name": "stop_media",
            "description": "Arrêter la lecture (radio, musique) en cours",
            "parameters": {
                "type": "object",
                "properties": {"room": media_room_param, **later_too},
                "required": [],
            },
        },
        {
            "name": "set_volume",
            "description": (
                "Régler le volume à un niveau précis. "
                "Utiliser uniquement quand l'utilisateur donne un pourcentage "
                "ou un niveau (ex: « mets le son à 40 », « volume à 70 »)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {
                        "type": "integer",
                        "description": "Niveau du volume de 0 à 100",
                    },
                    "room": media_room_param,
                },
                "required": ["level"],
            },
        },
        {
            "name": "change_volume",
            "description": (
                "Augmenter ou baisser le volume d'un cran. "
                "À utiliser pour « plus fort », « moins fort », « monte le son », "
                "« baisse le son »."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["up", "down"],
                        "description": "« up » pour plus fort, « down » pour moins fort",
                    },
                    "room": media_room_param,
                },
                "required": ["direction"],
            },
        },
    ]

    if music:
        media_tools += [
            {
                "name": "play_music",
                # « de l'opéra »: once `later` was offered, « mets de l'opéra sur la Sonos » became France Musique Opéra
                # 0 to 5 times of 10, against 9 on main (AD-135); with it, 10 of 10
                "description": (
                    "Mettre de la musique sur Spotify : un artiste, un titre, un album, une "
                    "playlist, un genre ou une ambiance (ex: « mets du Daft Punk », « joue "
                    "Get Lucky », « mets ma playlist du matin », « mets du jazz », « de l'opéra »). "
                    "Pas pour les radios en direct (play_radio)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Ce qu'il faut chercher, tel que dit (ex: « Daft Punk », "
                                "« Get Lucky Daft Punk », « du matin », « jazz »)"
                            ),
                        },
                        "kind": {
                            "type": "string",
                            "enum": ["artist", "track", "album", "playlist", "liked"],
                            "description": (
                                "artist pour un artiste ou groupe, track pour un titre, album, "
                                "playlist pour une playlist, un genre ou une ambiance, "
                                "liked pour les titres likés / favoris"
                            ),
                        },
                        "shuffle": {
                            "type": "boolean",
                            "description": "Lecture aléatoire, si demandée",
                        },
                        "room": media_room_param,
                    },
                    "required": ["query", "kind"],
                },
            },
            {
                "name": "music_control",
                "description": (
                    "Piloter la musique Spotify : pause, reprendre (avec room, sur cette enceinte), titre "
                    "suivant ou précédent, ou savoir ce qui joue (« c'est quoi cette chanson ? »). "
                    "Pour passer la musique qui joue sur une autre enceinte : move_media."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["pause", "resume", "next", "previous", "current"],
                        },
                        "room": media_room_param,
                    },
                    "required": ["action"],
                },
            },
        ]

    # Shown in the web app that asks, else cast to a screen (a Nest Hub): offered without one (AD-069)
    image_tool = {
        "name": "show_image",
        "description": (
            "Montrer une image : une photo de quelque chose ou de quelqu'un "
            "(ex: « montre-moi la tour Eiffel », « à quoi ressemble un okapi ? », "
            "« montre-moi un chat roux »). Pour une autre image du même sujet "
            "(« une autre »), rappeler avec la même requête."
            + (" « Des photos de … », nos photos : show_photos." if photos else "")
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    # The name alone finds the Wikipedia article and its picture; with the
                    # request's description around it (« La Joconde au Louvre », « l'Everest,
                    # la plus haute montagne du monde »), the photo search showed a Monet, or nothing
                    "type": "string",
                    "description": (
                        "Le nom de ce qu'il faut montrer, seul, comme le titre de son article "
                        "Wikipédia : « tour Eiffel », « okapi », « Burj Khalifa » (pas « Burj "
                        "Khalifa, le plus haut bâtiment du monde »). Une demande qui désigne une chose "
                        "précise sans la nommer (un superlatif : « le plus haut bâtiment du monde », "
                        "« le plus grand lac ») prend le nom de cette chose (« Burj Khalifa », "
                        "« mer Caspienne ») ; si plusieurs conviennent, en choisir une et la nommer "
                        "dans la réponse. "
                        "Un mot de plus si le nom seul désigne autre chose (« Mercure planète »). "
                        "Sans nom propre, quelques mots (« chat roux »)."
                    ),
                },
                "room": {
                    "type": "string",
                    "description": (
                        "L'écran où la montrer, seulement si la demande en nomme un : « écran » "
                        "(« sur l'écran »), ou sa pièce (« sur l'écran du salon »). Sinon, rien"
                    ),
                },
            },
            "required": ["query"],
        },
    }

    # A picture made up (AD-145), described in English, which the image model reads better (a hedgehog drawn as a mouse,
    # a helmet as a cap); the parameter's name says so, gemma writing French otherwise. Short and before the calendar's:
    # longer, or beside show_photos, it had gemma say the photos on show were not found (AD-140)
    draw_tools = [
        {
            "name": "draw_image",
            "description": (
                "Dessiner ce qui est demandé : « dessine-moi… », « un coloriage de… », « génère une image de… ». "
                "Pour changer le dessin ou le mettre sur l'écran, rappeler avec tout. Refuser ce qui n'est pas pour "
                "des enfants, et une vraie personne en photo."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "english_prompt": {
                        "type": "string",
                        "description": "What the picture shows, in English: subject, action, setting, colours",
                    },
                    "room": {"type": "string", "description": "Comme pour show_image"},
                },
                "required": ["english_prompt"],
            },
        }
    ] if drawings else []

    # The family's photos from Immich, on the screen as a slideshow, which slideshow drives (AD-112). Short: each
    # request's prompt reaches 7.2K tokens of the model's 8K, and the first wording took 482 more
    photo_tools = [
        {
            "name": "show_photos",
            "description": (
                "Montrer nos photos de famille : « des photos de … » (« des photos de Zoé », « les vacances en "
                "Bretagne l'été dernier », « Charlie à la plage »). « D'autres » : rappeler pareil."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Ce qu'on y voit, sans personne, lieu ni date (« plage »)",
                    },
                    "people": {"type": "array", "items": {"type": "string"}, "description": "Prénoms"},
                    "place": {"type": "string", "description": "Ville, région ou pays, tel que dit"},
                    "when": {"type": "string", "description": "Période, telle que dite (« l'été dernier »)"},
                    "room": {"type": "string", "description": "Seulement si la demande nomme l'écran"},
                },
                "required": [],
            },
        },
        {
            "name": "slideshow",
            "description": "Le diaporama de photos en cours",
            "parameters": {
                "type": "object",
                "properties": {"action": {"type": "string", "enum": ["next", "previous", "pause", "resume", "stop"]}},
                "required": ["action"],
            },
        },
    ] if photos else []
    standalone_tools = [weather_tool, place_tool, *timer_tools, *draw_tools, *calendar_tools, *media_tools, image_tool, *photo_tools]
    if not ha_client:
        return standalone_tools

    # The parameters several tools share are said in full by the first that takes each (turn_on, open_cover,
    # get_state) and referred to by the others (AD-115)
    room_param = {"type": "string", "description": "Pièce ou groupe"}
    cover_params = {
        "entity": {"type": "string", "description": "Comme pour open_cover"},
        "room": room_param,
    }

    def home_param(said: str) -> dict:
        """Another home, named in the request (AD-068, AD-071); « seulement si »: told « si », the model named one
        unasked (AD-115)."""
        if len(homes) < 2:
            return {}
        description = f"La maison, seulement si la demande en nomme une{said}"
        return {"home": {"type": "string", "enum": list(homes), "description": description}}

    # The examples name this household's own homes, never another's (AD-128)
    at_home, other_home = (f"à {homes[0].capitalize()}", homes[-1].capitalize()) if homes else ("", "")
    # Its door from this one, its heating; `home` for the tools that name no device (AD-109)
    elsewhere = home_param(", comme pour get_state")
    home = home_param(f" (« {at_home} »)")

    # A home with air conditioners: their mode too, a temperature then no longer required, which « en mode froid » had
    # the model make up (AD-130). Turned on and off by turn_on and turn_off, which the model calls unasked
    if climate_modes:
        climate_tool = {
            "name": "set_temperature",
            "description": (
                "Régler une clim : sa température, son mode, ou les deux (« mets la clim à 20 », « en mode froid »). "
                "L'allume si elle est éteinte. Pour seulement l'allumer ou l'éteindre : turn_on, turn_off"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Nom de la clim"},
                    "room": room_param,
                    "temperature": {
                        "type": "number",
                        "description": "Température en degrés Celsius, seulement si la demande en dit une",
                    },
                    "mode": {
                        "type": "string",
                        "enum": list(climate_modes),
                        "description": "Seulement si la demande en dit un",
                    },
                    **later_too,
                },
                "required": ["entity"],
            },
        }
    else:
        climate_tool = {
            "name": "set_temperature",
            "description": "Régler la température d'un thermostat",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Nom du thermostat"},
                    "room": room_param,
                    "temperature": {"type": "number", "description": "Température en degrés Celsius"},
                    **later_too,
                },
                "required": ["entity", "temperature"],
            },
        }

    # No lock, no tool. Unlocking only proposes: a tap in the web app confirms, and the satellite refuses (AD-068)
    lock_tools = []
    if locks:
        door_params = {
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": "Nom de la serrure, ou « porte »"},
                "room": room_param,
                **elsewhere,
            },
            "required": ["entity"],
        }
        lock_tools = [
            {
                "name": "lock",
                # « à chaque demande » measured on gemma4:12b (AD-041): without it, a door locked earlier
                # in the conversation got no call. The last sentence keeps « ouvre la porte » off lock
                "description": (
                    "Verrouiller une porte, la fermer à clé (« ferme la porte », « tu peux fermer "
                    "la porte ? », « verrouille la porte »). Appelle-la à chaque demande, même si la "
                    "porte a déjà été verrouillée plus tôt : quelqu'un a pu la rouvrir depuis. "
                    "Jamais pour ouvrir ou déverrouiller : c'est unlock."
                ),
                "parameters": door_params,
            },
            {
                "name": "unlock",
                "description": (
                    "Ouvrir ou déverrouiller une porte (« ouvre la porte », « déverrouille la porte »). "
                    "N'ouvre rien tout de suite : le résultat dit si une confirmation est demandée dans "
                    "l'application ou si c'est refusé. Répète-le sans dire que la porte est ouverte."
                ),
                "parameters": door_params,
            },
        ]

    # A building's street door, opened by voice at any time, from the satellite too: Ivan's choice, unlike the flat's
    # door (AD-111). Plain « ouvre la porte » is the flat's but just after a ring, which the context message says
    door_tools = []
    if building_door:
        door_tools = [
            {
                "name": "open_building_door",
                "description": (
                    "Ouvrir la porte de l'immeuble, en bas sur la rue (« ouvre la porte de l'immeuble », « ouvre "
                    "en bas », « la porte d'en bas », « ouvre à la personne qui sonne », « l'interphone »). Pas la "
                    "porte de l'appartement : c'est unlock."
                ),
                "parameters": {"type": "object", "properties": {**home}, "required": []},
            }
        ]

    # An alarm, armed by voice; disarming only proposes, as unlocking does (AD-068, AD-083). « Pas un réveil »:
    # set_alarm's alarm is a clock's
    alarm_tools = []
    if alarm:
        alarm_tools = [
            {
                "name": "arm_alarm",
                "description": (
                    "Armer l'alarme anti-intrusion de la maison (« active l'alarme », « mets l'alarme en mode "
                    "nuit »). Pas un réveil : c'est set_alarm. Jamais pour la désactiver : c'est disarm_alarm."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": list(alarm),
                            "description": " ; ".join(f"{mode} : {_ALARM_MODE_WORDS[mode]}" for mode in alarm),
                        },
                        **home,
                    },
                    "required": ["mode"],
                },
            },
            {
                "name": "disarm_alarm",
                "description": (
                    "Désarmer, désactiver ou couper l'alarme anti-intrusion de la maison (« désactive l'alarme »). "
                    "Ne désarme rien tout de suite : le résultat dit si une confirmation est demandée dans "
                    "l'application ou si c'est refusé. Répète-le sans dire que l'alarme est désarmée."
                ),
                "parameters": {"type": "object", "properties": {**home}, "required": []},
            },
        ]

    # A home whose heating HA sets by a mode (Charras's Ökofen boiler), from either home (AD-071)
    heating_tools = []
    if heating:
        heating_tools = [
            {
                "name": "set_heating",
                "description": (
                    "Allumer le chauffage (« allume », « active » : mode Auto), l'éteindre (« coupe » : Off) ou "
                    "changer son mode (« mets le chauffage en confort » : Confort)"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "entity": {
                            "type": "string",
                            "description": "« chauffage » pour tout le chauffage, ou le circuit nommé (« radiateurs »)",
                        },
                        "mode": {
                            "type": "string",
                            "enum": list(heating),
                            "description": (
                                # « (horaires inconnus) »: the box does not give them (AD-075)
                                "Auto : selon le programme horaire de la chaudière (horaires inconnus), pour "
                                "« allume » ou « active » sans autre précision. Confort : à la température de "
                                "confort en permanence, seulement si la demande dit « confort ». Réduit : à la "
                                "température réduite. Off : arrêté (« éteins », « coupe »)"
                            ),
                        },
                        **elsewhere,
                        **later_too,
                    },
                    "required": ["entity", "mode"],
                },
            }
        ]

    # A home's robot vacuum, no device named (AD-106): the whole home, or the rooms its map has (AD-107). « arrête »
    # sends it home, where it charges, rather than leave it where it stopped
    vacuum_tools = []
    if vacuum:
        # Short: the prompt is ~6.8K tokens of gemma's 8K, the room list given once (AD-109)
        rooms, where = {}, ""
        if vacuum_rooms:
            where = " ou celui de certaines pièces"
            rooms["room"] = {
                "type": "string",
                "description": f"Si la demande nomme des pièces, séparées par des virgules : {', '.join(vacuum_rooms)}",
            }
        vacuum_tools = [
            {
                "name": "vacuum",
                "description": (
                    f"Le robot aspirateur : lancer le ménage{where} (« passe l'aspirateur »), le mettre en pause sur "
                    "place, ou le renvoyer à sa base (« arrête l'aspirateur »). Pas pour la musique."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": list(VACUUM_ACTIONS),
                            "description": "start : lancer ou reprendre ; pause : sur place ; return_to_base : à sa base",
                        },
                        **rooms,
                        **home,
                    },
                    "required": ["action"],
                },
            }
        ]
        if vacuum_schedules:
            schedule_rooms = {}
            if vacuum_rooms:
                schedule_rooms = {
                    "room": {"type": "string", "description": "add, change : les pièces, comme pour vacuum ; « tout »"},
                    "except_room": {"type": "string", "description": "change : les pièces à retirer"},
                }
            vacuum_tools.append(
                {
                    "name": "vacuum_schedule",
                    "description": (
                        "Les programmations hebdomadaires du robot aspirateur : les dire, en ajouter, changer, "
                        "supprimer, désactiver ou réactiver (vacances : disable avec until). Pas pour lancer le "
                        "ménage maintenant."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": list(SCHEDULE_ACTIONS),
                                "description": "show : les dire. Sauf add : celle d'un jour, ou toutes sans jour",
                            },
                            "day": {"type": "string", "description": "lundi, mardi…"},
                            "time": {"type": "string", "description": "HH:MM, d'une nouvelle ou la nouvelle"},
                            **schedule_rooms,
                            "until": {"type": "string", "description": "disable sans jour : date du retour, AAAA-MM-JJ"},
                            **home,
                        },
                        "required": ["action"],
                    },
                }
            )

    return [
        {
            "name": "turn_on",
            # « et baisse à 30% » after a light went to set_cover_position (dry run, 2026-10-11)
            "description": (
                "Allumer un appareil (lumière, prise, etc.), ou régler la luminosité d'une lumière "
                "(« baisse la lumière à 30% », « monte à 80% »)"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Nom de l'appareil"},
                    "room": {
                        "type": "string",
                        "description": "Pièce ou groupe (ex: chambre d'amis, salon, enfants, partout)",
                    },
                    "brightness": {
                        "type": "integer",
                        "description": "Luminosité 0-100, seulement pour les lumières",
                    },
                    **later,
                },
                "required": ["entity"],
            },
        },
        {
            "name": "turn_off",
            "description": "Éteindre un appareil (lumière, prise, etc.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Nom de l'appareil"},
                    "room": room_param,
                    **later_too,
                },
                "required": ["entity"],
            },
        },
        {
            "name": "open_cover",
            "description": (
                "Ouvrir un volet, un store ou une fenêtre, ou remonter une moustiquaire. Volets, fenêtres et "
                "moustiquaires sont des équipements distincts : n'agir que sur celui qui est demandé."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    # « Nom exact » made gemma list every shutter by name: 9 calls (5.3 s) for « ouvre tous les volets »
                    "entity": {
                        "type": "string",
                        "description": (
                            "Nom exact d'un volet, d'une fenêtre ou d'une moustiquaire ; ou « volets » / "
                            "« fenêtres » / « moustiquaires » avec room pour tous ceux d'une pièce, d'un groupe ou de "
                            "partout, en un seul appel"
                        ),
                    },
                    "room": room_param,
                    **later_too,
                },
                "required": ["entity"],
            },
        },
        {
            "name": "close_cover",
            "description": (
                "Fermer entièrement un volet, un store ou une fenêtre, ou baisser une moustiquaire. Volets, "
                "fenêtres et moustiquaires sont des équipements distincts : n'agir que sur celui qui est demandé."
            ),
            "parameters": {
                "type": "object",
                "properties": {**cover_params, **later_too},
                "required": ["entity"],
            },
        },
        {
            "name": "set_cover_position",
            "description": (
                "Régler la position d'un volet ou d'une fenêtre, jamais d'une lumière "
                "(0 = complètement fermé, 100 = complètement ouvert). "
                "Exemples : « ferme à moitié » = 50, « ouvre un peu » = 30, « ferme presque » = 10."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    **cover_params,
                    "position": {
                        "type": "integer",
                        "description": "Position du volet en pourcentage (0 = fermé, 100 = ouvert)",
                    },
                },
                "required": ["entity", "position"],
            },
        },
        climate_tool,
        {
            "name": "get_state",
            "description": (
                "Obtenir l'état actuel d'un appareil (allumé/éteint, température, ouvert/fermé, verrouillé, "
                "alarme armée, aspirateur)"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Nom de l'appareil"},
                    "room": room_param,
                    **home_param(
                        f" (« la porte de {other_home} », « {at_home} »). Ses appareils ne sont pas dans la liste : entity tel "
                        "que la demande le dit (« porte », « chauffage »)"
                    ),
                },
                "required": ["entity"],
            },
        },
        {
            "name": "get_sensor",
            "description": (
                "Consulter les capteurs de mesure de la maison par mot-clé : piscine "
                "(température de l'eau, pH, chlore, sel), chauffage et chaudière, "
                "températures intérieures/extérieure, CO2, humidité, consommation "
                "électrique, batteries. Ces capteurs ne figurent PAS dans la liste "
                "des appareils ci-dessus — utilise cet outil dès qu'on te demande une "
                "mesure qui n'y est pas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Mots-clés du capteur cherché (ex: « piscine », « piscine ph », "
                            "« chaudière », « température extérieure »). Rester large : "
                            "la recherche renvoie tous les capteurs correspondants."
                        ),
                    },
                    **home,
                },
                "required": ["query"],
            },
        },
        *standalone_tools,
        *lock_tools,
        *door_tools,
        *alarm_tools,
        *heating_tools,
        *vacuum_tools,
        {
            "name": "end_conversation",
            "description": (
                "Terminer la conversation. Appeler quand l'utilisateur dit "
                "au revoir, merci, ok merci, bonne nuit, c'est tout, etc."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    ]


def _max_tokens_key(api_key: str) -> str:
    return "max_completion_tokens" if api_key else "max_tokens"


def _payload(api_key: str, model: str, messages: list, tools: list | None, temperature: float, max_tokens: int) -> dict:
    """A chat completion's request, built alike for every call: all but the last two arguments make the prompt
    the model reads, and a warm-up's must be the request's (the reasoning effort too, which a template may
    write into the system turn)."""
    payload = {
        "messages": messages,
        _max_tokens_key(api_key): max_tokens,
        "temperature": temperature,
    }
    # Thinking models burn the whole token budget on internal deliberation before
    # emitting anything: gemma4:12b spent 441 tokens reasoning about "et dans la
    # salle de jeux ?" and 9.8s, vs 13 tokens and 0.7s with reasoning off. Worse,
    # it usually hits the cap first, leaving `content` empty and triggering the
    # length-retry below — which regenerates from scratch with a *bigger* budget
    # to ruminate in. Nothing here needs a scratchpad: the pipeline is a tool call
    # or a one-sentence answer. Beware "low" — it thinks anyway, then truncates.
    effort = REASONING_EFFORT or ("" if api_key else "none")
    if effort:
        payload["reasoning_effort"] = effort
    if model:
        payload["model"] = model
    if tools:
        payload["tools"] = [{"type": "function", "function": func} for func in tools]
    return payload


async def warm_up(url: str, model: str, messages: list, tools: list) -> None:
    """Has the local model read a prompt and answer one token, for nothing: loaded, if Ollama had let it go,
    and the prompt in its cache, where the request that follows finds what it shares."""
    t0 = time.monotonic()
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url, json=_payload("", model, messages, tools, 0, 1), timeout=aiohttp.ClientTimeout(total=60)
            ) as response:
                await response.read()
    except Exception as e:
        logger.debug(f"LLM warm-up failed: {e}")
        return
    if (seconds := time.monotonic() - t0) > 1:  # ~0.1 s when the cache had it all
        logger.info(f"LLM warmed up in {seconds:.1f} s")


async def ollama_has(url: str, model: str) -> Optional[bool]:
    """Whether Ollama, at its `/api/ps` endpoint `url`, has `model` loaded; None when it does not answer."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status != 200:
                    return None
                loaded = (await response.json()).get("models") or []
    except Exception as e:
        logger.debug(f"Ollama's loaded models unknown: {e}")
        return None
    tagged = model if ":" in model else f"{model}:latest"
    return any(entry.get("name") == tagged for entry in loaded)


async def chat_completion(
    url: str,
    api_key: str,
    model: str,
    messages: list,
    tools: list | None = None,
    temperature: float = 0.3,
    # A round is 79 tokens at most (900 rounds, a month to 2026-10-25; p99 49): 200 leaves room, and a
    # model looping past its answer stops after ~4.5 s instead of ~11.5 s at 500 (AD-080)
    max_tokens: int = 200,
) -> dict | None:
    """Send a chat completion request to an OpenAI-compatible API.
    Returns the message dict from the first choice, or None on error.
    """
    max_tokens_key = _max_tokens_key(api_key)
    payload = _payload(api_key, model, messages, tools, temperature, max_tokens)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    logger.debug(f"LLM request: {len(messages)} messages, last {messages[-1]['role']}: {messages[-1]['content']!r}")

    # finish_reason=length with the budget spent. A long answer cut short gets a bigger budget. But gemma4
    # mostly hits it by looping past its answer, with no hidden reasoning (AD-080): it said a few words or made
    # its call, and those are kept; or it said nothing, and a bigger budget only looped longer (500, 1000,
    # 2000 tokens: 67 s and an empty reply, 2026-10-24), so it samples again, warmer, at the same budget.
    MAX_TOKEN_CEILING = 2000
    MAX_LENGTH_RETRIES = 2
    RETRY_TEMPERATURE = 0.7

    try:
        async with aiohttp.ClientSession() as session:
            for attempt in range(MAX_LENGTH_RETRIES + 1):
                async with session.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        logger.error(f"LLM error {response.status}: {error_text}")
                        return None

                    result = await response.json()
                    choice = result["choices"][0]
                    finish_reason = choice.get("finish_reason")
                    usage = result.get("usage") or {}
                    called = [tc["function"]["name"] for tc in choice["message"].get("tool_calls") or []]
                    # Where a reply's tokens went when its text is empty: Ollama returns hidden thinking as
                    # `reasoning`, other servers as `reasoning_content` (2026-10-24: 3 × empty, 67 s, AD-080)
                    reasoning = choice["message"].get("reasoning") or choice["message"].get("reasoning_content") or ""
                    # One line per round: the raw response, indented, took ~30 journal lines each
                    logger.info(
                        f"LLM: {finish_reason}, prompt {usage.get('prompt_tokens')} + completion "
                        f"{usage.get('completion_tokens')} tokens, calls {called}, "
                        f"text {(choice['message'].get('content') or '')[:120]!r}"
                        + (f", reasoning {len(reasoning)} chars {reasoning[:200]!r}" if reasoning else "")
                    )

                    # A completion stopped well short of its budget hit the context, not the budget:
                    # more tokens cannot help (Ollama's 4096-token context, 2026-10-11: 3 retries, 7 tokens each)
                    hit_budget = (usage.get("completion_tokens") or 0) >= payload[max_tokens_key] * 0.9
                    budget = payload[max_tokens_key]
                    content = (choice["message"].get("content") or "").strip()
                    if finish_reason == "length" and not hit_budget:
                        logger.error(f"LLM context full: prompt {usage.get('prompt_tokens')} tokens")
                    elif finish_reason == "length" and len(called) > 1 and attempt == 0:
                        # Several calls: a batch longer than the budget, not a loop. Six events asked, four
                        # made, the last two cut, and the reply said all of them made (2026-12-11, AD-126)
                        logger.warning(f"LLM calls cut at {budget} tokens: {called}, retrying with {budget * 2}")
                        payload[max_tokens_key] = budget * 2
                        continue
                    elif finish_reason == "length" and (called or content and len(content) < budget):
                        # Fewer characters than tokens: the answer is there, the rest was a loop
                        logger.warning(f"LLM looped past its reply to {budget} tokens: keeping {content!r}, calls {called}")
                        choice["message"]["content"] = content
                    elif finish_reason == "length" and attempt < MAX_LENGTH_RETRIES:
                        if not content:
                            logger.warning(
                                f"LLM looped to {budget} tokens with nothing said, "
                                f"sampling again at temperature {RETRY_TEMPERATURE}"
                            )
                            payload["temperature"] = RETRY_TEMPERATURE
                            continue
                        if budget < MAX_TOKEN_CEILING:
                            new_limit = min(budget * 2, MAX_TOKEN_CEILING)
                            logger.warning(f"LLM truncated (finish_reason=length) at {budget} tokens, retrying with {new_limit}")
                            payload[max_tokens_key] = new_limit
                            continue
                    elif finish_reason == "length":
                        logger.warning(
                            f"LLM still truncated after {MAX_LENGTH_RETRIES} retries "
                            f"(max {budget} tokens), returning partial response"
                        )

                    return choice["message"]
    except Exception:
        logger.exception("LLM error")
        return None
