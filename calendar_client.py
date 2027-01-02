"""Google Calendar client for the voice assistant.

Provides async methods to query, create, change and delete calendar events using the
Google Calendar API. The underlying google-api-python-client is synchronous,
so all API calls run in a thread pool via asyncio.to_thread().
"""

import asyncio
import json
import locale
import logging
import os
import re
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from ha_client import fold, words
from places import DAYS, MONTHS, _date, _relative
from timer import _format_remaining

try:
    locale.setlocale(locale.LC_TIME, "fr_FR.UTF-8")
except locale.Error:
    pass  # Fall back to system locale

logger = logging.getLogger(__name__)


def _error(message: str) -> str:
    """A tool result the LLM reads as a failure, accents kept."""
    return json.dumps({"error": message}, ensure_ascii=False)


SCOPES = ["https://www.googleapis.com/auth/calendar.events"]


def _time_zone() -> str:
    """The home's time zone, which the server takes from Home Assistant into TZ."""
    return os.environ.get("TZ", "UTC")


LIST_FIELDS = "items(id,summary,start,end,status,location)"


class CalendarClient:
    """Async wrapper around the Google Calendar API."""

    def __init__(self, credentials_path: str, token_path: str):
        from pathlib import Path

        self._credentials_path = Path(credentials_path)
        self._token_path = Path(token_path)
        self._service = None
        # One API call at a time: the service's httplib2 connection is not thread-safe, and two
        # query_calendar calls of one turn ran concurrently, each in its own thread
        self._lock = asyncio.Lock()

    async def connect(self) -> bool:
        """Load OAuth credentials and build the Calendar API service."""
        try:
            creds = await asyncio.to_thread(self._load_credentials)
            if creds is None:
                return False

            from googleapiclient.discovery import build

            self._service = await asyncio.to_thread(build, "calendar", "v3", credentials=creds)

            now = datetime.now(timezone.utc).isoformat()
            await asyncio.to_thread(
                self._service.events().list(calendarId="primary", timeMin=now, maxResults=1).execute
            )

            return True
        except Exception as e:
            logger.error(f"Google Calendar connection failed: {e}")
            return False

    def _load_credentials(self):
        """Load and refresh OAuth credentials (runs in thread)."""
        from google.auth.exceptions import RefreshError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        if not self._token_path.exists():
            logger.info("No calendar token found. Run setup_calendar.py to authorize.")
            return None

        creds = Credentials.from_authorized_user_file(str(self._token_path), SCOPES)

        if creds.valid:
            return creds

        if creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                # Save refreshed token
                self._token_path.write_text(creds.to_json())
                return creds
            except RefreshError:
                logger.error("Calendar token expired or revoked. Run setup_calendar.py to re-authorize.")
                return None

        logger.error("Calendar token invalid. Run setup_calendar.py to re-authorize.")
        return None

    async def close(self):
        """Clean up the API service."""
        if self._service:
            self._service.close()
            self._service = None

    async def query_events(
        self,
        start_date: str,
        end_date: str | None = None,
        search: str | None = None,
        said: str = "",
    ) -> str:
        """Query calendar events for a date range.

        Args:
            start_date: Start date in YYYY-MM-DD format.
            end_date: End date in YYYY-MM-DD format. Defaults to start_date.
            search: Optional text to search in event titles.
            said: The request, whose weekday for that date is said back when it is another (AD-133).

        Returns:
            JSON string with events list for the LLM.
        """
        if not self._service:
            return _error("Agenda non disponible")

        try:
            start_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=ZoneInfo(_time_zone()))
        except ValueError:
            return _error(f"Date invalide: {start_date} (format attendu: AAAA-MM-JJ)")

        # A day picked (« le train des enfants samedi »), not a question of when (« c'est quand le
        # dentiste ? », from today): the whole day. Titles seldom hold the request's words (the train
        # is « PARIS EST - STRASBOURG »), and a year-long search would answer with another train
        if search and not end_date and start_dt.date() != datetime.now(start_dt.tzinfo).date():
            search = None
        day_end = start_dt + timedelta(days=1)
        if end_date:
            try:
                end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=ZoneInfo(_time_zone()))
                # Include the full end day
                end_dt = end_dt + timedelta(days=1)
            except ValueError:
                return _error(f"Date invalide: {end_date} (format attendu: AAAA-MM-JJ)")
        elif search:
            # « c'est quand le dentiste ? » comes with today only: search the year ahead
            end_dt = start_dt + timedelta(days=365)
        else:
            end_dt = day_end

        try:
            events = await self._events(start_dt, end_dt, search)
            notes = [slip] if (slip := _weekday_slip(said, start_dt)) else []
            # Nothing found in a period (« le train ce week-end »): its events, for the LLM to recognise
            # the one asked. A week at most: a month of events would fill the 8K-token context
            period_end = end_dt if end_date else day_end
            if search and not events and period_end - start_dt <= timedelta(days=7):
                events = await self._events(start_dt, period_end, None)
                notes.append(f"Aucun événement ne contient « {search} » : voici tous ceux de la période")
        except Exception as e:
            logger.error(f"Calendar query failed: {e}")
            return _error("Erreur lors de la consultation de l'agenda")

        # Build period description in French
        if end_date and end_date != start_date:
            period = f"du {_format_date_fr(start_dt)} au {_format_date_fr(end_dt - timedelta(days=1))}"
        else:
            period = _format_date_fr(start_dt)

        result = {"events": events, "period": period, "count": len(events)}
        if notes:
            result["note"] = ". ".join(notes)
        return json.dumps(result, ensure_ascii=False)

    async def _events(self, start_dt: datetime, end_dt: datetime, search: str | None) -> list[dict]:
        return [_format_event(item) for item in await self._items(start_dt, end_dt, search)]

    async def _items(self, start_dt: datetime, end_dt: datetime, search: str | None = None) -> list[dict]:
        """The calendar's events in a period, as the API gives them."""
        async with self._lock:
            result = await asyncio.to_thread(self._list_events, start_dt.isoformat(), end_dt.isoformat(), search)
        return [item for item in result.get("items", []) if item.get("status") != "cancelled"]

    def _list_events(self, time_min: str, time_max: str, search: str | None) -> dict:
        """Execute the events.list API call (runs in thread)."""
        kwargs = {
            "calendarId": "primary",
            "timeMin": time_min,
            "timeMax": time_max,
            "maxResults": 250,
            "singleEvents": True,
            "orderBy": "startTime",
            "fields": LIST_FIELDS,
            "timeZone": _time_zone(),
        }
        if search:
            kwargs["q"] = search

        return self._service.events().list(**kwargs).execute()

    async def create_event(
        self,
        title: str,
        start_datetime: str,
        duration_minutes: int = 60,
        location: str | None = None,
        reminder: bool = False,
        made: list[str] | None = None,
    ) -> str:
        """Create a calendar event; its id added to `made`, the conversation's (AD-072).

        Args:
            title: Event title.
            start_datetime: Start in "YYYY-MM-DD HH:MM" format, or a day and its moment (`_start`).
            duration_minutes: Duration in minutes (default 60).
            location: Where, an address or a place's name (AD-072).
            reminder: Notified at its start, not before it as the calendar's appointments are (AD-139).

        Returns:
            JSON string with confirmation for the LLM.
        """
        if not self._service:
            return _error("Agenda non disponible")

        now = datetime.now(ZoneInfo(_time_zone()))
        try:
            start_dt = _start(start_datetime, now)
        except ValueError:
            return _error(f"Date/heure invalide: {start_datetime} (format attendu: AAAA-MM-JJ HH:MM)")

        if reminder and start_dt <= now:
            return _error(
                f"Rien n'a été fait : {_format_datetime_fr(start_dt)} est déjà passé. Choisis une heure à venir, "
                "ou demande laquelle"
            )

        end_dt = start_dt + timedelta(minutes=duration_minutes)

        event_body = {
            "summary": title,
            "start": {"dateTime": start_dt.isoformat(), "timeZone": _time_zone()},
            "end": {"dateTime": end_dt.isoformat(), "timeZone": _time_zone()},
        }
        if location:
            event_body["location"] = location
        if reminder:
            event_body["reminders"] = {"useDefault": False, "overrides": [{"method": "popup", "minutes": 0}]}

        try:
            async with self._lock:
                created = await asyncio.to_thread(self._insert_event, event_body)
        except Exception as e:
            logger.error(f"Calendar event creation failed: {e}")
            return _error("Erreur lors de la création de l'événement")
        if made is not None:
            made.append(created["id"])

        result = {
            "status": "created",
            "title": created.get("summary", title),
            "start": _format_datetime_fr(start_dt),
            "duration": _format_remaining(duration_minutes * 60),
            "note": _to_say(start_dt, now),
        }
        if location:
            result["location"] = location
        return json.dumps(result, ensure_ascii=False)

    def _insert_event(self, event_body: dict) -> dict:
        """Execute the events.insert API call (runs in thread)."""
        return self._service.events().insert(calendarId="primary", body=event_body).execute()

    async def update_event(
        self,
        event: str,
        date: str,
        title: str | None = None,
        start_datetime: str | None = None,
        duration_minutes: int | None = None,
        location: str | None = None,
        made: list[str] | None = None,
    ) -> str:
        """Change an event already in the calendar: its title, start, duration or place. Patched, never created again:
        « ajoute le lieu à ce rendez-vous » made a second (AD-072). The event is found on its day (_one_event)."""
        if not self._service:
            return _error("Agenda non disponible")
        now = datetime.now(ZoneInfo(_time_zone()))
        try:
            day = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=now.tzinfo)
            start_dt = _start(start_datetime, now) if start_datetime else None
        except ValueError:
            return _error(
                f"Date invalide: {date} {start_datetime or ''} (format attendu: AAAA-MM-JJ, AAAA-MM-JJ HH:MM)"
            )
        item = await self._one_event(event, day, made)
        if isinstance(item, str):
            return item

        body = {}
        if title:
            body["summary"] = title
        if location:
            body["location"] = location
        note = None
        a_day_alone = start_dt and _A_DAY.fullmatch(start_datetime.strip()) and not duration_minutes
        if a_day_alone and (first := item["start"].get("date")):
            # Whole days moved stay so, and as many: eight days of holidays became an hour, at 9:00
            day = start_dt.date()
            length = datetime.fromisoformat(item["end"]["date"]) - datetime.fromisoformat(first)
            body["start"], body["end"] = {"date": str(day)}, {"date": str(day + length)}
            note = f"Dis ce jour dans ta réponse : {_relative(day, now.date()) or _date(start_dt)}"
        elif start_dt or duration_minutes:
            if was := item["start"].get("dateTime"):
                was = datetime.fromisoformat(was).astimezone(now.tzinfo)
                if start_dt and _A_DAY.fullmatch(start_datetime.strip()):  # « décale le dentiste à mardi »
                    start_dt = start_dt.replace(hour=was.hour, minute=was.minute)
                length = datetime.fromisoformat(item["end"]["dateTime"]) - was  # moved, it keeps it
            elif not start_dt:
                return _error("Événement sur toute la journée : donner aussi l'heure de début")
            else:
                length = timedelta(hours=1)
            start_dt = start_dt or was
            if duration_minutes:
                length = timedelta(minutes=duration_minutes)
            body["start"] = {"dateTime": start_dt.isoformat(), "timeZone": _time_zone()}
            body["end"] = {"dateTime": (start_dt + length).isoformat(), "timeZone": _time_zone()}
        if not body:
            return _error("Rien à modifier : préciser le lieu, l'heure, la durée ou le titre. Le supprimer : delete_event")

        try:
            async with self._lock:
                patched = await asyncio.to_thread(self._patch_event, item["id"], body)
        except Exception as e:
            logger.error(f"Calendar event update failed: {e}")
            return _error("Erreur lors de la modification de l'événement")
        result = {"status": "updated", **_format_event(patched)}
        if start_datetime:
            result["note"] = note or _to_say(start_dt, now)
        return json.dumps(result, ensure_ascii=False)

    def _patch_event(self, event_id: str, body: dict) -> dict:
        """Execute the events.patch API call (runs in thread)."""
        return self._service.events().patch(calendarId="primary", eventId=event_id, body=body).execute()

    async def delete_event(self, event: str, date: str, made: list[str] | None = None) -> str:
        """Delete one event, found on its day by every word that names it, where update_event takes most of them
        (AD-147): none goes when they name several, or none (AD-133). Of a repeated event, that day's
        alone. Google keeps it 30 days in the calendar's bin."""
        if not self._service:
            return _error("Agenda non disponible")
        try:
            day = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=ZoneInfo(_time_zone()))
        except ValueError:
            return _error(f"Date invalide: {date} (format attendu: AAAA-MM-JJ)")
        item = await self._one_event(event, day, made, in_full=True)
        if isinstance(item, str):
            return item
        try:
            async with self._lock:
                await asyncio.to_thread(self._delete_event, item["id"])
        except Exception as e:
            logger.error(f"Calendar event deletion failed: {e}")
            return _error("Erreur lors de la suppression de l'événement")
        if made and item["id"] in made:
            made.remove(item["id"])
        return json.dumps({"status": "deleted", **_format_event(item)}, ensure_ascii=False)

    def _delete_event(self, event_id: str) -> None:
        """Execute the events.delete API call (runs in thread)."""
        self._service.events().delete(calendarId="primary", eventId=event_id).execute()

    async def _one_event(
        self, event: str, day: datetime, made: list[str] | None, in_full: bool = False
    ) -> dict | str:
        """The one event of that day a call names, or the error to answer it with: by the words of its title,
        those the conversation made (`made`) first among equals; when the call names none (« ce rendez-vous »), the
        one it made that day. `in_full`, a title that lacks one of the words is another event's."""
        try:
            items = await self._items(day, day + timedelta(days=1))
        except Exception as e:
            logger.error(f"Calendar query failed: {e}")
            return _error("Erreur lors de la consultation de l'agenda")

        mine = [item for item in items if item["id"] in (made or ())]
        naming = _naming_words(event, day) if in_full else _title_words(event)
        unnamed = len(mine) == 1 and not naming
        # Its own first among equals only: « Cours de piano de Zoé », just made, went for « Cours de piano de Charlie »
        named = _named_in_full(items, naming) if in_full else _matching(items, event)
        found = [item for item in named if item in mine] or named or (mine if unnamed else [])
        if len(found) == 1:
            return found[0]
        # « Rien n'a été fait » first: told « Lequel ? » alone, the model answered « C'est fait »
        events = map(_format_event, found or items)
        listed = ", ".join(f"{e['title']} ({e.get('heure') or e['start']})" for e in events)
        which = f"« {event} » le {_format_date_fr(day)}"
        if found:
            return _error(f"Rien n'a été fait : plusieurs événements {which} : {listed}")
        nothing = f"Rien n'a été fait : aucun événement {which}. Ce jour-là : {listed or 'aucun'}"
        # The titles read, the model must not delete another by itself (AD-147)
        return _error(nothing + (". Dis-le et demande si c'est bien celui-là" if in_full and items else ""))


# Words that name no event: « Déjeuner avec Marc » is not « Déjeuner avec Clémence » for its « avec »
_FILLER = {"avec", "chez", "pour", "au", "aux", "et", "en", "a", "rendez", "vous", "rdv", "ce", "cet", "evenement"}


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 2 and word[-1] in "sx" else word


def _title_words(text: str) -> set[str]:
    return words(text) - _FILLER


def _matching(items: list[dict], event: str) -> list[dict]:
    """The events whose titles hold the most of the words naming one (« le déjeuner avec Clémence »), and more
    than half of them: « Déjeuner avec Marc » is not « Déjeuner avec Clémence »."""
    words = _title_words(event)
    scores = [(len(words & _title_words(item.get("summary", ""))), item) for item in items]
    best = max((score for score, _ in scores), default=0)
    return [item for score, item in scores if score == best and 2 * score > len(words)]


# Around a title in a request to delete it, naming no event: whose it is, its day, which the call gives apart
_AROUND = {"l", "d", "mon", "ma", "me", "ton", "ta", "te", "votre", "vo", "notre", "no", "son", "sa", "se", "leur"}
_AROUND |= {"cette", "celui", "prevu", "agenda", "calendrier", "dan", "demain", "apre", "aujourd", "hui", "prochain"}
_AROUND |= {_singular(fold(word)) for word in (*DAYS, *MONTHS)}


def _naming_words(event: str, day: datetime) -> set[str]:
    """The words of a request that name the event to delete: « l'anniversaire d'Émilie de samedi », by two."""
    return {_singular(word) for word in _title_words(event)} - _AROUND - {str(day.day), "1er"}


def _named_in_full(items: list[dict], words: set[str]) -> list[dict]:
    """The events whose titles hold every one of these words: « Cours de piano de Charlie » deleted Zoé's, alone
    that day (AD-147)."""
    titles = [({_singular(word) for word in _title_words(item.get("summary", ""))}, item) for item in items]
    return [item for title, item in titles if words and words <= title]


def _format_event(item: dict) -> dict:
    """Format a Google Calendar event item for the LLM. Its hours as « de 10:55 à 15:15 »: of a flight's `start`
    and `end`, the answer to « on arrive à quelle heure ? » was its start (2026-12-14, AD-133)."""
    start = item.get("start", {})
    end = item.get("end", {})
    result = {"title": item.get("summary", "(sans titre)")}

    if "dateTime" in start:
        start_dt = datetime.fromisoformat(start["dateTime"])
        result["date"] = start_dt.strftime("%Y-%m-%d")
        result["heure"] = start_dt.strftime("%H:%M")
        if "dateTime" in end:
            end_dt = datetime.fromisoformat(end["dateTime"])
            # With its date when it ends another day
            ends = "%H:%M" if end_dt.date() == start_dt.date() else "%Y-%m-%d %H:%M"
            result["heure"] = f"de {result['heure']} à {end_dt.strftime(ends)}"
    else:
        result["date"] = start.get("date", "")
        result["start"] = "toute la journée"
        # The end, when it is another day: the Toussaint holidays came out as one day. All-day events end the day
        # after their last day
        if end.get("date"):
            last_day = (datetime.strptime(end["date"], "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
            if last_day != result["date"]:
                result["end"] = last_day

    if item.get("location"):
        result["location"] = item["location"]
    return result


# A request for something in the calendar, by a word of it: « ajoute », « note », « mets », « rappelle-moi »…
_ASKS_EVENT = re.compile(
    r"\b(?:r?ajout\w*|note[sz]?|noter|mets|met|mettre|mettez|inscri\w*|cree\w*|rappel\w*|programme\w*|planifi\w*"
    r"|prevoi\w*|cale[sz]?|caler|bloque\w*|reserve\w*|enregistre\w*|marque\w*|agenda|calendrier|souvien\w*"
    r"|retien\w*|oublie\w*|evenement)\b"
)
# A reply that offers it: « Voulez-vous que je l'ajoute à l'agenda ? »
_OFFERS_EVENT = re.compile(r"\b(?:agenda|r?ajout|note|inscri|rappel)[^.!?]*\?")
EVENT_WRITES = {"create_event", "update_event", "delete_event"}


def asks_event(said: str, before: list[dict]) -> bool:
    """Whether a request asks for a new event: by its words, or because the exchange before it (`before`, its
    messages) made, changed or offered one (« et un dîner à 20h », « oui »). A remark does not: one heard as « on
    est marries à 15h15 » made an event named « Mariage » (2026-12-14, AD-133)."""
    if _ASKS_EVENT.search(fold(said)):
        return True
    wrote = any(
        call["function"]["name"] in EVENT_WRITES for message in before for call in message.get("tool_calls") or ()
    )
    replies = [message.get("content") or "" for message in before if message["role"] == "assistant"]
    return wrote or bool(replies and _OFFERS_EVENT.search(fold(replies[-1])))


def with_a_reminder(said: str) -> bool:
    """« Ajoute le dentiste à 10h, avec un rappel »: an appointment, notified ahead as any, and no reminder (AD-139)."""
    return bool(re.search(r"\bavec (?:un |des )?rappels?\b", fold(said)))


_NAMES_A_DAY = re.compile(
    rf"\b(?:demain|lendemain|{'|'.join(DAYS)}|week-?end|semaines?|jours?|prochaine?s?|rappel\w*|agenda|rendez-vous|rdv)\b"
)


def names_a_day(said: str) -> bool:
    """Whether a request may be about another day than today."""
    return bool(_NAMES_A_DAY.search(fold(said)))


def days_ahead(today: date) -> str:
    """The seven days to come and their dates, for the model to read and not work out: on 29 December, it took
    « demain » for 1 January, « mardi » and « samedi » for other days (AD-148)."""
    days = [today + timedelta(days=n) for n in range(1, 8)]
    return "Jours à venir : demain, " + ", ".join(f"{DAYS[day.weekday()]} {day.isoformat()}" for day in days) + "."


# The hour of an event with none said, by its moment of the day, or of a day alone (AD-139)
_HOURS = {"matin": 8, "midi": 12, "apres-midi": 14, "soir": 19, "week-end": 10, "": 9}
_A_DAY = re.compile(r"\d{4}-\d\d-\d\d")
_MOMENT = re.compile(rf"({_A_DAY.pattern})?\s*({'|'.join(_HOURS)})")


def _start(said: str, now: datetime) -> datetime:
    """When an event starts, as the model writes it: « 2026-12-18 10:30 »; or, its hour not said, « 2026-12-18 matin »,
    « 2026-12-18 », « soir » (today's), « week-end », the first of its days still to come (from its date,
    « 2026-12-18 week-end » being a Friday). ValueError if it says none of these."""
    match = _MOMENT.fullmatch(fold(said).strip())
    if not match or not any(match.groups()):
        return datetime.strptime(said, "%Y-%m-%d %H:%M").replace(tzinfo=now.tzinfo)
    date, moment = match.groups()
    day = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=now.tzinfo) if date else now
    start = day.replace(hour=_HOURS[moment], minute=0, second=0, microsecond=0)
    while moment == "week-end" and (start.weekday() < 5 or start <= now):
        start += timedelta(days=1)
    if start <= now and start.date() == now.date():  # « ce soir », said at 20h40: 21h30
        soon = now + timedelta(hours=1)
        start = soon.replace(minute=soon.minute // 30 * 30, second=0, microsecond=0)
    return start


def week_end_said(said: str, start: str) -> bool:
    """« Ce week-end », which the model, given the dates, writes as Saturday's alone: its hour is the week-end's (AD-148)."""
    return bool(_A_DAY.fullmatch(start.strip()) and re.search(r"\bweek-?\s?end\b", fold(said)))


_DAY_SAID = re.compile(rf"\b({'|'.join(DAYS)}) (?:(\d{{1,2}})(?:er)?|premier)\b(?! ?h)")  # not « samedi 15 h »


def _weekday_slip(said: str, day: datetime) -> str | None:
    """What to say back when the request gives the date asked another weekday than its own (« le samedi 1er
    janvier », a Friday): the answer repeated the request's (2026-12-14, AD-133)."""
    for weekday, number in _DAY_SAID.findall(fold(said)):
        if int(number or 1) == day.day and weekday != (real := DAYS[day.weekday()]):
            date = f"{'1er' if day.day == 1 else day.day} {day.strftime('%B %Y')}"
            return f"Le {date} est un {real}, pas un {weekday} : dis-le dans ta réponse"
    return None


def _to_say(start: datetime, now: datetime) -> str:
    """The day and hour the reply is to say, « demain à 9h »: the hour may be no one's choice but _HOURS', and heard,
    it can be corrected."""
    day = _relative(start.date(), now.date()) or _date(start)
    hour = f"{start.hour}h{start:%M}".removesuffix("00")
    return f"Dis ce jour et cette heure dans ta réponse : {day} à {hour}"


def _format_date_fr(dt: datetime) -> str:
    """Format a date in French using locale (e.g., 'mercredi 25 mars 2026')."""
    return dt.strftime("%A %d %B %Y")


def _format_datetime_fr(dt: datetime) -> str:
    """Format a datetime in French (e.g., 'mercredi 25 mars 2026 à 14:00')."""
    return dt.strftime("%A %d %B %Y à %H:%M")
