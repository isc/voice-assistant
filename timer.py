"""Timer manager — in-memory timers with asyncio scheduling and ESP event forwarding."""

import asyncio
import contextlib
import logging
import math
import re
import time
import uuid
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from typing import Callable, Coroutine

from aioesphomeapi import VoiceAssistantTimerEventType

from ha_client import fold

logger = logging.getLogger(__name__)

# Callback signature: (event_type, timer) -> None (async)
TimerCallback = Callable[
    ["VoiceAssistantTimerEventType", "Timer"],
    Coroutine,
]


@dataclass
class Timer:
    """A single timer instance."""

    id: str
    name: str | None
    total_seconds: int
    fire_at: float
    is_active: bool = True
    is_alarm: bool = False  # True for set_alarm (has a target time)
    target_time: str | None = None  # "HH:MM" for alarms
    client: str | None = None  # the web app's browser that set it, told when it rings (AD-070)
    satellite: bool = True  # shown and rung by its site's satellite: not when set from a phone away (AD-070)
    # A deferred action's calls and the request they came from, run when it is due instead of ringing (AD-135)
    action: dict | None = None
    task: asyncio.Task | None = field(default=None, repr=False)

    @property
    def seconds_left(self) -> int:
        return max(0, int(self.fire_at - time.time()))


# What a timer is saved with (AD-127): all but its task
_SAVED = [f.name for f in fields(Timer) if f.name != "task"]


def saved(timer: Timer) -> dict:
    """The timer as saved, which Timer(**saved) arms again after a restart (AD-127)."""
    return {name: getattr(timer, name) for name in _SAVED}


class TimerManager:
    """Manages in-memory timers with asyncio scheduling."""

    def __init__(self):
        self.timers: dict[str, Timer] = {}
        # Called after each change: the server saves the timers, armed again at its next start (AD-127)
        self.on_change: Callable[[], None] = lambda: None

    def start_timer(
        self,
        total_seconds: int,
        name: str | None,
        on_event: TimerCallback,
        client: str | None = None,
        satellite: bool = True,
        **kind,
    ) -> Timer:
        """Create and start a new timer (an alarm's `is_alarm` and `target_time`, a deferred action's `action` with
        it). Fires STARTED event immediately."""
        fire_at = time.time() + total_seconds
        owners = {"client": client, "satellite": satellite}
        timer = Timer(uuid.uuid4().hex[:8], name, total_seconds, fire_at, **owners, **kind)
        logger.info(f"Timer started: id={timer.id} name={name} duration={total_seconds}s")
        return self.arm(timer, on_event)

    def arm(self, timer: Timer, on_event: TimerCallback) -> Timer:
        """Run a timer: a new one, or one saved before a restart (AD-127)."""
        self.timers[timer.id] = timer
        timer.task = asyncio.create_task(self._run_timer(timer, on_event))
        self.on_change()
        return timer

    def start_alarm(
        self,
        time_str: str,
        name: str | None,
        on_event: TimerCallback,
        client: str | None = None,
        satellite: bool = True,
    ) -> Timer:
        """Create a timer that fires at a specific time (HH:MM). Wraps to next day if past."""
        hour, minute = parse_time(time_str)
        total_seconds = _seconds_to(hour, minute)
        target_time_str = f"{hour:02d}:{minute:02d}"
        logger.info(f"Alarm for {target_time_str} -> {total_seconds}s from now")
        alarm = {"is_alarm": True, "target_time": target_time_str}
        return self.start_timer(total_seconds, name, on_event, client=client, satellite=satellite, **alarm)

    def cancel_timer(self, timer_id: str) -> Timer | None:
        """Cancel an active timer by ID (a spoken one: `matching`). Returns the cancelled timer or None."""
        timer = self.timers.get(timer_id)
        if timer and timer.is_active:
            timer.is_active = False
            if timer.task and not timer.task.done():
                timer.task.cancel()
            del self.timers[timer.id]
            self.on_change()
            logger.info(f"Timer cancelled: id={timer.id} name={timer.name}")
            return timer
        return None

    def matching(
        self, name: str | None = None, at: str | None = None, client: str | None = None, every: bool = False
    ) -> list[Timer]:
        """The active timers `client` sees (get_timers) that a spoken cancel means: those so named, plural or
        not, or any when the name is none of theirs (« annule le minuteur »); of these, the alarms ringing at
        `at`, if it says an hour. All of them when `every`; else the one left, or the first to ring of a name
        several share (« annule le rappel »). None when several remain unnamed: which one is a question."""
        active = self.get_timers(client)
        named = [t for t in active if name and t.name and _same_name(t.name, name)]
        chosen = named or active
        if at:
            with contextlib.suppress(ValueError):  # not an hour: every hour
                hour = parse_time(str(at))
                # An action's too, whose hour the prompt gives as due_at (AD-135)
                due = {t.id: due_at(t) if t.action else t.target_time for t in chosen}
                chosen = [t for t in chosen if due[t.id] and parse_time(due[t.id]) == hour]
        if every or len(chosen) <= 1:
            return chosen
        return chosen[:1] if named else []

    def get_timers(self, client: str | None = None) -> list[Timer]:
        """Active timers by fire time, those `client` sees: its site's satellite's, and the ones that
        browser of the web app set away from home (AD-070); with no client, the satellite's alone."""
        return sorted(
            [t for t in self.timers.values() if t.is_active and (t.satellite or t.client == client)],
            key=lambda t: t.fire_at,
        )

    def cancel_all(self):
        """Cancel all active timers, the saved ones left as they are (AD-127)."""
        for timer in list(self.timers.values()):
            timer.is_active = False
            if timer.task and not timer.task.done():
                timer.task.cancel()
        self.timers.clear()

    async def _run_timer(self, timer: Timer, on_event: TimerCallback):
        """Run a timer: send STARTED, then FINISHED when it fires."""
        try:
            await on_event(VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_STARTED, timer)
            # The satellite counts down from STARTED itself, as with Home Assistant: an UPDATED every
            # second sent 28,800 events for an 8-hour alarm
            await asyncio.sleep(max(0.0, timer.fire_at - time.time()))

            if timer.is_active:
                timer.is_active = False
                # Gone before it is rung, which may wait for the satellite: a restart then does not ring it twice
                self.timers.pop(timer.id, None)
                self.on_change()
                await on_event(VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_FINISHED, timer)
                logger.info(f"Timer finished: id={timer.id} name={timer.name}")

        except asyncio.CancelledError:
            logger.debug(f"Timer task cancelled: id={timer.id}")
        except Exception as e:
            logger.error(f"Timer error: {e}")


def _seconds_to(hour: int, minute: int) -> int:
    """Seconds to the next time it is hour:minute, tomorrow if it is past today."""
    now = datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    # From the target's own timestamp: subtracting naive datetimes counts wall-clock hours, and
    # « réveille-moi à 7h » said on 24 October at 23:00 rang at 6:00 (the clocks go back)
    return math.ceil(target.timestamp() - time.time())  # at it, not a second before: an action said due at 18:59


_IN = re.compile(r"(?:dans\s+)?(?:(\d+(?:[.,]\d+)?)\s*h(?:eures?)?)?\s*(?:(\d+)\s*(?:mn|min(?:ute)?s?)?)?")


def seconds_until(later: str) -> int:
    """When a deferred action is due, as the model writes it (AD-135): « dans 10 min », « dans 1 h 30 »; « à 19:00 »,
    « 7h », the next time it is that hour. A bare number is minutes. ValueError if it says none of these, or more than a
    day. The model writes « dans une demi-heure » as « dans 30 minutes »; « une heure » is read too."""
    said = re.sub(r"\bune?\b", "1", fold(str(later)).strip())
    if not said.startswith("dans") and re.fullmatch(r"(?:a\s*)?\d{1,2}\s*[h:]\s*(?:\d{2})?", said):
        return _seconds_to(*parse_time(said.removeprefix("a").replace(" ", "")))
    match = _IN.fullmatch(said)
    if not match or not any(match.groups()):
        raise ValueError(f"Cannot tell when: {later}")
    seconds = round(float((match[1] or "0").replace(",", ".")) * 3600) + int(match[2] or 0) * 60
    if not 0 < seconds <= 24 * 3600:
        raise ValueError(f"Not within a day: {later}")
    return seconds


def _same_name(a: str, b: str) -> bool:
    """Two timer names alike, the one said plural or not, accents or not: « les rappels » are the timers « Rappel »."""

    def singular(name: str) -> str:
        return " ".join(word.rstrip("sx") for word in fold(name).split())

    return singular(a) == singular(b)


def parse_time(time_str: str) -> tuple[int, int]:
    """Parse a time string like '7:00', '07:00', '7h', '7h30', '9 h 30' into (hour, minute); ValueError else."""
    time_str = time_str.strip().lower()
    # "7h30", "07h00", "7h", then "7:00", "07:00"
    separator = "h" if "h" in time_str else ":" if ":" in time_str else None
    if separator:
        hour, minute = time_str.split(separator, 1)
        hour, minute = int(hour), int(minute) if minute.strip() else 0
        if 0 <= hour < 24 and 0 <= minute < 60:
            return hour, minute
    raise ValueError(f"Cannot parse time: {time_str}")


def _format_remaining(seconds: int) -> str:
    """Format remaining seconds into a French human-readable string."""
    if seconds >= 3600:
        h = seconds // 3600
        m = (seconds % 3600) // 60
        return f"{h}h{m:02d}" if m else f"{h}h"
    if seconds >= 60:
        m = seconds // 60
        s = seconds % 60
        return f"{m}min{s:02d}s" if s else f"{m}min"
    return f"{seconds}s"


def due_at(timer: Timer) -> str:
    """The time it is due, HH:MM."""
    return datetime.fromtimestamp(timer.fire_at).strftime("%H:%M")


def format_timers_for_prompt(timers: list[Timer]) -> str:
    """Format active timers for inclusion in the LLM system prompt."""
    if not timers:
        return ""
    parts = []
    for t in timers:
        remaining = _format_remaining(t.seconds_left)
        if t.action:
            parts.append(f"action « {t.name} » prévue à {due_at(t)} ({remaining} restantes)")
        elif t.is_alarm and t.target_time:
            label = f'"{t.name}" ' if t.name else ""
            parts.append(f"alarme {label}pour {t.target_time} ({remaining} restantes)")
        else:
            label = f'"{t.name}" ' if t.name else ""
            total = _format_remaining(t.total_seconds)
            parts.append(f"timer {label}de {total} ({remaining} restantes)")
    return "Minuteurs/alarmes en cours (tu les as programmés, donne ces infos si l'utilisateur demande): " + ", ".join(
        parts
    )
