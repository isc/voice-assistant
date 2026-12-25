---
paths:
  - "weather.py"
  - "places.py"
  - "calendar_client.py"
  - "setup_calendar.py"
---

# Weather, places and the calendar

## Files

- `weather.py`: Open-Meteo weather API: geocoding, current conditions, 5-day forecast (French)
- `places.py`: Shops and places from OpenStreetMap, nearest to the home first: address, phone, the week's opening hours read by opening-hours-py; an event's place as its address (`address_of`, AD-072); a place's names in every language and its bounds, for the photos (`osm_place`, AD-112)
- `calendar_client.py`: Google Calendar client: OAuth2, event queries, event creation, changes to an event in place (`update_event`: the conversation's own first among titles that match as well, AD-072) and its deletion (`delete_event`, a tool of its own: one event, found by its day and every word that names it, where a change takes most of them: none when they name several or its title lacks one, what was found said instead, AD-133, AD-147). An event's hours are read as « de 10:55 à 15:15 », in one piece: of `start` and `end` apart, a flight's start was said as when it arrives; a date the request gives another weekday (« le samedi 1er janvier », a Friday) is said back as it is (`_weekday_slip`). `create_event` runs only for a request that asks for it by a word (« ajoute », « note », « mets », « rappelle-moi »…) or follows an event made, changed or offered (`asks_event`): for a remark the server refuses the call and the model asks (AD-133). The hour not said, the model writes the moment (« 2026-12-18 matin », « week-end ») and the server gives the hour (`_HOURS`), which the result has the reply say; a `reminder` is notified at its start, an appointment as the calendar's owner set (AD-139). One per household, from the `token.json` of its folder; without one, no calendar tools (AD-128)
- `setup_calendar.py`: One-time OAuth setup script for Google Calendar (requires browser)
