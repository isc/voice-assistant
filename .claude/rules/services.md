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
- `calendar_client.py`: Google Calendar client: OAuth2, event queries, event creation, and changes to an event in place (`update_event`: the conversation's own first, AD-072), prompt summary. One per household, from the `token.json` of its folder; without one, no calendar tools (AD-128)
- `setup_calendar.py`: One-time OAuth setup script for Google Calendar (requires browser)
