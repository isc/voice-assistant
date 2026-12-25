"""Weather via Open-Meteo API (free, no API key)."""

import json
import logging
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


def _error(message: str) -> str:
    """A tool result the LLM reads as a failure, accents kept."""
    return json.dumps({"error": message}, ensure_ascii=False)


# WMO weather codes → French descriptions
_WMO_CODES = {
    0: "ciel dégagé",
    1: "plutôt dégagé",
    2: "partiellement nuageux",
    3: "couvert",
    45: "brouillard",
    48: "brouillard givrant",
    51: "bruine légère",
    53: "bruine",
    55: "bruine forte",
    56: "bruine verglaçante",
    57: "forte bruine verglaçante",
    61: "pluie légère",
    63: "pluie",
    65: "forte pluie",
    66: "pluie verglaçante",
    67: "forte pluie verglaçante",
    71: "neige légère",
    73: "neige",
    75: "forte neige",
    77: "neige en grains",
    80: "averses légères",
    81: "averses",
    82: "fortes averses",
    85: "averses de neige",
    86: "fortes averses de neige",
    95: "orage",
    96: "orage avec grêle",
    99: "orage violent avec grêle",
}


async def _geocode(city: str) -> Optional[tuple[float, float, str]]:
    """Resolve city name to (lat, lon, display_name) via Open-Meteo geocoding. None for a town it does not know; raises
    when it does not answer."""
    url = "https://geocoding-api.open-meteo.com/v1/search"
    # Encoded: « Saint-Jean-de-Luz & co », an accent or a space must not break the query
    params = {"name": city, "count": 1, "language": "fr"}
    async with aiohttp.ClientSession() as session:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=5)) as r:
            r.raise_for_status()
            results = (await r.json()).get("results")
    if not results:
        return None
    loc = results[0]
    return loc["latitude"], loc["longitude"], loc["name"]


async def get_weather(location: str = "", home: Optional[dict] = None) -> str:
    """Fetch weather and return structured JSON string for the LLM to interpret.

    No location means the home, as configured in Home Assistant."""
    city = (location or "").strip()
    if city:
        try:
            geo = await _geocode(city)
        except Exception as e:  # not « Ville Paris introuvable », the network down
            logger.error(f"Geocoding error: {e!r}")
            return _error("API météo indisponible")
        if not geo:
            return _error(f"Ville {city} introuvable")
        lat, lon, display_name = geo
    elif home and home.get("latitude") is not None:
        lat, lon, display_name = home["latitude"], home["longitude"], "la maison"
    else:
        return _error("Ville non précisée")

    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,apparent_temperature,weather_code"
        f"&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code"
        f"&timezone=auto&forecast_days=5"
    )

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as r:
                if r.status != 200:
                    return _error("API météo indisponible")
                data = await r.json()
    except Exception as e:
        logger.error(f"Weather API error: {e}")
        return _error("API météo indisponible")

    current = data.get("current", {})
    daily = data.get("daily", {})

    # Build structured result for the LLM
    result = {
        "ville": display_name,
        "maintenant": {
            "temperature": current.get("temperature_2m"),
            "ressenti": current.get("apparent_temperature"),
            "conditions": _WMO_CODES.get(current.get("weather_code", -1), "inconnu"),
        },
        "previsions": [],
    }

    days = daily.get("time", [])
    maxs = daily.get("temperature_2m_max", [])
    mins = daily.get("temperature_2m_min", [])
    rain = daily.get("precipitation_probability_max", [])
    codes = daily.get("weather_code", [])

    for i, day in enumerate(days):
        result["previsions"].append(
            {
                "date": day,
                "min": mins[i] if i < len(mins) else None,
                "max": maxs[i] if i < len(maxs) else None,
                "pluie_pct": rain[i] if i < len(rain) else None,
                "conditions": _WMO_CODES.get(codes[i], "inconnu") if i < len(codes) else "inconnu",
            }
        )

    return json.dumps(result, ensure_ascii=False)
