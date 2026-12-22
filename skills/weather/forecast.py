"""Weather lookup, using Open-Meteo (free, no API key). ``input`` comes from the graph."""
import json
import urllib.parse
import urllib.request


def _get(url: str, params: dict) -> dict:
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def forecast(config: dict, input: dict) -> dict:
    """Tomorrow's precipitation forecast for a city: probability (%), amount (mm), temperatures (°C)."""
    city = input["city"]
    places = _get("https://geocoding-api.open-meteo.com/v1/search", {"name": city, "count": 1}).get("results")
    if not places:
        raise ValueError(f"city not found: {city}")
    p = places[0]
    daily = _get("https://api.open-meteo.com/v1/forecast", {
        "latitude": p["latitude"], "longitude": p["longitude"], "timezone": "auto", "forecast_days": 2,
        "daily": "precipitation_probability_max,precipitation_sum,temperature_2m_max,temperature_2m_min",
    })["daily"]
    return {
        "city": p["name"], "country": p.get("country"), "date": daily["time"][1],
        "precipitation_probability_max": daily["precipitation_probability_max"][1],
        "precipitation_sum_mm": daily["precipitation_sum"][1],
        "temperature_max": daily["temperature_2m_max"][1],
        "temperature_min": daily["temperature_2m_min"][1],
    }
