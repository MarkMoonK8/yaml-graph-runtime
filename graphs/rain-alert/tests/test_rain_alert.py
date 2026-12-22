"""rain-alert end to end, offline: the weather API is faked and the model is scripted."""
import io
import json
import urllib.request

import pytest
import yaml

from ygr import Runtime

G = "rain-alert"
GEO = {"results": [{"name": "Seoul", "country": "South Korea", "latitude": 37.57, "longitude": 126.98}]}


def weather(chance: int):
    return {"daily": {"time": ["2026-12-17", "2026-12-18"], "precipitation_probability_max": [0, chance],
                      "precipitation_sum": [0, 6.0], "temperature_2m_max": [4, 5], "temperature_2m_min": [-2, 0]}}


@pytest.fixture
def setup(copy_project, monkeypatch):
    proj = copy_project(G)

    def install(chance: int, places=GEO) -> str:
        def urlopen(url, timeout=None):
            return io.BytesIO(json.dumps(places if "geocoding" in url else weather(chance)).encode())
        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        rain = chance >= 50
        answer = {"reason": f"{chance}%", "next": ["remind"] if rain else [], "about": ["Seoul"] if rain else [],
                  "text": "Take an umbrella." if rain else ""}
        f = proj / "test-mock.yaml"
        f.write_text(yaml.safe_dump({G: {"judge": [{"text": answer}]}}))
        return str(f)
    return proj, install


def test_rain_sends_a_reminder(setup):
    proj, install = setup
    run = Runtime(proj).invoke(G, mock=install(80))
    assert run.status == "completed" and run.path == ["forecast", "judge", "remind"]
    assert run.state["forecast"]["precipitation_probability_max"] == 80       # a skill, no LLM
    assert "80" in run.state["judge"]["input"]
    assert run.state["remind"] == {"ok": True, "text": "Take an umbrella."}


def test_no_rain_ends_quietly(setup):
    proj, install = setup
    run = Runtime(proj).invoke(G, {"city": "Seoul"}, mock=install(0))
    assert run.status == "completed" and run.path == ["forecast", "judge"]


def test_unknown_city_fails_with_the_reason(setup):
    proj, install = setup
    run = Runtime(proj).invoke(G, {"city": "Nowhere"}, mock=install(0, places={}))
    assert run.status == "failed" and "city not found: Nowhere" in run.error


def test_bundled_mock_script(setup):
    proj, install = setup
    install(80)
    run = Runtime(proj).invoke(G, mock=str(proj / "graphs" / G / "mock.yaml"))
    assert run.status == "completed" and run.path[-1] == "remind"
