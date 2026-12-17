"""rain-alert end to end, offline: the weather API is faked and the model is scripted."""
import io
import json
import urllib.request

import pytest
import yaml

from ygr import Runtime

GEO = {"results": [{"name": "Seoul", "country": "South Korea", "latitude": 37.57, "longitude": 126.98}]}


def weather(chance: int):
    return {"daily": {"time": ["2026-12-17", "2026-12-18"], "precipitation_probability_max": [0, chance],
                      "precipitation_sum": [0, 6.0], "temperature_2m_max": [4, 5], "temperature_2m_min": [-2, 0]}}


@pytest.fixture
def setup(copy_project, monkeypatch):
    proj = copy_project("rain-alert")

    def install(chance: int) -> str:
        def urlopen(url, timeout=None):
            return io.BytesIO(json.dumps(GEO if "geocoding" in url else weather(chance)).encode())
        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        rain = chance >= 50
        answer = {"city": "Seoul", "date": "2026-12-18", "rain": rain, "chance": chance,
                  "summary": "Take an umbrella." if rain else "No rain."}
        f = proj / "test-mock.yaml"
        f.write_text(yaml.safe_dump({"rain-alert": {"write": [{"text": answer}]}}))
        return str(f)
    return proj, install


def test_rain_sends_a_reminder(setup):
    proj, install = setup
    run = Runtime(proj).invoke("rain-alert", mock=install(80))
    assert run.status == "completed" and run.path == ["fetch", "write", "decide", "remind"]
    assert run.state["fetch"]["precipitation_probability_max"] == 80          # tool node, no LLM
    assert "80" in run.state["write"]["input"]
    assert run.state["remind"]["ok"]


def test_no_rain_ends_quietly(setup):
    proj, install = setup
    run = Runtime(proj).invoke("rain-alert", {"city": "Seoul"}, mock=install(0))
    assert run.status == "completed" and run.path == ["fetch", "write", "decide"]


def test_bundled_mock_script(setup):
    proj, install = setup
    install(80)
    run = Runtime(proj).invoke("rain-alert", mock=str(proj / "graphs" / "rain-alert" / "mock.yaml"))
    assert run.status == "completed" and run.state["decide"]["passed"]
