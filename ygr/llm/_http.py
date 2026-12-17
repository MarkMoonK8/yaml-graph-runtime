"""Minimal JSON-over-HTTPS client shared by HTTP-based providers (stdlib only)."""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Iterator

from ..errors import LLMError, RetryableLLMError

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def post_json(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        cls = RetryableLLMError if e.code in RETRY_STATUS else LLMError
        raise cls(f"HTTP {e.code} from {url}: {detail}") from None
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
        raise RetryableLLMError(f"network error calling {url}: {e}") from None


def post_sse(url: str, body: dict, headers: dict, timeout: float) -> Iterator[tuple[str, dict]]:
    """POST and read a server-sent event stream: yields (event name, JSON data) pairs.
    Errors before the first byte are classified like ``post_json``."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream", **headers})
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        cls = RetryableLLMError if e.code in RETRY_STATUS else LLMError
        raise cls(f"HTTP {e.code} from {url}: {detail}") from None
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
        raise RetryableLLMError(f"network error calling {url}: {e}") from None
    event, data = "message", []
    try:
        with r:
            for raw in r:
                line = raw.decode("utf-8").rstrip("\r\n")
                if not line:
                    if data:
                        payload = "\n".join(data)
                        if payload.strip() != "[DONE]":
                            yield event, json.loads(payload)
                    event, data = "message", []
                elif line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data.append(line[5:].lstrip())
    except (socket.timeout, TimeoutError, ConnectionError) as e:
        raise RetryableLLMError(f"stream from {url} broke off: {e}") from None
