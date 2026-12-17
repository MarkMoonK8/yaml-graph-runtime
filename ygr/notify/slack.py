"""Slack channel via chat.postMessage. Config: ``token``, ``channel``, optional ``timeout``."""
from __future__ import annotations

import json
import urllib.request
from typing import Any

from ..errors import NotifyError
from . import Notifier


class SlackNotifier(Notifier):
    URL = "https://slack.com/api/chat.postMessage"

    def send(self, text: str) -> Any:
        token, channel = self.config.get("token"), self.config.get("channel")
        if not token or not channel:
            raise NotifyError(f"notify '{self.name}': 'token' and 'channel' are required")
        req = urllib.request.Request(
            self.URL,
            data=json.dumps({"channel": channel, "text": text}).encode("utf-8"),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=utf-8"},
        )
        with urllib.request.urlopen(req, timeout=float(self.config.get("timeout", 15))) as r:
            res = json.loads(r.read().decode("utf-8"))
        if not res.get("ok"):
            raise NotifyError(f"notify '{self.name}': slack error {res.get('error', 'unknown')}")
        return {"ok": True, "ts": res.get("ts")}
