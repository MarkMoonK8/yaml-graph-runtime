"""Log channel: writes to the 'ygr.notify' logger (stdout locally, CloudWatch on Lambda)."""
from __future__ import annotations

import logging
from typing import Any

from . import Notifier

log = logging.getLogger("ygr.notify")


class LogNotifier(Notifier):
    def send(self, text: str) -> Any:
        log.info("[%s] %s", self.config.get("prefix", self.name), text)
        return {"ok": True}
