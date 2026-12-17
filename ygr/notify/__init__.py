"""Notification channels.

One declaration per file under ``notify/``. The file name is the channel name and, unless
``type`` says otherwise, also its type::

    # notify/team.yaml
    type: slack
    token: ${env.SLACK_BOT_TOKEN}
    channel: ${env.SLACK_CHANNEL}

``type`` is a name from ``CHANNELS`` (built-in: log, slack), a ``Notifier`` subclass
(``"module:Class"`` / ``"file.py:Class"``), or a plain function ``func(config, text)``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from ..plugins import Registry, load_object


class Notifier(ABC):
    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config

    @abstractmethod
    def send(self, text: str) -> Any:
        """Deliver ``text``. Raise on failure."""


class FunctionNotifier(Notifier):
    def __init__(self, name: str, config: dict, fn: Callable[[dict, str], Any]):
        super().__init__(name, config)
        self.fn = fn

    def send(self, text: str) -> Any:
        return self.fn(self.config, text)


CHANNELS: Registry[Notifier] = Registry("notify type", Notifier, {
    "log": "ygr.notify.log:LogNotifier",
    "slack": "ygr.notify.slack:SlackNotifier",
})


def create(name: str, config: dict, root: Path) -> Notifier:
    kind = str(config.get("type", name))
    if ":" in kind:
        obj = load_object(kind, root)
        if callable(obj) and not isinstance(obj, type):
            return FunctionNotifier(name, config, obj)
    return CHANNELS.resolve(kind, root)(name, config)
