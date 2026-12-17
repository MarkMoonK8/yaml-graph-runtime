"""Stores: a small key/value store with expiry, behind two roles a graph can give it:

checkpointer   thread state, one checkpoint per superstep (needed for interrupts, threads,
               history and replay)
store          long-term memory shared across threads (cooldowns, the memory tools of
               agent nodes, node caches)

Stores are optional: a graph without interrupts, cooldowns, memory or caching needs none.
One declaration per file under ``stores/``; the file name is the store name and, unless
``type`` says otherwise, also its type::

    # stores/shared.yaml
    type: s3
    bucket: my-bucket
    prefix: ygr/

Built-in types: memory, file, s3, dynamodb. Anything else (MySQL, Redis, ...) is a
``Store`` subclass referenced as ``type: "module:Class"`` or ``type: "file.py:Class"``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..plugins import Registry


class Store(ABC):
    """Key -> JSON-serializable value, each with a time to live.

    The engine namespaces its keys (``ckpt/...``, ``thread/...``, ``cooldown/...``, ``memory/...``,
    ``cache/...``), so one store can serve many graphs and both roles. Stores only save and fetch; meaning is the engine's concern.
    """

    def __init__(self, name: str, config: dict, root: Path):
        self.name = name
        self.config = config
        self.root = root

    @abstractmethod
    def get(self, keys: list[str]) -> dict[str, Any]:
        """Values for the keys that exist and have not expired."""

    @abstractmethod
    def put(self, items: dict[str, Any], ttl: int) -> None:
        """Save ``items``; the store may forget them after ``ttl`` seconds."""

    def get_one(self, key: str) -> Any:
        return self.get([key]).get(key)


TYPES: Registry[Store] = Registry("store type", Store, {
    "memory": "ygr.stores.memory:MemoryStore",
    "file": "ygr.stores.file:FileStore",
    "s3": "ygr.stores.s3:S3Store",
    "dynamodb": "ygr.stores.dynamodb:DynamoStore",
})


def create(name: str, config: dict, root: Path) -> Store:
    config = dict(config)
    return TYPES.resolve(str(config.pop("type", name)), root)(name, config, root)
