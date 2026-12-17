"""Checkpointer: thread state persisted per superstep, on top of any Store.

Keys (one store can hold many graphs and threads)::

    thread/<graph>/<thread_id>            head: latest checkpoint id and count
    ckpt/<graph>/<thread_id>/<n>          checkpoint n (0-based, never rewritten)

A checkpoint is the full picture needed to continue: channel values, the tasks to run next,
join barriers, pending interrupts, writes of tasks that already finished in an interrupted
superstep, and the parent checkpoint (so a fork from history keeps its lineage).

Without a declared store the checkpointer keeps everything in memory for the life of the
process: a graph still runs, it just cannot pause and be resumed later.
"""
from __future__ import annotations

import copy
import time
from typing import Any

from .stores import Store
from .stores.memory import MemoryStore


class Checkpointer:
    def __init__(self, store: Store | None, ttl: int):
        self.store = store or MemoryStore("ephemeral", {}, None)
        self.persistent = store is not None
        self.ttl = ttl

    @staticmethod
    def _head(graph: str, thread: str) -> str:
        return f"thread/{graph}/{thread}"

    @staticmethod
    def _key(graph: str, thread: str, n: int) -> str:
        return f"ckpt/{graph}/{thread}/{n:06d}"

    def head(self, graph: str, thread: str) -> dict | None:
        return self.store.get_one(self._head(graph, thread))

    def put(self, graph: str, thread: str, ckpt: dict) -> dict:
        head = self.head(graph, thread) or {"count": 0}
        n = head["count"]
        ckpt = copy.deepcopy(ckpt)
        ckpt.update(id=f"{n:06d}", ts=time.time())
        self.store.put({self._key(graph, thread, n): ckpt,
                        self._head(graph, thread): {"count": n + 1, "latest": ckpt["id"],
                                                    "status": ckpt.get("status"), "updated": ckpt["ts"]}},
                       ttl=self.ttl)
        return ckpt

    def get(self, graph: str, thread: str, checkpoint_id: str | None = None) -> dict | None:
        head = self.head(graph, thread)
        if head is None:
            return None
        cid = checkpoint_id or head["latest"]
        return self.store.get_one(self._key(graph, thread, int(cid)))

    def history(self, graph: str, thread: str) -> list[dict]:
        """Every checkpoint of the thread, newest first."""
        head = self.head(graph, thread)
        if head is None:
            return []
        keys = [self._key(graph, thread, n) for n in range(head["count"])]
        found = self.store.get(keys)
        return [found[k] for k in reversed(keys) if k in found]
