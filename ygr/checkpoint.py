"""LangGraph checkpointer on top of any Store (file, S3, DynamoDB...), so interrupted threads survive
between Lambda invocations.

Keys (one store can hold many graphs and threads)::

    lg/<graph>/<thread>                       checkpoint ids per namespace, oldest first
    lg/<graph>/<thread>/<ns>/<id>             one checkpoint
    lg/<graph>/<thread>/<ns>/<id>/writes      results of tasks that finished before the step did
"""
from __future__ import annotations

import base64
import threading
from typing import Any, Iterator

from langgraph.checkpoint.base import (WRITES_IDX_MAP, BaseCheckpointSaver, CheckpointTuple, get_checkpoint_id,
                                       get_checkpoint_metadata, writes_sort_key)

from .stores import Store


class StoreSaver(BaseCheckpointSaver):
    def __init__(self, store: Store, graph: str, ttl: int):
        super().__init__()
        self.store, self.graph, self.ttl = store, graph, ttl
        self._lock = threading.RLock()                 # parallel tasks report their writes at the same time

    # ------------------------------------------------------------ encoding
    def _dump(self, value: Any) -> list[str]:
        kind, data = self.serde.dumps_typed(value)
        return [kind, base64.b64encode(data).decode()]

    def _load(self, saved: list[str]) -> Any:
        return self.serde.loads_typed((saved[0], base64.b64decode(saved[1])))

    def _thread(self, thread: str) -> str:
        return f"lg/{self.graph}/{thread}"

    def _key(self, thread: str, ns: str, cid: str) -> str:
        return f"{self._thread(thread)}/{ns}/{cid}"

    def _ids(self, thread: str) -> dict[str, list[str]]:
        return self.store.get_one(self._thread(thread)) or {}

    # ------------------------------------------------------------ writing
    def put(self, config, checkpoint, metadata, new_versions):
        where = config["configurable"]
        thread, ns, cid = where["thread_id"], where.get("checkpoint_ns", ""), checkpoint["id"]
        with self._lock:
            ids = self._ids(thread)
            if cid not in ids.setdefault(ns, []):
                ids[ns] = sorted([*ids[ns], cid])      # checkpoint ids sort by time
            self.store.put({self._key(thread, ns, cid): {
                "checkpoint": self._dump(checkpoint), "parent": where.get("checkpoint_id"),
                "metadata": self._dump(get_checkpoint_metadata(config, metadata))}}, ttl=self.ttl)
            self.store.put({self._thread(thread): ids}, ttl=self.ttl)
        return {"configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": cid}}

    def put_writes(self, config, writes, task_id, task_path=""):
        where = config["configurable"]
        key = self._key(where["thread_id"], where.get("checkpoint_ns", ""), where["checkpoint_id"]) + "/writes"
        with self._lock:
            saved = self.store.get_one(key) or []
            by_id = {(w["task"], w["idx"]): w for w in saved}
            for i, (channel, value) in enumerate(writes):
                idx = WRITES_IDX_MAP.get(channel, i)
                if idx >= 0 and (task_id, idx) in by_id:
                    continue                           # already saved; special writes (errors...) are replaced
                by_id[(task_id, idx)] = {"task": task_id, "idx": idx, "path": task_path, "channel": channel,
                                         "value": self._dump(value)}
            self.store.put({key: list(by_id.values())}, ttl=self.ttl)

    def delete_thread(self, thread_id):
        self.store.put({self._thread(thread_id): {}}, ttl=0)

    # ------------------------------------------------------------ reading
    def _tuple(self, thread: str, ns: str, cid: str) -> CheckpointTuple | None:
        key = self._key(thread, ns, cid)
        found = self.store.get([key, f"{key}/writes"])
        saved = found.get(key)
        if saved is None:
            return None
        writes = sorted(found.get(f"{key}/writes") or [], key=lambda w: writes_sort_key(w["path"], w["task"], w["idx"]))

        def config(c: str) -> dict:
            return {"configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": c}}
        return CheckpointTuple(config=config(cid), checkpoint=self._load(saved["checkpoint"]),
                               metadata=self._load(saved["metadata"]),
                               parent_config=config(saved["parent"]) if saved["parent"] else None,
                               pending_writes=[(w["task"], w["channel"], self._load(w["value"])) for w in writes])

    def get_tuple(self, config):
        where = config["configurable"]
        thread, ns = where["thread_id"], where.get("checkpoint_ns", "")
        cid = get_checkpoint_id(config)
        if not cid:
            ids = self._ids(thread).get(ns)
            if not ids:
                return None
            cid = ids[-1]
        return self._tuple(thread, ns, cid)

    def list(self, config, *, filter=None, before=None, limit=None) -> Iterator[CheckpointTuple]:
        if config is None:
            raise NotImplementedError("list needs a thread_id")
        where = config["configurable"]
        thread, only, stop = where["thread_id"], get_checkpoint_id(config), get_checkpoint_id(before) if before else None
        for ns, ids in self._ids(thread).items():
            if where.get("checkpoint_ns") is not None and ns != where["checkpoint_ns"]:
                continue
            for cid in reversed(ids):
                if (only and cid != only) or (stop and cid >= stop):
                    continue
                if limit is not None and limit <= 0:
                    return
                t = self._tuple(thread, ns, cid)
                if t is None or (filter and any(t.metadata.get(k) != v for k, v in filter.items())):
                    continue
                limit = None if limit is None else limit - 1
                yield t
