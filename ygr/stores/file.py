"""JSON file on local disk. Config: ``path`` (default .ygr/<name>.json, relative to the project).
Not for Lambda: the disk does not survive between invocations. Safe across the threads of one
process (parallel tasks); not across processes."""
from __future__ import annotations

import json
import threading
import time

from . import Store


class FileStore(Store):
    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        self.path = root / config.get("path", f".ygr/{name}.json")
        self._lock = threading.Lock()

    def _load(self) -> dict[str, dict]:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def get(self, keys):
        with self._lock:
            data = self._load()
        now = time.time()
        return {k: data[k]["value"] for k in keys if k in data and data[k]["expires"] > now}

    def put(self, items, ttl):
        with self._lock:
            self._put(items, ttl)

    def _put(self, items, ttl):
        now = time.time()
        data = {k: v for k, v in self._load().items() if v["expires"] > now}     # drop expired
        data.update({k: {"expires": now + ttl, "value": v} for k, v in items.items()})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str))
        tmp.replace(self.path)
