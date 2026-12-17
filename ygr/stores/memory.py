"""In-process store. Lost when the process ends; for tests and one-off runs."""
from __future__ import annotations

import copy
import threading
import time

from . import Store


class MemoryStore(Store):
    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        self._data: dict[str, tuple[float, object]] = {}      # key -> (expires, value)
        self._lock = threading.Lock()

    def get(self, keys):
        now = time.time()
        with self._lock:
            return {k: copy.deepcopy(self._data[k][1]) for k in keys if k in self._data and self._data[k][0] > now}

    def put(self, items, ttl):
        expires = time.time() + ttl
        with self._lock:
            self._data.update({k: (expires, copy.deepcopy(v)) for k, v in items.items()})
