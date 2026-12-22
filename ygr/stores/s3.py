"""S3: one JSON file per graph and kind of record, updated in place, e.g. ``once/<graph>.json``.
Config: ``bucket`` (required), ``prefix`` (default ygr/state/), ``region``.

S3 cannot expire single records, so expired ones are dropped whenever a file is written and the
files do not pile up. A file is replaced only if nobody changed it since it was read; otherwise it
is read again, so runs at the same time do not lose each other's records.

Checkpoints (``lg/...``) are large and written at every step, so each keeps a file of its own. Those
stay in the bucket: add a lifecycle rule on ``<prefix>lg/`` if a graph uses them."""
from __future__ import annotations

import json
import random
import threading
import time
from urllib.parse import quote

from ..errors import DefinitionError, YgrError
from . import Store

ATTEMPTS = 10


class S3Store(Store):
    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        if not config.get("bucket"):
            raise DefinitionError(f"store '{name}': type s3 needs 'bucket'")
        import boto3

        self.s3 = boto3.client("s3", region_name=config.get("region"))
        self.bucket = config["bucket"]
        self.prefix = config.get("prefix", "ygr/state/")
        self._lock = threading.Lock()                  # parallel tasks of one run take turns

    def _file(self, key: str) -> str:
        """``once/<graph>/...`` -> ``once/<graph>.json``."""
        parts = key.split("/")
        if parts[0] != "lg":
            parts = parts[:2]
        return self.prefix + "/".join(quote(p, safe="") for p in parts) + ".json"

    def _by_file(self, keys) -> dict[str, list[str]]:
        files: dict[str, list[str]] = {}
        for k in keys:
            files.setdefault(self._file(k), []).append(k)
        return files

    def _read(self, file: str) -> tuple[dict, str | None]:
        """The records that have not expired, and the version they were read from."""
        try:
            found = self.s3.get_object(Bucket=self.bucket, Key=file)
        except self.s3.exceptions.NoSuchKey:
            return {}, None
        now = time.time()
        return {k: r for k, r in json.loads(found["Body"].read()).items() if r["expires"] > now}, found["ETag"]

    def get(self, keys):
        out = {}
        for file, wanted in self._by_file(keys).items():
            records = self._read(file)[0]
            out.update({k: records[k]["value"] for k in wanted if k in records})
        return out

    def put(self, items, ttl):
        expires = time.time() + ttl
        with self._lock:
            for file, keys in self._by_file(items).items():
                self._update(file, {k: {"expires": expires, "value": items[k]} for k in keys})

    def _update(self, file: str, new: dict) -> None:
        from botocore.exceptions import ClientError

        for attempt in range(ATTEMPTS):
            records, version = self._read(file)
            unchanged = {"IfMatch": version} if version else {"IfNoneMatch": "*"}
            try:
                self.s3.put_object(Bucket=self.bucket, Key=file, ContentType="application/json",
                                   Body=json.dumps({**records, **new}, ensure_ascii=False).encode("utf-8"), **unchanged)
                return
            except ClientError as e:
                if e.response["Error"]["Code"] not in ("PreconditionFailed", "ConditionalRequestConflict", "NoSuchKey"):
                    raise
            time.sleep(random.uniform(0, 0.1 * (attempt + 1)))      # someone else wrote it first
        raise YgrError(f"store '{self.name}': {file} kept changing, gave up after {ATTEMPTS} attempts")
