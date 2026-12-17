"""S3: one object per key, so concurrent runs never overwrite each other.
Config: ``bucket`` (required), ``prefix`` (default ygr/state/), ``region``.
Add a lifecycle rule on the prefix to delete old objects; expiry is also checked on read."""
from __future__ import annotations

import json
import time
from urllib.parse import quote

from ..errors import DefinitionError
from . import Store


class S3Store(Store):
    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        if not config.get("bucket"):
            raise DefinitionError(f"store '{name}': type s3 needs 'bucket'")
        import boto3

        self.s3 = boto3.client("s3", region_name=config.get("region"))
        self.bucket = config["bucket"]
        self.prefix = config.get("prefix", "ygr/state/")

    def _key(self, key: str) -> str:
        return self.prefix + quote(key, safe="")

    def get(self, keys):
        now, out = time.time(), {}
        for k in keys:
            try:
                body = self.s3.get_object(Bucket=self.bucket, Key=self._key(k))["Body"].read()
            except self.s3.exceptions.NoSuchKey:
                continue
            item = json.loads(body)
            if item["expires"] > now:
                out[k] = item["value"]
        return out

    def put(self, items, ttl):
        expires = time.time() + ttl
        for k, v in items.items():
            self.s3.put_object(Bucket=self.bucket, Key=self._key(k), ContentType="application/json",
                               Body=json.dumps({"expires": expires, "value": v}, ensure_ascii=False))
