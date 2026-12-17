"""DynamoDB. Config: ``table`` (required), ``region``.
Table: partition key ``key`` (string). Enable TTL on attribute ``ttl``; expiry is also checked on read.
Values are stored as JSON text in attribute ``value``."""
from __future__ import annotations

import json
import time

from ..errors import DefinitionError
from . import Store


class DynamoStore(Store):
    def __init__(self, name, config, root):
        super().__init__(name, config, root)
        if not config.get("table"):
            raise DefinitionError(f"store '{name}': type dynamodb needs 'table'")
        import boto3

        self.table = boto3.resource("dynamodb", region_name=config.get("region")).Table(config["table"])

    def get(self, keys):
        now, out = time.time(), {}
        for k in keys:
            item = self.table.get_item(Key={"key": k}).get("Item")
            if item and float(item["ttl"]) > now:
                out[k] = json.loads(item["value"])
        return out

    def put(self, items, ttl):
        expires = int(time.time() + ttl)
        with self.table.batch_writer() as batch:
            for k, v in items.items():
                batch.put_item(Item={"key": k, "ttl": expires, "value": json.dumps(v, ensure_ascii=False)})
