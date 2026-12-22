"""One registry mechanism for providers and state backends."""
import pytest

from ygr.errors import DefinitionError
from ygr.plugins import Registry, load_object
from ygr.stores import TYPES, Store
from ygr.stores import create as create_store


def test_builtins_are_registered():
    assert TYPES.names() == ["dynamodb", "file", "memory", "s3"]


def test_project_file_reference_and_escape(tmp_path):
    (tmp_path / "x.py").write_text("VALUE = 42\n")
    assert load_object("x.py:VALUE", tmp_path) == 42
    with pytest.raises(DefinitionError, match="leaves the project"):
        load_object("../x.py:VALUE", tmp_path / "sub")
    with pytest.raises(DefinitionError, match="invalid reference"):
        load_object("nothing", tmp_path)


def test_registry_checks_base_class():
    class Base: ...
    reg = Registry("thing", Base, {"bad": "pathlib:Path"})
    with pytest.raises(DefinitionError, match="not a .*Base subclass"):
        reg.resolve("bad")
    with pytest.raises(DefinitionError, match="unknown thing 'nope'"):
        reg.resolve("nope")


def test_custom_state_type(tmp_path):
    (tmp_path / "mem.py").write_text(
        "import time\nfrom ygr.stores import Store\n"
        "class Mine(Store):\n    seen = {}\n"
        "    def get(self, keys):\n        return {k: self.seen[k] for k in keys if k in self.seen}\n"
        "    def put(self, items, ttl):\n        self.seen.update(items)\n")
    store = create_store("x", {"type": "mem.py:Mine"}, tmp_path)
    store.put({"a": 1}, 60)
    assert set(store.get(["a", "b"])) == {"a"}


@pytest.mark.parametrize("kind", ["memory", "file"])
def test_builtin_stores_expire(tmp_path, kind):
    store = create_store("s", {"type": kind}, tmp_path)
    store.put({"k": {"n": [1, "가"]}}, 60)
    store.put({"gone": 1}, -1)
    assert store.get(["k", "gone", "z"]) == {"k": {"n": [1, "가"]}}
    assert store.get_one("k") == {"n": [1, "가"]} and store.get_one("z") is None


@pytest.fixture
def s3(monkeypatch, tmp_path):
    """An S3 store on a fake client that honours IfMatch / IfNoneMatch. Returns (store, files)."""
    import io
    import sys
    import threading
    import types

    from botocore.exceptions import ClientError

    files, lock = {}, threading.Lock()

    class NoSuchKey(Exception): ...

    class Client:
        exceptions = types.SimpleNamespace(NoSuchKey=NoSuchKey)

        def get_object(self, Bucket, Key):
            with lock:
                if Key not in files:
                    raise NoSuchKey()
                body, version = files[Key]
            return {"Body": io.BytesIO(body), "ETag": version}

        def put_object(self, Bucket, Key, Body, ContentType, IfMatch=None, IfNoneMatch=None):
            with lock:
                current = files.get(Key, (None, None))[1]
                if IfMatch != current or (IfNoneMatch == "*") != (current is None):
                    raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
                files[Key] = (Body, str(int(current or 0) + 1))

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *a, **k: Client()))
    return lambda: create_store("s", {"type": "s3", "bucket": "b", "prefix": "p/"}, tmp_path), files


def test_s3_keeps_one_file_per_graph_and_drops_what_expired(s3):
    make, files = s3
    store = make()
    store.put({"once/watch/judge/slack/seoul:1": 1.0}, -1)            # expired
    store.put({"once/watch/judge/slack/a/b": 2.0, "once/other/x": 3.0, "cache/watch/n/d": ["가"]}, 60)
    assert set(files) == {"p/once/watch.json", "p/once/other.json", "p/cache/watch.json"}
    assert b"seoul:1" not in files["p/once/watch.json"][0]
    store.put({"once/watch/judge/slack/a/b": 5.0}, 60)                    # updated in place
    assert store.get(["once/watch/judge/slack/a/b", "once/watch/judge/slack/seoul:1", "cache/watch/n/d", "once/no/x"]) \
        == {"once/watch/judge/slack/a/b": 5.0, "cache/watch/n/d": ["가"]}


def test_s3_checkpoints_keep_their_own_files(s3):
    make, files = s3
    make().put({"lg/g/t": {}, "lg/g/t//c1": 1, "lg/g/t//c1/writes": 2}, 60)
    assert set(files) == {"p/lg/g/t.json", "p/lg/g/t//c1.json", "p/lg/g/t//c1/writes.json"}


def test_s3_runs_at_the_same_time_lose_nothing(s3):
    from concurrent.futures import ThreadPoolExecutor
    make, _ = s3
    stores = [make() for _ in range(4)]                                   # four processes, two tasks each
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: stores[i % 4].put({f"once/g/{i}": i}, 60), range(24)))
    assert len(stores[0].get([f"once/g/{i}" for i in range(24)])) == 24


def test_s3_needs_a_bucket(tmp_path):
    with pytest.raises(DefinitionError, match="bucket"):
        create_store("s", {"type": "s3"}, tmp_path)
