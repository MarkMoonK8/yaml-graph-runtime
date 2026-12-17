"""One registry mechanism for providers, channels and state backends."""
import pytest

from ygr.errors import DefinitionError
from ygr.notify import CHANNELS, Notifier
from ygr.notify import create as create_channel
from ygr.plugins import Registry, load_object
from ygr.stores import TYPES, Store
from ygr.stores import create as create_store


def test_builtins_are_registered():
    assert CHANNELS.names() == ["log", "slack"]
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


def test_custom_channel_class_and_function(tmp_path):
    (tmp_path / "ch.py").write_text(
        "from ygr.notify import Notifier\n"
        "class Upper(Notifier):\n    def send(self, text):\n        return text.upper()\n"
        "def plain(config, text):\n    return config['p'] + text\n")
    assert create_channel("a", {"type": "ch.py:Upper"}, tmp_path).send("hi") == "HI"
    assert create_channel("b", {"type": "ch.py:plain", "p": ">"}, tmp_path).send("hi") == ">hi"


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


def test_s3_store_one_object_per_key(monkeypatch, tmp_path):
    import io
    import sys
    import types

    objects = {}

    class NoSuchKey(Exception): ...

    class Client:
        exceptions = types.SimpleNamespace(NoSuchKey=NoSuchKey)

        def put_object(self, Bucket, Key, Body, **kw):
            objects[(Bucket, Key)] = Body

        def get_object(self, Bucket, Key):
            if (Bucket, Key) not in objects:
                raise NoSuchKey()
            return {"Body": io.BytesIO(objects[(Bucket, Key)].encode())}

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *a, **k: Client()))
    store = create_store("s", {"type": "s3", "bucket": "b"}, tmp_path)
    store.put({"cooldown/job/errorCode:E1": 123.0}, 60)
    assert list(objects) == [("b", "ygr/state/cooldown%2Fjob%2FerrorCode%3AE1")]
    assert store.get(["cooldown/job/errorCode:E1", "other"]) == {"cooldown/job/errorCode:E1": 123.0}
    with pytest.raises(DefinitionError, match="bucket"):
        create_store("s", {"type": "s3"}, tmp_path)
