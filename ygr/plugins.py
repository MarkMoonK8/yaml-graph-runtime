"""One extension mechanism for every pluggable part of the engine.

A ``Registry`` maps a short name to an implementation. Implementations are referenced
lazily, so optional dependencies are imported only when used. Anywhere a name is accepted,
a reference to your own implementation works too:

    "package.module:Name"     importable module
    "path/to/file.py:Name"    file inside the project (cannot leave the project root)

Registries: ``ygr.llm.PROVIDERS``, ``ygr.notify.CHANNELS``, ``ygr.stores.TYPES``.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
from pathlib import Path
from typing import Any, Generic, TypeVar

from .errors import DefinitionError

T = TypeVar("T")
_FILE_MODULES: dict[Path, Any] = {}


def load_object(ref: str, root: Path | None = None) -> Any:
    """Resolve ``"module:attr"`` or ``"file.py:attr"`` (relative to ``root``)."""
    target, sep, attr = ref.partition(":")
    if not sep or not attr:
        raise DefinitionError(f"invalid reference '{ref}' (expected 'module:name' or 'file.py:name')")
    if target.endswith(".py"):
        if root is None:
            raise DefinitionError(f"file reference '{ref}' needs a project root")
        root = root.resolve()
        path = (root / target).resolve()
        if root not in path.parents:
            raise DefinitionError(f"reference leaves the project: {target}")
        if not path.exists():
            raise DefinitionError(f"file not found: {target}")
        module = _FILE_MODULES.get(path)
        if module is None:
            name = "ygr_user_" + hashlib.sha1(str(path).encode()).hexdigest()[:12]
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise DefinitionError(f"cannot load {target}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _FILE_MODULES[path] = module
    else:
        try:
            module = importlib.import_module(target)
        except ImportError as e:
            raise DefinitionError(f"cannot import '{target}': {e}") from None
    obj = getattr(module, attr, None)
    if obj is None:
        raise DefinitionError(f"'{target}' has no '{attr}'")
    return obj


class Registry(Generic[T]):
    """Name -> implementation (class or lazy ``"module:Name"``), checked against a base class."""

    def __init__(self, kind: str, base: type[T], builtins: dict[str, Any] | None = None):
        self.kind = kind
        self.base = base
        self._items: dict[str, Any] = dict(builtins or {})

    def register(self, name: str, impl: type[T] | str) -> None:
        self._items[name] = impl

    def names(self) -> list[str]:
        return sorted(self._items)

    def resolve(self, name: str, root: Path | None = None) -> type[T]:
        ref = self._items.get(name)
        if ref is None:
            if ":" not in name:
                raise DefinitionError(f"unknown {self.kind} '{name}' (built-in: {', '.join(self.names())}, "
                                      f"or 'module:Name' / 'file.py:Name')")
            ref = name
        impl = load_object(ref, root) if isinstance(ref, str) else ref
        if not (isinstance(impl, type) and issubclass(impl, self.base)):
            raise DefinitionError(f"{self.kind} '{name}' is not a {self.base.__module__}.{self.base.__name__} subclass")
        return impl
