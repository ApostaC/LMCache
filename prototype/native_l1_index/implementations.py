# SPDX-License-Identifier: Apache-2.0
"""Discover the L1 index implementations that can run in this environment.

The Python baseline is always present. The native modules are picked up when
they import; a missing module is reported, not raised, so tests and the
benchmark run with whatever has been built.
"""

# Standard
from collections.abc import Callable
from dataclasses import dataclass
import importlib

# Third Party
from interface import L1IndexProtocol

# Name -> module that exports ``L1Index``; None marks the baseline.
NATIVE_MODULES: dict[str, str] = {
    "cpp": "lmcache_l1_index_cpp",
    "rust": "lmcache_l1_index_rs",
}
ALL_NAMES: tuple[str, ...] = ("python", *NATIVE_MODULES)


@dataclass(frozen=True)
class Implementation:
    """One importable implementation of ``L1IndexProtocol``."""

    name: str
    """Short name: ``python``, ``cpp`` or ``rust``."""

    factory: Callable[..., L1IndexProtocol]
    """Called as ``factory(hash_len)``; the baseline also takes ``capacity``."""

    @property
    def is_baseline(self) -> bool:
        """Whether this is the Python baseline over ``DramL1Manager``."""
        return self.name == "python"

    def create(self, hash_len: int, capacity: int) -> L1IndexProtocol:
        """Create an empty index.

        Args:
            hash_len: Chunk hash length in bytes.
            capacity: Objects the baseline's memory pool must hold at once;
                ignored by the native modules, which own no memory.

        Returns:
            A new index.
        """
        if self.is_baseline:
            return self.factory(hash_len, capacity=capacity)
        return self.factory(hash_len)


def load(name: str) -> Implementation:
    """Import one implementation by name.

    Args:
        name: One of :data:`ALL_NAMES`.

    Returns:
        The implementation.

    Raises:
        ImportError: If its module cannot be imported.
        KeyError: If ``name`` is not known.
    """
    if name == "python":
        # Third Party
        from baseline import BaselineL1Index

        return Implementation(name, BaselineL1Index)
    module = importlib.import_module(NATIVE_MODULES[name])
    return Implementation(name, module.L1Index)


def available() -> tuple[list[Implementation], dict[str, str]]:
    """Import every implementation that can be imported.

    Returns:
        ``(implementations, missing)``: the importable ones in
        :data:`ALL_NAMES` order, and the import error of each missing one.
    """
    found: list[Implementation] = []
    missing: dict[str, str] = {}
    for name in ALL_NAMES:
        try:
            found.append(load(name))
        except ImportError as exc:
            missing[name] = str(exc)
    return found, missing


def close(index: L1IndexProtocol) -> None:
    """Release resources an index holds beyond the interface (the baseline's
    memory pool); a no-op for the native modules."""
    closer = getattr(index, "close", None)
    if closer is not None:
        closer()
