# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the L1 index contract tests.

Every test that takes the ``index`` (or ``impl``) fixture runs once per
implementation in ``implementations.ALL_NAMES``; a native module that is not
importable is skipped with its import error.

A test marked ``@pytest.mark.baseline_gap("...")`` covers behavior the
Python baseline cannot provide because of a gap listed in ``baseline.py``.
On the baseline it is a strict xfail, so it fails loudly if the gap closes.
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
import sys

# Third Party
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Third Party
import implementations  # noqa: E402

HASH_LEN = 16
# Large enough for every test's live objects in the baseline's pool.
CAPACITY = 1 << 16

_FOUND, _MISSING = implementations.available()
_BY_NAME = {impl.name: impl for impl in _FOUND}


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "baseline_gap(reason): the Python baseline cannot satisfy this test "
        "because of a gap listed in baseline.py; strict xfail there",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    for item in items:
        gap = item.get_closest_marker("baseline_gap")
        callspec = getattr(item, "callspec", None)
        if gap is None or callspec is None:
            continue
        if callspec.params.get("impl") == "python":
            item.add_marker(
                pytest.mark.xfail(reason=f"baseline gap: {gap.args[0]}", strict=True)
            )


@pytest.fixture(params=implementations.ALL_NAMES)
def impl(request: pytest.FixtureRequest) -> implementations.Implementation:
    """One implementation; skips when its module is not importable."""
    name = request.param
    if name not in _BY_NAME:
        pytest.skip(f"{name} not importable: {_MISSING[name]}")
    return _BY_NAME[name]


@pytest.fixture
def index(impl: implementations.Implementation) -> Iterator:
    """A fresh, empty index with ``hash_len == HASH_LEN``."""
    idx = impl.create(HASH_LEN, CAPACITY)
    yield idx
    implementations.close(idx)
