"""Shared pytest isolation fixtures: block accidental live loopback GPU/LLM calls in unit tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _block_live_gpu_ports_in_unit_tests(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("integration"):
        return
    # Ensure unit tests never mutate the host developer config or accidentally talk to :30500/:8510.
    monkeypatch.setenv("MANGA_REMAKE_SKIP_GPU_LEASE", "1")
