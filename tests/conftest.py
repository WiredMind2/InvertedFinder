import socket

import pytest


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Every test runs offline: a Python-socket connection fails loudly."""

    def _blocked(*args, **kwargs):
        raise RuntimeError("network access is blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
