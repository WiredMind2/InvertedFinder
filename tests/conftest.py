import socket

import pytest
import requests
import yfinance


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Every test runs offline. Python sockets are blocked, and the two
    network entry points the project uses are replaced by raising stubs
    (yfinance downloads through libcurl, which Python's socket module
    cannot see). A test that needs one of them patches it with its own fake."""

    def _blocked(*args, **kwargs):
        raise RuntimeError("network access is blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(yfinance, "download", _blocked)
    monkeypatch.setattr(requests, "get", _blocked)
