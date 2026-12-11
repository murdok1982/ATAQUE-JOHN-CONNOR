"""Unit tests for the offline socket guard used by ``jc env --offline`` (JC-004)."""

from __future__ import annotations

import socket

import pytest

from john_connor.cli.commands.env import offline_socket_guard

pytestmark = pytest.mark.unit

GUARDED_ATTRIBUTES = ("socket", "create_connection", "getaddrinfo", "gethostbyname")


@pytest.fixture
def originals() -> dict[str, object]:
    return {name: getattr(socket, name) for name in GUARDED_ATTRIBUTES}


def test_guard_blocks_socket_constructor(originals: dict[str, object]) -> None:
    with offline_socket_guard(), pytest.raises(RuntimeError, match=r"socket\.socket is blocked"):
        socket.socket()

    assert socket.socket is originals["socket"]


def test_guard_blocks_name_resolution_and_connections() -> None:
    with offline_socket_guard():
        with pytest.raises(RuntimeError, match="create_connection"):
            socket.create_connection(("example.invalid", 80))
        with pytest.raises(RuntimeError, match="getaddrinfo"):
            socket.getaddrinfo("example.invalid", 80)
        with pytest.raises(RuntimeError, match="gethostbyname"):
            socket.gethostbyname("example.invalid")


def test_guard_records_blocked_attempts() -> None:
    attempts: list[str] = []

    with offline_socket_guard(attempts):
        for call in (
            socket.socket,
            lambda: socket.create_connection(("localhost", 1)),
            lambda: socket.getaddrinfo("localhost", 1),
            lambda: socket.gethostbyname("localhost"),
        ):
            with pytest.raises(RuntimeError):
                call()

    assert attempts == ["socket", "create_connection", "getaddrinfo", "gethostbyname"]


def test_guard_restores_every_patched_primitive(originals: dict[str, object]) -> None:
    with offline_socket_guard():
        pass

    for name in GUARDED_ATTRIBUTES:
        assert getattr(socket, name) is originals[name]


def test_guard_restores_after_blocked_call(originals: dict[str, object]) -> None:
    with pytest.raises(RuntimeError), offline_socket_guard():
        socket.socket()

    assert socket.socket is originals["socket"]


def test_sockets_work_after_the_guard() -> None:
    with offline_socket_guard():
        pass

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        assert probe.family == socket.AF_INET


def test_nested_guards_restore_in_order(originals: dict[str, object]) -> None:
    with offline_socket_guard():
        inner = socket.socket
        with offline_socket_guard():
            assert socket.socket is not inner
        assert socket.socket is inner

    assert socket.socket is originals["socket"]
