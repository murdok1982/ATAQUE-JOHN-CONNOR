"""Unit tests for the structured JSON logging facade (JC-010 / REQ-03 / AC-03).

Every assertion inspects a real emitted line captured through an in-memory stream: no files, no
network, no dependence on the root logger configuration.
"""

from __future__ import annotations

import io
import json
import logging
import uuid
from collections.abc import Iterator
from datetime import datetime

import pytest

from john_connor.core.errors import ConfigurationError, ValidationFailure
from john_connor.core.logging import (
    MASK,
    bind_request_id,
    bind_run_id,
    configure_logging,
    current_request_id,
    current_run_id,
    get_logger,
    new_request_id,
    redact,
)

PACKAGE_LOGGER = "john_connor"
TEST_LOGGER = "john_connor.tests.logging"
RUN_ID = "exp_0192c3d4e5f60718293a4b5c6d7e8f90"


@pytest.fixture(autouse=True)
def _restore_logging_state() -> Iterator[None]:
    """Snapshot and restore the package logger around each test."""
    logger = logging.getLogger(PACKAGE_LOGGER)
    handlers = list(logger.handlers)
    level = logger.level
    propagate = logger.propagate
    try:
        yield
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            if handler not in handlers:
                handler.close()
        for handler in handlers:
            logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate


@pytest.fixture
def stream() -> io.StringIO:
    return io.StringIO()


def _lines(buffer: io.StringIO) -> list[str]:
    return [line for line in buffer.getvalue().splitlines() if line]


def _last_record(buffer: io.StringIO) -> dict[str, object]:
    lines = _lines(buffer)
    assert lines, "no log line was emitted"
    record = json.loads(lines[-1])
    assert isinstance(record, dict)
    return record


def _emit(buffer: io.StringIO, message: str = "hello") -> None:
    get_logger(TEST_LOGGER).info(message)


@pytest.mark.unit
def test_json_line_parses_with_the_documented_fields(stream: io.StringIO) -> None:
    configure_logging(level="INFO", stream=stream)
    _emit(stream)

    record = _last_record(stream)

    required = {"timestamp", "level", "logger", "message", "request_id", "service", "module"}
    assert required <= set(record)
    assert record["level"] == "INFO"
    assert record["logger"] == TEST_LOGGER
    assert record["message"] == "hello"
    assert record["service"] == "john-connor"
    assert record["request_id"] is None
    timestamp = str(record["timestamp"])
    assert timestamp.endswith("+00:00")
    assert datetime.fromisoformat(timestamp).tzinfo is not None
    assert len(_lines(stream)) == 1


@pytest.mark.unit
def test_structured_extras_are_merged_and_cannot_spoof_base_fields(stream: io.StringIO) -> None:
    configure_logging(stream=stream)
    logger = get_logger(TEST_LOGGER)
    logger.info("with extras", extra={"error_code": "jc.validation.failed", "service": "spoofed"})

    record = _last_record(stream)

    assert record["error_code"] == "jc.validation.failed"
    assert record["service"] == "john-connor"


@pytest.mark.unit
def test_request_id_is_propagated_from_the_context(stream: io.StringIO) -> None:
    configure_logging(stream=stream)
    logger = get_logger(TEST_LOGGER)

    assert current_request_id() is None
    logger.info("outside")
    with bind_request_id("req-0001"):
        assert current_request_id() == "req-0001"
        logger.info("inside")
    assert current_request_id() is None

    outside, inside = (_line for _line in _lines(stream))
    assert json.loads(outside)["request_id"] is None
    assert json.loads(inside)["request_id"] == "req-0001"


@pytest.mark.unit
def test_run_id_is_propagated_from_the_context(stream: io.StringIO) -> None:
    configure_logging(stream=stream)
    logger = get_logger(TEST_LOGGER)

    assert current_run_id() is None
    logger.info("no run")
    with bind_run_id(RUN_ID):
        assert current_run_id() == RUN_ID
        logger.info("with run")
    assert current_run_id() is None

    without_run, with_run = (_line for _line in _lines(stream))
    assert json.loads(without_run)["run_id"] is None
    assert json.loads(with_run)["run_id"] == RUN_ID


@pytest.mark.unit
def test_new_request_id_is_a_unique_uuid() -> None:
    first = new_request_id()
    second = new_request_id()

    assert first != second
    assert uuid.UUID(first).version == 7
    assert uuid.UUID(second).version == 7


@pytest.mark.unit
@pytest.mark.parametrize("value", ["", "   "])
def test_binding_an_empty_identifier_is_rejected(value: str) -> None:
    with pytest.raises(ValidationFailure), bind_request_id(value):
        pytest.fail("the context manager must not yield for an empty id")


@pytest.mark.unit
def test_redaction_masks_secrets_and_bytes_recursively() -> None:
    value = {
        "password": "hunter2",
        "nested": {
            "access_token": "tok_live",
            "weights_digest": "a" * 64,
            "notes": "public",
        },
        "items": [{"secret": "s3cret"}, b"\x00\x01\x02", ("plain", 3)],
        "blob": memoryview(b"abcd"),
        "tensor": [[1.0, 2.0]],
    }

    rendered = redact(value)
    serialized = json.dumps(rendered)

    assert rendered["password"] == MASK
    assert rendered["nested"]["access_token"] == MASK
    assert rendered["nested"]["weights_digest"] == "a" * 64
    assert rendered["nested"]["notes"] == "public"
    assert rendered["items"][0] == {"secret": MASK}
    assert rendered["items"][1] == "<redacted bytes: 3>"
    assert rendered["items"][2] == ["plain", 3]
    assert rendered["blob"] == "<redacted bytes: 4>"
    assert rendered["tensor"] == MASK
    assert "hunter2" not in serialized
    assert "tok_live" not in serialized


@pytest.mark.unit
def test_redaction_caps_strings_items_and_depth() -> None:
    long_text = "x" * 2000
    assert redact(long_text).startswith("x" * 512)
    assert len(redact(long_text)) < len(long_text)

    capped_items = redact(list(range(60)))
    assert isinstance(capped_items, list)
    assert len(capped_items) == 51
    assert capped_items[-1] == "<10 more items truncated>"

    nested: dict[str, object] = {"g": 1}
    for key in ("f", "e", "d", "c", "b", "a"):
        nested = {key: nested}
    deep = redact(nested)
    assert deep["a"]["b"]["c"]["d"]["e"]["f"]["g"] == "<max-depth>"

    assert redact(float("nan")) == "NaN"
    assert redact(float("inf")) == "Infinity"


@pytest.mark.unit
def test_exception_is_rendered_without_a_traceback(stream: io.StringIO) -> None:
    configure_logging(stream=stream)
    logger = get_logger(TEST_LOGGER)

    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("domain failure")

    record = _last_record(stream)
    exception = record["exception"]

    assert isinstance(exception, dict)
    assert exception["type"] == "ValueError"
    assert exception["message"] == "boom"
    assert "traceback" not in exception
    assert "Traceback" not in stream.getvalue()


@pytest.mark.unit
def test_traceback_is_emitted_only_when_explicitly_enabled(
    stream: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JC_LOG_TRACEBACKS", "1")
    configure_logging(stream=stream)
    logger = get_logger(TEST_LOGGER)

    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("domain failure")

    exception = _last_record(stream)["exception"]
    assert isinstance(exception, dict)
    assert "traceback" in exception
    assert "ValueError: boom" in str(exception["traceback"])


@pytest.mark.unit
def test_configure_logging_is_idempotent(stream: io.StringIO) -> None:
    configure_logging(stream=stream)
    configure_logging(stream=stream)

    logger = logging.getLogger(PACKAGE_LOGGER)
    assert len(logger.handlers) == 1
    assert logger.propagate is False

    get_logger(TEST_LOGGER).info("once")
    assert len(_lines(stream)) == 1


@pytest.mark.unit
def test_unknown_level_is_a_configuration_error(stream: io.StringIO) -> None:
    with pytest.raises(ConfigurationError) as captured:
        configure_logging(level="LOUD", stream=stream)

    assert captured.value.details["field"] == "log_level"


@pytest.mark.unit
def test_logger_name_must_not_be_empty() -> None:
    with pytest.raises(ValidationFailure):
        get_logger("  ")


@pytest.mark.unit
def test_error_log_is_redacted_and_correlated(stream: io.StringIO) -> None:
    """AC-03: a domain failure line carries the ids and leaks neither secrets nor payloads."""
    configure_logging(stream=stream)
    logger = get_logger(TEST_LOGGER)

    with bind_request_id("req-ac03"), bind_run_id(RUN_ID):
        try:
            raise RuntimeError("domain invariant violated")
        except RuntimeError:
            logger.error(
                "handler rejected the envelope",
                exc_info=True,
                extra={
                    "error_code": "jc.validation.failed",
                    "secret": "hunter2",
                    "tensor": b"\x01\x02\x03",
                    "payload": {"sha256": "deadbeef"},
                    "blob": b"\xff",
                },
            )

    line = _lines(stream)[-1]
    record = json.loads(line)

    assert record["run_id"] == RUN_ID
    assert record["request_id"] == "req-ac03"
    assert record["error_code"] == "jc.validation.failed"
    assert record["secret"] == MASK
    assert record["tensor"] == MASK
    assert record["payload"] == MASK
    assert record["blob"] == "<redacted bytes: 1>"
    assert "traceback" not in record["exception"]
    assert "hunter2" not in line
    assert "deadbeef" not in line
    assert "Traceback" not in line
