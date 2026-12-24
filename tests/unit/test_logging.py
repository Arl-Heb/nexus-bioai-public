import json
import logging
import sys

from nexus.core.logging import JsonFormatter, _ContextFilter, log_context


def render(**extra: object) -> dict[str, object]:
    record = logging.getLogger("test").makeRecord(
        "test", logging.INFO, __file__, 1, "hello %s", ("world",), None, extra=extra
    )
    _ContextFilter().filter(record)
    payload: dict[str, object] = json.loads(JsonFormatter().format(record))
    return payload


def test_record_is_one_json_object_with_extra_fields() -> None:
    payload = render(rows=3)
    assert payload["message"] == "hello world"
    assert payload["level"] == "INFO"
    assert payload["rows"] == 3


def test_context_applies_only_inside_the_block() -> None:
    with log_context(request_id="r1"), log_context(run_id="u1"):
        inside = render()
    assert (inside["request_id"], inside["run_id"]) == ("r1", "u1")
    assert "request_id" not in render()


def test_exceptions_and_newlines_stay_on_one_line() -> None:
    try:
        raise ValueError("line one\nline two")
    except ValueError:
        record = logging.LogRecord("t", logging.ERROR, "", 1, "a\nb", (), sys.exc_info())
    line = JsonFormatter().format(record)
    assert "\n" not in line
    assert "ValueError" in json.loads(line)["exception"]
