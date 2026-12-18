"""Tests for ToolContext: unbound behavior, level validation, and bound delegation."""

from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from fastapi_mcp_router import InMemorySessionStore, MCPError, ToolContext
from fastapi_mcp_router.session import MCPLoggingHandler

_SAMPLING_UNBOUND = (
    "Sampling is not available here: use it from a tool in a stateful session, or on a 2026-07-28 request"
)
_ELICITATION_UNBOUND = (
    "Elicitation is not available here: use it from a tool in a stateful session, or on a 2026-07-28 request"
)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unbound_progress_and_log_are_noops() -> None:
    ctx = ToolContext()

    assert await ctx.report_progress(1, 2, "half") is None
    assert await ctx.log("info", "hello") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unbound_sample_raises_32601() -> None:
    ctx = ToolContext()

    with pytest.raises(MCPError) as exc_info:
        await ctx.sample([], max_tokens=10)

    assert exc_info.value.code == -32601
    assert exc_info.value.message == _SAMPLING_UNBOUND


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unbound_elicit_raises_32601() -> None:
    ctx = ToolContext()

    with pytest.raises(MCPError) as exc_info:
        await ctx.elicit("name?", {"type": "object"})

    assert exc_info.value.code == -32601
    assert exc_info.value.message == _ELICITATION_UNBOUND


@pytest.mark.unit
@pytest.mark.asyncio
async def test_invalid_log_level_raises_32602_bound() -> None:
    calls: list[tuple] = []

    async def log(level: str, data: object, logger: str | None) -> None:
        calls.append((level, data, logger))

    ctx = ToolContext(log=log)

    with pytest.raises(MCPError) as exc_info:
        await ctx.log("loud", "x")

    assert exc_info.value.code == -32602
    assert calls == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_bound_operations_delegate() -> None:
    seen: dict[str, Any] = {}
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}

    async def progress(current: int, total: int, message: str | None) -> None:
        seen["progress"] = (current, total, message)

    async def log(level: str, data: object, logger: str | None) -> None:
        seen["log"] = (level, data, logger)

    async def sample(messages: list[dict], **kwargs: object) -> dict:
        seen["sample"] = (messages, kwargs)
        return {"model": "m"}

    async def elicit(message: str, requested_schema: dict) -> dict:
        seen["elicit"] = (message, requested_schema)
        return {"action": "accept", "content": {"a": "b"}}

    ctx = ToolContext(progress=progress, log=log, sample=sample, elicit=elicit)

    await ctx.report_progress(1, 2)
    await ctx.log("INFO", "d", "lg")
    result = await ctx.sample([{"role": "user"}], max_tokens=5)
    answer = await ctx.elicit("q", schema)

    assert seen["progress"] == (1, 2, None)
    assert seen["log"] == ("info", "d", "lg")
    assert result == {"model": "m"}
    assert seen["sample"][1]["max_tokens"] == 5
    assert answer["action"] == "accept"
    assert seen["elicit"][1] is schema


@pytest.mark.unit
@pytest.mark.asyncio
async def test_invalid_log_level_error_matches_between_context_and_handler() -> None:
    handler = MCPLoggingHandler(InMemorySessionStore())

    with pytest.raises(MCPError) as ctx_exc:
        await ToolContext().log("LOUD", "data")
    with pytest.raises(MCPError) as handler_exc:
        handler.set_level("sid", "LOUD")

    assert ctx_exc.value.code == -32602
    assert handler_exc.value.code == -32602
    assert ctx_exc.value.message == handler_exc.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unbound_list_roots_raises_32601() -> None:
    with pytest.raises(MCPError) as exc_info:
        await ToolContext().list_roots()

    assert exc_info.value.code == -32601
    assert exc_info.value.message == "Roots listing requires a 2026-07-28 request"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_key_forwarded_to_bound_callables_only_when_given() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    async def sample(messages: list[dict], **options: Any) -> dict:
        calls.append(("sample", options))
        return {}

    async def elicit(message: str, schema: dict, **options: Any) -> dict:
        calls.append(("elicit", options))
        return {}

    async def list_roots(**options: Any) -> dict:
        calls.append(("roots", options))
        return {"roots": []}

    ctx = ToolContext(sample=sample, elicit=elicit, list_roots=list_roots)

    await ctx.sample([], max_tokens=1)
    await ctx.elicit("q", {})
    await ctx.list_roots()
    await ctx.sample([], max_tokens=1, key="a")
    await ctx.elicit("q", {}, key="b")
    await ctx.list_roots(key="c")

    assert "key" not in calls[0][1]
    assert calls[1][1] == {}
    assert calls[2][1] == {}
    assert calls[3][1]["key"] == "a"
    assert calls[4][1] == {"key": "b"}
    assert calls[5][1] == {"key": "c"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_bound_callable_without_key_param_works_when_key_omitted() -> None:
    async def elicit(message: str, schema: dict) -> dict:
        return {"action": "accept"}

    async def list_roots() -> dict:
        return {"roots": []}

    ctx = ToolContext(elicit=elicit, list_roots=list_roots)

    assert (await ctx.elicit("q", {}))["action"] == "accept"
    assert await ctx.list_roots() == {"roots": []}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unbound_start_task_is_noop() -> None:
    # Arrange
    ctx = ToolContext()

    # Act / Assert
    assert await ctx.start_task() is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_bound_start_task_invokes_callback() -> None:
    # Arrange
    calls: list[int] = []

    async def start() -> None:
        calls.append(1)

    ctx = ToolContext(start_task=start)

    # Act
    await ctx.start_task()

    # Assert
    assert calls == [1]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unbound_elicit_url_raises_32601() -> None:
    # Arrange
    ctx = ToolContext()

    # Act
    with pytest.raises(MCPError) as exc_info:
        await ctx.elicit_url("pay", "https://example.com/pay")

    # Assert
    assert exc_info.value.code == -32601
    assert exc_info.value.message == "URL elicitation requires a 2026-07-28 request"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "",
        "ftp://h/x",
        "javascript:alert(1)",
        "https://u:p@h/",
        "https://@h/",
        "https:///p",
        "https://h/a b",
        "https://h:99999/",
    ],
)
async def test_elicit_url_rejects_invalid_urls(url: str) -> None:
    # Arrange
    calls: list[str] = []

    async def elicit_url(message: str, url: str) -> dict:
        calls.append(url)
        return {"action": "accept"}

    ctx = ToolContext(elicit_url=elicit_url)

    # Act / Assert
    with pytest.raises(ValueError):
        await ctx.elicit_url("m", url)
    assert calls == []


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["", 5])
@pytest.mark.parametrize(
    "ask",
    [
        lambda ctx, key: ctx.elicit_url("m", "https://example.com/", key=key),
        lambda ctx, key: ctx.elicit("m", {"type": "object"}, key=key),
        lambda ctx, key: ctx.sample([], max_tokens=1, key=key),
        lambda ctx, key: ctx.list_roots(key=key),
    ],
    ids=["elicit_url", "elicit", "sample", "list_roots"],
)
async def test_client_requests_reject_bad_key(ask: Callable[[ToolContext, Any], Awaitable[object]], key: Any) -> None:
    # Arrange
    ctx = ToolContext()

    # Act / Assert
    with pytest.raises(ValueError, match="key must be a non-empty string"):
        await ask(ctx, key)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_bound_elicit_url_receives_message_url_and_key_only_when_given() -> None:
    # Arrange
    calls: list[tuple[str, str, dict[str, Any]]] = []

    async def elicit_url(message: str, url: str, **options: Any) -> dict:
        calls.append((message, url, options))
        return {"action": "accept"}

    ctx = ToolContext(elicit_url=elicit_url)

    # Act
    first = await ctx.elicit_url("m", "https://example.com/a")
    await ctx.elicit_url("m2", "https://example.com/b", key="pay")

    # Assert
    assert first == {"action": "accept"}
    assert calls[0] == ("m", "https://example.com/a", {})
    assert calls[1] == ("m2", "https://example.com/b", {"key": "pay"})


class _Unencodable:
    """Value JSON cannot encode; its repr must never reach a server log."""

    def __repr__(self) -> str:
        return "SECRET-VALUE"


def _circular() -> dict:
    value: dict = {}
    value["self"] = value
    return value


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "error_type"),
    [
        ({"x": _Unencodable()}, "TypeError"),
        ({"x": float("nan")}, "ValueError"),
        (_circular(), "ValueError"),
        ({"x": "\ud800"}, "UnicodeEncodeError"),
    ],
)
async def test_log_with_unencodable_data_is_dropped_with_a_type_only_warning(
    data: object, error_type: str, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[object] = []

    async def log(level: str, payload: object, logger: str | None) -> None:
        calls.append(payload)

    ctx = ToolContext(log=log)

    with caplog.at_level("WARNING"):
        await ctx.log("info", data)

    assert calls == []
    assert any(error_type in r.getMessage() for r in caplog.records if r.levelname == "WARNING")
    assert "SECRET-VALUE" not in caplog.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_log_with_too_deeply_nested_data_is_dropped_with_a_type_only_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Whether json.dumps raises RecursionError for a deep list depends on the interpreter
    # version, so the encoder failure is simulated rather than provoked.
    def too_deep(value: object) -> None:
        raise RecursionError("SECRET-VALUE")

    monkeypatch.setattr("fastapi_mcp_router.session._require_wire_json", too_deep)
    calls: list[object] = []

    async def log(level: str, payload: object, logger: str | None) -> None:
        calls.append(payload)

    ctx = ToolContext(log=log)

    with caplog.at_level("WARNING"):
        await ctx.log("info", [])

    assert calls == []
    assert any("RecursionError" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")
    assert "SECRET-VALUE" not in caplog.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_log_with_encodable_data_still_reaches_the_callback() -> None:
    calls: list[object] = []

    async def log(level: str, payload: object, logger: str | None) -> None:
        calls.append(payload)

    await ToolContext(log=log).log("info", {"x": [1, "é"]})

    assert calls == [{"x": [1, "é"]}]
