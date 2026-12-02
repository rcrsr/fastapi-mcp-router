"""Unit tests for the in-process task manager."""

import asyncio
import contextlib
import json
import threading
from typing import Any, Literal, cast

import httpx
import pytest
from fastapi import FastAPI

from fastapi_mcp_router import MCPError, MCPRouter, MCPToolRegistry, ToolContext, ToolError, create_mcp_router
from fastapi_mcp_router import router as router_module
from fastapi_mcp_router import tasks as tasks_module
from fastapi_mcp_router.tasks import _TaskManager

_BASE_KEYS = {"resultType", "taskId", "status", "createdAt", "lastUpdatedAt", "ttlMs"}


@pytest.fixture(name="manager")
def manager_fixture() -> _TaskManager:
    return _TaskManager()


@pytest.mark.unit
def test_create_then_get_returns_same_record(manager):
    record = manager.create("alice")

    assert manager.get(record.task_id, "alice") is record
    assert record.status == "working"


@pytest.mark.unit
def test_create_result_has_exact_keys_and_integer_ttl(manager):
    record = manager.create("alice")

    result = manager.create_result(record)

    assert set(result) == _BASE_KEYS
    assert result["resultType"] == "task"
    assert result["status"] == "working"
    assert isinstance(result["ttlMs"], int)
    assert str(result["createdAt"]).endswith("Z")


@pytest.mark.unit
def test_foreign_owner_and_unknown_id_give_same_error(manager):
    record = manager.create("alice")

    with pytest.raises(MCPError) as foreign:
        manager.get(record.task_id, "bob")
    with pytest.raises(MCPError) as unknown:
        manager.get("missing", "alice")

    assert foreign.value.code == unknown.value.code == -32602
    assert foreign.value.message == unknown.value.message == "Unknown task"


@pytest.mark.unit
def test_detailed_key_sets_per_status(manager):
    working = manager.create("a")
    completed = manager.create("a")
    failed = manager.create("a")
    cancelled = manager.create("a")
    manager.complete(completed, {"content": []})
    manager.fail(failed, -32603, "Internal error", {"x": 1})
    manager.mark_cancelled(cancelled)

    assert set(manager.detailed(working)) == _BASE_KEYS
    assert set(manager.detailed(completed)) == _BASE_KEYS | {"result"}
    assert set(manager.detailed(failed)) == _BASE_KEYS | {"error"}
    assert manager.detailed(failed)["error"] == {"code": -32603, "message": "Internal error", "data": {"x": 1}}
    assert set(manager.detailed(cancelled)) == _BASE_KEYS


@pytest.mark.unit
@pytest.mark.asyncio
async def test_await_input_parks_then_partial_update_keeps_input_required(manager):
    record = manager.create("a")
    first = asyncio.create_task(manager.await_input(record, "k1", {"method": "elicitation/create", "params": {}}))
    second = asyncio.create_task(manager.await_input(record, "k2", {"method": "sampling/createMessage", "params": {}}))
    await asyncio.sleep(0)

    detail = manager.detailed(record)
    assert detail["status"] == "input_required"
    assert set(detail) == _BASE_KEYS | {"inputRequests"}
    assert set(detail["inputRequests"]) == {"k1", "k2"}
    assert all(set(value) == {"method", "params"} for value in detail["inputRequests"].values())

    manager.update(record.task_id, "a", {"k1": {"action": "accept"}})
    await asyncio.sleep(0)

    detail = manager.detailed(record)
    assert detail["status"] == "input_required"
    assert set(detail["inputRequests"]) == {"k2"}
    assert first.result() == {"action": "accept"}

    manager.update(record.task_id, "a", {"k2": "done"})
    await asyncio.sleep(0)

    assert record.status == "working"
    assert second.result() == "done"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_unknown_key_is_noop(manager):
    record = manager.create("a")
    waiter = asyncio.create_task(manager.await_input(record, "k", {"method": "m", "params": {}}))
    await asyncio.sleep(0)

    before = record.last_updated_at
    manager.update(record.task_id, "a", {"other": 1})

    assert record.status == "input_required"
    assert set(record.input_requests) == {"k"}
    assert set(record.pending) == {"k"}
    assert not waiter.done()
    assert record.last_updated_at == before

    manager.update(record.task_id, "a", {"k": "first"})
    await asyncio.sleep(0)
    assert waiter.result() == "first"
    answered_at = record.last_updated_at
    manager.update(record.task_id, "a", {"k": "second"})

    assert record.status == "working"
    assert record.last_updated_at == answered_at
    assert waiter.result() == "first"


@pytest.mark.unit
def test_update_on_terminal_task_is_noop(manager):
    record = manager.create("a")
    manager.complete(record, {"content": []})

    manager.update(record.task_id, "a", {"k": 1})

    assert record.status == "completed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_await_input_on_terminal_record_does_not_revive(manager):
    record = manager.create("a")
    manager.mark_cancelled(record)

    with pytest.raises(asyncio.CancelledError):
        await manager.await_input(record, "k", {"method": "m", "params": {}})

    assert record.status == "cancelled"
    assert not record.pending
    assert not record.input_requests


@pytest.mark.unit
def test_cancel_after_complete_stays_completed(manager):
    record = manager.create("a")
    manager.complete(record, {"content": []})

    manager.cancel(record.task_id, "a")

    assert record.status == "completed"


@pytest.mark.unit
def test_first_terminal_write_wins(manager):
    record = manager.create("a")

    assert manager.mark_cancelled(record) is True
    assert manager.complete(record, {}) is False
    assert manager.fail(record, -1, "x") is False

    assert record.status == "cancelled"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_cancels_runner_and_marks_cancelled(manager):
    record = manager.create("a")
    record.runner = asyncio.create_task(asyncio.sleep(60))

    manager.cancel(record.task_id, "a")
    await asyncio.sleep(0)

    assert record.status == "cancelled"
    assert record.runner.cancelled()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expiry_cancels_runner_and_drops_record(manager, monkeypatch):
    record = manager.create("a")
    record.runner = asyncio.create_task(asyncio.sleep(60))
    monkeypatch.setattr(tasks_module, "_TASK_TTL_MS", 0)

    with pytest.raises(MCPError) as exc:
        manager.get(record.task_id, "a")
    await asyncio.sleep(0)

    assert exc.value.code == -32602
    assert record.runner.cancelled()
    assert record.task_id not in manager._tasks


_VERSION = "2026-07-28"
_META_VERSION = "io.modelcontextprotocol/protocolVersion"
_META_CAPS = "io.modelcontextprotocol/clientCapabilities"
_TASKS_KEY = "io.modelcontextprotocol/tasks"
_DECLARED: dict[str, object] = {"extensions": {_TASKS_KEY: {}}}


def _tasks_client(extensions: dict[str, dict[str, object]] | None) -> httpx.AsyncClient:
    router = create_mcp_router(MCPToolRegistry(), extensions=extensions)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def _task_rpc(
    client: httpx.AsyncClient,
    method: str,
    *,
    caps: dict[str, object] | None = None,
    name_header: str | None = "t-1",
    extra: dict[str, object] | None = None,
    version: str = _VERSION,
) -> httpx.Response:
    params: dict[str, object] = {"_meta": {_META_VERSION: version, _META_CAPS: _DECLARED if caps is None else caps}}
    params.update({"taskId": "t-1"} if extra is None else extra)
    headers = {"MCP-Protocol-Version": version, "Mcp-Method": method, "X-API-Key": "k"}
    if name_header is not None:
        headers["Mcp-Name"] = name_header
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    return await client.post("/mcp", json=body, headers=headers)


def _error(response: httpx.Response) -> dict[str, Any]:
    return response.json()["error"]


_TASK_METHODS = ["tasks/get", "tasks/update", "tasks/cancel"]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("name_header", ["t-1", None, "other"])
@pytest.mark.parametrize("method", [*_TASK_METHODS, "tasks/result", "tasks/list"])
async def test_tasks_methods_are_not_found_without_the_extension(method, name_header):
    async with _tasks_client(None) as client:
        response = await _task_rpc(client, method, name_header=name_header)

    assert response.status_code == 404
    assert _error(response)["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tasks/result", "tasks/list"])
async def test_tasks_result_and_list_are_not_found_with_the_extension(method):
    async with _tasks_client({_TASKS_KEY: {}}) as client:
        response = await _task_rpc(client, method)

    assert response.status_code == 404
    assert _error(response)["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", _TASK_METHODS)
async def test_tasks_method_without_client_declaration_requires_the_extension(method):
    async with _tasks_client({_TASKS_KEY: {}}) as client:
        response = await _task_rpc(client, method, caps={})

    assert response.status_code == 400
    error = _error(response)
    assert error["code"] == -32021
    assert error["data"] == {"requiredCapabilities": {"extensions": {_TASKS_KEY: {}}}}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("name_header", [None, "other"])
@pytest.mark.parametrize("method", _TASK_METHODS)
async def test_tasks_method_with_mismatched_mcp_name_is_header_mismatch(method, name_header):
    async with _tasks_client({_TASKS_KEY: {}}) as client:
        response = await _task_rpc(client, method, name_header=name_header)

    assert response.status_code == 400
    assert _error(response)["code"] == -32020


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", _TASK_METHODS)
async def test_tasks_method_with_unknown_task_id_is_invalid_params(method):
    async with _tasks_client({_TASKS_KEY: {}}) as client:
        response = await _task_rpc(client, method, extra={"taskId": "t-1", "inputResponses": {}})

    assert response.status_code == 200
    error = _error(response)
    assert error["code"] == -32602
    assert error["message"] == "Unknown task"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_update_with_non_object_input_responses_is_invalid_params():
    async with _tasks_client({_TASKS_KEY: {}}) as client:
        response = await _task_rpc(client, "tasks/update", extra={"taskId": "t-1", "inputResponses": []})

    assert response.status_code == 200
    assert _error(response)["code"] == -32602


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_get_without_task_id_is_invalid_params():
    async with _tasks_client({_TASKS_KEY: {}}) as client:
        response = await _task_rpc(client, "tasks/get", extra={}, name_header=None)

    assert response.status_code == 200
    assert _error(response)["code"] == -32602


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_methods_are_not_found_on_legacy_versions():
    async with _tasks_client({_TASKS_KEY: {}}) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"taskId": "t-1"}},
            headers={"MCP-Protocol-Version": "2025-11-25", "X-API-Key": "k"},
        )

    assert _error(response)["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_server_discover_lists_the_extension_without_a_tasks_capability():
    async with _tasks_client({_TASKS_KEY: {}}) as client:
        response = await _task_rpc(client, "server/discover", name_header=None, extra={})

    capabilities = response.json()["result"]["capabilities"]
    assert _TASKS_KEY in capabilities["extensions"]
    assert "tasks" not in capabilities


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_omits_the_tasks_extension_key():
    async with _tasks_client({_TASKS_KEY: {}, "io.example/other": {}}) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
            headers={"X-API-Key": "k"},
        )

    capabilities = response.json()["result"]["capabilities"]
    assert capabilities["extensions"] == {"io.example/other": {}}
    assert "tasks" not in capabilities


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_omits_extensions_when_only_tasks_is_configured():
    async with _tasks_client({_TASKS_KEY: {}}) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
            headers={"X-API-Key": "k"},
        )

    assert "extensions" not in response.json()["result"]["capabilities"]


_NAME_SCHEMA: dict[str, object] = {"type": "object", "properties": {"name": {"type": "string"}}}
_ANSWER = {"action": "accept", "content": {"name": "Ada"}}
_FULL_CAPS: dict[str, object] = {**_DECLARED, "elicitation": {}}


async def _rpc(
    client: httpx.AsyncClient,
    method: str,
    params: dict[str, object],
    *,
    name: str,
    caps: dict[str, object] | None = None,
    api_key: str = "k",
    accept: str | None = None,
) -> httpx.Response:
    meta = {_META_VERSION: _VERSION, _META_CAPS: _DECLARED if caps is None else caps}
    meta.update(cast(dict[str, object], params.get("_meta", {})))
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": {**params, "_meta": meta}}
    headers = {"MCP-Protocol-Version": _VERSION, "Mcp-Method": method, "Mcp-Name": name, "X-API-Key": api_key}
    if accept is not None:
        headers["Accept"] = accept
    return await client.post("/mcp", json=body, headers=headers)


def _tool_client(registry: MCPToolRegistry, extensions: dict[str, dict[str, object]] | None) -> httpx.AsyncClient:
    router = create_mcp_router(registry, extensions=extensions)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def _call(client: httpx.AsyncClient, tool: str, **kwargs: Any) -> httpx.Response:
    arguments = kwargs.pop("arguments", {})
    return await _rpc(client, "tools/call", {"name": tool, "arguments": arguments}, name=tool, **kwargs)


async def _get_task(client: httpx.AsyncClient, task_id: str, **kwargs: Any) -> dict[str, Any]:
    response = await _rpc(client, "tasks/get", {"taskId": task_id}, name=task_id, **kwargs)
    return response.json()["result"]


async def _wait_for_status(client: httpx.AsyncClient, task_id: str, status: str, **kwargs: Any) -> dict[str, Any]:
    detail: dict[str, Any] = {}
    for _ in range(200):
        detail = await _get_task(client, task_id, **kwargs)
        if detail["status"] == status:
            return detail
        await asyncio.sleep(0.01)
    raise AssertionError(f"task never reached {status}: {detail}")


def _escalating_registry(
    gate: asyncio.Event, outcome: Exception | None = None, support: Literal["optional", "required"] = "optional"
) -> MCPToolRegistry:
    registry = MCPToolRegistry()

    @registry.tool(task_support=support)
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        await gate.wait()
        if outcome is not None:
            raise outcome
        return "done"

    return registry


def _cancel_recording_registry(gate: asyncio.Event, cancelled: asyncio.Event) -> MCPToolRegistry:
    registry = MCPToolRegistry()

    @registry.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    return registry


@pytest.mark.integration
@pytest.mark.asyncio
async def test_optional_tool_without_extension_runs_synchronously():
    gate = asyncio.Event()
    gate.set()
    async with _tool_client(_escalating_registry(gate), None) as client:
        response = await _call(client, "work")

    result = response.json()["result"]
    assert result["content"][0]["text"] == "done"
    assert result["resultType"] == "complete"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_required_tool_without_client_declaration_is_rejected_and_never_runs():
    ran = False
    registry = MCPToolRegistry()

    @registry.tool(task_support="required")
    async def work(ctx: ToolContext) -> str:
        nonlocal ran
        ran = True
        return "done"

    async with _tool_client(registry, {_TASKS_KEY: {}}) as client:
        response = await _call(client, "work", caps={})

    assert response.status_code == 400
    error = _error(response)
    assert error["code"] == -32021
    assert error["data"] == {"requiredCapabilities": {"extensions": {_TASKS_KEY: {}}}}
    assert ran is False


@pytest.mark.integration
@pytest.mark.asyncio
async def test_escalating_tool_returns_create_task_result_and_record_is_fetchable():
    gate = asyncio.Event()
    async with _tool_client(_escalating_registry(gate), {_TASKS_KEY: {}}) as client:
        response = await _call(client, "work")
        created = response.json()["result"]
        detail = await _get_task(client, created["taskId"])
        gate.set()
        done = await _wait_for_status(client, created["taskId"], "completed")

    assert set(created) == _BASE_KEYS
    assert created["resultType"] == "task"
    assert created["status"] == "working"
    assert detail["status"] == "working"
    assert set(detail) == _BASE_KEYS
    assert done["result"]["content"][0]["text"] == "done"
    assert done["result"]["resultType"] == "complete"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_error_after_escalation_completes_with_is_error_result():
    gate = asyncio.Event()
    gate.set()
    async with _tool_client(_escalating_registry(gate, ToolError("nope")), {_TASKS_KEY: {}}) as client:
        created = (await _call(client, "work")).json()["result"]
        done = await _wait_for_status(client, created["taskId"], "completed")

    assert done["result"]["isError"] is True
    assert done["result"]["content"][0]["text"] == "nope"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (MCPError(code=-32602, message="bad", data={"x": 1}), {"code": -32602, "message": "bad", "data": {"x": 1}}),
        (RuntimeError("boom"), {"code": -32603, "message": "Tool execution failed"}),
    ],
)
async def test_protocol_and_registry_wrapped_errors_after_escalation_fail_the_task(outcome, expected):
    gate = asyncio.Event()
    gate.set()
    async with _tool_client(_escalating_registry(gate, outcome), {_TASKS_KEY: {}}) as client:
        created = (await _call(client, "work")).json()["result"]
        failed = await _wait_for_status(client, created["taskId"], "failed")

    assert failed["error"] == expected
    assert "result" not in failed


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unexpected_exception_after_escalation_is_logged_and_fails_with_internal_error(monkeypatch, caplog):
    gate = asyncio.Event()
    gate.set()
    registry = _escalating_registry(gate)

    original = registry.call_tool

    async def boom(*args: Any, **kwargs: Any) -> dict[str, object]:
        await original(*args, **kwargs)
        raise RuntimeError("boom")

    monkeypatch.setattr(registry, "call_tool", boom)
    with caplog.at_level("ERROR", logger="fastapi_mcp_router.router"):
        async with _tool_client(registry, {_TASKS_KEY: {}}) as client:
            created = (await _call(client, "work")).json()["result"]
            failed = await _wait_for_status(client, created["taskId"], "failed")

    assert failed["error"] == {"code": -32603, "message": "Internal error"}
    assert any(record.exc_info is not None for record in caplog.records)
    handler_logs = [r.getMessage() for r in caplog.records if "handler failed" in r.getMessage()]
    assert handler_logs
    assert all(created["taskId"] not in message and "boom" not in message for message in handler_logs)
    assert all("RuntimeError" in message for message in handler_logs)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_caller_cancellation_before_escalation_cancels_the_handler():
    started = asyncio.Event()
    cancelled = asyncio.Event()
    handler_tasks: list[asyncio.Task[Any] | None] = []
    registry = MCPToolRegistry()

    @registry.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        handler_tasks.append(asyncio.current_task())
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    async with _tool_client(registry, {_TASKS_KEY: {}}) as client:
        post = asyncio.ensure_future(_call(client, "work"))
        await asyncio.wait_for(started.wait(), timeout=2)
        post.cancel()
        with pytest.raises(asyncio.CancelledError):
            await post
        await asyncio.wait_for(cancelled.wait(), timeout=2)
        await asyncio.sleep(0.05)

    assert cancelled.is_set()
    assert len(handler_tasks) == 1
    assert handler_tasks[0] is not None
    assert handler_tasks[0].done()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancel_while_running_marks_cancelled_and_is_idempotent():
    gate = asyncio.Event()
    cancelled = asyncio.Event()
    async with _tool_client(_cancel_recording_registry(gate, cancelled), {_TASKS_KEY: {}}) as client:
        created = (await _call(client, "work")).json()["result"]
        task_id = created["taskId"]
        first = await _rpc(client, "tasks/cancel", {"taskId": task_id}, name=task_id)
        await asyncio.wait_for(cancelled.wait(), timeout=2)
        second = await _rpc(client, "tasks/cancel", {"taskId": task_id}, name=task_id)
        detail = await _get_task(client, task_id)

    assert first.json()["result"] == {"resultType": "complete"}
    assert second.json()["result"] == {"resultType": "complete"}
    assert detail["status"] == "cancelled"
    assert set(detail) == _BASE_KEYS
    assert cancelled.is_set()


def _elicit_registry() -> MCPToolRegistry:
    registry = MCPToolRegistry()

    @registry.tool(task_support="optional")
    async def ask(ctx: ToolContext) -> str:
        await ctx.start_task()
        first, second = await asyncio.gather(
            ctx.elicit("one?", _NAME_SCHEMA, key="a"), ctx.elicit("two?", _NAME_SCHEMA, key="b")
        )
        return f"{first['content']['name']}-{second['content']['name']}"

    return registry


@pytest.mark.integration
@pytest.mark.asyncio
async def test_elicit_after_escalation_parks_task_until_updates_answer_it():
    async with _tool_client(_elicit_registry(), {_TASKS_KEY: {}}) as client:
        created = (await _call(client, "ask", caps=_FULL_CAPS)).json()["result"]
        task_id = created["taskId"]
        waiting = await _wait_for_status(client, task_id, "input_required", caps=_FULL_CAPS)
        await _rpc(
            client, "tasks/update", {"taskId": task_id, "inputResponses": {"a": _ANSWER}}, name=task_id, caps=_FULL_CAPS
        )
        partial = await _get_task(client, task_id, caps=_FULL_CAPS)
        await _rpc(
            client, "tasks/update", {"taskId": task_id, "inputResponses": {"b": _ANSWER}}, name=task_id, caps=_FULL_CAPS
        )
        done = await _wait_for_status(client, task_id, "completed", caps=_FULL_CAPS)

    assert created["status"] == "working"
    assert set(waiting["inputRequests"]) == {"a", "b"}
    assert waiting["inputRequests"]["a"]["method"] == "elicitation/create"
    assert partial["status"] == "input_required"
    assert set(partial["inputRequests"]) == {"b"}
    assert done["result"]["content"][0]["text"] == "Ada-Ada"
    assert "inputRequests" not in done


@pytest.mark.integration
@pytest.mark.asyncio
async def test_invalid_answer_after_escalation_is_rejected_and_task_stays_answerable():
    async with _tool_client(_elicit_registry(), {_TASKS_KEY: {}}) as client:
        task_id = (await _call(client, "ask", caps=_FULL_CAPS)).json()["result"]["taskId"]
        await _wait_for_status(client, task_id, "input_required", caps=_FULL_CAPS)
        rejected = await _rpc(
            client,
            "tasks/update",
            {"taskId": task_id, "inputResponses": {"a": {"action": "bogus"}}},
            name=task_id,
            caps=_FULL_CAPS,
        )
        still_waiting = await _get_task(client, task_id, caps=_FULL_CAPS)
        for key in ("a", "b"):
            await _rpc(
                client,
                "tasks/update",
                {"taskId": task_id, "inputResponses": {key: _ANSWER}},
                name=task_id,
                caps=_FULL_CAPS,
            )
        done = await _wait_for_status(client, task_id, "completed", caps=_FULL_CAPS)

    assert _error(rejected)["code"] == -32602
    assert still_waiting["status"] == "input_required"
    assert set(still_waiting["inputRequests"]) == {"a", "b"}
    assert done["result"]["content"][0]["text"] == "Ada-Ada"


def _elicit_url_registry() -> MCPToolRegistry:
    registry = MCPToolRegistry()

    @registry.tool(task_support="optional")
    async def pay(ctx: ToolContext) -> str:
        await ctx.start_task()
        answer = await ctx.elicit_url("Pay now", "https://example.com/pay", key="pay")
        return f"paid {answer['action']}"

    return registry


@pytest.mark.integration
@pytest.mark.asyncio
async def test_elicit_url_after_escalation_parks_task_and_validates_answers():
    caps: dict[str, object] = {**_DECLARED, "elicitation": {"url": {}}}
    async with _tool_client(_elicit_url_registry(), {_TASKS_KEY: {}}) as client:
        task_id = (await _call(client, "pay", caps=caps)).json()["result"]["taskId"]
        waiting = await _wait_for_status(client, task_id, "input_required", caps=caps)
        rejected = await _rpc(
            client,
            "tasks/update",
            {"taskId": task_id, "inputResponses": {"pay": {"action": "bogus"}}},
            name=task_id,
            caps=caps,
        )
        still_waiting = await _get_task(client, task_id, caps=caps)
        await _rpc(
            client,
            "tasks/update",
            {"taskId": task_id, "inputResponses": {"pay": {"action": "accept"}}},
            name=task_id,
            caps=caps,
        )
        done = await _wait_for_status(client, task_id, "completed", caps=caps)

    assert waiting["inputRequests"]["pay"] == {
        "method": "elicitation/create",
        "params": {"mode": "url", "url": "https://example.com/pay", "message": "Pay now"},
    }
    assert _error(rejected)["code"] == -32602
    assert still_waiting["status"] == "input_required"
    assert set(still_waiting["inputRequests"]) == {"pay"}
    assert done["result"]["content"][0]["text"] == "paid accept"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_router_shutdown_requests_handler_cancellation_before_returning():
    gate = asyncio.Event()
    handler_tasks: list[asyncio.Task[Any] | None] = []
    mcp = MCPRouter(extensions={_TASKS_KEY: {}})

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        handler_tasks.append(asyncio.current_task())
        await ctx.start_task()
        await gate.wait()
        return "done"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await _call(client, "work")
        await mcp.shutdown()

    assert handler_tasks[0] is not None
    assert handler_tasks[0].cancelling() > 0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_router_shutdown_cancels_running_task_handlers():
    gate = asyncio.Event()
    cancelled = asyncio.Event()
    mcp = MCPRouter(extensions={_TASKS_KEY: {}})

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        task_id = (await _call(client, "work")).json()["result"]["taskId"]
        await mcp.shutdown()
        detail = await _wait_for_status(client, task_id, "cancelled")
        await asyncio.wait_for(cancelled.wait(), timeout=2)

    assert detail["status"] == "cancelled"
    assert cancelled.is_set()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mrtr_round_then_escalation_composes_without_request_state():
    registry = MCPToolRegistry()

    @registry.tool(task_support="optional")
    async def greet(ctx: ToolContext) -> str:
        answer = await ctx.elicit("name?", _NAME_SCHEMA, key="name")
        await ctx.start_task()
        return f"hello {answer['content']['name']}"

    async with _tool_client(registry, {_TASKS_KEY: {}}) as client:
        first = (await _call(client, "greet", caps=_FULL_CAPS)).json()["result"]
        second = (
            await _rpc(
                client,
                "tools/call",
                {
                    "name": "greet",
                    "arguments": {},
                    "inputResponses": {"name": _ANSWER},
                    "requestState": first["requestState"],
                },
                name="greet",
                caps=_FULL_CAPS,
            )
        ).json()["result"]
        done = await _wait_for_status(client, second["taskId"], "completed", caps=_FULL_CAPS)

    assert first["resultType"] == "input_required"
    assert "taskId" not in first
    assert second["resultType"] == "task"
    assert set(second) == _BASE_KEYS
    assert done["result"]["content"][0]["text"] == "hello Ada"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_handler_survives_an_sse_committed_post_ending():
    gate = asyncio.Event()
    registry = MCPToolRegistry()

    @registry.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.report_progress(1, 2)
        await ctx.start_task()
        await gate.wait()
        return "done"

    async with _tool_client(registry, {_TASKS_KEY: {}}) as client:
        response = await _rpc(
            client,
            "tools/call",
            {"name": "work", "arguments": {}, "_meta": {"progressToken": "p"}},
            name="work",
            accept="text/event-stream",
        )
        frames = [line for line in response.text.splitlines() if line.startswith("data:")]
        task_id = json.loads(frames[-1][len("data:") :])["result"]["taskId"]
        await asyncio.sleep(0.05)
        running = await _get_task(client, task_id)
        gate.set()
        done = await _wait_for_status(client, task_id, "completed")

    assert response.headers["content-type"].startswith("text/event-stream")
    assert running["status"] == "working"
    assert done["result"]["content"][0]["text"] == "done"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_foreign_caller_cannot_see_the_task():
    gate = asyncio.Event()
    async with _tool_client(_escalating_registry(gate), {_TASKS_KEY: {}}) as client:
        task_id = (await _call(client, "work")).json()["result"]["taskId"]
        response = await _rpc(client, "tasks/get", {"taskId": task_id}, name=task_id, api_key="other")
        gate.set()

    assert _error(response)["code"] == -32602
    assert _error(response)["message"] == "Unknown task"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_caller_cancelled_in_the_escalation_turn_leaves_the_task_running_to_completion(monkeypatch):
    gate = asyncio.Event()
    holder: dict[str, asyncio.Future[httpx.Response]] = {}
    records: list[Any] = []
    handler_cancelled = asyncio.Event()
    registry = MCPToolRegistry()
    original_create = _TaskManager.create

    def capturing_create(self: _TaskManager, *args: Any, **kwargs: Any) -> Any:
        record = original_create(self, *args, **kwargs)
        records.append(record)
        return record

    monkeypatch.setattr(_TaskManager, "create", capturing_create)

    @registry.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        holder["post"].cancel()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            handler_cancelled.set()
            raise
        return "done"

    async with _tool_client(registry, {_TASKS_KEY: {}}) as client:
        post = asyncio.ensure_future(_call(client, "work"))
        holder["post"] = post
        with pytest.raises(asyncio.CancelledError):
            await post
        gate.set()
        task_id = records[0].task_id
        done = await _wait_for_status(client, task_id, "completed")

    assert done["result"]["content"][0]["text"] == "done"
    assert not handler_cancelled.is_set()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_sweeps_expired_records_and_cancels_their_runners(manager, monkeypatch):
    stale = manager.create("a")
    stale.runner = asyncio.create_task(asyncio.sleep(60))
    monkeypatch.setattr(tasks_module, "_TASK_TTL_MS", 0)

    manager.create("b")
    await asyncio.sleep(0)

    assert stale.task_id not in manager._tasks
    assert stale.runner.cancelled()


@pytest.mark.unit
def test_create_rejects_past_the_per_caller_cap_and_frees_slots_when_terminal():
    capped = _TaskManager(max_tasks_per_caller=2)
    first = capped.create("a")
    capped.create("a")

    with pytest.raises(MCPError) as exc:
        capped.create("a")
    capped.create("b")
    capped.mark_cancelled(first)
    capped.create("a")

    assert exc.value.code == -32000


@pytest.mark.unit
def test_create_evicts_the_oldest_finished_records_past_the_retention_bound():
    capped = _TaskManager(max_tasks_per_caller=2)
    finished = [capped.create("a") for _ in range(2)]
    for record in finished:
        capped.complete(record, {})
    live = [capped.create("a") for _ in range(2)]
    capped.create("b")
    capped.mark_cancelled(live[0])

    newest = capped.create("a")

    with pytest.raises(MCPError):
        capped.get(finished[0].task_id, "a")
    assert capped.get(finished[1].task_id, "a") is finished[1]
    assert capped.get(live[0].task_id, "a") is live[0]
    assert capped.get(newest.task_id, "a") is newest


@pytest.mark.unit
def test_eviction_follows_finish_order_not_creation_order():
    capped = _TaskManager(max_tasks_per_caller=2)
    first = capped.create("a")
    second = capped.create("a")
    capped.complete(second, {})
    capped.complete(first, {})
    for _ in range(2):
        capped.complete(capped.create("a"), {})

    capped.create("a")

    with pytest.raises(MCPError):
        capped.get(second.task_id, "a")
    assert capped.get(first.task_id, "a") is first


@pytest.mark.unit
def test_create_rejects_when_active_tasks_hit_the_cap_even_with_finished_records():
    capped = _TaskManager(max_tasks_per_caller=1)
    done = capped.create("a")
    capped.complete(done, {})
    capped.create("a")

    with pytest.raises(MCPError) as exc:
        capped.create("a")

    assert exc.value.code == -32000


@pytest.mark.integration
@pytest.mark.asyncio
async def test_handler_that_swallows_the_input_signal_before_start_task_still_returns_the_task():
    gate = asyncio.Event()
    registry = MCPToolRegistry()

    @registry.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await asyncio.gather(ctx.elicit("name?", _NAME_SCHEMA), return_exceptions=True)
        await ctx.start_task()
        await gate.wait()
        return "done"

    async with _tool_client(registry, {_TASKS_KEY: {}}) as client:
        result = (await _call(client, "work", caps=_FULL_CAPS)).json()["result"]
        gate.set()
        await _wait_for_status(client, result["taskId"], "completed", caps=_FULL_CAPS)

    assert result["resultType"] == "task"


@pytest.mark.unit
@pytest.mark.parametrize("value", [0, -1, True, "5"])
def test_invalid_max_tasks_per_caller_is_rejected(value):
    with pytest.raises(ValueError, match="max_tasks_per_caller"):
        create_mcp_router(MCPToolRegistry(), max_tasks_per_caller=value)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_duplicate_pending_key_is_rejected_and_first_waiter_survives(manager):
    record = manager.create("a")
    waiter = asyncio.create_task(manager.await_input(record, "k", {"method": "m", "params": {}}))
    await asyncio.sleep(0)

    with pytest.raises(MCPError) as exc:
        await manager.await_input(record, "k", {"method": "m", "params": {}})
    manager.update(record.task_id, "a", {"k": "answer"})
    await asyncio.sleep(0)

    assert exc.value.code == -32602
    assert waiter.result() == "answer"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_rejects_invalid_answer_and_leaves_every_request_pending(manager):
    def require_str(answer: object) -> object:
        if not isinstance(answer, str):
            raise MCPError(code=-32602, message="bad answer")
        return answer.upper()

    record = manager.create("a")
    first = asyncio.create_task(manager.await_input(record, "k1", {"method": "m", "params": {}}, require_str))
    second = asyncio.create_task(manager.await_input(record, "k2", {"method": "m", "params": {}}, require_str))
    await asyncio.sleep(0)

    with pytest.raises(MCPError) as exc:
        manager.update(record.task_id, "a", {"k1": "fine", "k2": 5})
    assert exc.value.code == -32602
    assert record.status == "input_required"
    assert set(record.pending) == {"k1", "k2"}
    assert not first.done()

    manager.update(record.task_id, "a", {"k1": "fine", "k2": "ok"})
    await asyncio.sleep(0)

    assert first.result() == "FINE"
    assert second.result() == "OK"
    assert record.status == "working"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancelled_waiter_releases_its_key_so_a_retry_can_park(manager):
    record = manager.create("a")
    request: dict[str, object] = {"method": "m", "params": {}}

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(manager.await_input(record, "k", request), timeout=0.01)
    assert record.status == "working"
    assert not record.pending
    retry = asyncio.create_task(manager.await_input(record, "k", request))
    await asyncio.sleep(0)
    manager.update(record.task_id, "a", {"k": "again"})
    await asyncio.sleep(0)

    assert retry.result() == "again"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_sweeps_other_expired_records(manager, monkeypatch):
    stale = manager.create("a")
    stale.runner = asyncio.create_task(asyncio.sleep(60))
    fresh = manager.create("b")
    monkeypatch.setattr(tasks_module, "_TASK_TTL_MS", 0)

    with pytest.raises(MCPError):
        manager.get(fresh.task_id, "b")
    await asyncio.sleep(0)

    assert not manager._tasks
    assert stale.runner.cancelled()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_failure_recording_the_result_fails_the_task_with_internal_error(monkeypatch):
    def broken_complete(self, record, result):
        raise RuntimeError("boom")

    monkeypatch.setattr(_TaskManager, "complete", broken_complete)
    gate = asyncio.Event()
    gate.set()
    async with _tool_client(_escalating_registry(gate), {_TASKS_KEY: {}}) as client:
        task_id = (await _call(client, "work")).json()["result"]["taskId"]
        failed = await _wait_for_status(client, task_id, "failed")

    assert failed["error"] == {"code": -32603, "message": "Internal error"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_start_task_over_the_cap_fails_the_call_with_the_cap_error():
    gate = asyncio.Event()
    router = create_mcp_router(_escalating_registry(gate), extensions={_TASKS_KEY: {}}, max_tasks_per_caller=1)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        first = await _call(client, "work")
        second = await _call(client, "work")
        gate.set()

    assert first.json()["result"]["resultType"] == "task"
    assert _error(second)["code"] == -32000


@pytest.mark.integration
@pytest.mark.asyncio
async def test_start_task_after_shutdown_is_refused():
    mcp = MCPRouter(extensions={_TASKS_KEY: {}})

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        return "done"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await mcp.shutdown()
        response = await _call(client, "work")

    assert _error(response)["code"] == -32603


_Event = tuple[str, str, dict[str, object], object, object]


def _recording_manager() -> tuple[_TaskManager, list[_Event]]:
    events: list[_Event] = []

    def record_event(record: tasks_module._TaskRecord) -> None:
        events.append((record.status, record.last_updated_at, dict(record.input_requests), record.result, record.error))

    return _TaskManager(on_change=record_event), events


_REQUEST: dict[str, object] = {"method": "m", "params": {}}


@pytest.mark.unit
def test_on_change_is_not_called_on_create():
    manager, events = _recording_manager()

    manager.create("a")

    assert events == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_fires_once_per_input_request_and_answer():
    manager, events = _recording_manager()
    record = manager.create("a")

    first = asyncio.create_task(manager.await_input(record, "k1", _REQUEST))
    await asyncio.sleep(0)
    assert [(e[0], set(e[2])) for e in events] == [("input_required", {"k1"})]

    second = asyncio.create_task(manager.await_input(record, "k2", _REQUEST))
    await asyncio.sleep(0)
    assert len(events) == 2
    assert events[1][0] == "input_required"
    assert set(events[1][2]) == {"k1", "k2"}

    manager.update(record.task_id, "a", {"k1": "x"})
    await asyncio.sleep(0)
    assert len(events) == 3
    assert events[2][0] == "input_required"
    assert set(events[2][2]) == {"k2"}

    manager.update(record.task_id, "a", {"k2": "y"})
    await asyncio.sleep(0)
    assert len(events) == 4
    assert events[3][0] == "working"
    assert events[3][2] == {}
    assert first.result() == "x"
    assert second.result() == "y"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_fires_working_once_when_a_parked_waiter_is_cancelled():
    manager, events = _recording_manager()
    record = manager.create("a")

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(manager.await_input(record, "k", _REQUEST), timeout=0.01)

    assert [e[0] for e in events] == ["input_required", "working"]
    assert set(events[0][2]) == {"k"}
    assert events[1][2] == {}


@pytest.mark.unit
def test_on_change_fires_one_terminal_event_for_complete_fail_and_cancel():
    manager, events = _recording_manager()
    completed = manager.create("a")
    failed = manager.create("a")
    cancelled = manager.create("a")

    manager.complete(completed, {"content": []})
    manager.fail(failed, -32603, "Internal error")
    manager.cancel(cancelled.task_id, "a")

    assert [e[0] for e in events] == ["completed", "failed", "cancelled"]
    assert events[0][3] == {"content": []}
    assert events[0][4] is None
    assert events[1][3] is None
    assert events[1][4] == {"code": -32603, "message": "Internal error"}
    assert events[2][2] == {}
    assert events[2][3] is None
    assert events[2][4] is None


@pytest.mark.unit
def test_on_change_is_not_called_on_no_op_terminal_paths():
    manager, events = _recording_manager()
    record = manager.create("a")
    manager.complete(record, {"content": []})
    assert len(events) == 1

    manager.complete(record, {})
    manager.fail(record, -1, "x")
    manager.mark_cancelled(record)
    manager.cancel(record.task_id, "a")
    manager.update(record.task_id, "a", {"k": 1})

    assert len(events) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_is_not_called_when_update_answers_nothing():
    manager, events = _recording_manager()
    record = manager.create("a")
    waiter = asyncio.create_task(manager.await_input(record, "k", _REQUEST))
    await asyncio.sleep(0)

    manager.update(record.task_id, "a", {"other": 1})

    assert len(events) == 1
    waiter.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_fires_cancelled_for_expired_non_terminal_record_only(monkeypatch):
    manager, events = _recording_manager()
    live = manager.create("a")
    done = manager.create("a")
    manager.complete(done, {"content": []})
    events.clear()
    monkeypatch.setattr(tasks_module, "_TASK_TTL_MS", 0)

    with pytest.raises(MCPError):
        manager.get(live.task_id, "a")

    assert [e[0] for e in events] == ["cancelled"]
    assert events[0][1] == live.last_updated_at
    assert events[0][2] == {}
    assert events[0][3] is None
    assert events[0][4] is None


@pytest.mark.unit
def test_on_change_fires_per_non_terminal_record_on_cancel_all():
    manager, events = _recording_manager()
    first = manager.create("a")
    second = manager.create("b")
    done = manager.create("a")
    manager.complete(done, {"content": []})
    events.clear()

    manager.cancel_all()

    assert [e[0] for e in events] == ["cancelled", "cancelled"]
    assert {e[1] for e in events} == {first.last_updated_at, second.last_updated_at}
    assert all(e[2] == {} and e[3] is None and e[4] is None for e in events)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_sees_the_last_updated_at_the_record_holds_at_call_time(monkeypatch):
    counter = iter(range(1, 100))
    monkeypatch.setattr(tasks_module, "_now_iso", lambda: f"stamp-{next(counter)}")
    manager, events = _recording_manager()
    record = manager.create("a")
    created_at = record.last_updated_at

    waiter = asyncio.create_task(manager.await_input(record, "k", _REQUEST))
    await asyncio.sleep(0)
    manager.update(record.task_id, "a", {"k": "x"})
    await waiter
    manager.complete(record, {"content": []})

    stamps = [e[1] for e in events]
    assert [e[0] for e in events] == ["input_required", "working", "completed"]
    assert len({created_at, *stamps}) == 4
    assert stamps == sorted(stamps, key=lambda stamp: int(stamp.removeprefix("stamp-")))
    assert stamps[-1] == record.last_updated_at


@pytest.mark.integration
def test_shutdown_event_cancels_tasks_across_event_loops_without_leaking_pollers(monkeypatch):
    monkeypatch.setattr(router_module, "_TASK_SHUTDOWN_POLL_SECONDS", 0.01)
    caller_event = asyncio.Event()
    registry = _escalating_registry(asyncio.Event())
    handler_cancelled = threading.Event()
    gate_holder: list[asyncio.Event] = []

    @registry.tool(task_support="optional")
    async def cancellable(ctx: ToolContext) -> str:
        await ctx.start_task()
        try:
            await gate_holder[0].wait()
        except asyncio.CancelledError:
            handler_cancelled.set()
            raise
        return "done"

    app = FastAPI()
    app.include_router(
        create_mcp_router(registry, extensions={_TASKS_KEY: {}}, shutdown_event=caller_event), prefix="/mcp"
    )

    def new_client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def first_loop() -> list[asyncio.Task[Any]]:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(caller_event.wait(), 0.01)
        gate = asyncio.Event()
        gate_holder[:] = [gate]
        async with new_client() as client:
            task_id = (await _call(client, "cancellable")).json()["result"]["taskId"]
            gate.set()
            await _wait_for_status(client, task_id, "completed")
        await asyncio.sleep(0.05)
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]

    async def second_loop() -> dict[str, Any]:
        gate_holder[:] = [asyncio.Event()]
        async with new_client() as client:
            task_id = (await _call(client, "cancellable")).json()["result"]["taskId"]
            caller_event.set()
            await asyncio.wait_for(asyncio.to_thread(handler_cancelled.wait, 2), 3)
            return await _wait_for_status(client, task_id, "cancelled")

    leaked = asyncio.run(first_loop())
    detail = asyncio.run(second_loop())

    assert leaked == []
    assert handler_cancelled.is_set()
    assert detail["status"] == "cancelled"
