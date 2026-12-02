"""Tests for multi round-trip requests (input_required results) on stateless 2026-07-28 calls.

Covers InputRequiredResult construction, signed requestState round trips,
batching, multi-round flows, prompts/get, requestState rejection, the legacy
session flow staying unchanged, and the validation error contracts.
"""

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import time
from collections.abc import AsyncGenerator, Mapping, MutableMapping
from typing import Any, cast

import httpx2
import pytest
import pytest_asyncio
from fastapi import FastAPI

from fastapi_mcp_router import (
    InMemorySessionStore,
    MCPError,
    MCPRouter,
    MCPToolRegistry,
    ToolContext,
    create_mcp_router,
)
from fastapi_mcp_router.prompts import PromptRegistry
from fastapi_mcp_router.protocol import decode_request_state, encode_request_state

VERSION = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPS = "io.modelcontextprotocol/clientCapabilities"
SECRET = b"0123456789abcdef0123456789abcdef"
API_KEY = "test-key"
JSON_ACCEPT = "application/json"
SSE_ACCEPT = "application/json, text/event-stream"
ALL_CAPS: dict[str, object] = {"elicitation": {}, "sampling": {}, "roots": {}}
NAME_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}
PAY_URL = "https://example.com/pay?order=1"
PAY_MESSAGE = "Complete the payment"
SAMPLE_MESSAGES = [{"role": "user", "content": {"type": "text", "text": "hi"}}]


def _accepted(name: str) -> dict[str, object]:
    return {"action": "accept", "content": {"name": name}}


def _sampled(text: str) -> dict[str, object]:
    return {"role": "assistant", "content": {"type": "text", "text": text}, "model": "m"}


def _register_tools(registry: MCPToolRegistry) -> None:
    @registry.tool()
    async def ask(ctx: ToolContext) -> str:
        """Elicit a name."""
        answer = await ctx.elicit("Your name?", NAME_SCHEMA, key="name")
        return f"hello {answer['content']['name']}"

    @registry.tool()
    async def ask_other(ctx: ToolContext) -> str:
        """Same as ask, under another name."""
        answer = await ctx.elicit("Your name?", NAME_SCHEMA, key="name")
        return f"hello {answer['content']['name']}"

    @registry.tool()
    async def ask_about(topic: str, ctx: ToolContext) -> str:
        """Elicit a name about a topic."""
        answer = await ctx.elicit(f"Name for {topic}?", NAME_SCHEMA, key="name")
        return f"{topic}:{answer['content']['name']}"

    @registry.tool()
    async def sample(ctx: ToolContext) -> str:
        """Ask the client for a sample."""
        answer = await ctx.sample(SAMPLE_MESSAGES, max_tokens=5, system_prompt="be brief", key="sample")
        return str(answer["content"]["text"])

    @registry.tool()
    async def roots(ctx: ToolContext) -> str:
        """Ask the client for its roots."""
        answer = await ctx.list_roots(key="roots")
        return str(answer["roots"][0]["uri"])

    @registry.tool()
    async def batch(ctx: ToolContext) -> str:
        """Ask three questions concurrently with default keys."""
        answers = await asyncio.gather(
            ctx.elicit("first?", NAME_SCHEMA),
            ctx.elicit("second?", NAME_SCHEMA),
            ctx.elicit("third?", NAME_SCHEMA),
        )
        return ",".join(a["content"]["name"] for a in answers)

    @registry.tool()
    async def two_steps(ctx: ToolContext) -> str:
        """Ask two sequential questions."""
        first = await ctx.elicit("step one?", NAME_SCHEMA, key="step1")
        second = await ctx.elicit("step two?", NAME_SCHEMA, key="step2")
        return f"{first['content']['name']}+{second['content']['name']}"

    @registry.tool()
    async def swallower(ctx: ToolContext) -> str:
        """Catch everything around an elicitation."""
        try:
            answer = await ctx.elicit("Your name?", NAME_SCHEMA, key="name")
        except Exception:
            return "swallowed"
        return f"hello {answer['content']['name']}"

    @registry.tool()
    async def pay(ctx: ToolContext) -> str:
        """Send the user to a payment page."""
        answer = await ctx.elicit_url(PAY_MESSAGE, PAY_URL, key="pay")
        return json.dumps(answer, sort_keys=True)

    @registry.tool()
    async def form_and_url(ctx: ToolContext) -> str:
        """Ask a form question and a URL question in one round."""
        form, url = await asyncio.gather(
            ctx.elicit("Your name?", NAME_SCHEMA, key="name"), ctx.elicit_url(PAY_MESSAGE, PAY_URL, key="pay")
        )
        return f"{form['content']['name']}:{url['action']}"

    @registry.tool()
    async def progress_then_pay(ctx: ToolContext) -> str:
        """Report progress before sending the user to a URL."""
        await ctx.report_progress(1, 2, "working")
        answer = await ctx.elicit_url(PAY_MESSAGE, PAY_URL, key="pay")
        return answer["action"]

    @registry.tool()
    async def progress_then_ask(ctx: ToolContext) -> str:
        """Report progress before eliciting."""
        await ctx.report_progress(1, 2, "working")
        answer = await ctx.elicit("Your name?", NAME_SCHEMA, key="name")
        return f"hello {answer['content']['name']}"


def _build_prompts() -> PromptRegistry:
    prompts = PromptRegistry()

    @prompts.prompt()
    async def intro(ctx: ToolContext) -> list[dict[str, object]]:
        """Greet the person the client names."""
        answer = await ctx.elicit("Who?", NAME_SCHEMA, key="who")
        return [{"role": "user", "content": {"type": "text", "text": f"hi {answer['content']['name']}"}}]

    return prompts


def _build_app(secret: str | bytes | None = SECRET, registry: MCPToolRegistry | None = None) -> FastAPI:
    tools = registry if registry is not None else MCPToolRegistry()
    if registry is None:
        _register_tools(tools)
    router = create_mcp_router(tools, prompt_registry=_build_prompts(), request_state_secret=secret)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app


def _client(app: FastAPI) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test")


@pytest_asyncio.fixture(name="client")
async def client_fixture() -> AsyncGenerator[httpx2.AsyncClient]:
    async with _client(_build_app()) as client:
        yield client


def _meta(caps: Mapping[str, object] | None = None, **extra: object) -> dict[str, object]:
    return {META_VERSION: VERSION, META_CAPS: dict(ALL_CAPS if caps is None else caps), **extra}


async def _rpc(
    client: httpx2.AsyncClient,
    method: str,
    name: str | None,
    *,
    arguments: object = None,
    responses: object = None,
    state: object = None,
    caps: Mapping[str, object] | None = None,
    api_key: str = API_KEY,
    accept: str = JSON_ACCEPT,
    meta: Mapping[str, object] | None = None,
) -> httpx2.Response:
    params: dict[str, object] = {"_meta": {**_meta(caps), **(meta or {})}}
    if name is not None:
        params["name"] = name
    if arguments is not None:
        params["arguments"] = arguments
    if responses is not None:
        params["inputResponses"] = responses
    if state is not None:
        params["requestState"] = state
    headers = {"MCP-Protocol-Version": VERSION, "Mcp-Method": method, "X-API-Key": api_key, "Accept": accept}
    if name is not None:
        headers["Mcp-Name"] = name
    body = {"jsonrpc": "2.0", "id": 7, "method": method, "params": params}
    return await client.post("/mcp", json=body, headers=headers)


async def _call(client: httpx2.AsyncClient, name: str, **kwargs: Any) -> httpx2.Response:
    return await _rpc(client, "tools/call", name, **kwargs)


def _result(response: httpx2.Response) -> dict[str, Any]:
    body = response.json()
    assert "error" not in body, body
    return body["result"]


def _frames(response: httpx2.Response) -> list[dict[str, Any]]:
    return [json.loads(line[len("data: ") :]) for line in response.text.splitlines() if line.startswith("data: ")]


def _text(result: dict[str, Any]) -> str:
    return result["content"][0]["text"]


def _tampered_state(token: str, **changes: object) -> str:
    payload = decode_request_state(token, SECRET)
    return encode_request_state({**payload, **changes}, SECRET)


# --- AC1: one input request and its answer --------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "method", "key", "params", "answer", "expected"),
    [
        pytest.param(
            "ask",
            "elicitation/create",
            "name",
            {"message": "Your name?", "requestedSchema": NAME_SCHEMA},
            _accepted("Ada"),
            "hello Ada",
            id="elicit",
        ),
        pytest.param(
            "sample",
            "sampling/createMessage",
            "sample",
            {"messages": SAMPLE_MESSAGES, "maxTokens": 5, "systemPrompt": "be brief"},
            _sampled("sampled!"),
            "sampled!",
            id="sample",
        ),
        pytest.param(
            "roots",
            "roots/list",
            "roots",
            {},
            {"roots": [{"uri": "file:///work"}]},
            "file:///work",
            id="roots",
        ),
    ],
)
async def test_missing_answer_returns_input_required_and_retry_completes(
    client: httpx2.AsyncClient,
    tool: str,
    method: str,
    key: str,
    params: dict[str, object],
    answer: dict[str, object],
    expected: str,
) -> None:
    first = _result(await _call(client, tool))

    assert first["resultType"] == "input_required"
    assert first["inputRequests"] == {key: {"method": method, "params": params}}
    state = decode_request_state(first["requestState"], SECRET)
    assert state["method"] == "tools/call"
    assert state["name"] == tool

    retry = _result(await _call(client, tool, responses={key: answer}, state=first["requestState"]))

    assert retry["resultType"] == "complete"
    assert _text(retry) == expected


# --- AC2: batching ---------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_gathered_requests_are_batched_into_one_round_in_issue_order(client: httpx2.AsyncClient) -> None:
    result = _result(await _call(client, "batch"))

    assert result["resultType"] == "input_required"
    requests = result["inputRequests"]
    assert list(requests) == ["elicitation/create#1", "elicitation/create#2", "elicitation/create#3"]
    assert [r["params"]["message"] for r in requests.values()] == ["first?", "second?", "third?"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_batched_answers_complete_on_retry(client: httpx2.AsyncClient) -> None:
    first = _result(await _call(client, "batch"))
    answers = {key: _accepted(f"n{i}") for i, key in enumerate(first["inputRequests"], start=1)}

    retry = _result(await _call(client, "batch", responses=answers, state=first["requestState"]))

    assert _text(retry) == "n1,n2,n3"


# --- AC3: multiple rounds --------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_multi_round_carries_earlier_answers_in_state(client: httpx2.AsyncClient) -> None:
    round1 = _result(await _call(client, "two_steps"))
    round2 = _result(
        await _call(client, "two_steps", responses={"step1": _accepted("A")}, state=round1["requestState"])
    )
    round3 = _result(
        await _call(client, "two_steps", responses={"step2": _accepted("B")}, state=round2["requestState"])
    )

    assert list(round1["inputRequests"]) == ["step1"]
    assert list(round2["inputRequests"]) == ["step2"]
    assert round1["requestState"] != round2["requestState"]
    assert round3["resultType"] == "complete"
    assert _text(round3) == "A+B"


# --- AC4: missing and extra answers ----------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_wrong_key_answer_asks_again_for_the_missing_key(client: httpx2.AsyncClient) -> None:
    result = _result(await _call(client, "ask", responses={"wrong": _accepted("Ada")}))

    assert result["resultType"] == "input_required"
    assert list(result["inputRequests"]) == ["name"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_missing_second_answer_asks_only_for_what_is_missing(client: httpx2.AsyncClient) -> None:
    round1 = _result(await _call(client, "two_steps"))

    result = _result(
        await _call(client, "two_steps", responses={"step2": _accepted("B")}, state=round1["requestState"])
    )

    assert result["resultType"] == "input_required"
    assert list(result["inputRequests"]) == ["step1"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_extra_answers_are_ignored_and_not_carried_into_new_state(client: httpx2.AsyncClient) -> None:
    responses = {"step1": _accepted("A"), "unrelated": _accepted("Z")}

    result = _result(await _call(client, "two_steps", responses=responses))

    assert list(result["inputRequests"]) == ["step2"]
    carried = cast("dict[str, dict[str, object]]", decode_request_state(result["requestState"], SECRET)["answers"])
    assert {key: entry["answer"] for key, entry in carried.items()} == {"step1": _accepted("A")}


# --- AC5: prompts ----------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_returns_input_required_then_messages_on_retry(client: httpx2.AsyncClient) -> None:
    first = _result(await _rpc(client, "prompts/get", "intro"))
    retry = _result(
        await _rpc(client, "prompts/get", "intro", responses={"who": _accepted("Ada")}, state=first["requestState"])
    )

    assert first["resultType"] == "input_required"
    assert first["inputRequests"]["who"]["method"] == "elicitation/create"
    assert retry["resultType"] == "complete"
    assert retry["messages"][0]["content"]["text"] == "hi Ada"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["prompts/list", "tools/list"])
async def test_list_methods_are_never_input_required(client: httpx2.AsyncClient, method: str) -> None:
    result = _result(await _rpc(client, method, None))

    assert result["resultType"] == "complete"
    assert "inputRequests" not in result


# --- AC6: requestState rejection -------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "different-secret",
        "tampered-payload",
        "resigned-other-tool-name",
        "resigned-other-method",
        "other-tool",
        "other-caller",
        "other-arguments",
        "expired",
        "garbage",
        "unknown-version",
    ],
)
async def test_invalid_request_state_is_rejected_with_one_message(
    client: httpx2.AsyncClient, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    first = _result(await _call(client, "ask_about", arguments={"topic": "x"}))
    token = first["requestState"]
    tool, arguments, api_key = "ask_about", {"topic": "x"}, API_KEY
    if case == "different-secret":
        token = encode_request_state(decode_request_state(token, SECRET), b"another-secret-another-secret-0000")
    elif case == "tampered-payload":
        head, body, mac = token.split(".")
        token = f"{head}.{body[:-2]}AA.{mac}"
    elif case == "resigned-other-tool-name":
        token = _tampered_state(token, name="ask_other")
    elif case == "resigned-other-method":
        token = _tampered_state(token, method="prompts/get")
    elif case == "other-tool":
        tool, arguments = "ask_other", None
    elif case == "other-caller":
        api_key = "someone-else"
    elif case == "other-arguments":
        arguments = {"topic": "y"}
    elif case == "expired":
        now = time.time()
        monkeypatch.setattr(time, "time", lambda: now + 301)
    elif case == "garbage":
        token = "garbage"
    elif case == "unknown-version":
        token = token.replace("v1.", "v2.", 1)

    response = await _call(
        client, tool, arguments=arguments, responses={"name": _accepted("A")}, state=token, api_key=api_key
    )

    assert response.status_code == 200
    error = response.json()["error"]
    assert error["code"] == -32602
    assert error["message"] == "Invalid or expired requestState"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_request_state_exactly_at_ttl_is_accepted(
    client: httpx2.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _result(await _call(client, "ask"))
    issued = decode_request_state(first["requestState"], SECRET)["issuedAt"]
    monkeypatch.setattr(time, "time", lambda: float(cast(int, issued)) + 300)

    retry = _result(await _call(client, "ask", responses={"name": _accepted("Ada")}, state=first["requestState"]))

    assert _text(retry) == "hello Ada"


# --- AC7: legacy session flow is unchanged ---------------------------------


class _OpenCall:
    """An in-flight SSE POST whose frames are captured as they are sent."""

    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []
        self.finished = asyncio.Event()
        self.task: asyncio.Task[None] | None = None

    async def wait_for_frames(self, count: int) -> None:
        async def _poll() -> None:
            while len(self.frames) < count:
                await asyncio.sleep(0.005)

        await asyncio.wait_for(_poll(), timeout=5)

    async def wait_finished(self) -> None:
        await asyncio.wait_for(self.finished.wait(), timeout=5)


def _start_sse_call(app: FastAPI, session_id: str, body: dict[str, object]) -> _OpenCall:
    call = _OpenCall()
    headers = {
        "accept": SSE_ACCEPT,
        "content-type": "application/json",
        "x-api-key": API_KEY,
        "mcp-session-id": session_id,
    }
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "root_path": "",
        "query_string": b"",
        "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
        "server": ("test", 80),
        "client": ("127.0.0.1", 1234),
    }
    payload = json.dumps(body).encode()
    sent_request = False
    disconnect = asyncio.Event()
    buffer = ""

    async def receive() -> dict[str, object]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: MutableMapping[str, Any]) -> None:
        nonlocal buffer
        if message["type"] != "http.response.body":
            return
        chunk = message.get("body", b"")
        assert isinstance(chunk, bytes)
        buffer += chunk.decode()
        while "\n\n" in buffer:
            frame, buffer = buffer.split("\n\n", 1)
            if frame.startswith("data: "):
                call.frames.append(json.loads(frame[len("data: ") :]))
        if not message.get("more_body", False):
            call.finished.set()

    async def _run() -> None:
        try:
            await app(scope, receive, send)
        finally:
            call.finished.set()

    call.task = asyncio.ensure_future(_run())
    return call


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_router_still_sends_elicitation_request_frame_and_ignores_key() -> None:
    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        return api_key == API_KEY

    registry = MCPToolRegistry()
    _register_tools(registry)
    router = create_mcp_router(registry, session_store=InMemorySessionStore(), auth_validator=auth_validator)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    auth = {"X-API-Key": API_KEY}
    async with _client(app) as client:
        init = await client.post(
            "/mcp",
            headers=auth,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {"elicitation": {}}},
            },
        )
        session_id = init.headers["mcp-session-id"]
        call_body: dict[str, object] = {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "ask", "arguments": {}},
        }
        call = _start_sse_call(app, session_id, call_body)
        await call.wait_for_frames(1)

        request_frame = call.frames[0]
        assert request_frame["method"] == "elicitation/create"
        assert request_frame["params"]["message"] == "Your name?"

        reply = await client.post(
            "/mcp",
            headers={**auth, "Mcp-Session-Id": session_id},
            json={"jsonrpc": "2.0", "id": request_frame["id"], "result": _accepted("Ada")},
        )
        await call.wait_finished()

    assert reply.status_code == 202
    assert call.frames[-1]["result"]["content"][0]["text"] == "hello Ada"


# --- AC8: warning without a configured secret ------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_random_secret_warns_once_across_input_required_responses(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="fastapi_mcp_router.router")
    async with _client(_build_app(secret=None)) as client:
        first = _result(await _call(client, "ask"))
        second = _result(await _call(client, "ask"))

    assert first["resultType"] == second["resultType"] == "input_required"
    warnings = [r for r in caplog.records if "request_state_secret" in r.getMessage()]
    assert len(warnings) == 1


# --- AC9: handlers cannot swallow the signal --------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_handler_catching_exception_still_yields_input_required(client: httpx2.AsyncClient) -> None:
    result = _result(await _call(client, "swallower"))

    assert result["resultType"] == "input_required"
    assert list(result["inputRequests"]) == ["name"]


# --- error contracts --------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("responses", [None, [], "x", 5])
async def test_input_responses_that_is_not_an_object_is_invalid_params(
    client: httpx2.AsyncClient, responses: object
) -> None:
    params: dict[str, object] = {"name": "ask", "arguments": {}, "_meta": _meta(), "inputResponses": responses}
    headers = {"MCP-Protocol-Version": VERSION, "Mcp-Method": "tools/call", "Mcp-Name": "ask", "X-API-Key": API_KEY}

    response = await client.post(
        "/mcp", json={"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": params}, headers=headers
    )

    assert response.status_code == 200
    assert response.json()["error"] == {"code": -32602, "message": "Invalid params: inputResponses must be an object"}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("state", [None, 5, {}, ["x"]])
async def test_request_state_that_is_not_a_string_is_invalid_params(client: httpx2.AsyncClient, state: object) -> None:
    params: dict[str, object] = {"name": "ask", "arguments": {}, "_meta": _meta(), "requestState": state}
    headers = {"MCP-Protocol-Version": VERSION, "Mcp-Method": "tools/call", "Mcp-Name": "ask", "X-API-Key": API_KEY}

    response = await client.post(
        "/mcp", json={"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": params}, headers=headers
    )

    assert response.status_code == 200
    assert response.json()["error"] == {"code": -32602, "message": "Invalid params: requestState must be a string"}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "key", "answer", "message"),
    [
        pytest.param(
            "ask",
            "name",
            {"action": "bogus"},
            "Elicitation action must be one of: accept, decline, cancel",
            id="elicit",
        ),
        pytest.param("ask", "name", "text", "Elicitation response must be an object", id="elicit-non-object"),
        pytest.param(
            "pay",
            "pay",
            {"action": "bogus"},
            "Elicitation action must be one of: accept, decline, cancel",
            id="elicit-url",
        ),
        pytest.param("pay", "pay", "text", "Elicitation response must be an object", id="elicit-url-non-object"),
        pytest.param("sample", "sample", "text", "Sampling response must be an object", id="sample"),
        pytest.param("roots", "roots", {"nope": 1}, "Roots response must be an object with a roots list", id="roots"),
    ],
)
async def test_invalid_consumed_answer_is_invalid_params(
    client: httpx2.AsyncClient, tool: str, key: str, answer: object, message: str
) -> None:
    caps = {**ALL_CAPS, "elicitation": {"form": {}, "url": {}}}

    response = await _call(client, tool, responses={key: answer}, caps=caps)

    assert response.json()["error"] == {"code": -32602, "message": message}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unbound_list_roots_is_method_not_found() -> None:
    with pytest.raises(MCPError) as excinfo:
        await ToolContext().list_roots()

    assert excinfo.value.code == -32601
    assert excinfo.value.message == "Roots listing requires a 2026-07-28 request"


@pytest.mark.unit
@pytest.mark.parametrize("secret", [b"x" * 31, "x" * 31, b""])
def test_short_secret_is_rejected_at_construction(secret: str | bytes) -> None:
    with pytest.raises(ValueError, match="request_state_secret"):
        create_mcp_router(MCPToolRegistry(), request_state_secret=secret)
    with pytest.raises(ValueError, match="request_state_secret"):
        MCPRouter(request_state_secret=secret)


@pytest.mark.unit
@pytest.mark.parametrize("secret", [b"x" * 32, "x" * 32])
def test_secret_of_exactly_32_bytes_is_accepted(secret: str | bytes) -> None:
    create_mcp_router(MCPToolRegistry(), request_state_secret=secret)
    MCPRouter(request_state_secret=secret)


# --- boundaries -------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_empty_input_responses_is_treated_as_a_first_call(client: httpx2.AsyncClient) -> None:
    result = _result(await _call(client, "ask", responses={}))

    assert result["resultType"] == "input_required"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_missing_arguments_are_equivalent_to_empty_arguments_for_state_binding(
    client: httpx2.AsyncClient,
) -> None:
    first = _result(await _call(client, "ask"))

    retry = _result(
        await _call(client, "ask", arguments={}, responses={"name": _accepted("Ada")}, state=first["requestState"])
    )

    assert _text(retry) == "hello Ada"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_undeclared_capability_is_missing_capability_error_and_records_nothing(
    client: httpx2.AsyncClient,
) -> None:
    response = await _call(client, "ask", caps={})

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == -32021
    assert error["data"] == {"requiredCapabilities": {"elicitation": {}}}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sse_committed_call_delivers_input_required_as_final_frame(client: httpx2.AsyncClient) -> None:
    response = await _call(client, "progress_then_ask", accept=SSE_ACCEPT, meta={"progressToken": "tok"})

    assert response.headers["content-type"].startswith("text/event-stream")
    frames = _frames(response)
    assert frames[0]["method"] == "notifications/progress"
    assert frames[-1]["result"]["resultType"] == "input_required"
    assert list(frames[-1]["result"]["inputRequests"]) == ["name"]


# --- answer binding, swallowed signals, limits ------------------------------


def _drifting_app() -> FastAPI:
    registry = MCPToolRegistry()
    runs: list[int] = []

    @registry.tool()
    async def drifting(ctx: ToolContext) -> str:
        """Ask a question whose text changes with every run."""
        runs.append(1)
        answer = await ctx.elicit(f"Delete {len(runs)}?", NAME_SCHEMA, key="confirm")
        return f"deleted {answer['content']['name']}"

    @registry.tool()
    async def drifting_first(ctx: ToolContext) -> str:
        """Ask a first question that changes once the second has been reached."""
        runs.append(1)
        first = await ctx.elicit(f"a{len(runs) // 3}", NAME_SCHEMA, key="a")
        runs.append(1)
        second = await ctx.elicit("b", NAME_SCHEMA, key="b")
        return f"{first['content']['name']}+{second['content']['name']}"

    @registry.tool()
    async def same_key_twice(ctx: ToolContext) -> str:
        """Reuse one key for two different questions."""
        with contextlib.suppress(BaseException):
            await ctx.elicit("x?", NAME_SCHEMA, key="k")
        await ctx.elicit("y?", NAME_SCHEMA, key="k")
        return "unreachable"

    @registry.tool()
    async def gather_swallower(ctx: ToolContext) -> str:
        """Gather an elicitation with return_exceptions so the signal is swallowed."""
        results = await asyncio.gather(ctx.elicit("Your name?", NAME_SCHEMA, key="name"), return_exceptions=True)
        return f"done {len(results)}"

    return _build_app(registry=registry)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fresh_answer_for_a_changed_question_is_not_applied() -> None:
    async with _client(_drifting_app()) as client:
        first = _result(await _call(client, "drifting"))

        retry = _result(
            await _call(client, "drifting", responses={"confirm": _accepted("A")}, state=first["requestState"])
        )

    assert retry["resultType"] == "input_required"
    assert retry["inputRequests"]["confirm"]["params"]["message"] == "Delete 2?"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_carried_answer_for_a_changed_question_is_asked_again() -> None:
    async with _client(_drifting_app()) as client:
        first = _result(await _call(client, "drifting_first"))
        second = _result(
            await _call(client, "drifting_first", responses={"a": _accepted("A")}, state=first["requestState"])
        )
        third = _result(
            await _call(client, "drifting_first", responses={"b": _accepted("B")}, state=second["requestState"])
        )

    assert list(second["inputRequests"]) == ["b"]
    assert third["resultType"] == "input_required"
    assert list(third["inputRequests"]) == ["a"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_same_key_with_different_params_in_one_run_is_invalid_params() -> None:
    async with _client(_drifting_app()) as client:
        body = (await _call(client, "same_key_twice")).json()

    assert body["error"]["code"] == -32602
    assert "two different requests" in body["error"]["message"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_handler_swallowing_signal_with_gather_still_yields_input_required() -> None:
    async with _client(_drifting_app()) as client:
        result = _result(await _call(client, "gather_swallower"))

    assert result["resultType"] == "input_required"
    assert list(result["inputRequests"]) == ["name"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_configured_ttl_expires_request_state(monkeypatch: pytest.MonkeyPatch) -> None:
    tools = MCPToolRegistry()
    _register_tools(tools)
    app = FastAPI()
    app.include_router(
        create_mcp_router(tools, request_state_secret=SECRET, request_state_ttl_seconds=10), prefix="/mcp"
    )
    async with _client(app) as client:
        first = _result(await _call(client, "ask"))
        now = time.time()
        monkeypatch.setattr(time, "time", lambda: now + 11)

        response = await _call(client, "ask", responses={"name": _accepted("Ada")}, state=first["requestState"])

    assert response.json()["error"]["message"] == "Invalid or expired requestState"


@pytest.mark.unit
@pytest.mark.parametrize("ttl", [0, -1])
def test_non_positive_ttl_is_rejected_at_construction(ttl: int) -> None:
    with pytest.raises(ValueError, match="request_state_ttl_seconds"):
        create_mcp_router(MCPToolRegistry(), request_state_ttl_seconds=ttl)
    with pytest.raises(ValueError, match="request_state_ttl_seconds"):
        MCPRouter(request_state_ttl_seconds=ttl)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_oversized_request_state_is_rejected_before_decoding(client: httpx2.AsyncClient) -> None:
    response = await _call(client, "ask", responses={"name": _accepted("Ada")}, state="v1." + "a" * 70_000)

    error = response.json()["error"]
    assert error["code"] == -32602
    assert error["message"] == "Invalid or expired requestState"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_issuing_an_oversized_request_state_is_an_internal_error(client: httpx2.AsyncClient) -> None:
    first = _result(await _call(client, "two_steps"))

    response = await _call(
        client, "two_steps", responses={"step1": _accepted("x" * 70_000)}, state=first["requestState"]
    )

    assert response.json()["error"]["code"] == -32603


@pytest.mark.integration
@pytest.mark.asyncio
async def test_principal_hash_is_keyed_not_a_plain_digest(client: httpx2.AsyncClient) -> None:
    first = _result(await _call(client, "ask"))

    payload = decode_request_state(first["requestState"], SECRET)

    caller = "sha256:" + hashlib.sha256(f"api_key:{API_KEY}".encode()).hexdigest()
    assert payload["principalHash"] == hmac.new(SECRET, caller.encode(), hashlib.sha256).hexdigest()
    assert payload["principalHash"] != hashlib.sha256(caller.encode()).hexdigest()


# --- URL-mode elicitation ----------------------------------------------------

URL_CAPS: dict[str, object] = {"elicitation": {"url": {}}}
FORM_CAPS: dict[str, object] = {"elicitation": {"form": {}}}
URL_REQUEST = {
    "method": "elicitation/create",
    "params": {"mode": "url", "url": PAY_URL, "message": PAY_MESSAGE},
}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_url_elicitation_input_request_has_exact_url_params(client: httpx2.AsyncClient) -> None:
    result = _result(await _call(client, "pay", caps=URL_CAPS))

    assert result["resultType"] == "input_required"
    assert result["inputRequests"] == {"pay": URL_REQUEST}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["accept", "decline", "cancel"])
async def test_url_elicitation_handler_sees_only_the_action(client: httpx2.AsyncClient, action: str) -> None:
    first = _result(await _call(client, "pay", caps=URL_CAPS))

    retry = _result(
        await _call(
            client,
            "pay",
            caps=URL_CAPS,
            responses={"pay": {"action": action, "content": {"secret": "x"}}},
            state=first["requestState"],
        )
    )

    assert retry["resultType"] == "complete"
    assert json.loads(_text(retry)) == {"action": action}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("caps", [{}, {"elicitation": {}}, FORM_CAPS], ids=["none", "empty", "form-only"])
async def test_url_elicitation_requires_url_capability(client: httpx2.AsyncClient, caps: dict[str, object]) -> None:
    response = await _call(client, "pay", caps=caps)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == -32021
    assert error["data"] == {"requiredCapabilities": {"elicitation": {"url": {}}}}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_form_elicitation_requires_form_capability_when_only_url_declared(client: httpx2.AsyncClient) -> None:
    response = await _call(client, "ask", caps=URL_CAPS)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == -32021
    assert error["data"] == {"requiredCapabilities": {"elicitation": {"form": {}}}}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_form_and_url_capabilities_serve_both_modes(client: httpx2.AsyncClient) -> None:
    caps: dict[str, object] = {"elicitation": {"form": {}, "url": {}}}

    result = _result(await _call(client, "form_and_url", caps=caps))

    assert result["resultType"] == "input_required"
    assert result["inputRequests"]["pay"] == URL_REQUEST
    assert result["inputRequests"]["name"]["params"]["requestedSchema"] == NAME_SCHEMA


@pytest.mark.integration
@pytest.mark.asyncio
async def test_same_key_for_form_and_url_elicitation_is_invalid_params() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def mixed(ctx: ToolContext) -> str:
        """Reuse one key for a form and a URL request."""
        with contextlib.suppress(BaseException):
            await ctx.elicit("x?", NAME_SCHEMA, key="k")
        await ctx.elicit_url(PAY_MESSAGE, PAY_URL, key="k")
        return "unreachable"

    async with _client(_build_app(registry=registry)) as client:
        body = (await _call(client, "mixed", caps={"elicitation": {"form": {}, "url": {}}})).json()

    assert body["error"]["code"] == -32602
    assert "two different requests" in body["error"]["message"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_changed_url_invalidates_the_carried_answer() -> None:
    registry = MCPToolRegistry()
    target = {"url": "https://example.com/a"}

    @registry.tool()
    async def moving(ctx: ToolContext) -> str:
        """Send the user to a URL that the test can change."""
        answer = await ctx.elicit_url(PAY_MESSAGE, target["url"], key="pay")
        return answer["action"]

    async with _client(_build_app(registry=registry)) as client:
        first = _result(await _call(client, "moving", caps=URL_CAPS))
        target["url"] = "https://example.com/b"
        retry = _result(
            await _call(
                client, "moving", caps=URL_CAPS, responses={"pay": {"action": "accept"}}, state=first["requestState"]
            )
        )

    assert first["inputRequests"]["pay"]["params"]["url"] == "https://example.com/a"
    assert retry["resultType"] == "input_required"
    assert retry["inputRequests"]["pay"]["params"]["url"] == "https://example.com/b"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_url_elicitation_over_sse_sends_no_completion_or_request_frames(client: httpx2.AsyncClient) -> None:
    response = await _call(client, "progress_then_pay", caps=URL_CAPS, accept=SSE_ACCEPT, meta={"progressToken": "tok"})

    frames = _frames(response)
    assert frames[0]["method"] == "notifications/progress"
    assert all(frame.get("method") != "notifications/elicitation/complete" for frame in frames)
    assert all(frame.get("method") != "elicitation/create" for frame in frames)
    assert frames[-1]["result"]["resultType"] == "input_required"
    assert frames[-1]["result"]["inputRequests"]["pay"] == URL_REQUEST


@pytest.mark.integration
@pytest.mark.asyncio
async def test_legacy_session_elicit_url_is_method_not_found_and_sends_no_frame() -> None:
    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        return api_key == API_KEY

    registry = MCPToolRegistry()
    _register_tools(registry)
    router = create_mcp_router(registry, session_store=InMemorySessionStore(), auth_validator=auth_validator)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    auth = {"X-API-Key": API_KEY}
    async with _client(app) as client:
        init = await client.post(
            "/mcp",
            headers=auth,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-11-25", "capabilities": {"elicitation": {"form": {}, "url": {}}}},
            },
        )
        call_body: dict[str, object] = {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "pay", "arguments": {}},
        }
        call = _start_sse_call(app, init.headers["mcp-session-id"], call_body)
        await call.wait_finished()

    assert all(frame.get("method") != "elicitation/create" for frame in call.frames)
    error = call.frames[-1]["error"]
    assert error["code"] == -32601
    assert error["message"] == "URL elicitation requires a 2026-07-28 request"


def _run_counting_app() -> tuple[FastAPI, list[int]]:
    registry = MCPToolRegistry()
    runs: list[int] = []

    @registry.tool()
    async def sequential(ctx: ToolContext) -> str:
        """Ask two keyed questions one after the other."""
        runs.append(1)
        first = await ctx.elicit("a?", NAME_SCHEMA, key="a")
        second = await ctx.elicit("b?", NAME_SCHEMA, key="b")
        return f"{first['content']['name']}+{second['content']['name']}"

    @registry.tool()
    async def batched(ctx: ToolContext) -> str:
        """Ask two keyed questions concurrently."""
        runs.append(1)
        first, second = await asyncio.gather(
            ctx.elicit("a?", NAME_SCHEMA, key="a"), ctx.elicit("b?", NAME_SCHEMA, key="b")
        )
        return f"{first['content']['name']}+{second['content']['name']}"

    return _build_app(registry=registry), runs


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sequential_asks_rerun_handler_once_per_round() -> None:
    app, runs = _run_counting_app()
    async with _client(app) as client:
        first = _result(await _call(client, "sequential"))
        second = _result(
            await _call(client, "sequential", responses={"a": _accepted("A")}, state=first["requestState"])
        )
        third = _result(
            await _call(client, "sequential", responses={"b": _accepted("B")}, state=second["requestState"])
        )

    assert first["resultType"] == "input_required"
    assert second["resultType"] == "input_required"
    assert list(second["inputRequests"]) == ["b"]
    assert third["resultType"] == "complete"
    assert _text(third) == "A+B"
    assert len(runs) == 3


@pytest.mark.integration
@pytest.mark.asyncio
async def test_batched_asks_rerun_handler_once() -> None:
    app, runs = _run_counting_app()
    async with _client(app) as client:
        first = _result(await _call(client, "batched"))
        second = _result(
            await _call(
                client,
                "batched",
                responses={"a": _accepted("A"), "b": _accepted("B")},
                state=first["requestState"],
            )
        )

    assert first["resultType"] == "input_required"
    assert set(first["inputRequests"]) == {"a", "b"}
    assert _text(second) == "A+B"
    assert len(runs) == 2
