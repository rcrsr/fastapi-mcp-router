"""Fixture server for the official MCP conformance suite.

Exposes the tools, resources, and prompts that the server-side scenarios in
``@modelcontextprotocol/conformance`` call by name. Every handler uses only
documented public APIs (e.g. ``ToolContext`` injection) so that a failing
scenario points at a library gap, not at fixture trickery.

Start with:  uvicorn conformance.app:app --port 3001
Run suite:   bash conformance/run.sh
"""

import asyncio
import base64
import json
from typing import Annotated, Literal, Self

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import to_jsonable_python
from starlette.middleware.trustedhost import TrustedHostMiddleware

from fastapi_mcp_router import (
    AudioContent,
    AuthConfig,
    EmbeddedResource,
    ImageContent,
    InMemorySessionStore,
    MCPError,
    MCPRouter,
    ProgressCallback,
    ServerInfo,
    SessionConfig,
    StatelessConfig,
    TaskConfig,
    TextContent,
    ToolContext,
    ToolError,
)

# 1x1 red PNG and a 44-byte silent WAV header: the smallest valid payloads.
PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
WAV_SILENT = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little")
WAV_SILENT += (1).to_bytes(2, "little") + (1).to_bytes(2, "little") + (8000).to_bytes(4, "little")
WAV_SILENT += (8000).to_bytes(4, "little") + (1).to_bytes(2, "little") + (8).to_bytes(2, "little")
WAV_SILENT += b"data" + (0).to_bytes(4, "little")


# The $anchor and the 2020-12 keywords below are advertised through json_schema_extra;
# only the model_validator enforces the phone/email rule.
class _Models:
    """Namespace that keeps the nested model's $defs key at the lowercase name "address"."""

    class address(BaseModel):
        """Nested address model."""

        model_config = ConfigDict(json_schema_extra={"$anchor": "addressDef"})

        street: str | None = None
        city: str | None = None


class JsonSchema202012Args(BaseModel):
    """Arguments of the JSON Schema 2020-12 fixture tool."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "allOf": [{"anyOf": [{"required": ["phone"]}, {"required": ["email"]}]}],
            "if": {"properties": {"contactMethod": {"const": "phone"}}, "required": ["contactMethod"]},
            "then": {"required": ["phone"]},
            "else": {"required": ["email"]},
        },
    )

    name: str | None = None
    address: _Models.address | None = None
    contactMethod: Literal["phone", "email"] | None = None
    phone: str | None = None
    email: str | None = None

    @model_validator(mode="after")
    def _require_contact(self) -> Self:
        """Require a phone when contactMethod is phone, an email otherwise."""
        if self.contactMethod == "phone":
            if self.phone is None:
                raise ValueError("phone is required when contactMethod is phone")
        elif self.email is None:
            raise ValueError("email is required unless contactMethod is phone")
        return self


# Fixed so retries verify across uvicorn restarts; a real deployment loads it
# from configuration.
_REQUEST_STATE_SECRET = "conformance-fixture-request-state-secret-0123456789"


async def _allow_all(_request: Request, _api_key: str | None, _bearer: str | None) -> bool:
    return True


async def _complete(ref: dict, argument: dict) -> dict:
    """Minimal completion handler: prefix-match a fixed vocabulary."""
    candidates = ["testValue1", "testValue2", "test", "paris", "park", "party"]
    prefix = str(argument.get("value", ""))
    values = [c for c in candidates if c.startswith(prefix)]
    return {"values": values, "total": len(values), "hasMore": False}


_NAME_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}


def _answer_name(answer: dict) -> str:
    content = answer.get("content")
    return str(content.get("name", "")) if isinstance(content, dict) else ""


mcp = MCPRouter(
    auth=AuthConfig(validator=_allow_all),
    server_info=ServerInfo(name="fastapi-mcp-router-conformance", version="0.0.0"),
    sessions=SessionConfig(store=InMemorySessionStore(), sampling_enabled=True),
    completion_handler=_complete,
    stateless=StatelessConfig(request_state_secret=_REQUEST_STATE_SECRET),
    tasks=TaskConfig(),
)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def test_simple_text() -> str:
    """Return a plain text response."""
    return "This is a simple text response for testing."


@mcp.tool()
async def test_image_content() -> ImageContent:
    """Return a 1x1 PNG."""
    return ImageContent(data=base64.b64encode(PNG_1X1).decode(), mime_type="image/png")


@mcp.tool()
async def test_audio_content() -> AudioContent:
    """Return a minimal WAV clip."""
    return AudioContent(data=base64.b64encode(WAV_SILENT).decode(), mime_type="audio/wav")


@mcp.tool()
async def test_embedded_resource() -> EmbeddedResource:
    """Return an embedded resource content block."""
    return EmbeddedResource.model_validate(
        {
            "resource": {
                "uri": "test://embedded-resource",
                "mimeType": "text/plain",
                "text": "This is an embedded resource for testing.",
            }
        }
    )


@mcp.tool()
async def test_multiple_content_types() -> list[TextContent | ImageContent | EmbeddedResource]:
    """Return text, image, and embedded resource blocks in one response."""
    return [
        TextContent(text="Multiple content types test:"),
        ImageContent(data=base64.b64encode(PNG_1X1).decode(), mime_type="image/png"),
        EmbeddedResource.model_validate(
            {
                "resource": {
                    "uri": "test://mixed-content-resource",
                    "mimeType": "application/json",
                    "text": '{"test":"data","value":123}',
                }
            }
        ),
    ]


@mcp.tool()
async def test_error_handling() -> str:
    """Always fail so the client sees isError: true."""
    raise ToolError("This tool intentionally returns an error for testing")


@mcp.tool()
async def test_tool_with_progress(progress: ProgressCallback) -> str:
    """Emit three progress notifications 50ms apart."""
    await progress(0, 100, "started")
    await asyncio.sleep(0.05)
    await progress(50, 100, "halfway")
    await asyncio.sleep(0.05)
    await progress(100, 100, "done")
    return "Progress tool completed"


@mcp.tool()
async def test_tool_with_logging(ctx: ToolContext) -> str:
    """Log three messages during execution."""
    await ctx.log("info", "Tool execution started")
    await asyncio.sleep(0.05)
    await ctx.log("info", "Tool processing data")
    await asyncio.sleep(0.05)
    await ctx.log("info", "Tool execution completed")
    return "Logging tool completed"


@mcp.tool()
async def test_sampling(prompt: str, ctx: ToolContext) -> str:
    """Ask the client's LLM to answer the prompt."""
    result = await ctx.sample(
        [{"role": "user", "content": {"type": "text", "text": prompt}}],
        max_tokens=100,
    )
    content = result.get("content")
    text = content.get("text", "") if isinstance(content, dict) else ""
    return f"LLM response: {text}"


@mcp.tool()
async def test_elicitation(message: str, ctx: ToolContext) -> str:
    """Request structured input from the client."""
    result = await ctx.elicit(
        message,
        {
            "type": "object",
            "properties": {
                "username": {"type": "string", "description": "User's response"},
                "email": {"type": "string", "description": "User's email address"},
            },
            "required": ["username", "email"],
        },
    )
    return f"User response: action={result.get('action')}, content={json.dumps(result.get('content'))}"


@mcp.tool()
async def test_elicitation_sep1034_defaults(ctx: ToolContext) -> str:
    """Elicitation with default values for every primitive type."""
    result = await ctx.elicit(
        "Please review and update the form fields with defaults",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "User name", "default": "John Doe"},
                "age": {"type": "integer", "description": "User age", "default": 30},
                "score": {"type": "number", "description": "User score", "default": 95.5},
                "status": {
                    "type": "string",
                    "description": "User status",
                    "enum": ["active", "inactive", "pending"],
                    "default": "active",
                },
                "verified": {"type": "boolean", "description": "Verification status", "default": True},
            },
            "required": [],
        },
    )
    return f"Elicitation completed: action={result.get('action')}, content={json.dumps(result.get('content'))}"


@mcp.tool()
async def test_elicitation_sep1330_enums(ctx: ToolContext) -> str:
    """Elicitation with all five enum schema variants."""
    result = await ctx.elicit(
        "Select options from the enum fields",
        {
            "type": "object",
            "properties": {
                "untitledSingle": {
                    "type": "string",
                    "description": "Untitled single-select",
                    "enum": ["option1", "option2", "option3"],
                },
                "titledSingle": {
                    "type": "string",
                    "description": "Titled single-select",
                    "oneOf": [
                        {"const": "value1", "title": "First Option"},
                        {"const": "value2", "title": "Second Option"},
                        {"const": "value3", "title": "Third Option"},
                    ],
                },
                "legacyEnum": {
                    "type": "string",
                    "description": "Legacy titled enum",
                    "enum": ["opt1", "opt2", "opt3"],
                    "enumNames": ["Option One", "Option Two", "Option Three"],
                },
                "untitledMulti": {
                    "type": "array",
                    "description": "Untitled multi-select",
                    "items": {"type": "string", "enum": ["option1", "option2", "option3"]},
                },
                "titledMulti": {
                    "type": "array",
                    "description": "Titled multi-select",
                    "items": {
                        "anyOf": [
                            {"const": "value1", "title": "First Choice"},
                            {"const": "value2", "title": "Second Choice"},
                            {"const": "value3", "title": "Third Choice"},
                        ]
                    },
                },
            },
            "required": [],
        },
    )
    return f"Elicitation completed: action={result.get('action')}, content={json.dumps(result.get('content'))}"


@mcp.tool()
async def test_input_required_result_elicitation(ctx: ToolContext) -> str:
    """Ask for the user's name through an input-required round trip."""
    answer = await ctx.elicit("What is your name?", _NAME_SCHEMA, key="user_name")
    return f"Hello, {_answer_name(answer)}!"


@mcp.tool()
async def test_input_required_result_sampling(ctx: ToolContext) -> str:
    """Ask the client's LLM a question through an input-required round trip."""
    result = await ctx.sample(
        [{"role": "user", "content": {"type": "text", "text": "What is the capital of France?"}}],
        max_tokens=100,
        key="capital_question",
    )
    content = result.get("content")
    text = content.get("text", "") if isinstance(content, dict) else ""
    return f"LLM response: {text}"


@mcp.tool()
async def test_input_required_result_list_roots(ctx: ToolContext) -> str:
    """Ask the client for its roots through an input-required round trip."""
    result = await ctx.list_roots(key="client_roots")
    return f"Client roots: {json.dumps(result.get('roots'))}"


@mcp.tool()
async def test_input_required_result_request_state(ctx: ToolContext) -> str:
    """Confirm through an input-required round trip; the retry carries signed state."""
    answer = await ctx.elicit(
        "Please confirm",
        {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        key="confirm",
    )
    return f"state-ok: action={answer.get('action')}"


@mcp.tool()
async def test_input_required_result_multiple_inputs(ctx: ToolContext) -> str:
    """Request an elicitation, a sampling call, and roots in one round."""
    answer, greeting, roots = await asyncio.gather(
        ctx.elicit("What is your name?", _NAME_SCHEMA, key="user_name"),
        ctx.sample(
            [{"role": "user", "content": {"type": "text", "text": "Generate a greeting"}}],
            max_tokens=50,
            key="greeting",
        ),
        ctx.list_roots(key="client_roots"),
    )
    content = greeting.get("content")
    text = content.get("text", "") if isinstance(content, dict) else ""
    return f"Hello, {_answer_name(answer)}! {text} roots={json.dumps(roots.get('roots'))}"


@mcp.tool()
async def test_input_required_result_multi_round(ctx: ToolContext) -> str:
    """Ask two questions in sequence, one input-required round each."""
    first = await ctx.elicit("Step 1: What is your name?", _NAME_SCHEMA, key="step1")
    second = await ctx.elicit(
        "Step 2: What is your favorite color?",
        {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]},
        key="step2",
    )
    color = (second.get("content") or {}).get("color", "")
    return f"{_answer_name(first)} likes {color}"


@mcp.tool()
async def test_input_required_result_tampered_state(ctx: ToolContext) -> str:
    """Elicit once; the signed state on the retry is what the suite tampers with."""
    answer = await ctx.elicit("What is your name?", _NAME_SCHEMA, key="user_name")
    return f"Hello, {_answer_name(answer)}!"


@mcp.tool()
async def test_input_required_result_capabilities(ctx: ToolContext) -> str:
    """Request only the input kinds the client declared in its capabilities."""
    try:
        answer = await ctx.elicit("What is your name?", _NAME_SCHEMA, key="user_name")
        return f"Hello, {_answer_name(answer)}!"
    except MCPError as e:
        if e.code != -32021:
            raise
    result = await ctx.sample(
        [{"role": "user", "content": {"type": "text", "text": "Say hello"}}],
        max_tokens=50,
        key="greeting",
    )
    content = result.get("content")
    text = content.get("text", "") if isinstance(content, dict) else ""
    return f"LLM response: {text}"


@mcp.tool()
async def greet(name: str) -> str:
    """Greet by name; never becomes a task."""
    return f"Hello, {name}!"


@mcp.tool(task_support="optional")
async def slow_compute(seconds: float, label: str, ctx: ToolContext) -> str:
    """Become a task, sleep, then return the label."""
    await ctx.start_task()
    await asyncio.sleep(seconds)
    return f"computed: {label}"


@mcp.tool(task_support="required")
async def failing_job(ctx: ToolContext) -> str:
    """Become a task, then fail with a recoverable tool error."""
    await ctx.start_task()
    await asyncio.sleep(1)
    raise ToolError("job failed intentionally")


@mcp.tool(task_support="optional")
async def protocol_error_job(ctx: ToolContext) -> str:
    """Become a task, then raise an unexpected exception."""
    await ctx.start_task()
    raise RuntimeError("protocol error job failed intentionally")


@mcp.tool(task_support="optional")
async def confirm_delete(filename: str, ctx: ToolContext) -> str:
    """Become a task, then ask the client to confirm the deletion."""
    await ctx.start_task()
    answer = await ctx.elicit(
        f"Delete {filename}?",
        {"type": "object", "properties": {"confirm": {"type": "boolean"}}, "required": ["confirm"]},
        key="confirm",
    )
    return f"delete {filename}: action={answer.get('action')}"


@mcp.tool(task_support="optional")
async def multi_input(ctx: ToolContext) -> str:
    """Become a task, then ask two questions at once."""
    await ctx.start_task()
    first, second = await asyncio.gather(
        ctx.elicit("First name?", _NAME_SCHEMA, key="first"),
        ctx.elicit("Second name?", _NAME_SCHEMA, key="second"),
    )
    return f"{_answer_name(first)} and {_answer_name(second)}"


@mcp.tool(task_support="required")
async def test_tool_with_task(ctx: ToolContext) -> str:
    """Ask for the name before becoming a task, then finish as a task."""
    answer = await ctx.elicit("What is your name?", _NAME_SCHEMA, key="user_name")
    await ctx.start_task()
    return f"Hello, {_answer_name(answer)}!"


@mcp.tool()
async def test_missing_capability(ctx: ToolContext) -> str:
    """Request sampling without the client having declared the capability."""
    await ctx.sample([{"role": "user", "content": {"type": "text", "text": "hello"}}], max_tokens=10)
    return "sampling completed"


@mcp.tool()
async def test_logging_tool(ctx: ToolContext) -> str:
    """Log three info messages (delivered only when the request sets a log level)."""
    await ctx.log("info", "Logging tool started")
    await ctx.log("info", "Logging tool processing")
    await ctx.log("info", "Logging tool finished")
    return "logging tool completed"


@mcp.tool()
async def test_streaming_elicitation(ctx: ToolContext) -> str:
    """Report progress, then ask the client for input."""
    await ctx.report_progress(0, 100, "waiting for input")
    result = await ctx.elicit(
        "Please provide your name",
        {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    )
    return f"Elicitation completed: action={result.get('action')}"


@mcp.tool()
async def test_custom_header(
    region: Annotated[str, Field(json_schema_extra={"x-mcp-header": "Region"})],
) -> str:
    """Echo a parameter that is mirrored into the Mcp-Param-Region header."""
    return f"region={region}"


@mcp.tool(name="json_schema_2020_12_tool", input_schema=JsonSchema202012Args)
async def json_schema_2020_12_tool(**kwargs: object) -> str:
    """Tool with JSON Schema 2020-12 features."""
    return json.dumps(kwargs, default=to_jsonable_python)


@mcp.tool()
async def test_reconnection() -> str:
    """SEP-1699 polling probe. The library does not close the stream mid-call."""
    await asyncio.sleep(0.1)
    return "reconnection tool completed"


@mcp.tool()
async def test_trigger_tool_change() -> str:
    """Notify subscribers that the tool list changed."""
    await mcp.notify_tools_list_changed()
    return "tools/list_changed notification sent"


@mcp.tool()
async def test_trigger_prompt_change() -> str:
    """Notify subscribers that the prompt list changed."""
    await mcp.notify_prompts_list_changed()
    return "prompts/list_changed notification sent"


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


@mcp.resource("test://static-text", name="Static Text", mime_type="text/plain")
async def static_text() -> str:
    """A static text resource."""
    return "This is the content of the static text resource."


@mcp.resource("test://static-binary", name="Static Binary", mime_type="image/png")
async def static_binary() -> bytes:
    """A static binary resource."""
    return PNG_1X1


@mcp.resource("test://template/{id}/data", name="Template Data", mime_type="application/json")
async def template_data(id: str) -> str:
    """A templated resource."""
    return json.dumps({"id": id, "templateTest": True, "data": f"Data for ID: {id}"})


@mcp.resource("test://watched-resource", name="Watched Resource", mime_type="text/plain")
async def watched_resource() -> str:
    """A resource clients can subscribe to."""
    return "watched"


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def _text(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


@mcp.prompt()
async def test_simple_prompt() -> list[dict]:
    """A prompt with no arguments, using the ``content: str`` shorthand.

    The registry wraps the string into a text content block on the wire.
    """
    return [{"role": "user", "content": "This is a simple prompt for testing."}]


@mcp.prompt()
async def test_prompt_with_arguments(arg1: str, arg2: str) -> list[dict]:
    """A prompt with two required arguments."""
    return [{"role": "user", "content": _text(f"Prompt with arguments: arg1='{arg1}', arg2='{arg2}'")}]


@mcp.prompt()
async def test_prompt_with_embedded_resource(resourceUri: str) -> list[dict]:
    """A prompt that embeds a resource."""
    return [
        {
            "role": "user",
            "content": {
                "type": "resource",
                "resource": {
                    "uri": resourceUri,
                    "mimeType": "text/plain",
                    "text": "Embedded resource content for testing.",
                },
            },
        },
        {"role": "user", "content": _text("Please process the embedded resource above.")},
    ]


@mcp.prompt()
async def test_prompt_with_image() -> list[dict]:
    """A prompt that includes an image."""
    return [
        {
            "role": "user",
            "content": {
                "type": "image",
                "data": base64.b64encode(PNG_1X1).decode(),
                "mimeType": "image/png",
            },
        },
        {"role": "user", "content": _text("Please analyze the image above.")},
    ]


@mcp.prompt()
async def test_input_required_result_prompt(ctx: ToolContext) -> list[dict]:
    """A prompt that asks the client for context through an input-required round trip."""
    answer = await ctx.elicit(
        "What context should the prompt use?",
        {"type": "object", "properties": {"context": {"type": "string"}}, "required": ["context"]},
        key="user_context",
    )
    content = answer.get("content")
    context = str(content.get("context", "")) if isinstance(content, dict) else ""
    return [{"role": "user", "content": _text(f"Use this context: {context}")}]


app = FastAPI(title="fastapi-mcp-router conformance fixture")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]"])
app.include_router(mcp, prefix="/mcp")
