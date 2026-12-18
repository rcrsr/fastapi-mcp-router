"""
FastAPI router factory for MCP JSON-RPC protocol.

This module owns the public entry points `MCPRouter` and `create_prm_router`,
the private `_McpRuntime` that wires one router's state and routes together, and
the `notify_*` fan-out to sessions. The router serves POST
and DELETE at route="" (empty string), plus GET when legacy SSE is on, designed
to be mounted with prefix="/mcp" to create the /mcp endpoint.

Protocol behaviour lives in the runtime layers that `_McpRuntime` inherits:
`_RuntimeBase` (runtime_base.py), `_TasksRuntime` (runtime_tasks.py),
`_MethodsRuntime` (runtime_methods.py), and `_StatelessRuntime`
(runtime_stateless.py), joined with `_SseRuntime` (runtime_sse.py) in
`_PostRuntime` (runtime_post.py).

The router negotiates the protocol version against a three-entry whitelist:
`2025-11-25`, `2025-06-18`, `2025-03-26`. On `initialize`, a body
`protocolVersion` is clamped down to the highest whitelisted version that is
less than or equal to it. An `MCP-Protocol-Version` header must name a
whitelisted version exactly; any other header gets HTTP 400 with -32602,
except on a notification or client reply, which gets 202 (the notification is
not dispatched).

Requests that name protocol version `2026-07-28` or later are served
statelessly instead: the version, client capabilities, and routing headers
(`Mcp-Method`, `Mcp-Name`, `Mcp-Param-*`) arrive with every request, no
`initialize` handshake or `Mcp-Session-Id` exists, and an unsupported version
is rejected with -32022 rather than clamped. `server/discover` reports the
supported versions and capabilities. All other requests run the whitelist
negotiation described above, unchanged.

Key features:
- JSON-RPC 2.0 request/response handling
- MCP protocol version negotiation across 2025-11-25, 2025-06-18, and
  2025-03-26; initialize clamps to the highest mutually supported version
- Stateless 2026-07-28 serving with per-request validation and server/discover
- subscriptions/listen on 2026-07-28 (requires SessionConfig(store=...)): a long-lived
  SSE stream delivering the subscribed list-changed and resource-updated
  notifications, backed by an internal session deleted when the stream ends
- Tool, resource, and prompt registration through MCPRouter decorators
- Comprehensive error handling for protocol and business logic errors
"""

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from fastapi_mcp_router.auth import _warn_if_no_auth_validator
from fastapi_mcp_router.prompts import PromptRegistry
from fastapi_mcp_router.registry import (
    ToolRegistry,
)
from fastapi_mcp_router.resources import ResourceProvider, ResourceRegistry
from fastapi_mcp_router.runtime_base import _tool_scopes_problem
from fastapi_mcp_router.runtime_post import _PostRuntime
from fastapi_mcp_router.session import (
    ElicitationManager,
    MCPLoggingHandler,
    ProgressTracker,
    SamplingManager,
)
from fastapi_mcp_router.session_store import SessionConfig, SessionStore
from fastapi_mcp_router.tasks import (
    TaskConfig,
    _task_support_extension_problem,
)
from fastapi_mcp_router.telemetry import get_meter, get_tracer, log_tag
from fastapi_mcp_router.types import (
    AuthConfig,
    CompletionHandler,
    F,
    Icon,
    OAuthConfig,
    ServerInfo,
    StatelessConfig,
    TelemetryConfig,
    ToolAnnotations,
    ToolFilter,
    _callable_label,
    _is_async_callable,
    _resource_metadata_path,
    _scope_tokens,
)

logger = logging.getLogger(__name__)


def _reject_invalid_completion_handler(completion_handler: object) -> None:
    """Fail at construction when ``completion_handler`` is not an ``async def`` callable.

    Args:
        completion_handler: The callback passed to the router, or None.

    Raises:
        ValueError: When the value is not callable or is not ``async def``.
    """
    if completion_handler is None:
        return
    if not callable(completion_handler):
        raise ValueError(f"completion_handler must be an async callable, got {type(completion_handler).__name__}")
    if not _is_async_callable(completion_handler):
        raise ValueError(
            f"completion_handler must be an `async def` callable, got {_callable_label(completion_handler)}"
        )


def _reject_legacy_tool_filter(tool_filter: ToolFilter | None) -> None:
    """Raise when ``tool_filter`` still has the removed ``(is_oauth: bool)`` signature.

    A ``Request`` is always truthy, so an unmigrated filter would silently treat every caller as OAuth.
    Callables without an inspectable signature are accepted.

    Args:
        tool_filter: The callback passed to the router, or None.

    Raises:
        ValueError: When the first parameter is annotated ``bool`` or named ``is_oauth``.
    """
    if tool_filter is None:
        return
    try:
        parameters = list(inspect.signature(tool_filter).parameters.values())
    except (TypeError, ValueError):
        return
    if parameters and (parameters[0].name == "is_oauth" or parameters[0].annotation in (bool, "bool")):
        raise ValueError("tool_filter now receives the Request: change `(is_oauth: bool)` to `(request: Request)`")


def _require_config(name: str, value: object, config_type: type) -> None:
    """Fail at construction when a config argument is not an instance of its config class.

    Args:
        name: Keyword name, used in the error message.
        value: The value passed to the router, or None.
        config_type: The config class the value must be an instance of.

    Raises:
        ValueError: When the value is neither None nor an instance of ``config_type``.
    """
    if value is not None and not isinstance(value, config_type):
        raise ValueError(f"{name} must be an instance of {config_type.__name__} or None, got {type(value).__name__}.")


def _require_callable_and_server_info(tool_filter: object, server_info: object) -> None:
    """Fail at construction when ``tool_filter`` or ``server_info`` has the wrong type.

    Args:
        tool_filter: The callback passed to the router, or None.
        server_info: The server metadata passed to the router, or None.

    Raises:
        ValueError: When tool_filter is neither None nor callable, server_info is neither None nor a dict, or
            server_info holds an ``icons`` value that is not a list.
    """
    if tool_filter is not None and not callable(tool_filter):
        raise ValueError(f"tool_filter must be callable, got {type(tool_filter).__name__}.")
    if server_info is None:
        return
    if not isinstance(server_info, dict):
        raise ValueError(f"server_info must be a dict, got {type(server_info).__name__}.")
    icons = server_info.get("icons")
    if icons is not None and not isinstance(icons, list):
        raise ValueError(f"server_info icons must be a list, got {type(icons).__name__}.")


# Upper bound on concurrent enqueue_message() calls during a notification
# fan-out (notify_resource_updated / _broadcast_list_changed). No numeric
# concurrency target is specified anywhere in the project; this value caps
# in-flight Redis/store operations to a conservative fraction of a typical
# connection pool size so a large subscriber/session count cannot open an
# unbounded number of simultaneous requests.
_MAX_CONCURRENT_ENQUEUES = 50


class _McpRuntime(_PostRuntime):
    """State and request handlers behind one `MCPRouter`.

    The constructor takes the registries, the shutdown event, and the config objects
    (which validate themselves), derives the runtime settings from them, and registers
    the routes on `router`. The endpoint and helper methods are inherited from the
    runtime layers and read the settings stored on the instance.
    """

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        resource_registry: ResourceRegistry,
        prompt_registry: PromptRegistry,
        shutdown_event: asyncio.Event,
        auth: AuthConfig | None,
        oauth: OAuthConfig | None,
        sessions: SessionConfig | None,
        tool_filter: ToolFilter | None,
        server_info: ServerInfo | None,
        extensions: dict[str, dict[str, object]] | None,
        rate_limit_dependency: Callable[..., Awaitable[None]] | None,
        completion_handler: CompletionHandler | None,
        stateless: StatelessConfig | None,
        tasks: TaskConfig | None,
        telemetry: TelemetryConfig | None,
        allowed_origins: Sequence[str] | None,
        max_body_bytes: int | None,
    ) -> None:
        """Validate the options, build the per-router state, and register the routes.

        Args:
            registry: Tool registry served by tools/list and tools/call.
            resource_registry: Resource registry served by the resources methods.
            prompt_registry: Prompt registry served by prompts/list and prompts/get.
            shutdown_event: Event signalling graceful shutdown to streams and tasks.
            auth: Authentication settings, or None.
            oauth: OAuth protected-resource settings, or None.
            sessions: Session settings, or None.
            tool_filter: Optional per-request tool exclusion callback (sync or async).
            server_info: Optional server metadata merged into initialize.
            extensions: Optional extension settings keyed by identifier.
            rate_limit_dependency: Optional dependency applied to every route.
            completion_handler: Optional completion/complete handler.
            stateless: Stateless request settings; None uses the defaults.
            tasks: Tasks extension settings; None leaves tasks disabled.
            telemetry: OpenTelemetry settings; None uses the defaults.
            allowed_origins: Origins allowed besides loopback; see `MCPRouter`.
            max_body_bytes: POST body size limit in bytes, or None; see `MCPRouter`.

        Raises:
            ValueError: As `MCPRouter`.
        """
        self.registry = registry
        _reject_legacy_tool_filter(tool_filter)
        _reject_invalid_completion_handler(completion_handler)
        self._init_auth_and_sessions(auth, oauth, sessions)
        self.tool_filter = tool_filter
        self.server_info = server_info
        self.resource_registry = resource_registry
        self.prompt_registry = prompt_registry
        self.completion_handler = completion_handler
        self.shutdown_event = shutdown_event
        self.stateless = stateless if stateless is not None else StatelessConfig()
        self.telemetry = telemetry if telemetry is not None else TelemetryConfig()
        self._check_metadata_options(extensions, tasks)
        self._check_origin_options(allowed_origins)
        self._check_body_limit(max_body_bytes)
        self._init_request_state()
        self._init_tasks(tasks)
        self._init_telemetry()
        self._init_stateful_helpers(sessions is not None and sessions.sampling_enabled)
        self._init_method_handlers()
        self.router = APIRouter()
        self._register_routes(rate_limit_dependency, self.legacy_sse)
        _warn_if_no_auth_validator(self.auth_validator)

    def _init_telemetry(self) -> None:
        """Create the tracer and the request counter."""
        self._tracer = get_tracer(self.telemetry.enabled)
        meter = get_meter(self.telemetry.enabled)
        self._request_counter = None
        if meter is None:
            return
        try:
            self._request_counter = meter.create_counter("mcp.server.request.count")
        except Exception as meter_exc:
            logger.debug("OTel meter counter creation failed: %.80r", meter_exc)

    def _init_stateful_helpers(self, sampling_enabled: bool) -> None:
        """Create the progress, sampling, logging, and elicitation helpers; None without a session store.

        Args:
            sampling_enabled: Whether the session settings enable sampling.
        """
        store = self.session_store
        self._progress_tracker = ProgressTracker(session_store=store) if store is not None else None
        self._sampling_manager = SamplingManager(store, sampling_enabled) if store is not None else None
        self._logging_handler = MCPLoggingHandler(store) if store is not None else None
        self._elicitation_manager = ElicitationManager(session_store=store) if store is not None else None

    def _register_routes(self, rate_limit_dependency: Callable[..., Awaitable[None]] | None, legacy_sse: bool) -> None:
        """Register the GET (legacy SSE only), DELETE, and POST endpoints.

        Args:
            rate_limit_dependency: Optional dependency applied to every route.
            legacy_sse: Whether to register the legacy SSE GET endpoint.
        """
        dependencies = []
        if rate_limit_dependency is not None:
            dependencies.append(Depends(rate_limit_dependency))
        if legacy_sse:
            self.router.add_api_route(
                "", self.handle_mcp_sse, methods=["GET"], dependencies=dependencies, response_model=None
            )
        self.router.add_api_route(
            "", self.delete_mcp_session, methods=["DELETE"], dependencies=dependencies, status_code=204
        )
        self.router.add_api_route(
            "", self.handle_mcp_request, methods=["POST"], dependencies=dependencies, response_model=None
        )

    def _init_method_handlers(self) -> None:
        """Build the table mapping method names to their handlers."""
        self._method_handlers = {
            "notifications/initialized": self._handle_notification_initialized,
            "notifications/cancelled": self._handle_notification_cancelled,
            "initialize": self._handle_initialize_call,
            "server/discover": self._handle_server_discover,
            "tools/list": self._handle_tools_list,
            "tools/call": self._handle_tools_call_method,
            "resources/subscribe": self._handle_resources_subscribe,
            "resources/unsubscribe": self._handle_resources_unsubscribe,
            "ping": self._handle_ping,
            "resources/list": self._handle_resources_list,
            "resources/templates/list": self._handle_resource_templates_list,
            "resources/read": self._handle_resources_read,
            "prompts/list": self._handle_prompts_list,
            "prompts/get": self._handle_prompts_get,
            "logging/setLevel": self._handle_logging_set_level,
            "completion/complete": self._handle_completion_complete,
        }


class MCPRouter(APIRouter):
    """Unified MCP router extending FastAPI APIRouter.

    Provides decorator-based tool, resource, and prompt registration alongside
    MCP JSON-RPC endpoint setup. The POST and DELETE routes are added on
    construction, plus GET only when ``SessionConfig(legacy_sse=True)``.

    Use ``app.include_router(mcp, prefix="/mcp")`` to mount endpoints.

    Attributes:
        _tool_registry: Internal ToolRegistry for tool registration
        _resource_registry: Internal ResourceRegistry for resource registration
        _prompt_registry: Internal PromptRegistry for prompt registration

    Example:
        >>> from fastapi import FastAPI
        >>> from fastapi_mcp_router import MCPRouter
        >>>
        >>> app = FastAPI()
        >>> mcp = MCPRouter()
        >>>
        >>> @mcp.tool()
        >>> async def hello(name: str) -> str:
        ...     '''Say hello.'''
        ...     return f"Hello, {name}!"
        >>>
        >>> app.include_router(mcp, prefix="/mcp")
    """

    def __init__(
        self,
        *,
        auth: AuthConfig | None = None,
        oauth: OAuthConfig | None = None,
        sessions: SessionConfig | None = None,
        tool_filter: ToolFilter | None = None,
        server_info: "ServerInfo | None" = None,
        extensions: dict[str, dict[str, object]] | None = None,
        rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
        completion_handler: CompletionHandler | None = None,
        stateless: StatelessConfig | None = None,
        tasks: TaskConfig | None = None,
        telemetry: TelemetryConfig | None = None,
        allowed_origins: Sequence[str] | None = None,
        max_body_bytes: int | None = 4_194_304,
    ) -> None:
        """Initialize MCPRouter with MCP configuration.

        Creates the tool, resource, and prompt registries and the private runtime
        that serves the MCP endpoints, then adds the runtime's routes (POST and
        DELETE at route "", plus GET when ``sessions.legacy_sse`` is on) to this router.

        Args:
            auth: Authentication settings (validator and optional granted_scopes reader).
                Without it, only direct loopback clients with a credential header
                are accepted; remote or proxied requests get 401. ``granted_scopes`` is
                required by tool(scopes=...).
            oauth: OAuth protected-resource settings (RFC 9728). Serves the 401
                ``resource_metadata`` challenge URL and the scope advertised in it;
                see create_prm_router for the metadata document.
            sessions: Session settings: a SessionStore or SessionCallbacks, the legacy
                SSE stream and its event subscriber, sampling, and the per-caller
                listen-stream cap. A store selects stateful mode for legacy requests and
                enables subscriptions/listen on 2026-07-28.
            tool_filter: Optional per-request tool filtering callback. Excluded
                tools are hidden from tools/list and not callable (-32602).
            server_info: Optional server metadata for MCP initialize response.
            extensions: Optional extension settings advertised as capabilities.extensions.
            rate_limit_dependency: Optional FastAPI dependency applied to every
                endpoint (GET, DELETE, and POST). Should raise HTTPException when the
                rate limit is exceeded.
            completion_handler: Optional async callable serving completion/complete
                requests. Takes (ref, argument) and returns a dict with a "values" key
                (list). If None, completion/complete returns -32601 Method not found.
            stateless: Stateless request handling settings. None uses StatelessConfig
                defaults; see StatelessConfig.
            tasks: Tasks extension settings; see TaskConfig. None leaves tasks
                disabled; a TaskConfig enables them.
            telemetry: OpenTelemetry settings. None uses TelemetryConfig defaults;
                see TelemetryConfig.
            allowed_origins: Origins allowed to call the endpoint, as exact
                ``scheme://host[:port]`` strings. A request whose Origin header is
                neither loopback (localhost, 127.0.0.1, [::1]) nor listed gets 403,
                before authentication. Requests without an Origin header pass. None
                or [] allows loopback only; "*" or ["*"] disables the check.
            max_body_bytes: Largest POST body accepted, in bytes (default 4 MiB).
                A larger body gets 413 with JSON-RPC code -32600, after the Origin
                and authentication checks. None disables the limit.

        Raises:
            ValueError: If auth, oauth, or sessions is not an AuthConfig, OAuthConfig,
                or SessionConfig instance.
            ValueError: If max_body_bytes is a bool, not an int, or not positive.
            ValueError: If allowed_origins is a bare string other than "*", not a
                sequence, or holds an empty or non-string entry, "null", an entry
                that is not exactly scheme://host[:port], a "*" inside a host, or
                "*" combined with other entries.
            ValueError: If tool_filter's first parameter is annotated ``bool`` or named
                ``is_oauth``.
            ValueError: If completion_handler is not an ``async def`` callable.
            ValueError: If extensions is not a dict or None, a key is not a
                non-empty string, a value is not a dict, or the mapping is not
                JSON-serializable, or it contains TASKS_EXTENSION; use ``tasks=`` instead.
            ValueError: If server_info holds an invalid icon.
            ValueError: If stateless, tasks, telemetry, auth, oauth, or sessions is neither None nor an
                instance of its config class, tool_filter is neither None nor callable, server_info is
                neither None nor a dict, or server_info["icons"] is not a list.
        """
        super().__init__()
        _require_config("auth", auth, AuthConfig)
        _require_config("oauth", oauth, OAuthConfig)
        _require_config("sessions", sessions, SessionConfig)
        _require_config("stateless", stateless, StatelessConfig)
        _require_config("tasks", tasks, TaskConfig)
        _require_config("telemetry", telemetry, TelemetryConfig)
        _require_callable_and_server_info(tool_filter, server_info)

        self._tool_registry = ToolRegistry()
        self._resource_registry = ResourceRegistry()
        self._prompt_registry = PromptRegistry()
        self._shutdown_event: asyncio.Event = asyncio.Event()

        self._runtime = _McpRuntime(
            registry=self._tool_registry,
            resource_registry=self._resource_registry,
            prompt_registry=self._prompt_registry,
            shutdown_event=self._shutdown_event,
            auth=auth,
            oauth=oauth,
            sessions=sessions,
            tool_filter=tool_filter,
            server_info=server_info,
            extensions=extensions,
            rate_limit_dependency=rate_limit_dependency,
            completion_handler=completion_handler,
            stateless=stateless,
            tasks=tasks,
            telemetry=telemetry,
            allowed_origins=allowed_origins,
            max_body_bytes=max_body_bytes,
        )
        # FastAPI blocks include_router when both prefix and route path are
        # empty strings. Since the runtime registers routes at ""
        # and MCPRouter has no inherent prefix, we extend routes directly.
        # The user-supplied prefix (e.g. prefix="/mcp") is applied later by
        # app.include_router(mcp, prefix="/mcp") as expected.
        self.routes.extend(self._runtime.router.routes)

    async def shutdown(self) -> None:
        """Signal active SSE streams to close gracefully.

        Sets the internal shutdown event, causing all SSE generator loops to
        exit. Legacy SSE streams yield a ``: server-shutdown`` comment before
        returning; ``subscriptions/listen`` streams end with a ``complete``
        result frame. Running tasks of the tasks extension are marked cancelled
        in the task store and their runners cancelled before this returns, so
        each handler receives ``CancelledError`` on its next event-loop turn;
        the resulting ``notifications/tasks`` updates are best-effort because
        the streams are ending. In-flight SSE ``tools/call`` handlers are cancelled
        and awaited for up to 5 s, and their streams end with no response frame; a
        handler still running after that is left running and logged. shutdown()
        does not wait for a client that has stopped reading; its stream ends once
        the client reads the frames already queued. JSON-mode calls
        are left to the ASGI server's connection drain. A
        ``2026-07-28`` call is cancelled only once its first notification has committed
        the response to SSE; one that has sent no notification yet runs to completion and
        returns JSON. Any streamed call, legacy or ``2026-07-28``, that starts or commits
        after ``shutdown()`` begins is not cancelled.

        Typical usage inside a FastAPI lifespan handler::

            @asynccontextmanager
            async def lifespan(app: FastAPI):
                yield
                await mcp.shutdown()
        """
        self._shutdown_event.set()
        try:
            await self._runtime.cancel_tool_calls()
        finally:
            supervisor = self._runtime.task_supervisor
            if supervisor is not None:
                await supervisor.cancel_all()

    async def notify_tools_list_changed(self) -> None:
        """Notify all live sessions that the tool list has changed.

        Enqueues a ``notifications/tools/list_changed`` message onto every
        live session's message queue via the configured session store. Each
        call enqueues exactly one notification per session; callers control
        call frequency. Also reaches 2026-07-28 subscriptions/listen streams
        that enabled ``toolsListChanged``. Silently does nothing if no
        SessionConfig(store=...) was configured.

        Example:
            >>> await mcp.notify_tools_list_changed()
        """
        await self._broadcast_list_changed("notifications/tools/list_changed")

    async def notify_resources_list_changed(self) -> None:
        """Notify all live sessions that the resource list has changed.

        Enqueues a ``notifications/resources/list_changed`` message onto
        every live session's message queue via the configured session store.
        Also reaches 2026-07-28 subscriptions/listen streams that enabled
        ``resourcesListChanged``. Silently does nothing if no
        SessionConfig(store=...) was configured.

        Example:
            >>> await mcp.notify_resources_list_changed()
        """
        await self._broadcast_list_changed("notifications/resources/list_changed")

    async def notify_prompts_list_changed(self) -> None:
        """Notify all live sessions that the prompt list has changed.

        Enqueues a ``notifications/prompts/list_changed`` message onto every
        live session's message queue via the configured session store.
        Also reaches 2026-07-28 subscriptions/listen streams that enabled
        ``promptsListChanged``. Silently does nothing if no
        SessionConfig(store=...) was configured.

        Example:
            >>> await mcp.notify_prompts_list_changed()
        """
        await self._broadcast_list_changed("notifications/prompts/list_changed")

    async def notify_resource_updated(self, uri: str) -> None:
        """Notify subscribed sessions that a resource has been updated.

        Enqueues a ``notifications/resources/updated`` message, including the
        updated ``uri`` in ``params``, onto the message queue of every session
        subscribed to that URI, including 2026-07-28 subscriptions/listen
        streams that listed it in ``resourceSubscriptions``. Sessions that
        never subscribed to ``uri`` receive nothing. Silently does nothing if no
        SessionConfig(store=...) was configured.

        Args:
            uri: URI of the resource that was updated.

        Raises:
            Exception: Whatever the store's session lookup raises. This is
                MCPError (-32603) from RedisSessionStore when Redis fails, and
                a custom store's own exception unchanged. Failures to
                enqueue onto an individual session's queue are logged and
                do not prevent delivery to the remaining subscribers.

        Example:
            >>> await mcp.notify_resource_updated("file:///data/report.txt")
        """
        if self._runtime.session_store is None:
            return
        notification: dict[str, object] = {
            "jsonrpc": "2.0",
            "method": "notifications/resources/updated",
            "params": {"uri": uri},
        }
        session_store = self._runtime.session_store
        subscriber_ids = await session_store.find_subscribers(uri)
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_ENQUEUES)
        await asyncio.gather(
            *(
                self._enqueue_with_semaphore(
                    session_store,
                    session_id,
                    notification,
                    semaphore,
                    "Failed to enqueue resource update notification for session %s",
                )
                for session_id in subscriber_ids
            )
        )

    async def _broadcast_list_changed(self, method: str) -> None:
        """Enqueue a list_changed notification for every live session.

        Args:
            method: Fully qualified notification method name, e.g.
                ``notifications/tools/list_changed``.

        Raises:
            Exception: Whatever the store's session lookup raises. This is
                MCPError (-32603) from RedisSessionStore when Redis fails, and
                a custom store's own exception unchanged. Failures to
                enqueue onto an individual session's queue are logged and
                do not prevent delivery to the remaining sessions.
        """
        if self._runtime.session_store is None:
            return
        notification: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        session_store = self._runtime.session_store
        session_ids = await session_store.list_sessions()
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_ENQUEUES)
        await asyncio.gather(
            *(
                self._enqueue_with_semaphore(
                    session_store,
                    session_id,
                    notification,
                    semaphore,
                    "Failed to enqueue %s notification for session %s",
                    method,
                )
                for session_id in session_ids
            )
        )

    async def _enqueue_with_semaphore(
        self,
        session_store: SessionStore,
        session_id: str,
        notification: dict[str, object],
        semaphore: asyncio.Semaphore,
        error_message: str,
        *error_args: object,
    ) -> None:
        """Enqueue one notification onto a session's queue, bounded by a semaphore.

        Runs as a fan-out task under ``asyncio.gather``. A failure on this
        session's enqueue is logged and swallowed so it does not cancel or
        block delivery to the other sessions running concurrently.

        Args:
            session_store: SessionStore to enqueue onto (caller has already
                confirmed it is not None).
            session_id: UUID4 string identifying the target session.
            notification: JSON-RPC notification dict to enqueue.
            semaphore: Shared semaphore bounding concurrent enqueue calls.
            error_message: printf-style log message; must accept the trailing
                session_id argument in addition to any error_args.
            error_args: Extra positional arguments interpolated before
                session_id in error_message.
        """
        async with semaphore:
            try:
                await session_store.enqueue_message(session_id, notification)
            except Exception:
                logger.exception(error_message, *error_args, log_tag(session_id))

    def tool(
        self,
        name: str | None = None,
        *,
        description: str | None = None,
        input_schema: type[BaseModel] | None = None,
        annotations: ToolAnnotations | None = None,
        output_schema: type[BaseModel] | None = None,
        title: str | None = None,
        icons: list[Icon] | None = None,
        task_support: Literal["forbidden", "optional", "required"] = "forbidden",
        scopes: Sequence[str] | None = None,
    ) -> Callable[[F], F]:
        """Decorator to register an async function as an MCP tool.

        Delegates to the internal ToolRegistry.

        Args:
            name: Tool name (defaults to function name)
            description: Tool description (defaults to function docstring)
            input_schema: Pydantic model class (BaseModel subclass) describing the
                client-supplied parameters; generated from the handler signature
                when not provided. The advertised inputSchema is
                model.model_json_schema() plus additionalProperties: false when
                unknown arguments are rejected, and call arguments are validated
                against the model. A dict raises ValueError; see
                ToolRegistry.tool for the handler rules.
            annotations: MCP annotations as a ToolAnnotations model (e.g.,
                ToolAnnotations(readOnlyHint=True)). A dict raises ValueError at
                registration; ToolAnnotations rejects an unknown key at
                construction.
            output_schema: Pydantic model class (BaseModel or RootModel subclass)
                describing structured tool output; never inferred from the return
                annotation. When set, outputSchema (the model's serialization-mode
                JSON schema) is included in tools/list and tools/call validates
                each result against the model, returning structuredContent
                alongside the text content, for protocol versions 2025-06-18 and
                later; earlier versions get text content only. A result that
                fails validation is a -32603 error. A dict raises ValueError, as
                does a handler annotated to return ToolResponse; see
                ToolRegistry.tool for the rules.
            title: Human-readable display label for the tool. Distinct from name;
                never defaults to it. Omitted from tools/list when not provided.
            icons: Optional list of Icon models. A dict entry raises ValueError
                at registration. Only emitted in tools/list for clients negotiating a
                protocol version that supports icons.
            task_support: Whether the tool may run as a task: "forbidden"
                (default), "optional", or "required". Advertised as
                execution.taskSupport in tools/list only on stateless versions
                when the router was built with ``tasks=``. Anything but "forbidden"
                needs a ToolContext parameter. "required" is enforced only by
                the client-declaration check (-32021 when the client has not
                declared the tasks extension) on a stateless request when the
                router was built with ``tasks=``. It does not force the handler to call
                start_task(): a handler that never does returns a plain
                result, and on a legacy protocol version the tool runs
                synchronously. "required" does not escalate a plain call to a
                task; the handler decides.
                Anything but "forbidden" also needs ``tasks=`` on the router;
                otherwise registration fails.
            scopes: Scope tokens a caller must hold to call the tool; see
                ToolRegistry.tool. Needs ``auth=AuthConfig(validator=..., granted_scopes=...)`` on the router;
                otherwise registration fails.

        Returns:
            Decorator that returns the original function unchanged

        Raises:
            TypeError: If decorated function is not async, or the decorator is
                used without parentheses
            ValueError: If the tool name is not 1-128 ASCII characters from
                [A-Za-z0-9_.-] or is already registered; if task_support is unknown,
                or is not "forbidden" and
                the function has no ToolContext parameter or the router has no
                ``tasks=``; if scopes is given and the router has
                no ``auth=AuthConfig(validator=..., granted_scopes=...)``, or scopes
                is invalid; or if input_schema is not a Pydantic model class, cannot produce a JSON schema, or
                disagrees with the handler; nothing is registered
            ValueError: If output_schema is a dict, an instance or not a model
                class, cannot produce a JSON schema, or is given for an async
                generator handler whose model root schema type is not array,
                or the handler returns ToolResponse
            ValueError: If icons holds a non-Icon entry, or annotations is
                not a ToolAnnotations instance

        Example:
            >>> @mcp.tool()
            >>> async def search(query: str) -> str:
            ...     '''Search for items.'''
            ...     return f"results for {query}"
        """
        registry_decorator = self._tool_registry.tool(
            name=name,
            description=description,
            input_schema=input_schema,
            annotations=annotations,
            output_schema=output_schema,
            title=title,
            icons=icons,
            task_support=task_support,
            scopes=scopes,
        )

        def decorator(func: F) -> F:
            problem = _task_support_extension_problem(
                name or getattr(func, "__name__", ""), task_support, self._runtime.task_supervisor is not None
            )
            if problem is not None:
                raise ValueError(problem)
            tool_name = name or getattr(func, "__name__", "")
            problem = _tool_scopes_problem(
                tool_name,
                () if scopes is None else _scope_tokens(scopes, what=f"Tool {tool_name}: scopes"),
                self._runtime.granted_scopes is not None,
            )
            if problem is not None:
                raise ValueError(problem)
            return registry_decorator(func)

        return decorator

    def resource(
        self,
        uri_template: str,
        *,
        name: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
        icons: list[Icon] | None = None,
    ) -> Callable[[F], F]:
        """Decorator to register an async function as an MCP resource handler.

        Delegates to the internal ResourceRegistry.

        Args:
            uri_template: URI template string with optional {param} placeholders
            name: Resource name (defaults to function name)
            description: Resource description (defaults to function docstring)
            mime_type: Optional MIME type override
            icons: Optional list of Icon models. A dict entry raises ValueError
                at registration.
                Only emitted in resources/list and resources/templates/list
                for clients negotiating a protocol version that supports
                icons.

        Returns:
            Decorator that returns the original function unchanged

        Raises:
            TypeError: If uri_template is callable (bare decorator use) or the decorated
                function is not async
            ValueError: If uri_template uses anything other than simple {name}
                placeholders (e.g. {+path} or an unbalanced brace), has two
                placeholders in one path segment, is already registered, or
                disagrees with the handler's parameters
            ValueError: If icons is not a list of Icon instances (for example
                a dict entry)

        Example:
            >>> @mcp.resource("docs://{slug}", name="Document")
            >>> async def get_doc(slug: str) -> str:
            ...     '''Fetch a document by slug.'''
            ...     return f"Content of {slug}"
        """
        return self._resource_registry.resource(
            uri_template=uri_template,
            name=name,
            description=description,
            mime_type=mime_type,
            icons=icons,
        )

    def prompt(
        self,
        name: str | None = None,
        *,
        description: str | None = None,
        icons: list[Icon] | None = None,
    ) -> Callable[[F], F]:
        """Decorator to register a function as an MCP prompt.

        Delegates to the internal PromptRegistry, which generates argument
        metadata from the function signature.

        Args:
            name: Prompt name (defaults to function name)
            description: Prompt description (defaults to function docstring)
            icons: Optional list of Icon models. A dict entry raises ValueError
                at registration.
                Only emitted in prompts/list for clients negotiating a
                protocol version that supports icons.

        Returns:
            Decorator that returns the original function unchanged

        Raises:
            TypeError: If name is callable (the decorator was used without parentheses)
            ValueError: If a prompt with the same name is already registered
            ValueError: If icons holds a non-Icon entry (for example a dict)

        Example:
            >>> @mcp.prompt()
            >>> async def greet(username: str) -> list[dict]:
            ...     '''Greet a user.'''
            ...     return [{"role": "user", "content": f"Hello {username}"}]
        """
        return self._prompt_registry.prompt(
            name=name,
            description=description,
            icons=icons,
        )

    def register_provider(self, uri_prefix: str, *, provider: "ResourceProvider") -> None:
        """Register a ResourceProvider for all URIs starting with uri_prefix.

        Delegates to the internal ResourceRegistry.

        Args:
            uri_prefix: URI prefix; all URIs starting with this value are
                dispatched to the given provider
            provider: ResourceProvider instance to handle matching URIs

        Raises:
            ValueError: If list_resources is not async, if a
                FileResourceProvider is registered under a prefix other than
                "file://" or "file:///", or if uri_prefix already has a provider.

        Example:
            >>> from fastapi_mcp_router import FileResourceProvider
            >>> mcp.register_provider("file:///", provider=FileResourceProvider("/data/docs"))
        """
        self._resource_registry.register_provider(uri_prefix, provider=provider)


def create_prm_router(oauth: OAuthConfig) -> APIRouter:
    """
    Create a root-level FastAPI router for the OAuth PRM endpoint.

    Registers exactly one route, GET ``/.well-known/oauth-protected-resource``
    followed by the path of the ``resource`` URL (RFC 9728 path insertion); a
    resource without a path is served at the bare well-known URL. Mount this
    router on the main FastAPI app with no prefix so the path is absolute.

    The body holds ``resource``, ``authorization_servers`` and, when not empty,
    ``scopes_supported``, all read from ``oauth`` when this function is called.

    Args:
        oauth: The OAuthConfig also passed to MCPRouter.

    Returns:
        APIRouter with the single path-inserted PRM route registered.

    Raises:
        ValueError: If ``oauth`` is not an OAuthConfig.

    Example:
        >>> from fastapi import FastAPI
        >>> from fastapi_mcp_router import MCPRouter, OAuthConfig, create_prm_router
        >>>
        >>> app = FastAPI()
        >>> oauth = OAuthConfig(
        ...     base_url="https://api.example.io",
        ...     resource="https://api.example.io/mcp",
        ...     authorization_servers=["https://auth.example.io"],
        ... )
        >>> mcp = MCPRouter(oauth=oauth)
        >>> app.include_router(mcp, prefix="/mcp")
        >>> app.include_router(create_prm_router(oauth))  # serves /.well-known/oauth-protected-resource/mcp
    """
    if not isinstance(oauth, OAuthConfig):
        raise ValueError(f"create_prm_router requires an OAuthConfig, got {type(oauth).__name__}.")
    metadata: dict[str, object] = {
        "resource": oauth.resource,
        "authorization_servers": list(oauth.authorization_servers),
    }
    if oauth.scopes_supported:
        metadata["scopes_supported"] = list(oauth.scopes_supported)
    path = _resource_metadata_path(oauth.resource)

    prm_router = APIRouter()

    @prm_router.get(path, include_in_schema=False)
    async def get_prm() -> JSONResponse:
        """
        Return OAuth Protected Resource Metadata per RFC 9728.

        Returns:
            JSONResponse with Content-Type application/json and the
            configured resource metadata fields.
        """
        return JSONResponse(
            status_code=200,
            content=metadata,
        )

    return prm_router
