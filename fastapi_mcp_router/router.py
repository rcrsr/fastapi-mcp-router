"""
FastAPI router factory for MCP JSON-RPC protocol.

This module owns the public entry points `create_mcp_router`, `MCPRouter`, and
`create_prm_router`, the private `_McpRuntime` that wires one router's state and
routes together, and the `notify_*` fan-out to sessions. The router serves POST
and DELETE at route="" (empty string), plus GET when legacy SSE is on, designed
to be mounted with prefix="/mcp" to create the /mcp endpoint.

Protocol behaviour lives in the runtime layers that `_McpRuntime` inherits:
`_RuntimeBase` (runtime_base.py), `_TasksRuntime` (runtime_tasks.py),
`_MethodsRuntime` (runtime_methods.py), and `_StatelessRuntime`
(runtime_stateless.py), joined with `_SseRuntime` (runtime_sse.py) in
`_PostRuntime` (runtime_post.py).

The router negotiates the protocol version against a three-entry whitelist —
`2025-11-25`, `2025-06-18`, `2025-03-26` — clamping any requested version
down to the highest whitelisted version that is less than or equal to it
(rejecting with a protocol error if none qualifies), rather than accepting
a single version strictly.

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
  2025-03-26, with clamping to the highest mutually supported version
- Stateless 2026-07-28 serving with per-request validation and server/discover
- subscriptions/listen on 2026-07-28 (requires a session_store): a long-lived
  SSE stream delivering the subscribed list-changed and resource-updated
  notifications, backed by an internal session deleted when the stream ends
- Tool registration via MCPToolRegistry
- Comprehensive error handling for protocol and business logic errors
"""

import asyncio
import copy
import inspect
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from fastapi_mcp_router.auth import _reject_invalid_auth_validator, _warn_if_no_auth_validator
from fastapi_mcp_router.prompts import PromptRegistry
from fastapi_mcp_router.registry import (
    MCPToolRegistry,
)
from fastapi_mcp_router.resources import ResourceProvider, ResourceRegistry
from fastapi_mcp_router.runtime_base import _resource_metadata_path, _tool_scopes_problem
from fastapi_mcp_router.runtime_post import _PostRuntime
from fastapi_mcp_router.session import (
    ElicitationManager,
    MCPLoggingHandler,
    ProgressTracker,
    SamplingManager,
)
from fastapi_mcp_router.session_store import SessionStore
from fastapi_mcp_router.tasks import (
    TaskConfig,
    _task_support_extension_problem,
)
from fastapi_mcp_router.telemetry import get_meter, get_tracer, log_tag
from fastapi_mcp_router.types import (
    AuthValidator,
    EventSubscriber,
    Icon,
    ScopeReader,
    ServerInfo,
    SessionCallbacks,
    StatelessConfig,
    TelemetryConfig,
    ToolAnnotations,
    ToolFilter,
    _callable_label,
    _is_async_callable,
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


# Upper bound on concurrent enqueue_message() calls during a notification
# fan-out (notify_resource_updated / _broadcast_list_changed). No numeric
# concurrency target is specified anywhere in the project; this value caps
# in-flight Redis/store operations to a conservative fraction of a typical
# connection pool size so a large subscriber/session count cannot open an
# unbounded number of simultaneous requests.
_MAX_CONCURRENT_ENQUEUES = 50


# Attribute on the router from create_mcp_router() holding the callable that cancels running tasks.
_CANCEL_TASKS_ATTR = "_mcp_cancel_tasks"


class _McpRuntime(_PostRuntime):
    """State and request handlers behind one router built by `create_mcp_router`.

    The constructor takes the arguments of `create_mcp_router`, validates them,
    and registers the routes on `router`. The endpoint and helper methods are
    inherited from the runtime layers and read the settings stored on the instance.
    """

    def __init__(
        self,
        registry: MCPToolRegistry,
        *,
        rate_limit_dependency: Callable[..., Awaitable[None]] | None,
        auth_validator: AuthValidator | None,
        base_url: str | None,
        session_callbacks: SessionCallbacks | None,
        tool_filter: ToolFilter | None,
        server_info: ServerInfo | None,
        extensions: dict[str, dict[str, object]] | None,
        event_subscriber: EventSubscriber | None,
        oauth_resource_metadata: dict[str, object] | None,
        session_store: SessionStore | None,
        resource_registry: ResourceRegistry | None,
        prompt_registry: PromptRegistry | None,
        sampling_enabled: bool,
        completion_handler: Callable[..., Awaitable[object]] | None,
        legacy_sse: bool,
        shutdown_event: asyncio.Event | None,
        stateless: StatelessConfig | None,
        tasks: TaskConfig | None,
        telemetry: TelemetryConfig | None,
        allowed_origins: Sequence[str] | None,
        max_body_bytes: int | None,
        granted_scopes: ScopeReader | None,
    ) -> None:
        """Validate the options, build the per-router state, and register the routes.

        Args:
            registry: Tool registry served by tools/list and tools/call.
            rate_limit_dependency: Optional dependency applied to every route.
            auth_validator: Optional credential validator.
            base_url: Public URL that serves the metadata document; required with oauth_resource_metadata, as an
                absolute http(s) URL with a host and no whitespace, quotes, control characters, userinfo, query or
                fragment. The challenge path follows the resource: the resource URL path is inserted after
                /.well-known/oauth-protected-resource.
            session_callbacks: Optional callback-managed sessions (getter, creator, optional deleter).
            tool_filter: Optional per-request tool exclusion callback (sync or async).
            server_info: Optional server metadata merged into initialize.
            extensions: Optional extension settings keyed by identifier.
            event_subscriber: Optional legacy SSE event source.
            oauth_resource_metadata: Optional RFC 9728 metadata.
            session_store: Optional session store; selects stateful mode for legacy requests.
            resource_registry: Optional resource registry.
            prompt_registry: Optional prompt registry.
            sampling_enabled: Whether server-to-client sampling is enabled.
            completion_handler: Optional completion/complete handler.
            legacy_sse: Whether to register the legacy SSE GET endpoint.
            shutdown_event: Optional event signalling graceful shutdown.
            stateless: Stateless request settings; None uses the defaults.
            tasks: Tasks extension settings; None leaves tasks disabled.
            telemetry: OpenTelemetry settings; None uses the defaults.
            allowed_origins: Origins allowed besides loopback; see `create_mcp_router`.
            max_body_bytes: POST body size limit in bytes, or None; see `create_mcp_router`.
            granted_scopes: Reader of the scopes granted to a caller, or None; see `create_mcp_router`.

        Raises:
            ValueError: As `create_mcp_router`.
        """
        self.registry = registry
        self.auth_validator = auth_validator
        self.base_url = base_url
        self.session_callbacks = session_callbacks
        self.legacy_sse = legacy_sse
        _reject_legacy_tool_filter(tool_filter)
        _reject_invalid_auth_validator(auth_validator)
        _reject_invalid_completion_handler(completion_handler)
        self.tool_filter = tool_filter
        self.server_info = server_info
        self.event_subscriber = event_subscriber
        self.oauth_resource_metadata = oauth_resource_metadata
        self.session_store = session_store
        self.resource_registry = resource_registry
        self.prompt_registry = prompt_registry
        self.completion_handler = completion_handler
        self.shutdown_event = shutdown_event
        self.stateless = stateless if stateless is not None else StatelessConfig()
        self.telemetry = telemetry if telemetry is not None else TelemetryConfig()
        self._check_session_options(sampling_enabled)
        self._check_metadata_options(extensions, tasks)
        self._check_origin_options(allowed_origins)
        self._check_body_limit(max_body_bytes)
        self._check_scope_options(granted_scopes)
        self._init_request_state()
        self._init_tasks(tasks)
        self._init_telemetry()
        self._init_stateful_helpers(sampling_enabled)
        self._init_method_handlers()
        self.router = APIRouter()
        self._register_routes(rate_limit_dependency, legacy_sse)
        if self._task_supervisor is not None:
            setattr(self.router, _CANCEL_TASKS_ATTR, self._task_supervisor.cancel_all)
        _warn_if_no_auth_validator(auth_validator)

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
            sampling_enabled: Whether server-to-client sampling is enabled.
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


def create_mcp_router(
    registry: MCPToolRegistry,
    *,
    rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
    auth_validator: AuthValidator | None = None,
    base_url: str | None = None,
    session_callbacks: SessionCallbacks | None = None,
    tool_filter: ToolFilter | None = None,
    server_info: ServerInfo | None = None,
    extensions: dict[str, dict[str, object]] | None = None,
    event_subscriber: EventSubscriber | None = None,
    oauth_resource_metadata: dict[str, object] | None = None,
    session_store: SessionStore | None = None,
    resource_registry: ResourceRegistry | None = None,
    prompt_registry: PromptRegistry | None = None,
    sampling_enabled: bool = False,
    completion_handler: Callable[..., Awaitable[object]] | None = None,
    legacy_sse: bool = False,
    shutdown_event: asyncio.Event | None = None,
    stateless: StatelessConfig | None = None,
    tasks: TaskConfig | None = None,
    telemetry: TelemetryConfig | None = None,
    allowed_origins: Sequence[str] | None = None,
    max_body_bytes: int | None = 4_194_304,
    granted_scopes: ScopeReader | None = None,
) -> APIRouter:
    """
    Create FastAPI router for MCP protocol.

    Creates a configured APIRouter whose POST endpoint handles MCP JSON-RPC
    requests, with a DELETE endpoint to end sessions and, when legacy_sse is
    on, a GET endpoint for the legacy SSE stream. The POST endpoint validates the MCP-Protocol-Version
    header, routes methods to appropriate handlers, and returns JSON-RPC
    formatted responses.

    The router is designed to be mounted with prefix="/mcp" in the main
    FastAPI application, creating the /mcp endpoint for MCP communication.

    Args:
        registry: Tool registry containing registered MCP tools and their
            handlers. Used for tool discovery (tools/list) and execution
            (tools/call) operations.
        rate_limit_dependency: Optional FastAPI dependency for rate limiting.
            If provided, will be applied to every endpoint (GET, DELETE, and
            POST) using Depends(). Should be an async callable that raises HTTPException
            when rate limit is exceeded. If None, no rate limiting is applied.
        auth_validator: Optional callback to validate authentication credentials.
            Takes (request, api_key, bearer_token) and returns a truthy value if valid.
            It may set request.state.oauth_client_id and request.state.connection_id. If None,
            only checks credential presence without validation, and only for direct
            loopback clients: remote or proxied requests get 401. Should use
            constant-time comparison for tokens to prevent timing attacks.
        base_url: Public URL that serves the metadata document. Required (non-empty) when
            oauth_resource_metadata is set; it forms the resource_metadata URL in the
            WWW-Authenticate header, where the challenge path follows the resource (its URL
            path is inserted after /.well-known/oauth-protected-resource). The request Host
            header is never used.
        session_callbacks: Optional SessionCallbacks bundling the session getter (session ID to
            session data or None), creator (oauth_client_id, connection_id to new session ID), and
            optional deleter (session ID). Used for SSE streaming and legacy sessions. With a deleter,
            DELETE ends sessions and a session refused after creation is rolled back; without one,
            DELETE answers 405.
        tool_filter: Optional per-request callback (sync or async) receiving the Request
            and returning tool names to exclude, or None.
            Excluded tools are hidden from tools/list and rejected on tools/call
            with -32602 "Tool not found", exactly like an unregistered tool.
        server_info: Optional server metadata for MCP initialize response.
            If provided, merges with default server info (name, version).
            Supports fields like title, description, icons, and websiteUrl
            for Claude Custom Connectors branding.
        extensions: Optional extension settings keyed by extension identifier,
            advertised as capabilities.extensions in server/discover (and in
            initialize, except the tasks key). Snapshotted at construction; None
            or empty omits the key. Must not contain TASKS_EXTENSION: pass
            ``tasks=`` instead, which enables tasks/get, tasks/update, and
            tasks/cancel on stateless versions and advertises the key in
            server/discover; it is never advertised as capabilities.tasks, and
            legacy versions answer those methods with -32601. A registry tool
            whose task_support is not "forbidden" raises ValueError at
            construction when ``tasks`` is None; a tool registered after
            construction logs one warning on its first `tools/call` instead.
        event_subscriber: Optional callable that returns an async generator
            yielding (event_id, json_rpc_notification) tuples for a session.
            Takes (session_id, last_event_id) and returns AsyncGenerator. If
            None, SSE endpoint streams keepalives only (no regression).
            Raises ValueError if set while legacy_sse is False, since its events
            are delivered only on the legacy GET stream.
        oauth_resource_metadata: Optional RFC 9728 Protected Resource Metadata
            dict. Must contain "resource" and "authorization_servers" keys. Raises
            ValueError if provided without required keys.
        session_store: Optional SessionStore. On legacy (2025-*) requests, passing one
            selects stateful mode and provides session lifecycle (create/get/delete)
            and message queuing for streaming tool results. On 2026-07-28 requests it
            only enables subscriptions/listen. Cannot be combined with session_callbacks.
            Raises ValueError if both session_store and session_callbacks are
            provided, or if it is not a SessionStore instance (pass
            InMemorySessionStore(), not the class; custom stores subclass SessionStore).
        completion_handler: Optional async callable for completion/complete requests.
            Takes (ref, argument) and returns a dict with a "values" key (list).
            If None, completion/complete returns -32601 Method not found.
        resource_registry: Optional ResourceRegistry serving resources/list,
            resources/read, and resources/templates/list.
        prompt_registry: Optional PromptRegistry serving prompts/list and prompts/get.
        sampling_enabled: If True, enables server-to-client sampling. Requires
            session_store.
        legacy_sse: If True, also registers the legacy SSE GET endpoint. Raises
            ValueError without session_store or session_callbacks.
        shutdown_event: Optional asyncio.Event that signals SSE generators to
            exit gracefully. When set, both legacy SSE generators
            (store_event_stream and event_stream) break their loops and yield
            a ``: server-shutdown`` comment before returning. Running
            tasks-extension tasks are cancelled within about one poll interval
            (1 second) of the event being set; the event may be set from, and
            tasks may run on, any event loop. If None (default), generators
            run until client disconnect. MCPRouter creates and manages this
            automatically via its shutdown() method.
        stateless: Stateless request handling settings. None uses StatelessConfig
            defaults; see StatelessConfig.
        tasks: Tasks extension settings; see TaskConfig. None leaves tasks
            disabled; any TaskConfig, even ``TaskConfig()``, enables them and
            advertises TASKS_EXTENSION in server/discover.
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
        granted_scopes: Reader of the scopes granted to a caller: takes the
            value auth_validator stored for the request and returns an iterable
            of scope tokens. Required for any tool that declares scopes. None
            enforces no tool scopes. Requires auth_validator.

    Returns:
        Configured APIRouter with POST and DELETE endpoints at route "", plus
        GET when legacy SSE is on. When included in main app with
        prefix="/mcp", creates /mcp endpoint.

    Raises:
        ValueError: If granted_scopes is given without auth_validator or is not
            callable, or a registry tool declares scopes and granted_scopes is None.
        ValueError: If max_body_bytes is a bool, not an int, or not positive.
        ValueError: If allowed_origins is a bare string other than "*", not a
            sequence, or holds an empty or non-string entry, "null", an entry
            that is not exactly scheme://host[:port], a "*" inside a host, or
            "*" combined with other entries.
        ValueError: If both session_store and session_callbacks are provided.
        ValueError: If tool_filter's first parameter is annotated ``bool`` or named
            ``is_oauth``.
        ValueError: If sampling_enabled=True and session_store is None.
        ValueError: If oauth_resource_metadata is missing "resource" or
            "authorization_servers" keys.
        ValueError: If oauth_resource_metadata is set and base_url is None, empty, or not an absolute
            http(s) URL with a host and no whitespace, quotes, control characters, userinfo, query or fragment.
        ValueError: If oauth_resource_metadata["resource"] is not a str holding an absolute http(s) URL with a
            host and no userinfo, query, fragment, whitespace, quote, backslash, brace, percent sign, non-ASCII
            character or unparsable port.
        ValueError: If extensions contains TASKS_EXTENSION; use ``tasks=`` instead.
        ValueError: If a registry tool has task_support other than "forbidden" and tasks is None.
        ValueError: If extensions is not a dict or None, a key is not a
            non-empty string, a value is not a dict, or the mapping is not
            JSON-serializable.
        ValueError: If stateless.max_listen_streams_per_caller is explicitly set and neither session_store nor
            session_callbacks is given.

    Example:
        >>> from fastapi import FastAPI, HTTPException
        >>> from fastapi_mcp_router import MCPToolRegistry, create_mcp_router
        >>>
        >>> app = FastAPI()
        >>> registry = MCPToolRegistry()
        >>>
        >>> @registry.tool()
        >>> async def hello(name: str) -> str:
        ...     '''Say hello to someone.'''
        ...     return f"Hello, {name}!"
        >>>
        >>> # Optional: Add authentication validator
        >>> async def validate_auth(request: Request, api_key: str | None, token: str | None) -> bool:
        ...     if api_key:
        ...         return api_key == "valid-key"  # Use secrets.compare_digest
        ...     if token:
        ...         return token == "valid-token"  # Use secrets.compare_digest
        ...     return False
        >>>
        >>> # Optional: Add rate limiting dependency
        >>> async def rate_limit():
        ...     # Your rate limiting logic here
        ...     pass
        >>>
        >>> mcp_router = create_mcp_router(
        ...     registry,
        ...     rate_limit_dependency=rate_limit,
        ...     auth_validator=validate_auth,
        ...     base_url="https://api.example.com",
        ... )
        >>> app.include_router(mcp_router, prefix="/mcp")
        >>>
        >>> # Creates POST /mcp endpoint for MCP JSON-RPC requests
    """
    return _McpRuntime(
        registry,
        rate_limit_dependency=rate_limit_dependency,
        auth_validator=auth_validator,
        base_url=base_url,
        session_callbacks=session_callbacks,
        tool_filter=tool_filter,
        server_info=server_info,
        extensions=extensions,
        event_subscriber=event_subscriber,
        oauth_resource_metadata=oauth_resource_metadata,
        session_store=session_store,
        resource_registry=resource_registry,
        prompt_registry=prompt_registry,
        sampling_enabled=sampling_enabled,
        completion_handler=completion_handler,
        legacy_sse=legacy_sse,
        shutdown_event=shutdown_event,
        stateless=stateless,
        tasks=tasks,
        telemetry=telemetry,
        allowed_origins=allowed_origins,
        max_body_bytes=max_body_bytes,
        granted_scopes=granted_scopes,
    ).router


class MCPRouter(APIRouter):
    """Unified MCP router extending FastAPI APIRouter.

    Provides decorator-based tool, resource, and prompt registration alongside
    MCP JSON-RPC endpoint setup. All MCP endpoints (GET, POST, DELETE) are
    added automatically on construction.

    Use ``app.include_router(mcp, prefix="/mcp")`` to mount endpoints.

    Attributes:
        base_url: Public URL that serves the metadata document, passed at construction; None or empty only when
            oauth_resource_metadata is None; otherwise an absolute http(s) URL with a host and no whitespace,
            quotes, control characters, userinfo, query or fragment. The challenge path follows the resource.
        oauth_resource_metadata: RFC 9728 PRM fields passed at construction (may be None).
        _tool_registry: Internal MCPToolRegistry for tool registration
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
        auth_validator: AuthValidator | None = None,
        session_store: SessionStore | None = None,
        session_callbacks: SessionCallbacks | None = None,
        event_subscriber: "EventSubscriber | None" = None,
        tool_filter: ToolFilter | None = None,
        server_info: "ServerInfo | None" = None,
        extensions: dict[str, dict[str, object]] | None = None,
        base_url: str | None = None,
        oauth_resource_metadata: dict[str, object] | None = None,
        rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
        sampling_enabled: bool = False,
        legacy_sse: bool = False,
        completion_handler: Callable[..., Awaitable[object]] | None = None,
        stateless: StatelessConfig | None = None,
        tasks: TaskConfig | None = None,
        telemetry: TelemetryConfig | None = None,
        allowed_origins: Sequence[str] | None = None,
        max_body_bytes: int | None = 4_194_304,
        granted_scopes: ScopeReader | None = None,
    ) -> None:
        """Initialize MCPRouter with MCP configuration.

        Creates internal MCPToolRegistry, ResourceRegistry, and PromptRegistry
        instances. Adds all MCP endpoints to the router by calling the internal
        create_mcp_router() factory and including its routes.

        Args:
            auth_validator: Optional callback to validate authentication credentials.
                Without one, only direct loopback clients with a credential header
                are accepted; remote or proxied requests get 401.
            session_store: Optional SessionStore instance (not the class). Selects stateful mode for
                legacy requests and enables subscriptions/listen on 2026-07-28.
            session_callbacks: Optional callback-managed sessions (getter, creator, optional deleter).
            event_subscriber: Optional SSE event source callable; requires legacy_sse=True.
            tool_filter: Optional per-request tool filtering callback. Excluded
                tools are hidden from tools/list and not callable (-32602).
            server_info: Optional server metadata for MCP initialize response.
            extensions: Optional extension settings advertised as capabilities.extensions.
            base_url: Public URL that serves the metadata document; required with oauth_resource_metadata, as an
                absolute http(s) URL with a host and no whitespace, quotes, control characters, userinfo, query or
                fragment. The challenge path follows the resource: the resource URL path is inserted after
                /.well-known/oauth-protected-resource.
            oauth_resource_metadata: Optional RFC 9728 PRM fields.
            rate_limit_dependency: Optional rate limiting dependency.
            sampling_enabled: If True, enables sampling. Requires session_store.
            legacy_sse: If True, enables legacy SSE transport compatibility mode; requires
                session_store or session_callbacks.
            completion_handler: Optional async callable serving completion/complete
                requests; passed through to create_mcp_router.
            stateless: Stateless request handling settings. None uses StatelessConfig
                defaults; see StatelessConfig.
            tasks: Tasks extension settings; see TaskConfig. None leaves tasks
                disabled; a TaskConfig enables them.
            telemetry: OpenTelemetry settings. None uses TelemetryConfig defaults;
                see TelemetryConfig.
            allowed_origins: Origins allowed besides loopback; passed through to
                create_mcp_router.
            max_body_bytes: POST body size limit in bytes, or None; passed through
                to create_mcp_router.
            granted_scopes: Reader of the scopes granted to a caller; passed
                through to create_mcp_router. Required by tool(scopes=...).

        Raises:
            ValueError: As create_mcp_router; see its Raises section.
        """
        super().__init__()

        self.base_url = base_url
        self.oauth_resource_metadata = oauth_resource_metadata
        self._tool_registry = MCPToolRegistry()
        self._resource_registry = ResourceRegistry()
        self._prompt_registry = PromptRegistry()
        self._shutdown_event: asyncio.Event = asyncio.Event()
        self._session_store = session_store

        inner = create_mcp_router(
            registry=self._tool_registry,
            rate_limit_dependency=rate_limit_dependency,
            auth_validator=auth_validator,
            base_url=base_url,
            session_callbacks=session_callbacks,
            tool_filter=tool_filter,
            server_info=server_info,
            extensions=extensions,
            event_subscriber=event_subscriber,
            oauth_resource_metadata=oauth_resource_metadata,
            session_store=session_store,
            resource_registry=self._resource_registry,
            prompt_registry=self._prompt_registry,
            sampling_enabled=sampling_enabled,
            legacy_sse=legacy_sse,
            shutdown_event=self._shutdown_event,
            completion_handler=completion_handler,
            stateless=stateless,
            tasks=tasks,
            telemetry=telemetry,
            allowed_origins=allowed_origins,
            max_body_bytes=max_body_bytes,
            granted_scopes=granted_scopes,
        )
        # FastAPI blocks include_router when both prefix and route path are
        # empty strings. Since create_mcp_router() registers routes at ""
        # and MCPRouter has no inherent prefix, we extend routes directly.
        # The user-supplied prefix (e.g. prefix="/mcp") is applied later by
        # app.include_router(mcp, prefix="/mcp") as expected.
        self.routes.extend(inner.routes)
        self._cancel_tasks: Callable[[], Awaitable[None]] | None = getattr(inner, _CANCEL_TASKS_ATTR, None)
        self._tasks_enabled = tasks is not None
        self._scopes_enabled = granted_scopes is not None

    async def shutdown(self) -> None:
        """Signal active SSE streams to close gracefully.

        Sets the internal shutdown event, causing all SSE generator loops to
        exit. Legacy SSE streams yield a ``: server-shutdown`` comment before
        returning; ``subscriptions/listen`` streams end with a ``complete``
        result frame. Running tasks of the tasks extension are marked cancelled
        in the task store and their runners cancelled before this returns, so
        each handler receives ``CancelledError`` on its next event-loop turn;
        the resulting ``notifications/tasks`` updates are best-effort because
        the streams are ending.

        Typical usage inside a FastAPI lifespan handler::

            @asynccontextmanager
            async def lifespan(app: FastAPI):
                yield
                await mcp.shutdown()
        """
        self._shutdown_event.set()
        if self._cancel_tasks is not None:
            await self._cancel_tasks()

    async def notify_tools_list_changed(self) -> None:
        """Notify all live sessions that the tool list has changed.

        Enqueues a ``notifications/tools/list_changed`` message onto every
        live session's message queue via the configured SessionStore. Each
        call enqueues exactly one notification per session; callers control
        call frequency. Also reaches 2026-07-28 subscriptions/listen streams
        that enabled ``toolsListChanged``. Silently does nothing if no session_store was
        configured.

        Example:
            >>> await mcp.notify_tools_list_changed()
        """
        await self._broadcast_list_changed("notifications/tools/list_changed")

    async def notify_resources_list_changed(self) -> None:
        """Notify all live sessions that the resource list has changed.

        Enqueues a ``notifications/resources/list_changed`` message onto
        every live session's message queue via the configured SessionStore.
        Also reaches 2026-07-28 subscriptions/listen streams that enabled
        ``resourcesListChanged``. Silently does nothing if no session_store
        was configured.

        Example:
            >>> await mcp.notify_resources_list_changed()
        """
        await self._broadcast_list_changed("notifications/resources/list_changed")

    async def notify_prompts_list_changed(self) -> None:
        """Notify all live sessions that the prompt list has changed.

        Enqueues a ``notifications/prompts/list_changed`` message onto every
        live session's message queue via the configured SessionStore.
        Also reaches 2026-07-28 subscriptions/listen streams that enabled
        ``promptsListChanged``. Silently does nothing if no session_store
        was configured.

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
        never subscribed to ``uri`` receive nothing. Silently does nothing if no session_store was
        configured.

        Args:
            uri: URI of the resource that was updated.

        Raises:
            MCPError: -32603 if the subscriber lookup itself fails (e.g. a
                Redis-backed SessionStore is unreachable). Failures to
                enqueue onto an individual session's queue are logged and
                do not prevent delivery to the remaining subscribers.

        Example:
            >>> await mcp.notify_resource_updated("file:///data/report.txt")
        """
        if self._session_store is None:
            return
        notification: dict[str, object] = {
            "jsonrpc": "2.0",
            "method": "notifications/resources/updated",
            "params": {"uri": uri},
        }
        session_store = self._session_store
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
            MCPError: -32603 if the session lookup itself fails (e.g. a
                Redis-backed SessionStore is unreachable). Failures to
                enqueue onto an individual session's queue are logged and
                do not prevent delivery to the remaining sessions.
        """
        if self._session_store is None:
            return
        notification: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        session_store = self._session_store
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
    ) -> Callable:
        """Decorator to register an async function as an MCP tool.

        Delegates to the internal MCPToolRegistry.

        Args:
            name: Tool name (defaults to function name)
            description: Tool description (defaults to function docstring)
            input_schema: Pydantic model class (BaseModel subclass) describing the
                client-supplied parameters; generated from the handler signature
                when not provided. The advertised inputSchema is
                model.model_json_schema(), and call arguments are validated
                against the model. A dict raises ValueError; see
                MCPToolRegistry.tool for the handler rules.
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
                fails validation is a -32603 error. A dict raises ValueError; see
                MCPToolRegistry.tool for the rules.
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
                MCPToolRegistry.tool. Needs granted_scopes on the router;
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
                no granted_scopes, or scopes is invalid; or if input_schema is not a
                Pydantic model class, cannot produce a JSON schema, or
                disagrees with the handler; nothing is registered
            ValueError: If output_schema is a dict, an instance or not a model
                class, cannot produce a JSON schema, or is given for an async
                generator handler whose model root schema type is not array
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

        def decorator(func: Callable) -> Callable:
            problem = _task_support_extension_problem(
                name or getattr(func, "__name__", ""), task_support, self._tasks_enabled
            )
            if problem is not None:
                raise ValueError(problem)
            problem = _tool_scopes_problem(
                name or getattr(func, "__name__", ""),
                () if scopes is None else _scope_tokens(scopes, what="scopes"),
                self._scopes_enabled,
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
    ) -> Callable:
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
    ) -> Callable:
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
            TypeError: If the provider's list_resources is not async
            ValueError: If a FileResourceProvider is registered under a prefix other than
                "file://" or "file:///"

        Example:
            >>> from fastapi_mcp_router import FileResourceProvider
            >>> mcp.register_provider("file:///", provider=FileResourceProvider("/data/docs"))
        """
        self._resource_registry.register_provider(uri_prefix, provider=provider)


def create_prm_router(
    oauth_resource_metadata: dict[str, object] | None = None,
    *,
    mcp: "MCPRouter | None" = None,
) -> APIRouter:
    """
    Create a root-level FastAPI router for the OAuth PRM endpoint.

    Registers exactly one route, GET ``/.well-known/oauth-protected-resource``
    followed by the path of the ``resource`` URL (RFC 9728 path insertion); a
    resource without a path is served at the bare well-known URL. Mount this
    router on the main FastAPI app with no prefix so the path is absolute.

    Exactly one of ``mcp`` or ``oauth_resource_metadata`` must be provided.
    The metadata is copied when this function is called, so later changes to the
    source dict do not alter the served body or the registered path.

    Args:
        mcp: MCPRouter instance. Serves a copy of ``mcp.oauth_resource_metadata``
            as configured, including its ``resource``.
            Mutually exclusive with ``oauth_resource_metadata``.
        oauth_resource_metadata: RFC 9728 Protected Resource Metadata dict.
            Must contain "resource" and "authorization_servers" keys.
            Mutually exclusive with ``mcp``.

    Returns:
        APIRouter with the single path-inserted PRM route registered.

    Raises:
        TypeError: If both ``mcp`` and ``oauth_resource_metadata`` are provided.
        TypeError: If neither ``mcp`` nor ``oauth_resource_metadata`` is provided.
        ValueError: If the resolved metadata is missing "resource" or
            "authorization_servers" keys, or "resource" is not a valid absolute
            http(s) URL.

    Example:
        >>> from fastapi import FastAPI
        >>> from fastapi_mcp_router import MCPRouter, create_prm_router
        >>>
        >>> app = FastAPI()
        >>> mcp = MCPRouter(
        ...     base_url="https://api.example.io",
        ...     oauth_resource_metadata={
        ...         "resource": "https://api.example.io/mcp",
        ...         "authorization_servers": ["https://auth.example.io"],
        ...     },
        ... )
        >>> app.include_router(mcp, prefix="/mcp")
        >>> prm_router = create_prm_router(mcp=mcp)
        >>> app.include_router(prm_router)  # No prefix; serves /.well-known/oauth-protected-resource/mcp
        >>>
        >>> # Equivalent dict form:
        >>> prm_router = create_prm_router(oauth_resource_metadata={
        ...     "resource": "https://api.example.io/mcp",
        ...     "authorization_servers": ["https://auth.example.io"],
        ... })
        >>> app.include_router(prm_router)
    """
    if mcp is not None and oauth_resource_metadata is not None:
        raise TypeError("mcp and oauth_resource_metadata are mutually exclusive")
    if mcp is None and oauth_resource_metadata is None:
        raise TypeError("one of mcp or oauth_resource_metadata is required")

    if mcp is not None:
        metadata = copy.deepcopy(mcp.oauth_resource_metadata or {})
    else:
        assert oauth_resource_metadata is not None  # narrowing for type checker
        metadata = copy.deepcopy(oauth_resource_metadata)
    missing = [key for key in ("resource", "authorization_servers") if key not in metadata]
    if missing:
        raise ValueError(f"oauth_resource_metadata is missing required keys: {missing}")
    path = _resource_metadata_path(metadata["resource"])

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
