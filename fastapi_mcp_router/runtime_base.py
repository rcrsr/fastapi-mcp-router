"""Base runtime layer: declared state and the helpers shared by every layer."""

import asyncio
import copy
import inspect
import json
import logging
import secrets
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from typing import cast
from urllib.parse import urlsplit

from fastapi import APIRouter, BackgroundTasks, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.responses import Response

from fastapi_mcp_router.methods import (
    _validate_icons,
)
from fastapi_mcp_router.prompts import PromptRegistry
from fastapi_mcp_router.protocol import (
    json_rpc_error,
    json_rpc_response,
)
from fastapi_mcp_router.registry import (
    MCPToolRegistry,
)
from fastapi_mcp_router.resources import ResourceRegistry
from fastapi_mcp_router.session import (
    ElicitationManager,
    MCPLoggingHandler,
    ProgressTracker,
    SamplingManager,
)
from fastapi_mcp_router.session_store import SessionStore
from fastapi_mcp_router.stateless import (
    _TASK_METHODS,
)
from fastapi_mcp_router.streams import _RequestStream
from fastapi_mcp_router.tasks import (
    TASKS_EXTENSION,
    TaskConfig,
    _task_support_extension_problem,
    _TaskSupervisor,
)
from fastapi_mcp_router.telemetry import CounterLike, TracerLike, log_tag
from fastapi_mcp_router.types import (
    _MIN_REQUEST_STATE_SECRET_BYTES,
    AuthValidator,
    EventSubscriber,
    ScopeReader,
    ServerInfo,
    SessionCallbacks,
    StatelessConfig,
    TelemetryConfig,
    ToolFilter,
    _scope_tokens,
)

# Keep the router logger name: caplog tests and operators filter on it.
logger = logging.getLogger("fastapi_mcp_router.router")


# Capability name -> stateless methods it makes routable. The single source for
# both the routable method set and the server/discover capabilities.
_STATELESS_FEATURE_METHODS: dict[str, tuple[str, ...]] = {
    "tools": ("tools/list", "tools/call"),
    "resources": ("resources/list", "resources/templates/list", "resources/read"),
    "prompts": ("prompts/list", "prompts/get"),
    "completions": ("completion/complete",),
    "logging": (),
}


# Stateless methods whose results are cacheable (get ttlMs / cacheScope).
_STATELESS_CACHEABLE_METHODS = frozenset(
    {
        "server/discover",
        "tools/list",
        "prompts/list",
        "resources/list",
        "resources/templates/list",
        "resources/read",
    }
)


def _snapshot_extensions(extensions: dict[str, dict[str, object]] | None) -> dict[str, dict[str, object]]:
    """Validate extensions and return a deep snapshot detached from the caller's dict.

    Args:
        extensions: Optional mapping of extension identifier to its settings object.

    Returns:
        A deep copy of ``extensions``, or an empty dict when ``extensions`` is None.

    Raises:
        ValueError: If ``extensions`` is not a dict, a key is not a non-empty str,
            a value is not a dict, or the mapping is not JSON-serializable.
    """
    if extensions is None:
        return {}
    if not isinstance(extensions, dict):
        raise ValueError("extensions must be a dict or None.")
    for key, value in extensions.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"extensions keys must be non-empty strings, got {key!r}.")
        if not isinstance(value, dict):
            raise ValueError(f"extensions[{key!r}] must be a dict.")
    try:
        return json.loads(json.dumps(extensions, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise ValueError(f"extensions must be JSON-serializable: {e}") from e


_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_DEFAULT_PORTS = {"http": 80, "https": 443}


def _parse_origin(value: str) -> tuple[str, str] | None:
    """Parse an Origin value into its normalized form and lowercase hostname.

    Args:
        value: A raw Origin header value or a configured origin.

    Returns:
        ``(scheme://host[:port], hostname)`` with the scheme and host lowercased and a
        default port dropped, or None when ``value`` is not exactly scheme://host[:port]
        (``null``, userinfo, path, query, fragment, backslash, or an empty or unparsable
        port).
    """
    _scheme, separator, rest = value.partition("://")
    if not separator or rest.endswith(":") or any(char in "/?#@\\" or char.isspace() for char in rest):
        return None
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        return None
    host = parts.hostname
    if not parts.scheme or not host:
        return None
    netloc_host = f"[{host}]" if ":" in host else host
    if port is not None and port != _DEFAULT_PORTS.get(parts.scheme):
        return f"{parts.scheme}://{netloc_host}:{port}", host
    return f"{parts.scheme}://{netloc_host}", host


_PRM_WELL_KNOWN = "/.well-known/oauth-protected-resource"


def _is_valid_base_url(value: str) -> bool:
    """Return whether ``value`` is an absolute http(s) URL with a host and no unsafe characters.

    Args:
        value: Configured base_url.

    Returns:
        False for a non-http(s) or scheme-less value, a missing host, or any whitespace,
        quote, or control character; True otherwise.
    """
    if any(char.isspace() or char in "\"'" or not char.isprintable() for char in value):
        return False
    try:
        parts = urlsplit(value)
        if parts.query or parts.fragment or "?" in value or "#" in value or "@" in parts.netloc:
            return False
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False


def _resource_metadata_path(resource: object) -> str:
    """Return the well-known PRM path for ``resource``, with the resource path inserted.

    Args:
        resource: The ``resource`` value of ``oauth_resource_metadata``.

    Returns:
        ``/.well-known/oauth-protected-resource`` followed by the resource URL path, or the
        bare suffix when that path is empty or ``/``.

    Raises:
        ValueError: If ``resource`` is not a str holding an absolute http(s) URL with a host
            and no userinfo, query, fragment, dot-segment, empty path segment, whitespace, quote,
            backslash, ``{``, ``}``, ``%``, non-ASCII character, or unparsable port.
    """
    message = (
        "oauth_resource_metadata['resource'] must be an absolute http(s) URL with a host, no userinfo, query, "
        "fragment, dot or empty path segments, whitespace, quotes, backslash, braces, percent-encoding "
        "or non-ASCII characters, "
        f"got {resource!r}"
    )
    if not isinstance(resource, str):
        raise ValueError(message)
    if any(char.isspace() or char in "\"'\\{}%" or not char.isascii() or not char.isprintable() for char in resource):
        raise ValueError(message)
    try:
        parts = urlsplit(resource)
        _ = parts.port
    except ValueError as e:
        raise ValueError(message) from e
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.query
        or parts.fragment
        or "?" in resource
        or "#" in resource
        or "@" in parts.netloc
    ):
        raise ValueError(message)
    path = parts.path
    segments = path.split("/")[1:]
    if any(segment in (".", "..") for segment in segments) or "" in segments[:-1]:
        raise ValueError(message)
    return _PRM_WELL_KNOWN if path in ("", "/") else _PRM_WELL_KNOWN + path


def _origin_is_allowed(origin: str, allowed: frozenset[str]) -> bool:
    """Return whether ``origin`` is a loopback origin or equals a configured origin.

    Args:
        origin: Raw Origin header value.
        allowed: Normalized configured origins.

    Returns:
        True when the whole normalized origin matches; False for malformed values.
    """
    parsed = _parse_origin(origin)
    if parsed is None:
        return False
    normalized, host = parsed
    return host in _LOOPBACK_HOSTS or normalized in allowed


def _snapshot_origins(allowed_origins: Sequence[str] | None) -> frozenset[str] | None:
    """Validate ``allowed_origins`` and return the normalized policy.

    Args:
        allowed_origins: Origins as given to `create_mcp_router`.

    Returns:
        The normalized allowed origins, or None when the check is disabled by ``"*"``.

    Raises:
        ValueError: If the value is a bare string other than ``"*"``, not a Sequence,
            or holds an entry that is not a non-empty ``scheme://host[:port]`` string,
            is ``"null"``, has ``*`` in its host, or ``"*"`` is combined with others.
    """
    if allowed_origins is None:
        return frozenset()
    if allowed_origins == "*":
        return None
    if isinstance(allowed_origins, str) or not isinstance(allowed_origins, Sequence):
        raise ValueError(f'allowed_origins must be "*" or a sequence of origins, got {allowed_origins!r}.')
    if list(allowed_origins) == ["*"]:
        return None
    normalized: set[str] = set()
    for entry in allowed_origins:
        if not isinstance(entry, str) or not entry:
            raise ValueError(f"allowed_origins entries must be non-empty strings, got {allowed_origins!r}.")
        if entry == "*" or "*" in entry:
            raise ValueError(
                f'allowed_origins must not combine "*" with other entries or use it in a host, got {allowed_origins!r}.'
            )
        parsed = _parse_origin(entry)
        if parsed is None:
            raise ValueError(f"allowed_origins entries must be scheme://host[:port], got {allowed_origins!r}.")
        normalized.add(parsed[0])
    return frozenset(normalized)


@dataclass
class _MethodCall:
    """One inbound JSON-RPC call as routed to a method handler.

    Attributes:
        method: JSON-RPC method name, or None.
        params: Parsed params dict from the JSON-RPC body.
        request_id: JSON-RPC request ID.
        request: FastAPI Request object.
        background_tasks: FastAPI BackgroundTasks for async operations.
        active_session_id: Current session ID, or None in stateless mode.
        protocol_version: Negotiated MCP protocol version string.
        stream: Per-request SSE stream for tools/call, or None.
        excluded_tools: Tool names already resolved from ``tool_filter`` for this request, or None.
        caller: Identity from ``_caller_identity``; binds stateless requestState.
    """

    method: str | None
    params: dict
    request_id: object
    request: Request
    background_tasks: BackgroundTasks
    active_session_id: str | None
    protocol_version: str
    stream: "_RequestStream | None" = None
    excluded_tools: Collection[str] | None = None
    caller: str | None = None


_MethodHandler = Callable[[_MethodCall], Awaitable["dict | Response"]]


def _tool_scopes_problem(tool_name: str, scopes: Sequence[str], scopes_enabled: bool) -> str | None:
    """Describe a tool that declares scopes while scope enforcement is not enabled.

    Args:
        tool_name: Registered tool name.
        scopes: The tool's declared scopes.
        scopes_enabled: Whether granted_scopes is configured.

    Returns:
        An error message when the tool declares scopes and scopes are not enabled, else None.
    """
    if scopes_enabled or not scopes:
        return None
    return f"Tool {tool_name}: declares scopes {list(scopes)!r} but granted_scopes is not set; pass granted_scopes"


def _check_session_store_type(session_store: object) -> None:
    """Reject a session_store that is not a SessionStore instance.

    Args:
        session_store: The configured store, or None.

    Raises:
        ValueError: When a class or another object was passed instead of an instance.
    """
    if session_store is None or isinstance(session_store, SessionStore):
        return
    if isinstance(session_store, type):
        raise ValueError(
            f"session_store must be a SessionStore instance, got the class {session_store.__name__}. "
            f"Pass an instance, e.g. session_store={session_store.__name__}()."
        )
    raise ValueError(
        f"session_store must be a SessionStore instance, got {type(session_store).__name__}. "
        "Subclass SessionStore for a custom store, e.g. InMemorySessionStore()."
    )


def _check_legacy_sse_options(runtime: "_RuntimeBase") -> None:
    """Reject legacy_sse and event_subscriber settings that cannot work.

    Args:
        runtime: The runtime with legacy_sse, event_subscriber, and the session options set.

    Raises:
        ValueError: On legacy_sse without a session source, or event_subscriber without legacy_sse.
    """
    if runtime.legacy_sse and runtime.session_store is None and runtime.session_callbacks is None:
        raise ValueError(
            "legacy_sse=True requires session_store or session_callbacks; "
            "the legacy GET stream is only served with session support."
        )
    if runtime.event_subscriber is not None and not runtime.legacy_sse:
        raise ValueError(
            "event_subscriber requires legacy_sse=True; its events are delivered only on the legacy GET stream."
        )


class _RuntimeBase:
    """Instance attributes and the shared helpers every runtime layer builds on."""

    registry: MCPToolRegistry
    auth_validator: AuthValidator | None
    base_url: str | None
    resource_metadata_url: str
    challenge_scope: str | None = None
    granted_scopes: ScopeReader | None = None
    session_callbacks: SessionCallbacks | None
    legacy_sse: bool
    tool_filter: ToolFilter | None
    server_info: ServerInfo | None
    event_subscriber: EventSubscriber | None
    oauth_resource_metadata: dict[str, object] | None
    session_store: SessionStore | None
    resource_registry: ResourceRegistry | None
    prompt_registry: PromptRegistry | None
    completion_handler: Callable[..., Awaitable[object]] | None
    shutdown_event: asyncio.Event | None
    stateless: StatelessConfig
    telemetry: TelemetryConfig
    router: APIRouter
    extensions_snapshot: dict[str, dict[str, object]]
    _allowed_origins: frozenset[str] | None
    _max_body_bytes: int | None
    state_secret: bytes
    _secret_warning_pending: bool
    _task_support_warned: set[str]
    _scope_warned: set[str]
    open_listen_streams: dict[str | None, int]
    _running_calls: set[asyncio.Task[object]]
    task_feeds: dict[str, list[list[dict]]]
    _task_supervisor: _TaskSupervisor | None
    _tracer: TracerLike | None
    _request_counter: CounterLike | None
    _progress_tracker: ProgressTracker | None
    _sampling_manager: SamplingManager | None
    _logging_handler: MCPLoggingHandler | None
    _elicitation_manager: ElicitationManager | None
    _method_handlers: dict[str, _MethodHandler]

    def _check_session_options(self, sampling_enabled: bool) -> None:
        """Reject session and sampling options that cannot work together.

        Args:
            sampling_enabled: Whether server-to-client sampling is enabled.

        Raises:
            ValueError: On a conflicting or unsupported combination.
        """
        _check_session_store_type(self.session_store)
        _check_legacy_sse_options(self)
        if self.session_store is not None and self.session_callbacks is not None:
            raise ValueError(
                "session_store and session_callbacks are mutually exclusive. Provide one or the other, not both."
            )
        if sampling_enabled and self.session_store is None:
            raise ValueError("sampling_enabled=True requires session_store to be provided.")
        if (
            self.session_store is None
            and self.session_callbacks is None
            and self.stateless._max_listen_streams_explicit
        ):
            raise ValueError(
                "StatelessConfig.max_listen_streams_per_caller requires session_store or session_callbacks; "
                "listen and legacy GET streams are only served with session support."
            )

    def _reserve_listen_slot(self, caller: str | None) -> bool:
        """Reserve an open-stream slot for a caller, unless it is at its cap.

        Call with no await between this and the code that depends on the result,
        so concurrent opens cannot overshoot the cap.

        Args:
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            True when a slot was reserved, False when the caller is at the cap.
        """
        cap = self.stateless.max_listen_streams_per_caller
        if cap is not None and self.open_listen_streams.get(caller, 0) >= cap:
            return False
        self.open_listen_streams[caller] = self.open_listen_streams.get(caller, 0) + 1
        return True

    def _release_listen_slot(self, caller: str | None) -> None:
        """Give back the open-stream slot a stream reserved for its caller."""
        remaining = self.open_listen_streams[caller] - 1
        if remaining > 0:
            self.open_listen_streams[caller] = remaining
        else:
            self.open_listen_streams.pop(caller, None)

    def _check_oauth_resource_metadata(self) -> None:
        """Validate ``oauth_resource_metadata`` and derive the 401 challenge URL from it.

        Raises:
            ValueError: On missing keys, a missing or invalid base_url, an invalid resource,
                or an invalid scopes_supported entry.
        """
        if self.oauth_resource_metadata is None:
            return
        missing = [key for key in ("resource", "authorization_servers") if key not in self.oauth_resource_metadata]
        if missing:
            raise ValueError(f"oauth_resource_metadata is missing required keys: {missing}")
        if not self.base_url:
            raise ValueError(
                "oauth_resource_metadata requires base_url; the resource_metadata URL is never taken "
                "from the request Host header."
            )
        if not _is_valid_base_url(self.base_url):
            raise ValueError(
                "base_url must be an absolute http(s) URL with a host and no whitespace, quotes or "
                f"control characters, got {self.base_url!r}"
            )
        resource_path = _resource_metadata_path(self.oauth_resource_metadata["resource"])
        self.resource_metadata_url = self.base_url.rstrip("/") + resource_path
        scopes_supported = self.oauth_resource_metadata.get("scopes_supported")
        is_sequence = isinstance(scopes_supported, Sequence) and not isinstance(scopes_supported, str | bytes)
        if is_sequence and not scopes_supported:
            return
        if scopes_supported is not None:
            self.challenge_scope = " ".join(
                _scope_tokens(scopes_supported, what="oauth_resource_metadata scopes_supported")
            )

    def _check_metadata_options(
        self, extensions: dict[str, dict[str, object]] | None, tasks: TaskConfig | None
    ) -> None:
        """Validate the metadata, icons, and extensions, and snapshot the extensions.

        Args:
            extensions: Extension settings as given to `create_mcp_router`.
            tasks: Tasks settings as given to `create_mcp_router`.

        Raises:
            ValueError: On missing metadata keys, oauth_resource_metadata without base_url, an invalid icon,
                bad extensions, the tasks extension key in extensions, or a registered tool
                whose task_support needs the absent ``tasks=``.
        """
        self._check_oauth_resource_metadata()
        server_info_icons = (self.server_info or {}).get("icons")
        if server_info_icons:
            try:
                _validate_icons(server_info_icons)
            except ValidationError as e:
                raise ValueError(f"Invalid server_info icon: {e}") from e
        self.extensions_snapshot = _snapshot_extensions(extensions)
        if TASKS_EXTENSION in self.extensions_snapshot:
            raise ValueError(
                f"extensions must not contain {TASKS_EXTENSION!r}: tasks= is the only way to enable tasks. "
                "Pass tasks=TaskConfig() instead."
            )
        if tasks is not None:
            self.extensions_snapshot[TASKS_EXTENSION] = {}
        self._check_registered_task_support(tasks is not None)

    def _check_registered_task_support(self, tasks_enabled: bool) -> None:
        """Reject a registered tool whose task_support needs ``tasks=`` when tasks are not enabled.

        tool_filter depends on the request, so it is not applied: every registered tool is checked.
        Tools registered later are warned about on their first tools/call.

        Args:
            tasks_enabled: Whether ``tasks=`` was given.

        Raises:
            ValueError: When a registered tool has task_support other than "forbidden" and the
                tasks extension is not enabled.
        """
        for tool in self.registry._get_raw_tools():
            problem = _task_support_extension_problem(tool.name, tool.task_support, tasks_enabled)
            if problem is not None:
                raise ValueError(problem)

    def _check_origin_options(self, allowed_origins: Sequence[str] | None) -> None:
        """Validate ``allowed_origins`` and store the normalized origin policy.

        Args:
            allowed_origins: Origins as given to `create_mcp_router`.

        Raises:
            ValueError: On a misconfigured ``allowed_origins``.
        """
        self._allowed_origins = _snapshot_origins(allowed_origins)

    def _check_body_limit(self, max_body_bytes: int | None) -> None:
        """Validate ``max_body_bytes`` and store it as the POST body size limit.

        Args:
            max_body_bytes: Limit as given to `create_mcp_router`; None means unlimited.

        Raises:
            ValueError: If it is a bool, not an int, or not positive.
        """
        if max_body_bytes is not None and (
            isinstance(max_body_bytes, bool) or not isinstance(max_body_bytes, int) or max_body_bytes <= 0
        ):
            raise ValueError("max_body_bytes must be a positive int or None.")
        self._max_body_bytes = max_body_bytes

    def _init_request_state(self) -> None:
        """Pick the requestState signing secret and create the per-router bookkeeping."""
        configured_secret = self.stateless.request_state_secret
        if configured_secret is None:
            self.state_secret = secrets.token_bytes(_MIN_REQUEST_STATE_SECRET_BYTES)
        else:
            self.state_secret = cast(bytes, configured_secret)
        self._secret_warning_pending = configured_secret is None
        self._task_support_warned = set()
        self._scope_warned = set()
        # Open listen streams per caller key; in-process only, so the cap applies per worker.
        self.open_listen_streams = {}
        # Strong references keep streaming tools/call tasks alive until they finish.
        self._running_calls = set()

    def _bearer_challenge(
        self, *, error: str | None = None, scope: str | None = None, error_description: str | None = None
    ) -> str:
        """Build a WWW-Authenticate Bearer challenge value.

        Args:
            error: RFC 6750 error code, or None.
            scope: Space-joined scope string, or None to omit the parameter.
            error_description: Human-readable description, or None.

        Returns:
            The challenge; `Bearer realm="mcp"` when no parameter applies.
        """
        params: list[str] = []
        if error is not None:
            params.append(f'error="{error}"')
        if scope is not None:
            params.append(f'scope="{scope}"')
        if self.oauth_resource_metadata is not None:
            params.append(f'resource_metadata="{self.resource_metadata_url}"')
        if error_description is not None:
            params.append(f'error_description="{error_description}"')
        return "Bearer " + ", ".join(params) if params else 'Bearer realm="mcp"'

    def _unauthenticated_response(self, description: str | None = None) -> JSONResponse:
        """Build the 401 response for missing or invalid credentials.

        Args:
            description: Replacement error_description; the generic re-authenticate
                text when None.

        Returns:
            401 JSONResponse with a WWW-Authenticate challenge, pointing at the
            protected resource metadata when oauth_resource_metadata is configured
            and carrying the scopes_supported scope when one is advertised.
        """
        if description is None:
            description = "Bearer token missing or invalid. Re-authenticate."
        content: dict[str, object] = {"error": "Authentication required", "error_description": description}
        if self.oauth_resource_metadata is not None:
            content["resource_metadata"] = self.resource_metadata_url
        headers = {"WWW-Authenticate": self._bearer_challenge(scope=self.challenge_scope)}
        return JSONResponse(status_code=401, headers=headers, content=content)

    def _insufficient_scope_response(self, request_id: object, required: Sequence[str]) -> JSONResponse:
        """Build the 403 response for a caller missing scopes a tool requires.

        Args:
            request_id: JSON-RPC request id to echo.
            required: Every scope the tool declares, in declared order.

        Returns:
            403 JSONResponse with an insufficient_scope challenge and a JSON-RPC error body.
        """
        response = json_rpc_error(
            request_id,
            -32000,
            "Insufficient scope",
            data={"requiredScopes": list(required)},
            status_code=403,
        )
        response.headers["WWW-Authenticate"] = self._bearer_challenge(
            error="insufficient_scope",
            scope=" ".join(required),
            error_description="The access token lacks a scope required by this tool",
        )
        return response

    def _check_scope_options(self, granted_scopes: ScopeReader | None) -> None:
        """Validate the scope-enforcement settings and store them.

        Args:
            granted_scopes: Reader of the scopes granted to a caller, or None.

        Raises:
            ValueError: When granted_scopes is given without auth_validator or is not
                callable, or when a registry tool declares scopes and granted_scopes is None.
        """
        if granted_scopes is not None and self.auth_validator is None:
            raise ValueError("granted_scopes requires auth_validator")
        if granted_scopes is not None and not callable(granted_scopes):
            raise ValueError("granted_scopes must be callable")
        if inspect.iscoroutinefunction(granted_scopes) or inspect.iscoroutinefunction(type(granted_scopes).__call__):
            raise ValueError("granted_scopes must be a synchronous callable, not an async def")
        for tool in self.registry._get_raw_tools():
            problem = _tool_scopes_problem(tool.name, tool.scopes, granted_scopes is not None)
            if problem is not None:
                raise ValueError(problem)
        self.granted_scopes = granted_scopes

    def _forbidden_origin_response(self, request: Request) -> JSONResponse | None:
        """Build the 403 response for a request whose Origin header is not allowed.

        Args:
            request: FastAPI Request object.

        Returns:
            A 403 JSON-RPC error response, or None when the request may proceed (no
            Origin header, a loopback or listed origin, or the check is disabled).
        """
        origin = request.headers.get("Origin")
        if origin is None or self._allowed_origins is None or _origin_is_allowed(origin, self._allowed_origins):
            return None
        logger.info("Rejected request with Origin %.80r not in allowed_origins", origin)
        return json_rpc_error(
            None, -32000, "Origin not allowed; configure allowed_origins to permit it.", status_code=403
        )

    def _body_too_large_response(self) -> JSONResponse:
        """Build the 413 response for a POST body over ``max_body_bytes``.

        Returns:
            A 413 JSON-RPC error response.
        """
        return json_rpc_error(
            None, -32600, f"Request body exceeds the {self._max_body_bytes}-byte limit", status_code=413
        )

    def _accepted_response(self) -> Response:
        """Build the 202 Accepted response with an empty body.

        MCP Streamable HTTP requires this for POSTed JSON-RPC responses and
        notifications. No body means no JSON content type is set.

        Returns:
            Response with status 202 and no body.
        """
        return Response(status_code=202)

    def _stateless_features(self) -> dict[str, tuple[str, ...]]:
        """Return the features this server offers statelessly, with their methods.

        The single source for both the routable method set and the
        server/discover capabilities, so the two cannot drift.

        Returns:
            Mapping of capability name to the methods it makes routable.
        """
        offered = {
            "tools": True,
            "logging": True,
            "resources": self.resource_registry is not None and self.resource_registry._has_resources(),
            "prompts": self.prompt_registry is not None and self.prompt_registry._has_prompts(),
            "completions": self.completion_handler is not None,
        }
        return {cap: methods for cap, methods in _STATELESS_FEATURE_METHODS.items() if offered[cap]}

    def _offered_capabilities(self) -> dict[str, object]:
        """Return the capability objects for every offered feature.

        The single source for the initialize and server/discover capabilities.
        With a session store, tools, prompts, and resources advertise the
        list-changed notifications (and resource subscriptions) that
        subscriptions/listen and the stateful streams deliver.

        Returns:
            Mapping of capability name to its capability object.
        """
        with_store: dict[str, dict[str, object]] = {
            "tools": {"listChanged": True},
            "prompts": {"listChanged": True},
            "resources": {"subscribe": True, "listChanged": True},
        }
        offered: dict[str, object] = {
            cap: dict(with_store.get(cap, {})) if self.session_store is not None else {}
            for cap in self._stateless_features()
        }
        if self.extensions_snapshot:
            offered["extensions"] = copy.deepcopy(self.extensions_snapshot)
        return offered

    def _stateless_routable_methods(self) -> frozenset[str]:
        """Return every method a stateless request may be routed to."""
        methods = {"server/discover"} | {
            method for methods in self._stateless_features().values() for method in methods
        }
        if self.session_store is not None:
            methods.add("subscriptions/listen")
        if self._task_supervisor is not None:
            methods.update(_TASK_METHODS)
        return frozenset(methods)

    def _stamp_stateless_result(self, method: str, result: dict) -> dict:
        """Add resultType, and ttlMs/cacheScope for cacheable methods, to a stateless result.

        Every stateless result is built through here. Values the handler
        already set are kept.

        Args:
            method: JSON-RPC method the result answers.
            result: Result dict returned by the handler.

        Returns:
            A copy of the result with the stateless fields filled in.
        """
        stamped = dict(result)
        stamped.setdefault("resultType", "complete")
        if method in _STATELESS_CACHEABLE_METHODS:
            stamped.setdefault("ttlMs", 0)
            stamped.setdefault("cacheScope", "private")
        return stamped

    def _wants_sse(self, request: Request) -> bool:
        """Return True when the response should be SSE-framed.

        True when Accept includes text/event-stream AND a session_store is configured.
        """
        return "text/event-stream" in request.headers.get("Accept", "") and self.session_store is not None

    def _sse_headers(self, session_id_to_return: str | None) -> dict[str, str]:
        """Build SSE response headers, including Mcp-Session-Id when present."""
        headers: dict[str, str] = {"Cache-Control": "no-cache"}
        if session_id_to_return:
            headers["Mcp-Session-Id"] = session_id_to_return
            logger.info(
                "Including Mcp-Session-Id header in SSE response: %s",
                log_tag(session_id_to_return),
            )
        return headers

    def _response_text(self, response: Response) -> str:
        """Decode a Response body to text for use in an SSE data frame."""
        raw_body = response.body
        return bytes(raw_body).decode() if isinstance(raw_body, memoryview) else raw_body.decode()

    def _hold_task(self, task: asyncio.Task[object]) -> None:
        """Keep a strong reference to a task until it finishes.

        Args:
            task: The asyncio task to hold.
        """
        self._running_calls.add(task)
        task.add_done_callback(self._running_calls.discard)

    def _format_response(
        self,
        result: dict,
        request_id: object,
        request: Request,
        session_id_to_return: str | None,
    ) -> JSONResponse | StreamingResponse:
        """Wrap result dict in JSON-RPC envelope, select transport format.

        SSE when Accept contains text/event-stream AND session_store is not None.
        Adds Mcp-Session-Id header when session_id_to_return is not None.
        Paginated list methods stream the same single authoritative frame as
        every other method: the already-paginated page plus nextCursor (when
        present), never one frame per item.

        Args:
            result: Result dict to wrap in JSON-RPC response envelope.
            request_id: JSON-RPC request ID for the response envelope.
            request: FastAPI Request object for reading Accept header.
            session_id_to_return: Session ID to include in response header, or None.

        Returns:
            StreamingResponse for SSE clients, JSONResponse otherwise.
        """
        response = json_rpc_response(request_id, result)

        if self._wants_sse(request):
            sse_headers = self._sse_headers(session_id_to_return)
            result_body = self._response_text(response)

            async def _single_event() -> AsyncGenerator[str]:
                yield f"data: {result_body}\n\n"

            return StreamingResponse(
                _single_event(),
                media_type="text/event-stream",
                headers=sse_headers,
            )

        if session_id_to_return:
            response.headers["Mcp-Session-Id"] = session_id_to_return
            logger.info(
                "Including Mcp-Session-Id header in response: %s",
                log_tag(session_id_to_return),
            )

        return response
