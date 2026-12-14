"""
FastAPI MCP Router - Lightweight FastAPI integration for Model Context Protocol.

This package provides decorator-based tool registration and stateless HTTP
transport, serving MCP protocol versions 2026-07-28 (statelessly), 2025-11-25,
2025-06-18, and 2025-03-26.
"""

from fastapi_mcp_router._version import __version__ as __version__

# Public API exports
from fastapi_mcp_router.exceptions import (
    HEADER_MISMATCH,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    PARSE_ERROR,
    SERVER_ERROR,
    UNSUPPORTED_PROTOCOL_VERSION,
    MCPError,
    TaskExistsError,
    ToolError,
)
from fastapi_mcp_router.protocol import encode_cursor, paginate
from fastapi_mcp_router.redis_session_store import RedisSessionStore
from fastapi_mcp_router.redis_task_store import RedisTaskStore
from fastapi_mcp_router.resources import (
    FileResourceProvider,
    Resource,
    ResourceContents,
    ResourceProvider,
    ResourceTemplate,
)
from fastapi_mcp_router.router import MCPRouter, create_prm_router
from fastapi_mcp_router.session import ToolContext
from fastapi_mcp_router.session_store import (
    InMemorySessionStore,
    Session,
    SessionConfig,
    SessionStore,
    SubscriptionResult,
)
from fastapi_mcp_router.tasks import TASKS_EXTENSION, InMemoryTaskStore, TaskConfig, TaskRecord, TaskStatus, TaskStore
from fastapi_mcp_router.testing import (
    SESSION_STORE_CHECKS,
    TASK_STORE_CHECKS,
    SessionStoreHarness,
    TaskStoreHarness,
    ToolCallRequest,
    tool_call_request,
)
from fastapi_mcp_router.types import (
    AudioContent,
    AuthConfig,
    AuthValidator,
    EmbeddedResource,
    EmbeddedResourceContents,
    EventSubscriber,
    Icon,
    ImageContent,
    McpSessionData,
    OAuthConfig,
    ProgressCallback,
    ResourceLinkContent,
    ScopeReader,
    ServerIcon,
    ServerInfo,
    SessionCallbacks,
    SessionCreator,
    SessionDeleter,
    SessionGetter,
    StatelessConfig,
    TelemetryConfig,
    TextContent,
    ToolAnnotations,
    ToolFilter,
    ToolResponse,
)

__all__ = [
    "HEADER_MISMATCH",
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "MISSING_REQUIRED_CLIENT_CAPABILITY",
    "PARSE_ERROR",
    "SERVER_ERROR",
    "SESSION_STORE_CHECKS",
    "TASKS_EXTENSION",
    "TASK_STORE_CHECKS",
    "UNSUPPORTED_PROTOCOL_VERSION",
    "AudioContent",
    "AuthConfig",
    "AuthValidator",
    "EmbeddedResource",
    "EmbeddedResourceContents",
    "EventSubscriber",
    "FileResourceProvider",
    "Icon",
    "ImageContent",
    "InMemorySessionStore",
    "InMemoryTaskStore",
    "MCPError",
    "MCPRouter",
    "McpSessionData",
    "OAuthConfig",
    "ProgressCallback",
    "RedisSessionStore",
    "RedisTaskStore",
    "Resource",
    "ResourceContents",
    "ResourceLinkContent",
    "ResourceProvider",
    "ResourceTemplate",
    "ScopeReader",
    "ServerIcon",
    "ServerInfo",
    "Session",
    "SessionCallbacks",
    "SessionConfig",
    "SessionCreator",
    "SessionDeleter",
    "SessionGetter",
    "SessionStore",
    "SessionStoreHarness",
    "StatelessConfig",
    "SubscriptionResult",
    "TaskConfig",
    "TaskExistsError",
    "TaskRecord",
    "TaskStatus",
    "TaskStore",
    "TaskStoreHarness",
    "TelemetryConfig",
    "TextContent",
    "ToolAnnotations",
    "ToolCallRequest",
    "ToolContext",
    "ToolError",
    "ToolFilter",
    "ToolResponse",
    "create_prm_router",
    "encode_cursor",
    "paginate",
    "tool_call_request",
]
