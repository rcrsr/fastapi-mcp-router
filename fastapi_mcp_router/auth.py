"""Caller identity, session ownership, and authentication helpers for the MCP router."""

import hashlib
import hmac
import logging

from fastapi import Request

from fastapi_mcp_router.types import (
    AuthValidator,
    McpSessionData,
)

# Keep the router logger name: caplog tests and operators filter on it.
logger = logging.getLogger("fastapi_mcp_router.router")


def _caller_identity(request: Request, api_key: str | None, bearer_token: str | None) -> str | None:
    """Derive an opaque identity for the authenticated caller.

    Preference order: ``oauth:{request.state.oauth_client_id}``, then
    ``conn:{request.state.connection_id}`` (falsy values such as an empty
    string count as unset, matching the session creators), then ``sha256:`` plus an unsalted
    SHA-256 digest of the bearer token, then ``sha256:`` plus one of the API
    key. The prefixes keep the namespaces from colliding. Call only after
    ``_check_authentication`` so validators and middleware have set state.

    Args:
        request: FastAPI Request object.
        api_key: Value from the X-API-Key header, or None.
        bearer_token: Bearer token from the Authorization header, or None.

    Returns:
        Identity string, or None for an anonymous caller. Never a raw credential.
    """
    for attr, prefix in (("oauth_client_id", "oauth"), ("connection_id", "conn")):
        value = getattr(request.state, attr, None)
        if value:
            return f"{prefix}:{value}"
    if bearer_token:
        return "sha256:" + hashlib.sha256(f"bearer:{bearer_token}".encode()).hexdigest()
    if api_key:
        return "sha256:" + hashlib.sha256(f"api_key:{api_key}".encode()).hexdigest()
    return None


def _session_owner_mismatch(session: object, caller: str | None) -> bool:
    """Report whether a session is bound to a different caller.

    Args:
        session: Stored session object; an absent or None ``owner`` means unbound.
        caller: Identity from ``_caller_identity``, or None for anonymous.

    Returns:
        True when the session has an owner and the caller is not that owner.
    """
    stored = getattr(session, "owner", None)
    if stored is None:
        return False
    if caller is None:
        return True
    return not hmac.compare_digest(str(stored).encode(), caller.encode())


_anonymous_tasks_warned = False


def _warn_if_tasks_anonymous(caller: str | None) -> None:
    """Warn once per process when a task is created for an anonymous caller.

    Anonymous callers share one owner, so they can read and cancel each other's tasks.

    Args:
        caller: Identity from ``_caller_identity``.
    """
    global _anonymous_tasks_warned
    if caller is None and not _anonymous_tasks_warned:
        _anonymous_tasks_warned = True
        logger.warning(
            "Task created for an anonymous caller; anonymous callers share one task owner. "
            "Set request.state.connection_id or request.state.oauth_client_id (for example in an "
            "auth_validator) to isolate tasks per caller"
        )


_no_auth_validator_warned = False


def _warn_if_no_auth_validator(auth_validator: AuthValidator | None) -> None:
    """Warn once per process when a router is built without an ``auth_validator``.

    Args:
        auth_validator: The validator passed to the router, or None.
    """
    global _no_auth_validator_warned
    if auth_validator is None and not _no_auth_validator_warned:
        _no_auth_validator_warned = True
        logger.warning(
            "No auth_validator configured: any non-empty X-API-Key or Authorization: Bearer "
            "header is accepted without validation. Pass auth_validator to verify credentials"
        )


def _warn_if_owner_unset(session: McpSessionData, caller: str | None) -> None:
    """Warn when a freshly created callback session is not bound to the caller.

    The router never builds McpSessionData for callback sessions, so the
    user's ``session_creator`` and ``session_getter`` must persist the owner.

    Args:
        session: Session data returned by ``session_getter`` after creation.
        caller: Identity from ``_caller_identity``.
    """
    if session.owner != caller:
        logger.warning(
            "Callback session %s is not bound to its creator; "
            "session_creator must store McpSessionData.owner and session_getter must return it",
            session.session_id,
        )


async def _check_authentication(
    request: Request,
    auth_validator: AuthValidator | None = None,
) -> tuple[str | None, str | None, object]:
    """
    Check authentication headers and validate credentials.

    Extracts authentication credentials from request headers and optionally
    validates them using the provided auth_validator callback.

    Args:
        request: FastAPI Request object
        auth_validator: Optional callback to validate credentials

    Returns:
        Tuple of (api_key, bearer_token, auth_result) where:
        - api_key: Value from X-API-Key header or None
        - bearer_token: Token from Authorization Bearer header or None
        - auth_result: The raw validator return value when a validator is
          configured (truthy → authenticated; stored at
          request.state.auth_context), or a bool when no validator is
          configured (True if credentials are present, False otherwise)

    Note:
        Non-constant-time string comparison for "bearer " prefix is acceptable.
        This only leaks whether the 7-char prefix exists, not the actual token.
        Real token validation with constant-time comparison occurs in validator.
    """
    headers = request.headers
    api_key = headers.get("x-api-key")
    auth_header = headers.get("authorization", "")

    # Note: Non-constant-time string comparison for "bearer " prefix is acceptable here.
    # This only leaks whether the 7-char prefix exists, not the actual token value.
    # Real token validation with constant-time comparison occurs in auth_validator.
    has_bearer = auth_header.lower().startswith("bearer ")
    bearer_token = auth_header[7:].strip() if has_bearer else None

    # If validator provided, capture the full return value
    if auth_validator is not None:
        auth_result = await auth_validator(api_key, bearer_token)
        if auth_result:
            request.state.auth_context = auth_result
    else:
        # Default behavior: just check presence (no actual validation)
        auth_result = bool(api_key or has_bearer)

    return api_key, bearer_token, auth_result
