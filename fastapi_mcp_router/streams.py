"""Request streams and streaming response helpers for the MCP router."""

import asyncio
import contextlib
import json
from collections.abc import AsyncGenerator, Callable

from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from fastapi_mcp_router.protocol import (
    json_rpc_error,
)
from fastapi_mcp_router.session_store import _QUEUE_MAX

_STREAM_SEND_TIMEOUT = 30.0
"""Seconds a producer waits on a full request stream before falling back to the session queue."""


class _RequestStream:
    """Private per-request message channel backing a tools/call SSE response.

    Messages sent while the stream is open are framed onto the POST's own SSE
    response. A bounded queue makes a producer wait when the client reads
    slowly. ``None`` is the end-of-stream marker, queued by ``end_nowait``.
    """

    def __init__(self) -> None:
        """Create an open stream with a queue bounded at the session queue size."""
        self._queue: asyncio.Queue[tuple[dict, str] | None] = asyncio.Queue(maxsize=_QUEUE_MAX)
        self._closed = asyncio.Event()
        self._space = asyncio.Event()
        self._in_flight: dict | None = None
        self._end_pending = False
        self.flush: asyncio.Task[None] | None = None

    @property
    def is_open(self) -> bool:
        """Whether the stream can still accept messages."""
        return not self._closed.is_set()

    async def send(self, message: dict, *, timeout: float | None = None) -> bool:
        """Queue a message for the stream, waiting while the queue is full.

        The message is serialized here so an unserializable payload raises in
        the producing tool rather than inside the response body generator.

        Args:
            message: JSON-RPC message.
            timeout: Seconds to wait on a full queue before giving up; None
                waits until the message is queued or the stream closes. The
                final response must not use a timeout; end the stream with
                ``end_nowait``.

        Returns:
            True if queued, False if the stream closed or the queue stayed
            full for ``timeout`` seconds before it could be. A message is only
            ever queued while the stream is open, so after ``close`` nothing
            lands behind ``drain``; the caller of a False return still owns it.

        Raises:
            TypeError: If ``message`` is not JSON serializable.
            ValueError: If ``message`` contains a circular reference or a
                NaN or infinite number.
        """
        if self._closed.is_set():
            return False
        item = (message, f"data: {json.dumps(message, allow_nan=False)}\n\n")
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        while True:
            try:
                self._queue.put_nowait(item)
            except asyncio.QueueFull:
                pass
            else:
                return True
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                return False
            # No await between the full check and the clear, so a slot freed later still sets the event.
            self._space.clear()
            space = asyncio.ensure_future(self._space.wait())
            closed = asyncio.ensure_future(self._closed.wait())
            try:
                await asyncio.wait({space, closed}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            finally:
                space.cancel()
                closed.cancel()
            if self._closed.is_set():
                return False

    def close(self) -> None:
        """Stop accepting messages and release producers waiting on a full queue."""
        self._closed.set()

    def end_nowait(self) -> None:
        """End the stream without waiting; a no-op on a closed stream.

        Queues the end-of-stream marker. If the queue is full, ``frames`` ends
        once it has yielded every already-queued message. Call it on the
        stream's own loop.
        """
        if self._closed.is_set():
            return
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            self._end_pending = True

    async def frames(self) -> AsyncGenerator[str]:
        r"""Yield SSE data frames until the end-of-stream marker or a pending end.

        The message behind the last yielded frame stays recorded as in flight
        until the consumer asks for the next one, so a frame whose send failed
        or was cancelled can still be recovered by ``drain``.

        Yields:
            ``data: <json>\n\n`` frames.
        """
        while True:
            self._in_flight = None
            if self._end_pending and self._queue.empty():
                return
            item = await self._queue.get()
            self._space.set()
            if item is None:
                return
            message, frame = item
            self._in_flight = message
            yield frame

    async def wait_flushed(self) -> None:
        """Wait for the post-close leftover flush so later messages queue behind it."""
        if self.flush is not None:
            await asyncio.shield(self.flush)

    def drain(self) -> list[dict]:
        """Remove and return messages that were queued but never delivered.

        Includes the frame that was being sent when the stream ended, since its
        delivery cannot be confirmed.
        """
        pending: list[dict] = []
        if self._in_flight is not None:
            pending.append(self._in_flight)
            self._in_flight = None
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if item is not None:
                pending.append(item[0])
        return pending


class _CommitStream(_RequestStream):
    """Request stream that records when the first notification is queued.

    A stateless tools/call stays undecided between JSON and SSE until a
    notification exists; the first one commits the response to SSE.

    ``on_commit`` is an optional synchronous hook that ``send`` calls at most
    once, in the step that commits the stream and before the message is
    queued. It never fires for the final response, and it must not raise.
    """

    def __init__(self) -> None:
        """Create an open stream that has not yet committed to SSE."""
        super().__init__()
        self.first_message = asyncio.Event()
        self.on_commit: Callable[[], None] | None = None

    @property
    def committed(self) -> bool:
        """Whether a notification has been queued."""
        return self.first_message.is_set()

    async def send(self, message: dict, *, timeout: float | None = None) -> bool:
        """Queue a message, marking the stream committed when it is a notification.

        The first notification sets ``first_message`` and runs ``on_commit``
        synchronously, before awaiting the queue, so the hook has run by the
        time any waiter resumes.

        Args:
            message: JSON-RPC message.
            timeout: Seconds to wait on a full queue; see ``_RequestStream.send``.

        Returns:
            True if queued, False if the stream closed or the wait timed out.
        """
        if "method" in message and not self.first_message.is_set():
            self.first_message.set()
            if self.on_commit is not None:
                self.on_commit()
        return await super().send(message, timeout=timeout)


class _CleanupStreamingResponse(StreamingResponse):
    """StreamingResponse that runs a cleanup callback however the response ends.

    Runs on both ASGI disconnect paths (cancellation and send errors)
    without relying on the body iterator being garbage-collected.
    """

    def __init__(self, content: AsyncGenerator[str], on_close: Callable[[], None], headers: dict[str, str]) -> None:
        """Create an SSE response whose ``on_close`` runs once the response ends.

        Args:
            content: The SSE frame generator.
            on_close: Synchronous cleanup run once when the response ends, from the
                body generator or the response call, whichever finishes first; it must not raise.
            headers: Response headers.
        """
        closed = False

        def close_once() -> None:
            nonlocal closed
            if not closed:
                closed = True
                on_close()

        async def frames() -> AsyncGenerator[str]:
            try:
                async with contextlib.aclosing(content):
                    async for frame in content:
                        yield frame
            finally:
                close_once()

        super().__init__(frames(), media_type="text/event-stream", headers=headers)
        self._on_close = close_once

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Serve the response, then run the cleanup."""
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


def _error_frame(request_id: object, code: int, message: str, data: dict[str, object] | None = None) -> dict:
    """Build a JSON-RPC error message as a dict, ready to send as an SSE frame.

    Args:
        request_id: JSON-RPC request ID.
        code: JSON-RPC error code.
        message: Error message.
        data: Optional error data.

    Returns:
        The decoded JSON-RPC error body.
    """
    response = json_rpc_error(request_id=request_id, code=code, message=message, data=data)
    raw_body = response.body
    return json.loads(bytes(raw_body).decode() if isinstance(raw_body, memoryview) else raw_body.decode())
