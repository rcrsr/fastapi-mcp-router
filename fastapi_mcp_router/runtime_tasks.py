"""Tasks layer of the runtime: task supervision, escalation, and the input-required flow."""

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field
from typing import Literal, cast

from starlette.responses import Response

import fastapi_mcp_router.streams as streams_module
from fastapi_mcp_router.auth import (
    _warn_if_tasks_anonymous,
)
from fastapi_mcp_router.exceptions import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    MCPError,
    _InputRequired,
)
from fastapi_mcp_router.protocol import (
    _is_wire_id,
    encode_request_state,
)
from fastapi_mcp_router.registry import (
    ToolDefinition,
)
from fastapi_mcp_router.runtime_base import (
    _MethodCall,
    _RuntimeBase,
)
from fastapi_mcp_router.session import (
    ToolContext,
    _build_log_notification,
    _build_progress_notification,
    _log_level_enabled,
    _normalise_log_level,
    _sampling_params,
)
from fastapi_mcp_router.stateless import (
    _MAX_REQUEST_STATE_CHARS,
    _META_CLIENT_CAPABILITIES,
    _META_LOG_LEVEL,
    _REQUEST_STATE_VERSION,
    _answers_from_request_state,
    _arguments_hash,
    _principal_hash,
    _request_hash,
)
from fastapi_mcp_router.streams import (
    _RequestStream,
)
from fastapi_mcp_router.tasks import (
    _TERMINAL_STATUSES,
    TASKS_EXTENSION,
    InMemoryTaskStore,
    TaskConfig,
    TaskRecord,
    TaskStatus,
    _create_task_result,
    _task_detail,
    _TaskSupervisor,
    _validate_input,
)
from fastapi_mcp_router.telemetry import log_tag

# Keep the router logger name: caplog tests and operators filter on it.
logger = logging.getLogger("fastapi_mcp_router.router")


_TASKS_NOTIFICATION_METHOD = "notifications/tasks"


def _require_wire_json(value: object) -> None:
    """Raise unless ``value`` encodes to strict JSON in UTF-8, as a JSON response renders it.

    Raises:
        TypeError: If it holds a value JSON cannot encode.
        ValueError: If it holds NaN, infinity, a circular reference, or a lone surrogate.
    """
    json.dumps(value, allow_nan=False, ensure_ascii=False).encode()


@dataclass
class _InputRound:
    """Answers available to, and input requests recorded by, one stateless handler run.

    Attributes:
        answers: Answers by key: those carried in requestState, overridden by inputResponses.
        consumed: Answers the handler actually asked for, each with the hash of the
            request it answered, carried into the next requestState.
        pending: Input requests the handler made that have no answer yet, by key.
        counts: Default-key counters per input-request method.
        expected: Request hash each answer was given for, by key; an answer whose
            current request hashes differently is treated as unanswered.
        asked: Request hash of each key asked so far in this run.
    """

    answers: dict[str, object]
    expected: dict[str, str] = field(default_factory=dict)
    asked: dict[str, str] = field(default_factory=dict)
    consumed: dict[str, object] = field(default_factory=dict)
    pending: dict[str, dict[str, object]] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def default_key(self, method: str) -> str:
        """Return the next default key ``"<method>#<n>"``, counting from 1 per method."""
        self.counts[method] = self.counts.get(method, 0) + 1
        return f"{method}#{self.counts[method]}"


@dataclass
class _TaskRun:
    """Escalation state of one stateless tools/call that may turn into a task.

    Attributes:
        supervisor: Task supervisor that owns the task created on escalation.
        owner: Caller identity the task is bound to.
        escalated: Set once the handler called ``ToolContext.start_task``.
        task_id: Identifier of the created task; None until the handler escalates.
        created: The record as created, kept to answer with when the store cannot be read back.
        start_lock: Serializes concurrent ``start_task`` calls so one task is created.
        runner: The asyncio task running the handler.
    """

    supervisor: _TaskSupervisor
    owner: str | None
    escalated: asyncio.Event = field(default_factory=asyncio.Event)
    task_id: str | None = None
    created: TaskRecord | None = None
    start_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    runner: asyncio.Task[dict[str, object]] | None = None


class _StatelessToolContext:
    """Builds the `ToolContext` of one stateless tools/call or prompts/get request.

    Progress and log are bound only when the call has an SSE stream (the
    client accepts text/event-stream) and the request carries what they
    need: a progressToken for progress, a logLevel for log. Both emit onto
    this POST's own stream. Sampling, elicitation, and roots listing never
    send a server-to-client request: they raise -32021 when the client did
    not declare the capability. Otherwise they return the answer found in
    ``input_round`` (after validating it) or record the request there and
    raise the internal input-required signal.
    """

    def __init__(
        self,
        params: dict,
        stream: _RequestStream | None,
        tool_name: str,
        input_round: _InputRound,
        task_run: _TaskRun | None,
        shutdown_event: asyncio.Event,
    ) -> None:
        """Capture what the bound callbacks need.

        Args:
            params: Validated request params, including _meta.
            stream: This POST's SSE stream, or None for JSON-only clients.
            tool_name: Tool or prompt name, used as the default log logger name.
            input_round: Answers available to this run; receives the recorded requests.
            task_run: Escalation state when the call may become a task, else None.
            shutdown_event: Event signalling server shutdown.
        """
        self.meta = cast(dict[str, object], params["_meta"])
        self.client_caps = cast(dict[str, object], self.meta[_META_CLIENT_CAPABILITIES])
        self.stream = stream
        self.tool_name = tool_name
        self.input_round = input_round
        self.task_run = task_run
        self.shutdown_event = shutdown_event

    def build(self) -> tuple[ToolContext, Callable[[int, int, str | None], Awaitable[None]] | None]:
        """Bind the ToolContext.

        Returns:
            The bound ToolContext and the progress callable also injected into
            ProgressCallback parameters (None when progress is unbound).
        """
        progress_cb = self._progress_callback()
        context = ToolContext(
            progress=progress_cb,
            log=self._log_callback(),
            sample=self.sample,
            elicit=self.elicit,
            elicit_url=self.elicit_url,
            list_roots=self.list_roots,
            start_task=self._start_task_callback(),
        )
        return context, progress_cb

    async def _emit(self, message: dict) -> None:
        """Send a notification on the POST stream unless the call already became a task."""
        if self.task_run is not None and self.task_run.task_id is not None:
            return
        if self.stream is not None and not await self.stream.send(message, timeout=streams_module._STREAM_SEND_TIMEOUT):
            logger.warning("Stream closed or full; dropped %s for tools/call %.80r", message["method"], self.tool_name)

    def _progress_callback(self) -> Callable[[int, int, str | None], Awaitable[None]] | None:
        """Return the progress callable, or None without a stream or a valid progressToken."""
        raw_token = self.meta.get("progressToken")
        if self.stream is None or not _is_wire_id(raw_token):
            return None
        token = cast("str | int", raw_token)

        async def progress(current: int, total: int, message: str | None = None) -> None:
            await self._emit(_build_progress_notification(token, current, total, message))

        return progress

    def _log_callback(self) -> Callable[[str, object, str | None], Awaitable[None]] | None:
        """Return the log callable, or None without a stream or a _meta log level."""
        if self.stream is None or _META_LOG_LEVEL not in self.meta:
            return None
        min_level = _normalise_log_level(self.meta[_META_LOG_LEVEL])

        async def log(level: str, data: object, logger_name: str | None) -> None:
            if _log_level_enabled(level, min_level):
                await self._emit(_build_log_notification(level, logger_name or self.tool_name, data))

        return log

    def _start_task_callback(self) -> Callable[[], Awaitable[None]] | None:
        """Return ``start_task`` when the call may escalate into a task, else None."""
        run = self.task_run
        if run is None:
            return None

        async def start_task() -> None:
            async with run.start_lock:
                if run.task_id is not None:
                    return
                if self.shutdown_event.is_set():
                    raise MCPError(code=INTERNAL_ERROR, message="Server is shutting down")
                created = await run.supervisor.start(run.owner, cast(asyncio.Task[dict[str, object]], run.runner))
                run.created = created
                run.task_id = created.task_id
                run.escalated.set()

        return start_task

    def _check_capability(self, capability: str, mode: Literal["form", "url"] | None) -> None:
        """Raise -32021 when the client did not declare the capability (or elicitation mode).

        Args:
            capability: Client capability name.
            mode: Elicitation mode that must be declared, or None.

        Raises:
            MCPError: With the required capabilities in its data.
        """
        if capability not in self.client_caps:
            required: dict[str, object] = {capability: {mode: {}} if mode == "url" else {}}
            raise MCPError(
                code=MISSING_REQUIRED_CLIENT_CAPABILITY,
                message=f"Client did not declare the {capability} capability",
                data={"requiredCapabilities": required},
            )
        declared = self.client_caps[capability]
        if mode is not None and isinstance(declared, dict):
            has_form, has_url = "form" in declared, "url" in declared
            allowed = has_url if mode == "url" else (has_form or not has_url)
            if not allowed:
                raise MCPError(
                    code=MISSING_REQUIRED_CLIENT_CAPABILITY,
                    message=f"Client did not declare the {capability}.{mode} capability",
                    data={"requiredCapabilities": {capability: {mode: {}}}},
                )
        elif mode == "url":
            raise MCPError(
                code=MISSING_REQUIRED_CLIENT_CAPABILITY,
                message=f"Client did not declare the {capability}.url capability",
                data={"requiredCapabilities": {capability: {"url": {}}}},
            )

    async def _answer_or_signal(
        self,
        capability: str,
        method: str,
        key: str | None,
        request_params: dict[str, object],
        *,
        mode: Literal["form", "url"] | None = None,
    ) -> dict[str, object]:
        """Return the answer to an input request, or signal that the client must supply one.

        Args:
            capability: Client capability the request needs.
            method: Server-to-client method the request stands for.
            key: Caller-chosen retry key, or None for the next default key.
            request_params: Params of the request.
            mode: Elicitation mode, or None.

        Returns:
            The validated answer.

        Raises:
            MCPError: When the capability is not declared or a key is reused for a different request.
            TypeError: When the call became a task and the request holds a value JSON cannot encode.
            ValueError: As TypeError, for NaN, infinity, a circular reference, or a lone surrogate.
            _InputRequired: When no answer is available yet.
        """
        self._check_capability(capability, mode)
        resolved = key if key is not None else self.input_round.default_key(method)
        run = self.task_run
        if run is not None and run.task_id is not None:
            input_request: dict[str, object] = {"method": method, "params": request_params}
            # Raised in the tool: a stored request that cannot be encoded would break every tasks/get.
            _require_wire_json(input_request)
            answer = await run.supervisor.await_input(run.task_id, resolved, input_request)
            return cast(dict[str, object], answer)
        return self._answer_from_round(resolved, method, request_params)

    def _answer_from_round(self, resolved: str, method: str, request_params: dict[str, object]) -> dict[str, object]:
        """Look up an answer in the input round, or record the request as pending.

        Args:
            resolved: The request key.
            method: Server-to-client method the request stands for.
            request_params: Params of the request.

        Returns:
            The validated answer.

        Raises:
            MCPError: When the key was used for two different requests.
            _InputRequired: When no matching answer is available.
        """
        input_round = self.input_round
        request_hash = _request_hash(method, request_params)
        if input_round.asked.setdefault(resolved, request_hash) != request_hash:
            raise MCPError(
                code=INVALID_PARAMS,
                message=f"Input request key {resolved!r} was used for two different requests",
            )
        if resolved in input_round.answers and input_round.expected.get(resolved, request_hash) == request_hash:
            answer = input_round.answers[resolved]
            validated = _validate_input({"method": method, "params": request_params}, answer)
            input_round.consumed[resolved] = {"hash": request_hash, "answer": answer}
            return cast(dict[str, object], validated)
        input_round.pending[resolved] = {"method": method, "params": request_params}
        raise _InputRequired

    async def sample(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        system_prompt: str | None = None,
        temperature: float | None = None,
        stop_sequences: list[str] | None = None,
        model_preferences: dict | None = None,
        key: str | None = None,
    ) -> dict:
        """Ask the client for a sampling completion (``ToolContext.sample``)."""
        request_params = _sampling_params(
            messages,
            model_preferences=model_preferences,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stop_sequences=stop_sequences,
        )
        return await self._answer_or_signal("sampling", "sampling/createMessage", key, request_params)

    async def elicit(self, message: str, requested_schema: dict, *, key: str | None = None) -> dict:
        """Ask the client for form input (``ToolContext.elicit``)."""
        request_params: dict[str, object] = {"message": message, "requestedSchema": requested_schema}
        return await self._answer_or_signal("elicitation", "elicitation/create", key, request_params, mode="form")

    async def elicit_url(self, message: str, url: str, *, key: str | None = None) -> dict:
        """Ask the client to visit a URL (``ToolContext.elicit_url``)."""
        request_params: dict[str, object] = {"mode": "url", "url": url, "message": message}
        return await self._answer_or_signal("elicitation", "elicitation/create", key, request_params, mode="url")

    async def list_roots(self, *, key: str | None = None) -> dict:
        """Ask the client for its roots (``ToolContext.list_roots``)."""
        return await self._answer_or_signal("roots", "roots/list", key, {})


class _TasksRuntime(_RuntimeBase):
    """Task supervision and stateless escalation of tools/call into a task."""

    def _init_tasks(self, tasks: TaskConfig | None) -> None:
        """Create the task supervisor when ``tasks`` is given.

        Args:
            tasks: Tasks settings; None leaves tasks disabled.
        """
        # Per-stream task notification feeds, keyed by task id. In-process only: each stream feeds on this
        # router's own writes and on remote cancels and answers its task watcher observes.
        self.task_feeds = {}
        self._task_supervisor = (
            _TaskSupervisor(
                tasks.store if tasks.store is not None else InMemoryTaskStore(),
                max_tasks_per_caller=tasks.max_tasks_per_caller,
                shutdown_event=self.shutdown_event,
                on_change=self._on_task_change,
            )
            if tasks is not None
            else None
        )

    def _task_notification(self, record: TaskRecord) -> dict | None:
        """Build the notifications/tasks message for a record, or None when it is not strict JSON."""
        params = {key: value for key, value in _task_detail(record).items() if key != "resultType"}
        message = {"jsonrpc": "2.0", "method": _TASKS_NOTIFICATION_METHOD, "params": params}
        try:
            json.dumps(message, allow_nan=False)
        except (TypeError, ValueError):
            logger.error("Task %s notification is not serializable; skipping", log_tag(record.task_id))
            return None
        return message

    def _push_to_feed(self, feed: list[dict], message: dict, task_id: str) -> None:
        # A terminal status must never be lost: a full feed sheds its oldest non-terminal message instead.
        if len(feed) >= streams_module._QUEUE_MAX:
            victim = next(
                (i for i, queued in enumerate(feed) if queued["params"]["status"] not in _TERMINAL_STATUSES), None
            )
            if victim is None and message["params"]["status"] not in _TERMINAL_STATUSES:
                logger.warning("Task notification feed full for task %s; dropping notification", log_tag(task_id))
                return
            if victim is not None:
                logger.warning("Task notification feed full for task %s; dropping oldest update", log_tag(task_id))
                del feed[victim]
        feed.append(message)

    def _on_task_change(self, record: TaskRecord) -> None:
        # Runs synchronously inside the supervisor after a successful store write; it must never raise.
        try:
            feeds = self.task_feeds.get(record.task_id)
            if not feeds:
                return
            message = self._task_notification(record)
            if message is None:
                return
            for feed in feeds:
                self._push_to_feed(feed, message, record.task_id)
        except Exception:
            logger.exception("Failed to queue task notification for task %s", log_tag(record.task_id))

    def _build_stateless_tool_context(
        self,
        params: dict,
        stream: _RequestStream | None,
        tool_name: str,
        input_round: _InputRound,
        task_run: _TaskRun | None = None,
    ) -> tuple[ToolContext, object | None]:
        """Bind a ToolContext to one stateless tools/call or prompts/get request.

        Progress and log are bound only when the call has an SSE stream (the
        client accepts text/event-stream) and the request carries what they
        need: a progressToken for progress, a logLevel for log. Both emit onto
        this POST's own stream. Sampling, elicitation, and roots listing never
        send a server-to-client request: they raise -32021 when the client did
        not declare the capability. Otherwise they return the answer found in
        ``input_round`` (after validating it) or record the request there and
        raise the internal input-required signal.

        Args:
            params: Validated tools/call params, including _meta.
            stream: This POST's SSE stream, or None for JSON-only clients.
            tool_name: Tool or prompt name, used as the default log logger name.
            input_round: Answers available to this run; receives the recorded requests.
            task_run: Escalation state when the call may become a task, else None.
                ``ToolContext.start_task`` is bound only then. After escalation,
                input requests park the task in input_required instead of
                returning an input-required result, and progress and log do nothing.

        Returns:
            The bound ToolContext and the progress callable also injected into
            ProgressCallback parameters (None when progress is unbound).
        """
        return _StatelessToolContext(params, stream, tool_name, input_round, task_run, self.shutdown_event).build()

    async def _run_task_handler(
        self, task_run: _TaskRun, handler_call: Callable[[], Awaitable[dict[str, object]]]
    ) -> dict[str, object]:
        """Run the handler and, once it escalated into a task, write the task's terminal state.

        The terminal write happens inside the runner, before it finishes, so a finished runner
        always means a terminal record (or an earlier terminal write won). Before escalation
        the handler's outcome passes straight through; afterwards no exception is left on the
        runner, because the task record is where the outcome goes.
        """
        try:
            result = await handler_call()
        except asyncio.CancelledError:
            if task_run.task_id is not None:
                await self._finish_task_guarded(task_run, "cancelled")
            raise
        except Exception as e:
            if task_run.task_id is None:
                raise
            await self._fail_task(task_run, e)
            return {}
        if task_run.task_id is None:
            return result
        stamped = self._stamp_stateless_result("tools/call", result)
        if not await self._finish_task_guarded(task_run, "completed", result=stamped):
            await self._finish_task_guarded(
                task_run, "failed", error={"code": INTERNAL_ERROR, "message": "Internal error"}
            )
        return {}

    async def _fail_task(self, task_run: _TaskRun, exc: Exception) -> None:
        """Write the failed state for a task whose handler raised.

        Args:
            task_run: Escalation state of the task; its task_id is set.
            exc: What the handler raised; an MCPError is reported as is, except that a message
                or data that is not strict JSON is replaced by "Internal error" or dropped, and
                anything else is an internal error.
        """
        error: dict[str, object]
        if isinstance(exc, MCPError):
            error = {"code": exc.code, "message": exc.message}
            try:
                _require_wire_json(error)
            except Exception as e:
                logger.error(
                    "Task %s MCPError message replaced: %s", log_tag(cast(str, task_run.task_id)), type(e).__name__
                )
                error["message"] = "Internal error"
            if exc.data is not None:
                # Data the store or the response cannot encode would hide the failure from the client.
                try:
                    _require_wire_json(exc.data)
                except Exception as e:
                    logger.error(
                        "Task %s MCPError data dropped: %s", log_tag(cast(str, task_run.task_id)), type(e).__name__
                    )
                else:
                    error["data"] = exc.data
        else:
            logger.error(
                "Task %s handler failed: %s",
                log_tag(cast(str, task_run.task_id)),
                type(exc).__name__,
                exc_info=exc,
            )
            error = {"code": INTERNAL_ERROR, "message": "Internal error"}
        await self._finish_task_guarded(task_run, "failed", error=error)

    async def _finish_task_guarded(
        self,
        task_run: _TaskRun,
        status: TaskStatus,
        *,
        result: dict[str, object] | None = None,
        error: dict[str, object] | None = None,
    ) -> bool:
        """Write the terminal state; a store error is logged, never left on the runner.

        The write runs on the runner itself and is not shielded: a second cancellation
        during it abandons the write, and the shutdown or expiry watcher, which runs its own
        terminal write, then records the cancellation.

        Args:
            task_run: Escalation state of the task; its task_id is set.
            status: Terminal status to write.
            result: Result to store with a completed status.
            error: Error to store with a failed status.

        Returns:
            True when the write succeeded.
        """
        try:
            await task_run.supervisor.finish(cast(str, task_run.task_id), status, result=result, error=error)
        except Exception as e:
            logger.error(
                "Task %s terminal write (%s) failed: %s",
                log_tag(cast(str, task_run.task_id)),
                status,
                type(e).__name__,
                exc_info=e,
            )
            return False
        return True

    async def _run_escalatable(
        self, task_run: _TaskRun, handler_call: Callable[[], Awaitable[dict[str, object]]]
    ) -> dict[str, object]:
        """Run a handler in its own task until it finishes or escalates into a task.

        Cancelling the caller before escalation cancels the handler. After
        escalation the handler is detached: it is held in ``_running_calls``
        and by the supervisor, and its runner writes the task's terminal state.

        Args:
            task_run: Escalation state shared with the bound ToolContext.
            handler_call: Starts the handler coroutine to run.

        Returns:
            The handler's result, or the CreateTaskResult after escalation.

        Raises:
            Exception: Whatever the handler raised, when it finished before escalating.
        """
        runner = asyncio.ensure_future(self._run_task_handler(task_run, handler_call))
        task_run.runner = runner
        self._hold_task(runner)
        escalated = asyncio.ensure_future(task_run.escalated.wait())
        try:
            await asyncio.wait({runner, escalated}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # An already-escalated handler is detached and must survive the caller.
            if task_run.task_id is None:
                runner.cancel()
            raise
        finally:
            escalated.cancel()
        if task_run.task_id is None:
            return runner.result()
        record = cast(TaskRecord, task_run.created)
        try:
            record = await task_run.supervisor.get(task_run.task_id, task_run.owner)
        except Exception as e:
            logger.warning(
                "Task %s not readable after creation (%s); answering with the created record",
                log_tag(task_run.task_id),
                type(e).__name__,
            )
        # The handler may already have parked on input; the pinned wire shape is "working".
        return {**_create_task_result(record), "status": "working"}

    async def _run_with_input_requests(
        self,
        method: str,
        params: dict,
        caller: str | None,
        stream: _RequestStream | None,
        handler: Callable[[ToolContext, object | None], Awaitable[dict[str, object]]],
        task_run: _TaskRun | None = None,
    ) -> dict[str, object]:
        """Run a stateless tools/call or prompts/get handler, turning missing client input into a result.

        Validates the inputResponses and requestState params, verifies the state
        token's signature, binding and age, binds a ToolContext carrying the
        answers, and runs the handler. When the handler asks for input that has no
        answer yet it is stopped, and an ``input_required`` result is returned with
        the requests it made and a freshly signed requestState holding only the
        answers it consumed. An answer applies only to the request (method and
        params) it was given for; a changed question is asked again. An
        ``input_required`` result is also returned when the handler returns
        normally but swallowed the internal signal. The retry re-runs the handler from the start.

        Args:
            method: ``tools/call`` or ``prompts/get``.
            params: Validated request params, including ``_meta``.
            caller: Identity from ``_caller_identity``, or None for anonymous.
            stream: This POST's SSE stream, or None.
            handler: Runs the tool or prompt with the bound context and the
                progress callable, returning the result dict.
            task_run: Escalation state for a tools/call that may become a task, else None.
                With it the handler runs in its own asyncio task; if it calls
                ``ToolContext.start_task`` the CreateTaskResult is returned and the
                handler keeps running detached, with no requestState from then on.

        Returns:
            The handler's result, the CreateTaskResult, or the ``input_required`` result.

        Raises:
            MCPError: -32602 for bad inputResponses, requestState, a consumed
                answer that fails validation, or one key asked with two different
                requests; -32603 when the new requestState would be oversized; -32021 when a needed client
                capability was not declared; whatever the handler raises.
        """
        input_round, name, arguments = self._input_round_from_params(method, params, caller)
        context, progress = self._build_stateless_tool_context(params, stream, name, input_round, task_run)
        try:
            if task_run is None:
                result = await handler(context, progress)
            else:
                result = await self._run_escalatable(task_run, lambda: handler(context, progress))
        except _InputRequired:
            pass
        else:
            # A handler that swallowed the signal (e.g. gather(return_exceptions=True))
            # still leaves its requests pending; they must reach the client.
            # A task already created must be reported to the client, or it is orphaned.
            if not input_round.pending or (task_run is not None and task_run.task_id is not None):
                return result
        return self._input_required_result(method, name, arguments, caller, input_round)

    def _input_round_from_params(
        self, method: str, params: dict, caller: str | None
    ) -> tuple[_InputRound, str, object]:
        """Validate inputResponses and requestState and build the answers a handler run starts with.

        Args:
            method: ``tools/call`` or ``prompts/get``.
            params: Validated request params, including ``_meta``.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            The input round, the tool or prompt name, and the raw arguments.

        Raises:
            MCPError: -32602 for bad inputResponses or requestState.
        """
        input_responses = params.get("inputResponses", {})
        if not isinstance(input_responses, dict):
            raise MCPError(code=INVALID_PARAMS, message="Invalid params: inputResponses must be an object")
        state = params.get("requestState")
        if "requestState" in params and not isinstance(state, str):
            raise MCPError(code=INVALID_PARAMS, message="Invalid params: requestState must be a string")
        name = str(params.get("name", ""))
        arguments = params.get("arguments")

        answers: dict[str, object] = {}
        expected: dict[str, str] = {}
        issued_pending: dict[str, str] = {}
        if isinstance(state, str):
            carried, issued_pending = _answers_from_request_state(
                state, self.state_secret, method, name, arguments, caller, self.stateless.request_state_ttl_seconds
            )
            for carried_key, entry in carried.items():
                answers[carried_key] = entry["answer"]
                expected[carried_key] = cast(str, entry["hash"])
        answers.update(input_responses)
        expected.update({k: h for k, h in issued_pending.items() if k in input_responses})
        return _InputRound(answers=answers, expected=expected), name, arguments

    def _input_required_result(
        self, method: str, name: str, arguments: object, caller: str | None, input_round: _InputRound
    ) -> dict[str, object]:
        """Build the ``input_required`` result carrying a freshly signed requestState.

        Args:
            method: ``tools/call`` or ``prompts/get``.
            name: Tool or prompt name.
            arguments: Raw arguments of the request.
            caller: Identity from ``_caller_identity``, or None for anonymous.
            input_round: The finished round; its pending requests and consumed answers go into the result.

        Returns:
            The ``input_required`` result.

        Raises:
            MCPError: -32603 when the new requestState would be oversized.
        """
        if self._secret_warning_pending:
            self._secret_warning_pending = False
            logger.warning(
                "Issuing requestState signed with a random per-process secret; "
                "set request_state_secret so retries succeed across workers and restarts"
            )
        new_state = encode_request_state(
            {
                "version": _REQUEST_STATE_VERSION,
                "method": method,
                "name": name,
                "argumentsHash": _arguments_hash(arguments),
                "principalHash": _principal_hash(caller, self.state_secret),
                "issuedAt": int(time.time()),
                "answers": input_round.consumed,
                "pending": {k: input_round.asked[k] for k in input_round.pending},
            },
            self.state_secret,
        )
        if len(new_state) > _MAX_REQUEST_STATE_CHARS:
            raise MCPError(code=INTERNAL_ERROR, message="requestState would exceed the maximum size")
        return {"resultType": "input_required", "inputRequests": input_round.pending, "requestState": new_state}

    def _client_declares_tasks(self, params: dict) -> bool:
        """Whether the request's _meta clientCapabilities declare the tasks extension."""
        client_extensions = params["_meta"][_META_CLIENT_CAPABILITIES].get("extensions")
        return isinstance(client_extensions, dict) and TASKS_EXTENSION in client_extensions

    def _require_tasks_declared(self, params: dict) -> None:
        """Raise -32021 unless the client declared the tasks extension."""
        if not self._client_declares_tasks(params):
            raise MCPError(
                code=MISSING_REQUIRED_CLIENT_CAPABILITY,
                message=f"Client did not declare the {TASKS_EXTENSION} extension",
                data={"requiredCapabilities": {"extensions": {TASKS_EXTENSION: {}}}},
            )

    async def _handle_task_method(
        self, supervisor: _TaskSupervisor, method: str, params: dict, caller: str | None
    ) -> dict:
        """Serve tasks/get, tasks/update, or tasks/cancel for a stateless request.

        Checks run in order: the client declared the tasks extension, params are
        well formed, then the supervisor call.

        Args:
            supervisor: Task supervisor of this router.
            method: One of the tasks/* method names.
            params: Parsed params dict, including ``_meta``.
            caller: Identity from ``_caller_identity``; tasks are bound to it.

        Returns:
            The task detail for tasks/get, otherwise an empty result for the caller to stamp.

        Raises:
            MCPError: -32021 when the client did not declare the extension; -32602 for
                bad params or an unknown, expired, or foreign task.
        """
        self._require_tasks_declared(params)
        task_id = params.get("taskId")
        if not isinstance(task_id, str) or not task_id:
            raise MCPError(code=INVALID_PARAMS, message="Invalid params: taskId must be a non-empty string")
        if method == "tasks/get":
            return _task_detail(await supervisor.get(task_id, caller))
        if method == "tasks/cancel":
            await supervisor.cancel(task_id, caller)
            return {}
        input_responses = params.get("inputResponses")
        if not isinstance(input_responses, dict):
            raise MCPError(code=INVALID_PARAMS, message="Invalid params: inputResponses must be an object")
        await supervisor.answer(task_id, caller, input_responses)
        return {}

    async def _handle_task_call(self, call: _MethodCall) -> dict | Response:
        """Serve tasks/get, tasks/update, or tasks/cancel (routed only when tasks are enabled)."""
        return await self._handle_task_method(
            cast(_TaskSupervisor, self._task_supervisor), cast(str, call.method), call.params, call.caller
        )

    def _task_run_for(
        self,
        call: _MethodCall,
        tool_name: object,
        called_tool: ToolDefinition | None,
        excluded: Collection[str] | None,
    ) -> _TaskRun | None:
        """Return the escalation state when the tool may become a task for this call, else None.

        Args:
            call: The routed call.
            tool_name: Tool name from the params.
            called_tool: The registered tool, or None.
            excluded: Tool names ``tool_filter`` hid for this request.

        Returns:
            A `_TaskRun`, or None when tasks are off, the tool is unknown or hidden, forbids tasks,
            or the client did not declare the tasks extension.

        Raises:
            MCPError: -32021 when the tool requires tasks and the client did not declare them.
        """
        if self._task_supervisor is None or called_tool is None or tool_name in (excluded or ()):
            return None
        if called_tool.task_support == "required":
            self._require_tasks_declared(call.params)
        if called_tool.task_support == "forbidden" or not self._client_declares_tasks(call.params):
            return None
        _warn_if_tasks_anonymous(call.caller)
        return _TaskRun(supervisor=self._task_supervisor, owner=call.caller)
