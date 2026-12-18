# Examples

| File | Shows | Protocol |
|------|-------|----------|
| [`server.py`](server.py) | Tools, resources, prompts, sessions, progress | `2025-06-18` (stateful) |
| [`stateless_input.py`](stateless_input.py) | Asking the user for input with `ctx.elicit()` | `2026-07-28` (stateless) |
| [`tasks.py`](tasks.py) | A long-running tool as a task, polled with `tasks/get` | `2026-07-28` (stateless) |

`tests/test_examples.py` runs each example on every test run.

## server.py

Minimal FastAPI app that registers tools, resources, and prompts via `MCPRouter`. Use it to validate the library with MCP Inspector or `curl`.

### What the server registers

| Type     | Name           | Description                              |
|----------|----------------|------------------------------------------|
| Tool     | `echo`         | Returns the input message                |
| Tool     | `countdown`    | Counts down N seconds with progress      |
| Resource | `time://now`   | Current UTC timestamp                    |
| Resource | `config://{key}` | Demo config lookup (debug, version, region) |
| Prompt   | `code_review`  | Code review prompt (language + optional style) |

### Start the server

```bash
source .venv/bin/activate
uvicorn examples.server:app --reload
```

The MCP endpoint is at `http://localhost:8000/mcp`.

### Connect MCP Inspector

```bash
npx @modelcontextprotocol/inspector
```

In the Inspector UI:

1. Set transport to **Streamable HTTP**
2. Set URL to `http://localhost:8000/mcp`
3. Click **Connect**

### CLI validation

Initialize a session (`-i` prints the response headers):

```bash
curl -si -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2025-06-18" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
      "protocolVersion": "2025-06-18",
      "capabilities": {},
      "clientInfo": {"name": "curl", "version": "1.0"}
    }
  }'
```

Save the `Mcp-Session-Id` header from the response, then use it for subsequent requests:

```bash
SESSION="<paste session id here>"

# List tools
curl -s -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2025-06-18" \
  -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'

# Call echo tool
curl -s -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2025-06-18" \
  -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"echo","arguments":{"message":"hello"}}}'

# List resources
curl -s -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2025-06-18" \
  -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","id":4,"method":"resources/list","params":{}}'

# Read a resource
curl -s -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2025-06-18" \
  -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"time://now"}}'

# List prompts
curl -s -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2025-06-18" \
  -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","id":6,"method":"prompts/list","params":{}}'

# Get a prompt
curl -s -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2025-06-18" \
  -H "Mcp-Session-Id: $SESSION" \
  -d '{"jsonrpc":"2.0","id":7,"method":"prompts/get","params":{"name":"code_review","arguments":{"language":"python"}}}'
```

## stateless_input.py

The `greet` tool asks for a name with `ctx.elicit()`. On `2026-07-28` there is no session, so the first call returns `input_required` and the client retries with the answer. See [Asking the client for input](../docs/tool-context.md#asking-the-client-for-input-2026-07-28).

```bash
uvicorn examples.stateless_input:app --reload
```

Set `MCP_REQUEST_STATE_SECRET` (32 bytes or more) before you run more than one worker.

Call the tool. The response carries `inputRequests.user_name` and a `requestState`:

```bash
curl -s -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2026-07-28" \
  -H "Mcp-Method: tools/call" \
  -H "Mcp-Name: greet" \
  -H "X-API-Key: demo" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"greet","arguments":{},
       "_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientCapabilities":{"elicitation":{}}}}}'
```

Retry with the answer and the echoed `requestState`. The result is `Hello, Ada!`:

```bash
STATE="<paste requestState here>"

curl -s -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2026-07-28" \
  -H "Mcp-Method: tools/call" \
  -H "Mcp-Name: greet" \
  -H "X-API-Key: demo" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"greet","arguments":{},
       "inputResponses":{"user_name":{"action":"accept","content":{"name":"Ada"}}},
       "requestState":"'"$STATE"'",
       "_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientCapabilities":{"elicitation":{}}}}}'
```

## tasks.py

`build_report` calls `ctx.start_task()`, so `tools/call` returns a `taskId` at once and the work continues in the background. See [Tasks](../docs/tasks.md).

```bash
uvicorn examples.tasks:app --reload
```

Tasks live in process memory, so run one worker. Start a task:

```bash
curl -s -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2026-07-28" \
  -H "Mcp-Method: tools/call" \
  -H "Mcp-Name: build_report" \
  -H "X-API-Key: demo" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"build_report","arguments":{"topic":"Q3"},
       "_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientCapabilities":{"extensions":{"io.modelcontextprotocol/tasks":{}}}}}}'
```

Poll it with the same `X-API-Key`, because tasks are bound to the caller. The status turns `completed` after 2 s:

```bash
TASK="<paste taskId here>"

curl -s -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2026-07-28" \
  -H "Mcp-Method: tasks/get" \
  -H "Mcp-Name: $TASK" \
  -H "X-API-Key: demo" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tasks/get","params":{"taskId":"'"$TASK"'",
       "_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientCapabilities":{"extensions":{"io.modelcontextprotocol/tasks":{}}}}}}'
```
