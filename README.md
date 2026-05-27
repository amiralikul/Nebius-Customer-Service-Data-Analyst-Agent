# Assignment 3 — Customer Service Agent

LangGraph-based customer service agent powered by Nebius AI Studio.

## Setup

```bash
uv sync
cp .env.example .env
# Set NEBIUS_API_KEY in .env
```

## Run

```bash
uv run main.py --session my_session
```

The `--session` value persists conversation memory across turns and restarts. Checkpoints are
stored in `.agent_state/checkpoints.sqlite`, and distilled user profile facts are stored in
`.agent_state/profiles/`.

Examples:

```text
You: Show me 3 examples from the REFUND category
You: Show me 3 more
You: My name is Amir and I prefer refund analysis.
You: What do you remember about me?
```

## Memory

- Conversation memory uses LangGraph checkpoints through `langgraph-checkpoint-sqlite`.
- Each CLI `--session` maps to a LangGraph `thread_id`.
- User profile memory is stored separately from message history as distilled JSON facts.

## LangGraph Studio

Interactive graph visualizer with hot-reload:

```bash
uv run langgraph dev
```

## MCP Server

Start the MCP server over stdio:

```bash
uv run python -m src.agent.mcp_server
```

For an HTTP client or the MCP Inspector, start the server with streamable HTTP:

```bash
uv run python -m src.agent.mcp_server --transport streamable-http
```

Then connect the client to:

```text
http://localhost:8000/mcp
```

The server exposes these dataset tools:

- `list_categories`
- `list_intents`
- `count_rows`
- `get_examples`
- `get_distribution`

Example client configuration for stdio-based MCP clients:

```json
{
  "mcpServers": {
    "customer-service-data": {
      "command": "uv",
      "args": ["run", "python", "-m", "src.agent.mcp_server"],
      "cwd": "/Users/amir/projects/personal/nebius/assignment_3_customer_service"
    }
  }
}
```

Example tool call to test after connecting:

```text
Tool: count_rows
Arguments: {"intent": "get_refund"}
Expected result: Row count (intent=get_refund): 997
```

## Project Structure

```
├── main.py                 # Entrypoint
├── langgraph.json          # LangGraph Studio config
├── src/agent/
│   ├── __init__.py
│   ├── graph.py            # Graph definition (Nebius via ChatOpenAI)
│   ├── mcp_server.py       # FastMCP server exposing dataset tools
│   ├── profile.py          # Persistent user profile store
│   └── state.py            # AgentState (Pydantic)
```

# Nebius-Customer-Service-Data-Analyst-Agent
