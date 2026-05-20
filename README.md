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

## Project Structure

```
├── main.py                 # Entrypoint
├── langgraph.json          # LangGraph Studio config
├── src/agent/
│   ├── __init__.py
│   ├── graph.py            # Graph definition (Nebius via ChatOpenAI)
│   ├── profile.py          # Persistent user profile store
│   └── state.py            # AgentState (Pydantic)
```

# Nebius-Customer-Service-Data-Analyst-Agent
