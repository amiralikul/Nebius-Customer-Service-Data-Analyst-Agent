"""CLI interface for the Customer Service Data Analyst Agent."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from src.agent import build_graph

CHECKPOINT_PATH = Path(".agent_state") / "checkpoints.sqlite"


def print_step(msg) -> None:
    """Print a reasoning step (tool call or observation)."""
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        for tc in msg.tool_calls:
            args = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items()) if tc["args"] else ""
            print(f"  🔧 Tool call: {tc['name']}({args})")
    elif isinstance(msg, ToolMessage):
        content = msg.content
        if len(content) > 500:
            content = content[:500] + "..."
        print(f"  📋 Result: {content}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run the Customer Service Data Analyst Agent.")
    parser.add_argument(
        "--session",
        default="default",
        help="Session ID used to resume persisted conversation memory.",
    )
    return parser.parse_args()


def _new_messages_for_turn(messages: list, user_input: str) -> list:
    """Return messages produced after the latest matching user message."""
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        if isinstance(msg, HumanMessage) and msg.content == user_input:
            return messages[index + 1 :]
    return messages


def main() -> None:
    """Run the interactive agent CLI."""
    args = parse_args()
    load_dotenv()
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Customer Service Data Analyst Agent")
    print(f"Session: {args.session}")
    print("Type 'quit' or 'exit' to stop.\n")

    with SqliteSaver.from_conn_string(str(CHECKPOINT_PATH)) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": args.session}}

        while True:
            try:
                user_input = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit"):
                print("Goodbye!")
                break

            result = graph.invoke(
                {
                    "messages": [HumanMessage(content=user_input)],
                    "session_id": args.session,
                },
                config=config,
            )

            new_messages = _new_messages_for_turn(result["messages"], user_input)

            if result.get("route_reasoning") and not result.get("profile_handled"):
                print(f"  🧭 Router: {result['query_type']} — {result['route_reasoning']}")

            for msg in new_messages:
                print_step(msg)

            final = result["messages"][-1]
            if isinstance(final, AIMessage) and final.content:
                print(f"\nAgent: {final.content}\n")


if __name__ == "__main__":
    main()
