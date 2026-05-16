"""CLI interface for the Customer Service Data Analyst Agent."""

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent import build_graph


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


def main() -> None:
    """Run the interactive agent CLI."""
    load_dotenv()
    graph = build_graph()

    print("Customer Service Data Analyst Agent")
    print("Type 'quit' or 'exit' to stop.\n")

    messages: list = []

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

        messages.append(HumanMessage(content=user_input))

        result = graph.invoke({"messages": messages})

        new_messages = result["messages"][len(messages) :]

        if result.get("route_reasoning"):
            print(f"  🧭 Router: {result['query_type']} — {result['route_reasoning']}")

        for msg in new_messages:
            print_step(msg)

        messages = result["messages"]

        final = messages[-1]
        if isinstance(final, AIMessage) and final.content:
            print(f"\nAgent: {final.content}\n")


if __name__ == "__main__":
    main()
