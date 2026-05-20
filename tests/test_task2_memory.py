from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver


def test_graph_restores_conversation_history_by_session(monkeypatch, tmp_path):
    from src.agent import graph as graph_module
    from src.agent.router import QueryType, RouteDecision

    class FakeRouter:
        def __call__(self, query: str) -> RouteDecision:
            return RouteDecision(query_type=QueryType.STRUCTURED, reasoning="dataset query")

    class EchoHistoryAgent:
        def invoke(self, state, config=None):
            human_messages = [msg.content for msg in state["messages"] if isinstance(msg, HumanMessage)]
            return {
                "messages": [
                    *state["messages"],
                    AIMessage(content=f"human_count={len(human_messages)}"),
                ]
            }

    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    monkeypatch.setattr(graph_module, "create_router", lambda llm: FakeRouter())
    monkeypatch.setattr(graph_module, "create_agent", lambda *args, **kwargs: EchoHistoryAgent())

    db_path = tmp_path / "checkpoints.sqlite"
    config = {"configurable": {"thread_id": "session-a"}}

    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = graph_module.build_graph(checkpointer=checkpointer)
        first = graph.invoke({"messages": [HumanMessage(content="first")]}, config=config)
        assert first["messages"][-1].content == "human_count=1"

    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = graph_module.build_graph(checkpointer=checkpointer)
        second = graph.invoke({"messages": [HumanMessage(content="second")]}, config=config)

    assert second["messages"][-1].content == "human_count=2"


def test_profile_persists_and_answers_memory_question(monkeypatch, tmp_path):
    from src.agent import graph as graph_module
    from src.agent.router import QueryType, RouteDecision

    class FakeRouter:
        def __call__(self, query: str) -> RouteDecision:
            return RouteDecision(query_type=QueryType.STRUCTURED, reasoning="dataset query")

    class NoopAgent:
        def invoke(self, state, config=None):
            return {"messages": [*state["messages"], AIMessage(content="agent handled")]}

    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    monkeypatch.setattr(graph_module, "create_router", lambda llm: FakeRouter())
    monkeypatch.setattr(graph_module, "create_agent", lambda *args, **kwargs: NoopAgent())

    profile_dir = tmp_path / "profiles"
    config = {"configurable": {"thread_id": "amir-session"}}

    graph = graph_module.build_graph(profile_dir=profile_dir)
    graph.invoke(
        {
            "messages": [HumanMessage(content="My name is Amir and I prefer refund analysis.")],
            "session_id": "amir-session",
        },
        config=config,
    )

    graph = graph_module.build_graph(profile_dir=profile_dir)
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="What do you remember about me?")],
            "session_id": "amir-session",
        },
        config=config,
    )

    assert "Amir" in result["messages"][-1].content
    assert "refund analysis" in result["messages"][-1].content
    assert Path(profile_dir, "amir-session.json").exists()


def test_profile_only_statement_is_not_sent_to_dataset_agent(monkeypatch, tmp_path):
    from src.agent import graph as graph_module
    from src.agent.router import QueryType, RouteDecision

    class FakeRouter:
        def __call__(self, query: str) -> RouteDecision:
            return RouteDecision(query_type=QueryType.OUT_OF_SCOPE, reasoning="not a dataset query")

    class FailingAgent:
        def invoke(self, state, config=None):
            raise AssertionError("profile-only statements should not reach the dataset agent")

    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    monkeypatch.setattr(graph_module, "create_router", lambda llm: FakeRouter())
    monkeypatch.setattr(graph_module, "create_agent", lambda *args, **kwargs: FailingAgent())

    result = graph_module.build_graph(profile_dir=tmp_path / "profiles").invoke(
        {
            "messages": [HumanMessage(content="My name is Amir and I prefer refund analysis.")],
            "session_id": "amir-session",
        },
        config={"configurable": {"thread_id": "amir-session"}},
    )

    assert result["messages"][-1].content == "I'll remember that."
