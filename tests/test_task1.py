from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError


def test_graph_returns_fallback_when_inner_react_agent_hits_iteration_limit(monkeypatch):
    from src.agent import graph as graph_module
    from src.agent.router import QueryType, RouteDecision

    class FakeRouter:
        def __call__(self, query: str) -> RouteDecision:
            return RouteDecision(query_type=QueryType.STRUCTURED, reasoning="dataset query")

    class LoopingAgent:
        def invoke(self, state, config=None):
            raise GraphRecursionError("recursion limit reached")

    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    monkeypatch.setattr(graph_module, "create_router", lambda llm: FakeRouter())
    monkeypatch.setattr(
        graph_module,
        "create_agent",
        lambda *args, **kwargs: LoopingAgent(),
    )

    compiled = graph_module.build_graph()

    result = compiled.invoke({"messages": [HumanMessage(content="How many refunds?")]})

    assert isinstance(result["messages"][-1], AIMessage)
    assert "wasn't able to reach a complete answer" in result["messages"][-1].content
    assert "15" in result["messages"][-1].content


def test_agent_prompt_requires_direct_final_answers():
    from src.agent.graph import AGENT_SYSTEM_PROMPT

    prompt = AGENT_SYSTEM_PROMPT.lower()

    assert "direct final answer" in prompt
    assert "latest tool result" in prompt


def test_summarize_data_uses_bounded_prompt_for_large_categories(monkeypatch):
    from src.agent import tools as tools_module

    captured_prompts: list[str] = []

    class FakeSummaryModel:
        def __init__(self, *args, **kwargs):
            pass

        def invoke(self, prompt: str):
            captured_prompts.append(prompt)
            return AIMessage(content="bounded summary")

    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    monkeypatch.setattr(tools_module, "ChatOpenAI", FakeSummaryModel)

    result = tools_module.summarize_data.invoke({"category": "FEEDBACK"})

    assert result.startswith("Summary (1997 rows")
    assert captured_prompts
    assert len(captured_prompts[0]) < 60_000
    assert "sample" in captured_prompts[0].lower()
