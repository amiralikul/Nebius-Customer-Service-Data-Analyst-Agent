from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from src.agent import build_graph


def main() -> None:
    load_dotenv()
    graph = build_graph()
    result = graph.invoke({"messages": [HumanMessage(content="Hello!")]})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
