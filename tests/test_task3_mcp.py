import asyncio


def _tool_text(call_result) -> str:
    content_blocks, _structured = call_result
    return content_blocks[0].text


def test_mcp_server_exposes_required_dataset_tools():
    from src.agent.mcp_server import create_mcp_server

    server = create_mcp_server()

    tools = asyncio.run(server.list_tools())
    tool_names = {tool.name for tool in tools}

    assert {"list_categories", "count_rows", "get_examples"}.issubset(tool_names)


def test_mcp_tools_call_existing_dataset_logic():
    from src.agent.mcp_server import create_mcp_server

    server = create_mcp_server()

    categories = asyncio.run(server.call_tool("list_categories", {}))
    count = asyncio.run(server.call_tool("count_rows", {"intent": "get_refund"}))
    examples = asyncio.run(server.call_tool("get_examples", {"n": 1, "category": "SHIPPING"}))

    assert "ACCOUNT" in _tool_text(categories)
    assert "Row count (intent=get_refund): 997" in _tool_text(count)
    assert "Category: SHIPPING" in _tool_text(examples)
