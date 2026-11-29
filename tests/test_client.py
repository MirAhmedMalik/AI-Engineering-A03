"""
Tests for the MCP client

They test each function of the client on its own.
The real MCP communication is already covered by test_mcp_server.py.
"""

from client.main import mcp_tools_to_llm_format


class TestToolConversion:
    """Tests for converting MCP tools into the LLM format"""

    def test_mcp_to_llm_format(self):
        """An MCP tool is converted into the LLM format"""
        # Simulate an MCP Tool object (like a named tuple)
        class MockMCPTool:
            name = "search"
            description = "Search ChromaDB"
            # In SDK v2 this was renamed from inputSchema to input_schema
            input_schema = {"type": "object", "properties": {"query": {"type": "string"}}}

        mcp_tools = [MockMCPTool()]
        llm_tools = mcp_tools_to_llm_format(mcp_tools)

        assert len(llm_tools) == 1
        assert llm_tools[0]["type"] == "function"
        assert llm_tools[0]["function"]["name"] == "search"
        assert llm_tools[0]["function"]["description"] == "Search ChromaDB"
