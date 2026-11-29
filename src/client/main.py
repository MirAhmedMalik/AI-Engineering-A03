"""
The MCP client

Connects to the MCP server, asks the LLM (Groq) which tool to call, runs it,
and has the LLM write the answer from what came back.

Usage:
  uv run python -m client.main
"""

import json
import os
import asyncio
import subprocess
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from client.llm import chat
from server.config import CONFIG

# Debug mode. Prints the JSON-RPC traffic.
DEBUG = os.environ.get("RAG_DEBUG", "").lower() in ("1", "true", "yes")


def debug_jsonrpc(direction: str, method: str, data: dict) -> None:
    """Print the JSON-RPC traffic, in debug mode only."""
    if not DEBUG:
        return

    # Walk a copy of the data, shortening anything long.
    def truncate_strings(obj, max_len: int = 200):
        if isinstance(obj, str) and len(obj) > max_len:
            return obj[:max_len] + "..."
        if isinstance(obj, dict):
            return {k: truncate_strings(v, max_len) for k, v in obj.items()}
        if isinstance(obj, list):
            return [truncate_strings(item, max_len) for item in obj]
        return obj

    truncated = truncate_strings(data)
    formatted = json.dumps(truncated, indent=2, ensure_ascii=False)
    print(f"\n[JSON-RPC] {direction}: {method}")
    print(formatted)
    print()


# =============================================================================
# The LLM
# =============================================================================

def call_llm(message: str, tools: list[dict]):
    """Ask the LLM which tool to call, if any."""
    return chat([{"role": "user", "content": message}], tools=tools)


def generate_answer(context: str, question: str) -> str:
    """Ask the LLM to answer from the retrieved passages."""
    # The documents are English and so is this prompt, which is enough for the
    # answer to come back in English. Detecting a language and switching on it
    # would add a concern that has nothing to do with MCP or retrieval.
    prompt = f"""Answer the question using only the reference material below.

[Reference]
{context}

[Question]
{question}

[Answer]"""

    # No tools here: there is nothing to decide, only an answer to write.
    return chat([{"role": "user", "content": prompt}]).content


# =============================================================================
# Converting MCP tool definitions into the LLM's format
# =============================================================================

def mcp_tools_to_llm_format(mcp_tools: list) -> list[dict]:
    """
    Convert the tools reported by the MCP server into the format Groq expects
    (the OpenAI function-calling format).

    From MCP:
        Tool(name="search", description="...", input_schema={...})

    To the LLM:
        {"type": "function", "function": {"name": "search", "description": "...", "parameters": {...}}}

    Note that SDK v2 renamed the Python attribute to input_schema, while the
    JSON on the wire still says inputSchema, as the specification requires.
    """
    llm_tools = []
    for tool in mcp_tools:
        llm_tools.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            }
        })
    return llm_tools


# =============================================================================
# Main
# =============================================================================

async def run_client():
    """Connect, list the tools, then loop on questions."""

    # How to start the server. uv sync installs this project as editable,
    # so PYTHONPATH is not needed.
    server_params = StdioServerParameters(
        command="uv",
        args=["run", "python", "-m", "server.main"],
        env=dict(os.environ),
    )

    print("=== MCP RAG client ===")
    print(f"LLM: {CONFIG['llm_model']} (Groq)")
    print("Type 'quit' to leave.")
    print()

    # Connect to the MCP server. The server logs to stderr, which would mix
    # into this session, so it is dropped.
    async with stdio_client(server_params, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            # Initialize
            debug_jsonrpc("-> sent", "initialize", {
                "method": "initialize",
                "params": {"capabilities": {}},
            })
            init_result = await session.initialize()
            debug_jsonrpc("<- received", "initialize", {
                "serverInfo": {"name": init_result.server_info.name},
                "capabilities": str(init_result.capabilities),
            })
            print("[1] Connected to the MCP server")

            # Ask what tools it has (tools/list)
            debug_jsonrpc("-> sent", "tools/list", {
                "method": "tools/list",
            })
            tools_result = await session.list_tools()
            mcp_tools = tools_result.tools
            debug_jsonrpc("<- received", "tools/list", {
                "tools": [
                    # Printed as inputSchema to match the wire format. Only
                    # the Python attribute was renamed to input_schema.
                    {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                    for t in mcp_tools
                ],
            })
            print(f"[2] Tools reported by the server: {[t.name for t in mcp_tools]}")

            # Convert them into the shape the LLM expects
            llm_tools = mcp_tools_to_llm_format(mcp_tools)
            print("[3] Converted the tool definitions for the LLM")
            print()
            print("From here on, every question is sent to the LLM along with the tools.")
            print()

            # The conversation loop
            while True:
                # Read a question
                try:
                    user_input = input("Question: ").strip()
                except EOFError:
                    break

                if not user_input:
                    continue
                if user_input.lower() == "quit":
                    print("Bye.")
                    break

                # Send the question and the tools to the LLM
                print("  -> sending the question and the tools to the LLM...")
                response = call_llm(user_input, tools=llm_tools)

                # The LLM decides: call a tool, or answer directly
                if response.tool_calls:
                    # It asked for the tool, so search through the server
                    tool_call = response.tool_calls[0]
                    func_name = tool_call.function.name
                    # Groq sends the arguments as a JSON string
                    try:
                        func_args = json.loads(tool_call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        print("  -> the LLM sent malformed arguments. Please ask again.")
                        continue

                    print(f"  -> tool call: {func_name}({func_args})")

                    # Call the tool on the MCP server
                    debug_jsonrpc("-> sent", "tools/call", {
                        "method": "tools/call",
                        "params": {"name": func_name, "arguments": func_args},
                    })
                    result = await session.call_tool(func_name, func_args)

                    # Take the search results
                    search_result = result.content[0].text if result.content else ""
                    debug_jsonrpc("<- received", "tools/call", {
                        "content": [{"type": "text", "text": search_result}],
                    })
                    print("  -> got the search results")
                    # Show which passages were retrieved
                    for line in search_result.splitlines():
                        if line.startswith("[") and "source:" in line:
                            print(f"       {line}")

                    # Hand the results back to the LLM as context
                    print("  -> asking the LLM to answer from them...")
                    answer = generate_answer(context=search_result, question=user_input)

                    # Show the answer
                    print()
                    print("[Answer]")
                    print(answer)
                else:
                    # No tool call, so just show what it said
                    print("  -> the LLM answered without calling a tool")
                    content = response.content
                    print()
                    print("[Answer]")
                    print(content)

                print()


def main() -> None:
    """Entry point for the rag-client command."""
    asyncio.run(run_client())


if __name__ == "__main__":
    main()
