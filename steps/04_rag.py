"""
Step 4: RAG

The LLM arrives here. Everything before this was the retrieval half; this
adds the model that reads what came back and writes the answer.

    uv run python steps/04_rag.py
    uv run python steps/04_rag.py "Do you have oat milk?"

The LLM (Groq) is called twice, and the two calls want different things:

    1. question + tool definitions  ->  "call search with these arguments"
    2. question + search results     ->  the answer

The LLM never runs anything. It asks for a tool, and this script makes the
call over MCP.
"""

import asyncio
import json
import os
import subprocess
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from client.llm import chat
from client.main import mcp_tools_to_llm_format
from server.config import CONFIG

SERVER = StdioServerParameters(
    command="uv",
    args=["run", "python", "-m", "server.main"],
    env=dict(os.environ),
)

QUESTION = " ".join(sys.argv[1:]) or "Can I bring my dog to the cafe?"


async def main() -> None:
    print("=" * 72)
    print("Step 4: RAG")
    print("=" * 72)
    print(f"Model: {CONFIG['llm_model']} (Groq)")
    print(f"\nQuestion: {QUESTION}")

    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # =================================================================
            # [1] Ask the server what it offers, and repack it for the LLM
            # =================================================================
            tools = (await session.list_tools()).tools
            llm_tools = mcp_tools_to_llm_format(tools)
            print(f"\n[1] tools from the server: {[t.name for t in tools]}")

            # =================================================================
            # [2] First call: hand the question and the tools to the LLM
            #
            # What comes back is a request to call a tool, not a result.
            # =================================================================
            print("\n[2] asking the LLM what to do")
            decision = chat([{"role": "user", "content": QUESTION}], tools=llm_tools)

            # tool_calls is None when the model chose to answer instead of
            # calling anything.
            if not decision.tool_calls:
                print("    the LLM answered without the tool:")
                print(f"    {decision.content}")
                return

            name = decision.tool_calls[0].function.name
            arguments = json.loads(decision.tool_calls[0].function.arguments or "{}")
            print(f"    it asked for: {name}({arguments})")

            # =================================================================
            # [3] Run the tool over MCP
            # =================================================================
            print("\n[3] calling the tool through the MCP server")
            result = await session.call_tool(name, arguments)
            passages = result.content[0].text
            print(f"    got {len(passages)} characters back")
            for line in passages.splitlines():
                if line.startswith("[") and "source:" in line:
                    print(f"      {line}")

            # =================================================================
            # [4] Second call: hand the question and the passages to the LLM
            # =================================================================
            print("\n[4] asking the LLM to answer from them")
            prompt = (
                "Answer the question using only the reference material below.\n\n"
                f"[Reference]\n{passages}\n\n"
                f"[Question]\n{QUESTION}\n\n"
                "[Answer]"
            )
            answer = chat([{"role": "user", "content": prompt}])

    print("\n" + "=" * 72)
    print("Answer")
    print("=" * 72)
    print(answer.content.strip())


if __name__ == "__main__":
    asyncio.run(main())
