"""
Tests for the ReAct loop and the rate limit retry

A scripted stand-in replaces the LLM, so no API key or network is needed. The
MCP server object is real.
"""

from types import SimpleNamespace

import groq
import httpx
import pytest

from client.agent import check_allergy_coverage, execute_tool_call, run_agent
from client.llm import call_with_retry
from server.main import mcp


def tool_request(name: str, arguments: str, call_id: str = "call_1"):
    """An assistant message that asks for one tool."""
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(content=None, reasoning=None,
                           tool_calls=[SimpleNamespace(id=call_id, function=function)])


def final_answer(text: str):
    return SimpleNamespace(content=text, reasoning=None, tool_calls=None)


class ScriptedLLM:
    """Returns the prepared decisions in order and keeps the history it saw."""

    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.histories = []

    def __call__(self, messages, tools=None):
        self.histories.append(list(messages))
        return self.decisions.pop(0)


async def run(llm, max_steps: int = 6, question: str = "question") -> str:
    tools = await mcp.list_tools()
    return await run_agent(question, mcp, tools, ask_llm=llm,
                           max_steps=max_steps, log=lambda text: None)


async def check(name: str, arguments: str) -> str:
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    return await execute_tool_call(mcp, tools, name, arguments)


async def test_several_tool_calls_then_answer():
    llm = ScriptedLLM(
        tool_request("search", '{"query": "animals", "top_k": 2}', "call_1"),
        tool_request("get_document", '{"name": "menu_food.txt"}', "call_2"),
        final_answer("done"),
    )

    assert await run(llm) == "done"

    # The third decision saw both earlier requests and both results.
    history = llm.histories[2]
    assert [m["role"] for m in history] == ["system", "user", "assistant", "tool",
                                            "assistant", "tool"]
    assert history[3]["tool_call_id"] == "call_1"
    assert "Croissant" in history[5]["content"]


async def test_invalid_tool_name():
    assert "unknown tool 'book_table'" in await check("book_table", "{}")


async def test_malformed_arguments():
    assert "not valid JSON" in await check("search", '{"query": ')
    assert "must be a JSON object" in await check("search", '["dogs"]')
    assert "invalid arguments" in await check("search", "{}")
    assert "invalid arguments" in await check("search", '{"query": "x", "colour": "red"}')
    assert "invalid arguments" in await check("search", '{"query": "x", "top_k": "many"}')


async def test_tool_error_becomes_an_observation():
    class BrokenSession:
        async def call_tool(self, name, arguments):
            raise RuntimeError("database is gone")

    tools = {tool.name: tool for tool in await mcp.list_tools()}
    result = await execute_tool_call(BrokenSession(), tools, "list_documents", "{}")

    assert result.startswith("ERROR:") and "database is gone" in result


async def test_loop_continues_after_an_error():
    llm = ScriptedLLM(tool_request("no_such_tool", "{}"), final_answer("recovered"))

    assert await run(llm) == "recovered"
    assert llm.histories[1][-1]["content"].startswith("ERROR: unknown tool")


async def test_safe_stop_at_the_step_limit():
    llm = ScriptedLLM(*[tool_request("list_documents", "{}", f"call_{i}") for i in range(3)])

    answer = await run(llm, max_steps=3)

    assert "stopped after 3 steps" in answer
    assert len(llm.histories) == 3


# A made-up file, so these tests do not depend on the real cafe documents.
SEARCH_RESULT = (
    "[1] source: diet.txt | section: ALPHA (distance: 0.10)\nfirst\n\n"
    "[2] source: diet.txt | section: BETA (distance: 0.20)\nsecond\n\n"
    "[3] source: other.txt | section: GAMMA (distance: 0.30)\nthird\n"
)
FULL_FILE = "Cafe - Diet\n\nALPHA\n\nfirst\n\nBETA\n\nsecond\n\nWITHOUT DELTA\n\nfourth\n"
SEARCHED = ("search", {"query": "allergies"}, SEARCH_RESULT)
READ = ("get_document", {"name": "diet.txt"}, FULL_FILE)


def test_allergy_check_requires_search_then_whole_file_then_every_section():
    question = "Any allergy considerations?"

    assert "Use search" in check_allergy_coverage(question, [], "answer")
    assert "Read the whole file" in check_allergy_coverage(question, [SEARCHED], "answer")

    gap = check_allergy_coverage(question, [SEARCHED, READ], "[ALPHA] [BETA]")
    assert "WITHOUT DELTA" in gap

    # Case and the unusual spaces some models write do not matter.
    complete = "[alpha] [Beta] [Without Delta]"
    assert check_allergy_coverage(question, [SEARCHED, READ], complete) is None


def test_allergy_check_ignores_other_questions_and_failed_reads():
    assert check_allergy_coverage("What time do you open?", [], "answer") is None

    failed = ("get_document", {"name": "diet.txt"}, "ERROR: the tool call failed")
    gap = check_allergy_coverage("allergy?", [SEARCHED, failed], "answer")
    assert "Read the whole file" in gap


def test_allergy_check_accepts_a_titled_file_read_without_a_search():
    question = "Any allergy considerations?"
    titled = ("get_document", {"name": "diet.txt"},
              FULL_FILE.replace("Cafe - Diet", "Cafe - Dietary Notes"))

    assert "WITHOUT DELTA" in check_allergy_coverage(question, [titled], "[ALPHA] [BETA]")
    assert check_allergy_coverage(question, [titled], "ALPHA BETA WITHOUT DELTA") is None

    # A passing mention below the title does not make it the allergy file.
    mention = ("get_document", {"name": "faq.txt"},
               "\nCafe - Questions\n\nFOOD\n\nTell us about any allergy.\n")
    assert "Use search" in check_allergy_coverage(question, [mention], "FOOD")


async def test_loop_accepts_the_allergy_file_read_without_a_search():
    """The case from a failed live run: whole file read, never searched for."""
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    full = await execute_tool_call(mcp, tools, "get_document", '{"name": "allergens.txt"}')
    headings = [line for line in full.splitlines() if line and line.isupper()]
    llm = ScriptedLLM(
        tool_request("get_document", '{"name": "allergens.txt"}'),
        final_answer("all: " + ", ".join(headings)),
    )

    answer = await run(llm, max_steps=2, question="Any allergy considerations?")

    assert answer.startswith("all:")


async def test_loop_rejects_an_early_allergy_answer():
    """With the real documents: stopping after a search is not accepted."""
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    full = await execute_tool_call(mcp, tools, "get_document", '{"name": "allergens.txt"}')
    headings = [line for line in full.splitlines() if line and line.isupper()]
    llm = ScriptedLLM(
        tool_request("search", '{"query": "allergy"}', "call_1"),
        final_answer("too early"),
        tool_request("get_document", '{"name": "allergens.txt"}', "call_2"),
        final_answer("only " + headings[0]),
        final_answer("all: " + ", ".join(headings)),
    )

    answer = await run(llm, question="Any allergy considerations?")

    assert answer.startswith("all:")
    assert "WITHOUT MILK" in headings
    assert "Read the whole file" in llm.histories[2][-1]["content"]
    assert "WITHOUT MILK" in llm.histories[4][-1]["content"]


@pytest.mark.parametrize("code", ["tool_use_failed", "output_parse_failed"])
async def test_output_rejected_by_groq_does_not_crash(code):
    request = httpx.Request("POST", "https://api.groq.com")
    error = groq.BadRequestError(f"Error code: 400 - {code}",
                                 response=httpx.Response(400, request=request), body=None)
    replies = [error, final_answer("recovered")]

    def llm(messages, tools=None):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert await run(llm) == "recovered"


def test_rate_limit_waits_then_retries():
    request = httpx.Request("POST", "https://api.groq.com")
    response = httpx.Response(429, headers={"retry-after": "4"}, request=request)
    replies = [groq.RateLimitError("slow down", response=response, body=None), "ok"]
    waits = []

    def fake_request():
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert call_with_retry(fake_request, sleep=waits.append) == "ok"
    assert waits == [5.0]  # the retry-after value plus one second
