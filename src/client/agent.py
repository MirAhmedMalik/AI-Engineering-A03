"""
Part D: an iterative ReAct agent over the MCP tools

Each iteration:
    reasoning / decision  the LLM reads the whole history and chooses an action
    action                this program (not the LLM) runs the chosen MCP tool
    observation           the result is added to the history for the next turn
It ends when the LLM answers without asking for a tool, or at the step limit.
An allergy answer is accepted only after check_allergy_coverage() passes.

Usage:
    uv run python -m client.agent                       # the challenge request
    uv run python -m client.agent "your question"
    uv run python -m client.agent --max-steps 1         # show the safe stop
"""

import argparse
import asyncio
import functools
import json
import os
import re
import subprocess
import unicodedata
from collections import Counter

import groq
import jsonschema
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from client.llm import chat
from client.main import mcp_tools_to_llm_format
from server.config import CONFIG

CHALLENGE = (
    "I'm planning to visit the café with my cat. Can I sit outside, what food "
    "options are available, and are there any allergy considerations I should "
    "know about?"
)
MAX_STEPS = 10
# Questions and searches about these topics need complete evidence.
ALLERGY_WORDS = re.compile(r"allerg|intoleran|dietary", re.IGNORECASE)
# How much of a tool result to show in the trace. The LLM always gets all of it.
TRACE_CHARS = 700

SYSTEM_PROMPT = """You are the assistant of a cafe called The Wandering Kettle.
You know nothing about this cafe except what the tools return.

How to work:
- Split the question into its parts.
- Before each tool call, decide which part still has no evidence. Call one tool
  at a time and read its result before choosing the next action.
- Search for one topic per query. Do not repeat a call you have already made.
- Every part of the question needs its own search. A section that turned up
  while searching for something else does not cover that part.
- Search results are only the few closest sections, not everything. When a part
  asks for all options or all considerations on a topic, find which file covers
  it and read the whole file with get_document before answering.
- For allergy or dietary questions: first search for allergies, then read the
  whole file those results come from, and cite every section heading in it.
- Only report something as not found after you have searched for that exact
  topic. When every part has been covered this way, answer without calling a tool.

Final answer rules:
- Use only facts written in the tool results. Never invent policies, menu items,
  prices or ingredients.
- A rule about one thing does not tell you the rule for a different thing. If
  the documents do not mention exactly what was asked, say it is not stated.
- Use this layout:
  CONFIRMED BY THE DOCUMENTS
  - fact [file name / section]
  NOT FOUND IN THE DOCUMENTS
  - what is missing (or "nothing"), and suggest asking the cafe staff
"""

SAFE_STOP = (
    "I stopped after {steps} steps without a complete answer, so I can't confirm "
    "the details you asked about. Please check with the cafe staff."
)


async def execute_tool_call(session, tools_by_name: dict, name: str, raw_arguments: str) -> str:
    """
    Check one tool call and run it through MCP.

    Never raises. A problem comes back as text starting with "ERROR:", so the
    LLM sees it as an observation and can correct itself.
    """
    if name not in tools_by_name:
        return f"ERROR: unknown tool '{name}'. Available tools: {', '.join(tools_by_name)}."

    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as error:
        return f"ERROR: the arguments are not valid JSON ({error.msg})."
    if not isinstance(arguments, dict):
        return "ERROR: the arguments must be a JSON object."

    # Check against the schema the server published in tools/list. Unknown
    # argument names are rejected too.
    schema = {**tools_by_name[name].input_schema, "additionalProperties": False}
    try:
        jsonschema.validate(arguments, schema)
    except jsonschema.ValidationError as error:
        return f"ERROR: invalid arguments for {name}: {error.message}"

    try:
        result = await session.call_tool(name, arguments)
    except Exception as error:  # any failure must reach the LLM, not crash the loop
        return f"ERROR: the tool call failed: {error}"

    text = "\n".join(block.text for block in result.content if block.type == "text")
    if result.is_error:
        return f"ERROR: the tool reported an error: {text}"
    return text or "ERROR: the tool returned nothing."


def shorten(text: str) -> str:
    """Cut a long tool result for the trace, and say that it was cut."""
    if len(text) <= TRACE_CHARS:
        return text
    return f"{text[:TRACE_CHARS]}\n... (cut in this trace; {len(text)} characters in total)"


def indent(text: str) -> str:
    return "\n".join("    " + line for line in text.splitlines())


def sources(text: str) -> list[str]:
    """The "[n] source: ..." header lines of a search result."""
    return [line for line in text.splitlines() if line.startswith("[") and "source:" in line]


def normalise(text: str) -> str:
    """Upper case with plain single spaces, for comparing section headings."""
    return " ".join(unicodedata.normalize("NFKC", text).upper().split())


def check_allergy_coverage(question: str, calls: list[tuple], answer: str) -> str | None:
    """
    Check that an allergy answer rests on the whole allergy document.

    Top-K search returns only some sections, so the model could stop early and
    leave one out. No file or section name is written into this check: both
    come from the tool results.

    Args:
        question: what the user asked
        calls: (tool name, arguments, result) for every tool call so far
        answer: the final answer the LLM proposed

    Returns:
        None if the answer can be accepted, otherwise what is still missing.
    """
    if not ALLERGY_WORDS.search(question):
        return None

    # The allergy document is the file most often hit by the allergy searches.
    hits = Counter()
    for name, arguments, result in calls:
        if name == "search" and ALLERGY_WORDS.search(str(arguments.get("query", ""))):
            hits.update(re.findall(r"^\[\d+\] source: (\S+)", result, re.MULTILINE))
    if hits:
        document = hits.most_common(1)[0][0]
    else:
        # No search is needed if a file already read in full says in its title
        # that it is about this topic. A passing mention further down is not enough.
        document = next(
            (arguments.get("name") for name, arguments, result in calls
             if name == "get_document" and not result.startswith("ERROR:")
             and ALLERGY_WORDS.search(result.strip().partition("\n")[0])),
            None,
        )
        if document is None:
            return "No search about allergies has returned results yet. Use search for it."

    full_text = next(
        (result for name, arguments, result in calls
         if name == "get_document" and arguments.get("name") == document
         and not result.startswith("ERROR:")),
        None,
    )
    if full_text is None:
        return (f"Search showed only some sections of {document}. Read the whole file "
                "with get_document before answering.")

    # Headings are short lines in capitals, the same rule the indexer uses.
    headings = [line.strip() for line in full_text.splitlines()
                if len(line.strip()) < 40 and line.strip().isupper()]
    missing = [h for h in headings if normalise(h) not in normalise(answer)]
    if missing:
        return (f"Your answer leaves out these sections of {document}: {'; '.join(missing)}. "
                "Give the full answer again, with the facts from every section and each "
                "section heading in its citation.")
    return None


async def run_agent(question: str, session, tools: list, ask_llm=chat,
                    max_steps: int = MAX_STEPS, log=print) -> str:
    """
    Run the ReAct loop for one question.

    Args:
        question: what the user asked
        session: a connected MCP ClientSession
        tools: the tools returned by tools/list
        ask_llm: function(messages, tools=...) returning the assistant message
        max_steps: maximum number of LLM decisions
        log: where the trace goes

    Returns:
        The final answer, or the safe stop message.
    """
    tools_by_name = {tool.name: tool for tool in tools}
    llm_tools = mcp_tools_to_llm_format(tools)
    # The history. Every decision and every observation is appended to it.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    calls = []  # (tool name, arguments, result), used by the coverage check

    for step in range(1, max_steps + 1):
        log(f"\n{'=' * 72}\nITERATION {step}/{max_steps}   (history: {len(messages)} messages)\n{'=' * 72}")

        # --- Reasoning / decision ------------------------------------------
        try:
            decision = ask_llm(messages, tools=llm_tools)
        except groq.BadRequestError as error:
            # Groq itself rejects some bad tool calls (wrong name or arguments),
            # and model output it cannot parse, before they reach this program.
            text = str(error).lower()
            if "tool" not in text and "output_parse_failed" not in text:
                raise
            log(f"OBSERVATION: Groq rejected the model's output:\n{indent(shorten(str(error)))}")
            messages.append({
                "role": "user",
                "content": "Your last reply was rejected as invalid. Use only these tools: "
                           f"{', '.join(tools_by_name)}, with arguments that match their schemas.",
            })
            continue

        reasoning = getattr(decision, "reasoning", None)
        if reasoning:
            log(f"REASONING:\n{indent(shorten(reasoning.strip()))}")

        # No tool requested means the model has chosen to answer.
        if not decision.tool_calls:
            if decision.content and decision.content.strip():
                log("DECISION: final answer (no tool requested)")
                answer = decision.content.strip()
                gap = check_allergy_coverage(question, calls, answer)
                if gap is None:
                    return answer
                # Not accepted: the LLM sees why and chooses what to do next.
                log(f"APPLICATION CHECK: answer not accepted.\n{indent(gap)}")
                messages.append({"role": "assistant", "content": answer})
                messages.append({"role": "user",
                                 "content": f"Application check: answer not accepted. {gap}"})
                continue
            log("DECISION: empty reply, asking again")
            messages.append({"role": "user", "content": "Call a tool or give the final answer."})
            continue

        messages.append({
            "role": "assistant",
            "content": decision.content or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in decision.tool_calls
            ],
        })

        # --- Action and observation ----------------------------------------
        # Every requested call needs a matching "tool" message.
        for call in decision.tool_calls:
            log(f"DECISION: call a tool\nACTION: {call.function.name}\n"
                f"ARGUMENTS: {call.function.arguments}")
            observation = await execute_tool_call(
                session, tools_by_name, call.function.name, call.function.arguments
            )
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            if isinstance(arguments, dict):
                calls.append((call.function.name, arguments, observation))
            found = sources(observation)
            if found:
                log("SOURCES RETRIEVED:\n" + indent("\n".join(found)))
            log(f"OBSERVATION:\n{indent(shorten(observation))}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": observation})

    log(f"\nSTOP: reached the limit of {max_steps} iterations")
    return SAFE_STOP.format(steps=max_steps)


async def run(question: str, max_steps: int) -> None:
    server = StdioServerParameters(
        command="uv",
        args=["run", "python", "-m", "server.main"],
        env=dict(os.environ),
    )
    print(f"=== ReAct agent ===\nModel: {CONFIG['llm_model']} (Groq)\nQuestion: {question}")

    async with stdio_client(server, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            print(f"Tools from the MCP server: {[tool.name for tool in tools]}")
            # Planning over several steps needs more reasoning than one RAG
            # call: at "low" the agent stopped before covering every part.
            answer = await run_agent(
                question, session, tools, max_steps=max_steps,
                ask_llm=functools.partial(chat, effort="medium"),
            )

    print(f"\n{'=' * 72}\nFINAL ANSWER\n{'=' * 72}\n{answer}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ReAct agent for The Wandering Kettle")
    parser.add_argument("question", nargs="*", help="defaults to the challenge request")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    options = parser.parse_args()
    asyncio.run(run(" ".join(options.question) or CHALLENGE, options.max_steps))


if __name__ == "__main__":
    main()
