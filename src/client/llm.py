"""
The LLM: Groq's free API (replaces Ollama in the starter code)

Reads GROQ_API_KEY from .env, and waits and retries when Groq answers with a
rate limit error.
"""

import time

import groq
from dotenv import load_dotenv

from server.config import CONFIG, PROJECT_ROOT

MAX_RETRIES = 5
# A longer wait than this means a daily limit, so waiting is not useful.
MAX_WAIT_SECONDS = 120

# Variables already set in the shell win over the .env file.
load_dotenv(PROJECT_ROOT / ".env")

_client = None


def get_client() -> groq.Groq:
    """Create the Groq client on first use."""
    global _client
    if _client is None:
        try:
            # Retries are done in chat() so that every wait is visible.
            _client = groq.Groq(max_retries=0)
        except groq.GroqError as error:
            raise SystemExit(
                "GROQ_API_KEY is not set. Copy .env.example to .env and put your key in it."
            ) from error
    return _client


def retry_delay(error: Exception, attempt: int) -> float:
    """
    How long to wait before the next try.

    Groq sends a retry-after header (seconds) with a 429. Without it, the wait
    doubles each time: 2, 4, 8, 16, 32 seconds.
    """
    response = getattr(error, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    try:
        return float(header) + 1
    except (TypeError, ValueError):
        return float(2 ** (attempt + 1))


def call_with_retry(request, sleep=time.sleep):
    """
    Run request(), waiting and retrying on temporary errors.

    Args:
        request: a function with no arguments that calls the API
        sleep: the wait function (replaced in tests)
    """
    for attempt in range(MAX_RETRIES + 1):
        try:
            return request()
        except (groq.RateLimitError, groq.InternalServerError, groq.APIConnectionError) as error:
            delay = retry_delay(error, attempt)
            if attempt == MAX_RETRIES or delay > MAX_WAIT_SECONDS:
                print(f"  !! giving up after {attempt + 1} tries (asked to wait {delay:.0f}s)")
                raise
            if isinstance(error, groq.RateLimitError):
                kind = "rate limit (429)"
            else:
                status = getattr(error, "status_code", "no response")
                kind = f"temporary error ({type(error).__name__}, {status})"
            print(f"  !! Groq {kind}: waiting {delay:.0f}s, then retry {attempt + 1}/{MAX_RETRIES}")
            sleep(delay)


def chat(messages: list[dict], tools: list[dict] | None = None, effort: str = "low"):
    """
    Send a conversation to the model.

    Args:
        messages: the conversation so far
        tools: tool definitions. Leave out when only an answer is wanted.
        effort: how much the model reasons ("low", "medium" or "high").

    Returns:
        The assistant message (.content, .tool_calls, .reasoning).
    """
    options = {
        "model": CONFIG["llm_model"],
        "messages": messages,
        "temperature": 0.2,
        # Less reasoning text means fewer tokens against the per-minute limit.
        "reasoning_effort": effort,
    }
    if tools:
        options["tools"] = tools
        options["tool_choice"] = "auto"

    response = call_with_retry(lambda: get_client().chat.completions.create(**options))
    return response.choices[0].message
