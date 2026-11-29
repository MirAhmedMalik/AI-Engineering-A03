# The Wandering Kettle: Knowledge Assistant Bot

A question-answering assistant for a fictional café: vector search (ChromaDB),
retrieval exposed through MCP, RAG with an LLM, and an iterative ReAct agent.

AI Engineering practical assignment by **Mir Ahmed (23i-0142)**.
Instructor: Dr. Farhan Feroz.

## Credit

Built on [t-ishii66/mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch)
([course page](https://t-ishii66.github.io/mcp-rag-from-scratch/)). The first commit
is the starter code unmodified (docs, images and Docker files left out); every later
commit is a change made for the assignment. `git log --stat` shows them.

## What changed from the starter

| Change | Files |
|---|---|
| Section chunking with `source` and `section` metadata | `src/server/indexer.py`, `src/server/main.py` |
| Before/after retrieval comparison | `steps/05_retrieval_compare.py` |
| Groq API instead of Ollama, with wait-and-retry on rate limits | `src/client/llm.py`, `src/client/main.py`, `steps/04_rag.py` |
| Iterative ReAct agent | `src/client/agent.py` |
| Tests for chunking, the agent and the retry; Windows temp-folder fix | `tests/` |
| Runs directly on Windows, without Docker | this README |

**Why Groq, not Ollama:** the development PC has 7.8 GB of RAM, a 2-core CPU and no
dedicated GPU, so local inference would have been slow and tight on memory. Groq's
free API runs `openai/gpt-oss-120b`, which supports tool calling. Search, embeddings
and the MCP server still run locally. Questions and retrieved passages are sent to
Groq.

## Setup (Windows, PowerShell)

Needs Python 3.14, Git and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Docker is not needed.

Optional: to keep caches, temp files and models off the C: drive, set these first in
each PowerShell window (change the paths to suit; the folders must exist):

```powershell
$env:TEMP = $env:TMP = 'E:\ai\temp'; $env:UV_CACHE_DIR = 'E:\ai\cache\uv'; $env:HF_HOME = 'E:\ai\cache\huggingface'
```

ChromaDB's default model (about 170 MB, used only by some tests) always goes to
`%USERPROFILE%\.cache\chroma`. A directory junction can move it to another drive.

1. Install the packages (about 1 GB, CPU-only PyTorch):

   ```powershell
   uv sync
   ```

2. Add your Groq API key. Create it at <https://console.groq.com/keys>, then:

   ```powershell
   Copy-Item .env.example .env
   ```

   Open `.env` in Notepad and paste the key after `GROQ_API_KEY=`. Git ignores `.env`.
   If `.env` already exists, edit it instead of copying over it.

3. Build the index (the first run downloads the embedding model, about 470 MB):

   ```powershell
   uv run python -m server.indexer
   ```

## Run each part

| Part | Command | Needs a key |
|---|---|---|
| A: vector database example | `uv run python steps/01_chromadb.py` | no |
| A: before/after chunking | `uv run python steps/05_retrieval_compare.py --text` | no |
| A: your own queries (add ` /3` for top 3) | `uv run python tools/query_chromadb.py` | no |
| B: raw JSON-RPC | `uv run python steps/02_mcp_raw.py` | no |
| B: MCP SDK | `uv run python steps/03_mcp_sdk.py` | no |
| C: one RAG question | `uv run python steps/04_rag.py "Do you have oat milk?"` | yes |
| C: interactive | `uv run python -m client.main` | yes |
| D: ReAct agent, challenge request | `uv run python -m client.agent` | yes |
| D: your own question | `uv run python -m client.agent "How much is a flat white?"` | yes |
| D: safe stop at the step limit | `uv run python -m client.agent --max-steps 1` | yes |
| Tests (no key needed) | `uv run pytest` | no |

## Architecture

```
user question
     |
client (src/client)  <-- HTTPS -->  Groq LLM: chooses a tool, or answers
     |
     | MCP: JSON-RPC 2.0 over stdio
     v
server (src/server): search, list_documents, get_document
     |
ChromaDB (35 section chunks, multilingual-e5-small embeddings)
```

The LLM never runs a tool. It returns a tool name and arguments, and the client
calls the MCP server. The agent also checks them before the call.

## ReAct agent safeguards

- Step limit (default 10) with a safe stop message
- Unknown tool names, invalid JSON and arguments that do not match the tool's
  schema are returned to the LLM as `ERROR:` observations
- MCP tool failures, and tool calls or output that Groq rejects, are fed back to
  the LLM instead of ending the run
- **Allergy coverage check** (`check_allergy_coverage`): when the question mentions
  allergy, intolerance or dietary needs, a final answer is accepted only if
  (1) the agent has identified the file on that topic, (2) read it in full, and
  (3) named every section heading of it. The file is the one most of the agent's
  searches on that topic hit. If it made no such search, a file it read in full
  counts when its title line mentions the topic. No file or section name is
  written into the check. A rejected answer goes back to the LLM with the reason,
  and the LLM chooses what to do next.
- The prompt requires cited facts and a separate "not found" list. This guides the
  model; it does not guarantee a grounded answer.
- The agent uses reasoning effort `medium` (the RAG client uses `low`)

**Known limitation:** the coverage check is narrow, and a run can still end with
no answer. It starts only on those words (not on "I can't eat dairy"), looks at
one file, and checks that headings are cited, not that the facts under them are
right. Rejected model output and repeated searches still use up steps. The
title-line fallback works here because `allergens.txt` has "Dietary" in its
title; a file without such a word would still need a search.

## Challenge request results

| Code | Runs | Result |
|---|---|---|
| Before the check | 3 | 1 cited every allergy section; 2 left out `WITHOUT MILK` |
| Check, first version | 3 | 1 crashed on a Groq `output_parse_failed` error; 2 cited all 7 sections but needed all 10 steps |
| Check, second version (crash fixed, one prompt line) | 3 | All cited all 7 sections, in 8, 9 and 9 steps |
| Same code, a later live run by me | 1 | **Failed:** step limit, no answer. See `outputs/user_run_step_limit.md` |
| Current code (title-line fallback) | 3 | All finished and cited all 7 sections, in 9, 8 and 7 steps |

The failed run lost a step to a parse error and others to repeated cat searches.
It read `allergens.txt` at step 8, but had never searched for allergies, so the
check did not accept step 9 and the limit was reached at step 10.

**What the three current runs do not show:** all three searched for allergens at
step 5, so none used the new fallback. The fallback is covered only by tests with
a scripted LLM, one of which replays "read the file, never searched". No parse
error occurred in these three runs. Three runs is a small sample.

### Fact check of the three current answers

Each answer was read against `allergens.txt`, `faq.txt` and `menu_food.txt`.
Correct in all three: the 13 food names (and run 3's prices); the milk, egg and
peanut facts; no gluten-free bread; wheat in all pastries. No answer says that
cats are or are not allowed, and all 7 allergy sections are cited. **None of the
three answers is fully faithful:**

| Answer says or leaves out | What the documents say | Runs |
|---|---|---|
| Barley warning without "ask on the day" | The soup sometimes uses a barley stock, "so ask on the day" | 1, 2, 3 |
| Severe nut allergy warning without naming the pastry case | No item **from the pastry case** can be promised free of traces | 1, 2, 3 |
| Lists "Outdoor seating for cats" under confirmed facts, or "Outside seating / pets" | No document mentions outdoor or terrace seating | 1, 2 |
| The dog rule is "the only animal policy documented" | There is also a rule for assistance animals (and a water bowl) | 1 |
| Dog rule without "not inside the room" | Dogs are welcome on the terrace, "but not inside the room itself" | 1, 3 |
| No animal fact among the confirmed facts; dog rule appears uncited under "not found" | The dog rule is in `faq.txt` | 3 |
| "most soups" are plant based | "Most days the soup is" | 2 |
| Tell the register, without "before you order" | "Tell the person at the register before you order" | 1 |
| Soup "may contain barley stock", without "sometimes" | "sometimes uses a stock that contains barley" | 1, 3 |
| Plant-based list without "at the moment" | "Fully plant based at the moment" | 1, 3 |
| "All preparation surfaces ... are shared" | There is one preparation surface | 2 |

The first two matter for safety. The coverage check does not catch any of these.

## Saved terminal output

`outputs/` holds real runs from 29 November 2026. `A_*`, `B_*` need no key.
`C_*` are the RAG runs (piped input, so the typed questions are not echoed).

- `D_agent_challenge.txt`, `D_agent_challenge_run2.txt`, `..._run3.txt`: the three
  current-code runs (run 2 is traced in the report)
- `user_run_step_limit.md`: summary of the live run that failed
- `before_title_fix/`: the three runs of the second version of the check
- `D_agent_simple.txt`, `D_agent_safe_stop.txt`: the two stopping cases (recorded
  before the title-line fallback, which does not affect them)
- `allergy_check_first_round/`: the three runs of the first version, and the
  error that ended run 1
- `D_agent_incomplete_run.txt`: a run from before the check that missed dairy
- `D_agent_first_prompt.txt`: an early run with the first prompt on
  `openai/gpt-oss-20b`

## Groq free-plan limits

Per [Groq's rate-limit page](https://console.groq.com/docs/rate-limits) (checked
29 November 2026), `openai/gpt-oss-120b`: 30 requests/min, 1,000 requests/day,
8,000 tokens/min, 200,000 tokens/day. Your account's own values are on the
[limits page](https://console.groq.com/settings/limits). On a 429 the client waits
for the time in `retry-after` and tries again, up to 5 times; if asked to wait more
than 120 seconds (usually a daily limit) it stops with an error.
