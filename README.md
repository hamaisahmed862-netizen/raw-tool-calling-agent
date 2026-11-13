# Raw Tool-Calling Agent (no frameworks)

A small command-line coding agent written in plain Python. You give it a task in
plain English; it asks an LLM what to do, runs the requested commands in a
sandbox, feeds the results back, and repeats until the task is done.

No LangChain, no CrewAI: the only dependency is `requests`.

## How it works

```
task -> [agent loop] <-> LLM (tool-calling API over plain HTTP)
            |
            +- tool call -> [sandbox]  (timeout, working folder, optional Docker)
            |                  -> {exit_code, stdout, stderr, timed_out}
            +- [observation formatter]  errors shown clearly, big output truncated
            +- [context manager]        old long tool outputs trimmed when history grows
```

1. Send the message history and the tool schemas to the LLM.
2. If the reply contains tool calls, execute them and append each result as a
   `tool` message, then go back to step 1.
3. If the reply has no tool calls, that is the final answer.
4. `MAX_STEPS` stops the loop if the model never finishes.

### Tools

| Tool | What it does |
|------|--------------|
| `run_command` | Runs a shell command in the sandbox, returns exit code, stdout, stderr |
| `write_file` | Writes a text file inside the sandbox working folder (path escapes are rejected) |

### Failure handling

- Non-zero exit codes, stderr and timeouts are returned to the model as readable
  text with a "command FAILED, fix it and try again" hint, so it can correct itself.
- Bad tool arguments, unknown tool names and tool crashes become `ERROR: ...`
  text instead of crashing the loop.
- Each LLM call is retried up to 3 times.

### Context-window control

- `truncate()` keeps the head and tail of long stdout/stderr and replaces the
  middle with `[... N characters omitted ...]`.
- `shrink_history()` trims old, long tool outputs when the history exceeds the
  token budget `MAX_CONTEXT_TOKENS` (default 4000). Short outputs and the newest
  outputs are left alone.
- Token counts come from the `usage` field the API returns after each call. The
  agent prints them per call and as a run total. For text added since the last
  call, it estimates about 4 characters per token.

### Sandbox backends (`sandbox.py`)

| Backend | When used | What you get |
|---------|-----------|--------------|
| `docker` | Docker is running (auto-detected) | No network, 256 MB memory, 1 CPU, process limit, timeout |
| `subprocess` | Fallback | Timeout, process-tree kill, dedicated `workspace/` folder |

Force one with `SANDBOX=docker` or `SANDBOX=subprocess`.

**Important:** the `subprocess` backend is NOT isolated. Commands run with the
permissions of your user account. Use Docker for anything untrusted.

> Status note: the Docker backend is implemented; verify it on your machine with
> `python test_sandbox.py` (first line should say `Backend: docker`).

## Setup (Windows PowerShell)

```
pip install -r requirements.txt
$env:GROQ_API_KEY="your_key_here"
```

Get a key at https://console.groq.com. Never commit your key.

Optional: `$env:GROQ_MODEL="model_name"` to change the model
(default: `openai/gpt-oss-120b`; it must support tool calling).
Optional: `$env:MAX_CONTEXT_TOKENS="3000"` to change the history token budget.

## Run

```
python agent.py
python agent.py "Write stats.py that sums [3, 'abc', 5] using sum(), run it, and fix it if it fails"
```

## Demo tasks

- Failure recovery:
  `python agent.py "Write stats.py that sums the list [3, 'abc', 5, 'x', 10] using sum(), run it, and if it fails fix it so it skips non-numeric values, then run it again"`
- Timeout:
  `python agent.py "Write loop.py containing an infinite loop and run it. Then write loop_fixed.py that finishes and run it to prove it."`
- Large output:
  `python agent.py "Write flood.py that prints the numbers 1 to 100000, one per line. Run it directly without redirecting output and tell me the last number printed."`

## Tests (no LLM needed)

```
python test_sandbox.py    # success, non-zero exit, stderr, timeout
python test_context.py    # truncation, token estimate and history trimming
python test_tokens.py     # token accounting, using a fake API (spends no tokens)
```

## Files

- `agent.py`: the loop, tools, LLM call, context control
- `sandbox.py`: Docker and subprocess backends
- `test_sandbox.py`, `test_context.py`, `test_tokens.py`: checks for the sandbox,
  context control and token accounting

## Known limits

- Text added since the last API call is counted by estimate, not exactly. If an API
  does not return `usage`, the agent falls back to estimating from characters.
- `write_file` contents inside assistant messages are not shrunk.
- Output is held in memory before truncation; the timeout bounds how large it gets.
- Model behaviour varies between runs.