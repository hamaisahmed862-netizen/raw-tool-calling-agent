import json
import os
import sys
import time

import requests

import sandbox

API_URL = "https://api.groq.com/openai/v1/chat/completions"
# Change the default below, or set the GROQ_MODEL environment variable.
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_STEPS = 12
CMD_TIMEOUT = 10  # seconds a command may run in the sandbox

# Context-window control
STREAM_LIMIT = 2000        # max characters kept from stdout, and from stderr
MAX_CONTEXT_TOKENS = int(os.environ.get("MAX_CONTEXT_TOKENS", "4000"))
CHARS_PER_TOKEN = 4        # rough estimate, used only for text the API has not counted yet
KEEP_RECENT_TOOL_OUTPUTS = 2  # newest tool outputs that are never shrunk

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command inside the sandbox and return its exit code, stdout and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to run."}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a text file in the sandbox working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path, e.g. main.py"},
                    "content": {"type": "string", "description": "Full file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
]


# ---------- context-window control ----------

def truncate(text, limit=STREAM_LIMIT):
    """Keep the head and the tail of long text, drop the middle."""
    if len(text) <= limit:
        return text
    half = limit // 2
    omitted = len(text) - 2 * half
    return text[:half] + f"\n[... {omitted} characters omitted ...]\n" + text[-half:]


def context_size(messages):
    """Size of the history in characters."""
    return sum(len(json.dumps(m, default=str)) for m in messages)


def estimate_tokens(messages, last_tokens=None, last_chars=0):
    """Best estimate of how many tokens the next request will use.

    If the API told us the real prompt size for the previous call (last_tokens,
    measured when the history was last_chars long), start from that and add an
    estimate only for what has changed since. Otherwise estimate from characters.
    """
    chars = context_size(messages)
    if last_tokens is None:
        return chars // CHARS_PER_TOKEN
    return max(0, last_tokens + (chars - last_chars) // CHARS_PER_TOKEN)


SHRINK_TO = 300         # old long tool outputs are cut down to about this many characters
SHRINK_THRESHOLD = 450  # tool outputs shorter than this are never touched


def shrink_history(messages, tokens=None):
    """If the history is over the token budget, trim OLD and LONG tool outputs.

    tokens: current token count or estimate; computed from characters if not given.
    Returns how many tool outputs were trimmed.
    """
    if tokens is None:
        tokens = estimate_tokens(messages)
    if tokens <= MAX_CONTEXT_TOKENS:
        return 0
    chars_before = context_size(messages)
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    old = tool_idx[: max(0, len(tool_idx) - KEEP_RECENT_TOOL_OUTPUTS)]
    shrunk = 0
    for i in old:
        content = messages[i].get("content") or ""
        if len(content) <= SHRINK_THRESHOLD:
            continue
        messages[i]["content"] = truncate(content, SHRINK_TO)
        shrunk += 1
    if shrunk:
        print(
            f"[context] ~{tokens} tokens is over the {MAX_CONTEXT_TOKENS} budget: "
            f"trimmed {shrunk} old tool output(s) ({chars_before} -> {context_size(messages)} chars)"
        )
    return shrunk


# ---------- tools ----------

def format_result(result):
    """Turn the sandbox result into text the model can read and act on."""
    parts = [f"exit_code: {result['exit_code']}"]
    if result["timed_out"]:
        parts.append(f"TIMED OUT: the command was killed after {CMD_TIMEOUT} seconds.")
    if result["stdout"]:
        parts.append("stdout:\n" + truncate(result["stdout"]))
    if result["stderr"]:
        parts.append("stderr:\n" + truncate(result["stderr"]))
    if result["exit_code"] != 0:
        parts.append("The command FAILED. Read the error above, fix the problem and try again.")
    return "\n".join(parts)


def tool_run_command(command):
    return format_result(sandbox.run_command(command, CMD_TIMEOUT))


def tool_write_file(path, content):
    root = sandbox.WORKDIR
    full = os.path.abspath(os.path.join(root, path))
    try:
        inside = os.path.commonpath([full, root]) == root
    except ValueError:
        inside = False
    if not inside:
        return "ERROR: path must stay inside the working directory."
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)
    return f"OK: wrote {len(content)} characters to {path}"


REGISTRY = {"run_command": tool_run_command, "write_file": tool_write_file}


def execute_tool(name, raw_args):
    """Never crash the loop: every failure becomes text the model can react to."""
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as e:
        return f"ERROR: tool arguments were not valid JSON: {e}"
    if name not in REGISTRY:
        return f"ERROR: unknown tool '{name}'. Available tools: {', '.join(REGISTRY)}"
    try:
        return REGISTRY[name](**args)
    except TypeError as e:
        return f"ERROR: bad arguments for {name}: {e}"
    except Exception as e:
        return f"ERROR: {name} crashed: {e}"


# ---------- LLM ----------

def call_llm(messages):
    """Returns (message, usage). usage is the token counts the API reports, or {}."""
    last_error = None
    for attempt in range(1, 4):
        try:
            response = requests.post(
                API_URL,
                headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
                json={
                    "model": MODEL,
                    "messages": messages,
                    "tools": TOOLS,
                    "tool_choice": "auto",
                },
                timeout=60,
            )
            if response.ok:
                data = response.json()
                return data["choices"][0]["message"], data.get("usage") or {}
            last_error = f"{response.status_code} {response.text}"
        except requests.RequestException as e:
            last_error = str(e)
        print(f"[llm] attempt {attempt} failed: {last_error[:300]}")
        time.sleep(2)
    raise RuntimeError("LLM call failed after 3 attempts: " + str(last_error))


# ---------- agent loop ----------

def system_prompt():
    if sandbox.BACKEND == "docker":
        shell = "Commands run in a Linux container (sh, Python 3.12, no network access)."
    else:
        shell = "Commands run in Windows cmd.exe. Use the command 'python' to run Python."
    return (
        "You are a coding agent. " + shell + " "
        "Your working directory is a workspace folder. Use write_file to create files "
        "and run_command to run them. If a command fails (non-zero exit code, stderr, "
        "or timeout), read the error, fix the cause and try again. "
        "Long command output is shortened: the middle is replaced by an 'omitted' note. "
        "When the task is done, reply with a short final answer and no tool call."
    )


def run_agent(task):
    """Runs the loop. Returns (final_answer, token_totals)."""
    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": task},
    ]
    totals = {"prompt": 0, "completion": 0, "calls": 0, "reported": 0}
    last_tokens = None  # real prompt size the API reported for the previous call
    last_chars = 0      # how long the history was (in characters) at that call

    for step in range(1, MAX_STEPS + 1):
        shrink_history(messages, estimate_tokens(messages, last_tokens, last_chars))
        msg, usage = call_llm(messages)
        last_chars = context_size(messages)  # size of what was just sent
        totals["calls"] += 1

        prompt_t = usage.get("prompt_tokens")
        completion_t = usage.get("completion_tokens") or 0
        if prompt_t is not None:
            last_tokens = prompt_t
            totals["prompt"] += prompt_t
            totals["completion"] += completion_t
            totals["reported"] += 1
            run_total = totals["prompt"] + totals["completion"]
            print(
                f"\n[tokens] call {step}: prompt={prompt_t} completion={completion_t} "
                f"| run total={run_total}"
            )
        else:
            last_tokens = None  # fall back to the character estimate
            print(f"\n[tokens] call {step}: the API did not report usage")

        messages.append(msg)
        calls = msg.get("tool_calls")
        if not calls:
            return msg.get("content") or "(no answer)", totals
        for call in calls:
            name = call["function"]["name"]
            raw_args = call["function"]["arguments"]
            print(f"[step {step}] tool call: {name} {raw_args[:200]}")
            result = execute_tool(name, raw_args)
            if len(result) > 500:
                preview = result[:200] + "\n   ...(console preview shortened)...\n" + result[-200:]
            else:
                preview = result
            print(f"[step {step}] result ({len(result)} chars sent to the model):\n{preview}")
            if "characters omitted" in result:
                print("[context] large output was truncated before reaching the model")
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )
    return "Stopped: reached MAX_STEPS.", totals


def print_token_summary(totals):
    if totals["reported"] == 0:
        print("\n[tokens] the API reported no usage, so there is no token total")
        return
    used = totals["prompt"] + totals["completion"]
    note = ""
    if totals["reported"] < totals["calls"]:
        note = f" (usage missing for {totals['calls'] - totals['reported']} call(s))"
    print(
        f"\n[tokens] run total: {used} "
        f"(prompt {totals['prompt']} + completion {totals['completion']}) "
        f"across {totals['calls']} LLM call(s){note}"
    )


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or (
        "Write a Python script primes.py that prints how many primes are below 1000, "
        "run it, and tell me the count."
    )
    print("Backend:", sandbox.BACKEND)
    answer, totals = run_agent(task)
    print("\nFINAL ANSWER:", answer)
    print_token_summary(totals)