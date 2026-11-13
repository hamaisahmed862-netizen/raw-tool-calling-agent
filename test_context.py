import agent

# 1. truncate keeps the head and the tail of a huge output
text = "".join(f"{i}\n" for i in range(1, 100001))
short = agent.truncate(text)
print("truncate:", len(text), "->", len(short), "characters")
print("starts with:", short[:12].split(), "| ends with:", short.split()[-1])
assert short.split()[-1] == "100000"

# 2. a flooding command becomes a small observation
result = {"exit_code": 0, "stdout": text, "stderr": "", "timed_out": False}
observation = agent.format_result(result)
print("format_result observation:", len(observation), "characters")

# 3. shrink_history trims old long outputs, keeps short and recent ones
agent.MAX_CONTEXT_CHARS = 5000
big = "exit_code: 0\nstdout:\n" + ("x" * 1800)
small = "exit_code: 0\nstdout:\none\n"
messages = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
]
for n, content in enumerate([small, big, big, big, big]):
    messages.append({"role": "tool", "tool_call_id": str(n), "content": content})

before = agent.context_size(messages)
agent.shrink_history(messages)
after = agent.context_size(messages)
lengths = [len(m["content"]) for m in messages if m["role"] == "tool"]
print("history:", before, "->", after, "characters")
print("tool output lengths after shrinking:", lengths)
assert lengths[0] == len(small)   # short old output untouched
assert lengths[1] < 450 and lengths[2] < 450  # old long outputs trimmed
assert lengths[3] == len(big) and lengths[4] == len(big)  # two newest untouched
assert after < before
print("All checks passed.")