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


def build_history():
    big = "exit_code: 0\nstdout:\n" + ("x" * 1800)
    small = "exit_code: 0\nstdout:\none\n"
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    for n, content in enumerate([small, big, big, big, big]):
        messages.append({"role": "tool", "tool_call_id": str(n), "content": content})
    return messages, small, big


# 3. shrink_history trims old long outputs, keeps short and recent ones
agent.MAX_CONTEXT_TOKENS = 1250  # about 5000 characters
messages, small, big = build_history()
before = agent.context_size(messages)
trimmed = agent.shrink_history(messages)
after = agent.context_size(messages)
lengths = [len(m["content"]) for m in messages if m["role"] == "tool"]
print("history:", before, "->", after, "characters;", trimmed, "output(s) trimmed")
print("tool output lengths after shrinking:", lengths)
assert trimmed == 2
assert lengths[0] == len(small)   # short old output untouched
assert lengths[1] < 450 and lengths[2] < 450  # old long outputs trimmed
assert lengths[3] == len(big) and lengths[4] == len(big)  # two newest untouched
assert after < before

# 4. token estimate: characters only, or real API count plus the change since
messages, _, _ = build_history()
chars = agent.context_size(messages)
assert agent.estimate_tokens(messages) == chars // agent.CHARS_PER_TOKEN
est = agent.estimate_tokens(messages, last_tokens=1000, last_chars=chars - 400)
assert est == 1000 + 400 // agent.CHARS_PER_TOKEN, est
print("estimate_tokens: chars only =", chars // agent.CHARS_PER_TOKEN, "| with API count =", est)

# 5. a real token count decides whether to trim, regardless of character count
agent.MAX_CONTEXT_TOKENS = 4000
messages, _, _ = build_history()
assert agent.shrink_history(messages, tokens=100) == 0     # under budget: nothing trimmed
assert agent.shrink_history(messages, tokens=5000) == 2    # over budget: old long ones trimmed
print("shrink_history follows the token count it is given")

print("All checks passed.")