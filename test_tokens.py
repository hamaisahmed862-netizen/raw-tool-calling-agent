"""Checks the token accounting in run_agent with a fake API (no key, no network, no tokens spent)."""
import json
import os

os.environ["SANDBOX"] = "subprocess"
os.environ.setdefault("GROQ_API_KEY", "test")

import agent


class FakeResponse:
    def __init__(self, data):
        self.ok = True
        self.status_code = 200
        self.text = ""
        self._data = data

    def json(self):
        return self._data


def tool_call(call_id, name, args):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def fake_api(replies):
    """Make requests.post return the given replies one by one."""
    queue = list(replies)

    def fake_post(*args, **kwargs):
        return FakeResponse(queue.pop(0))

    agent.requests.post = fake_post


def reply(message, usage=None):
    data = {"choices": [{"message": message}]}
    if usage is not None:
        data["usage"] = usage
    return data


# 1. usage is read from every call and added up
fake_api([
    reply({"role": "assistant", "content": None,
           "tool_calls": [tool_call("c1", "write_file", {"path": "hello.py", "content": "print('hi')\n"})]},
          {"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340}),
    reply({"role": "assistant", "content": None,
           "tool_calls": [tool_call("c2", "run_command", {"command": "python hello.py"})]},
          {"prompt_tokens": 380, "completion_tokens": 30, "total_tokens": 410}),
    reply({"role": "assistant", "content": "done"},
          {"prompt_tokens": 450, "completion_tokens": 10, "total_tokens": 460}),
])
answer, totals = agent.run_agent("say hi")
print("answer:", answer, "| totals:", totals)
assert answer == "done"
assert totals == {"prompt": 1130, "completion": 80, "calls": 3, "reported": 3}
agent.print_token_summary(totals)

# 2. an API that reports no usage does not break anything
fake_api([reply({"role": "assistant", "content": "no usage here"})])
answer, totals = agent.run_agent("anything")
assert answer == "no usage here"
assert totals["calls"] == 1 and totals["reported"] == 0
agent.print_token_summary(totals)

# 3. a real token count that is over budget triggers trimming on the next call
agent.MAX_CONTEXT_TOKENS = 500
long_out = "python -c \"print('y' * 1500)\""
fake_api([
    reply({"role": "assistant", "content": None,
           "tool_calls": [tool_call("a", "run_command", {"command": long_out})]},
          {"prompt_tokens": 100, "completion_tokens": 10}),
    reply({"role": "assistant", "content": None,
           "tool_calls": [tool_call("b", "run_command", {"command": long_out})]},
          {"prompt_tokens": 900, "completion_tokens": 10}),
    reply({"role": "assistant", "content": None,
           "tool_calls": [tool_call("c", "run_command", {"command": long_out})]},
          {"prompt_tokens": 1000, "completion_tokens": 10}),
    reply({"role": "assistant", "content": "finished"},
          {"prompt_tokens": 1100, "completion_tokens": 10}),
])
answer, totals = agent.run_agent("trim test")
assert answer == "finished"
assert totals["prompt"] == 100 + 900 + 1000 + 1100
print("All checks passed.")