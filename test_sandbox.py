from sandbox import run_command, BACKEND

TESTS = [
    ("success", 'python -c "print(\'hello from the sandbox\')"', 10),
    ("non-zero exit code", 'python -c "import sys; sys.exit(3)"', 10),
    ("stderr output", 'python -c "import sys; sys.stderr.write(\'boom\')"', 10),
    ("infinite loop (timeout)", 'python -c "while True: pass"', 3),
]

print("Backend:", BACKEND)
for label, command, timeout in TESTS:
    print("\n---", label, "---")
    print("command:", command)
    print(run_command(command, timeout))