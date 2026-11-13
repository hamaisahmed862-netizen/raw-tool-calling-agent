import os
import shutil
import signal
import subprocess
import uuid

WORKDIR = os.path.abspath("workspace")
DOCKER_IMAGE = "python:3.12-slim"


def docker_available():
    if shutil.which("docker") is None:
        return False
    try:
        result = subprocess.run(["docker", "info"], capture_output=True, timeout=15)
        return result.returncode == 0
    except Exception:
        return False


def get_backend():
    mode = os.environ.get("SANDBOX", "auto")
    if mode == "docker":
        return "docker"
    if mode == "subprocess":
        return "subprocess"
    return "docker" if docker_available() else "subprocess"


BACKEND = get_backend()


def _kill_tree(proc):
    """Kill the process and everything it started."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _execute(args, timeout, shell=False, cwd=None, container=None):
    kwargs = {}
    if os.name != "nt":
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        args,
        shell=shell,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        **kwargs,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return {
            "exit_code": proc.returncode,
            "stdout": out,
            "stderr": err,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        if container:
            subprocess.run(["docker", "kill", container], capture_output=True)
        _kill_tree(proc)
        try:
            out, err = proc.communicate(timeout=5)
        except Exception:
            out, err = "", ""
        return {
            "exit_code": -1,
            "stdout": out or "",
            "stderr": (err or "") + f"\n[killed: exceeded {timeout}s timeout]",
            "timed_out": True,
        }


def _run_docker(command, timeout):
    name = "agent-" + uuid.uuid4().hex[:8]
    args = [
        "docker", "run", "--rm",
        "--name", name,
        "--network", "none",
        "--memory", "256m",
        "--cpus", "1",
        "--pids-limit", "64",
        "-v", f"{WORKDIR}:/work",
        "-w", "/work",
        DOCKER_IMAGE,
        "sh", "-c", command,
    ]
    return _execute(args, timeout, container=name)


def _run_subprocess(command, timeout):
    return _execute(command, timeout, shell=True, cwd=WORKDIR)


def run_command(command, timeout=10):
    """Run a shell command in the sandbox.

    Returns a dict: exit_code, stdout, stderr, timed_out, backend.
    """
    os.makedirs(WORKDIR, exist_ok=True)
    if BACKEND == "docker":
        result = _run_docker(command, timeout)
    else:
        result = _run_subprocess(command, timeout)
    result["backend"] = BACKEND
    return result