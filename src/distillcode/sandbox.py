"""A disposable Docker container holding the target library, with no network."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .container.runner import RunnerError

REPO = "/workspace/repo"
TOOLS = "/opt/distillcode"
GRACE = 30  # seconds on top of a test run's own time limit


class SandboxError(RuntimeError):
    """Docker or the container failed. Never the model's mistake."""


def _docker(*args: str, input: str | None = None, timeout: int = 120) -> str:
    try:
        done = subprocess.run(
            ["docker", *args], input=input, capture_output=True, encoding="utf-8", timeout=timeout
        )
    except FileNotFoundError as error:
        raise SandboxError("Docker is not installed") from error
    except subprocess.TimeoutExpired as error:
        raise SandboxError(f"docker {args[0]} took more than {timeout} seconds") from error
    if done.returncode != 0:
        raise SandboxError(f"docker {args[0]} failed: {done.stderr.strip()[-500:]}")
    return done.stdout


class Sandbox:
    """Use as a context manager: starts from the image, and is deleted on exit."""

    def __init__(self, image: str):
        self.image = image
        self.container = ""

    def __enter__(self) -> Sandbox:
        self.container = _docker(
            "run", "--detach", "--init", "--pull", "never",
            "--network", "none", "--memory", "2g", "--pids-limit", "512",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            self.image,
        ).strip()  # fmt: skip
        try:
            _docker("cp", f"{Path(__file__).parent / 'container'}/.", f"{self.container}:{TOOLS}")
        except SandboxError:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc) -> None:
        subprocess.run(["docker", "rm", "--force", self.container], capture_output=True)

    def call(self, action: str, **args) -> dict:
        """Run one action of container/runner.py. Raises RunnerError if it refuses."""
        output = _docker(
            "exec", "--interactive", self.container, "python", f"{TOOLS}/runner.py",
            input=json.dumps({"action": action, "root": REPO, "args": args}),
            timeout=args.get("timeout", 60) + GRACE,
        )  # fmt: skip
        try:
            answer = json.loads(output)
        except ValueError as error:
            raise SandboxError(f"unreadable answer from the container: {output[-500:]}") from error
        if "error" in answer:
            raise RunnerError(answer["error"], answer["message"])
        return answer["result"]
