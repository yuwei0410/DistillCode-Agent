"""The sandbox in real Docker, on the real target library."""

import dataclasses
import subprocess

import pytest

from distillcode import tools
from distillcode.container.runner import RunnerError
from distillcode.sandbox import Sandbox, SandboxError
from distillcode.tasks import REQUESTS, Edit, build_task, grade, open_task

pytestmark = pytest.mark.docker
IMAGE = REQUESTS.image
UTILS = "src/requests/utils.py"


@pytest.fixture(scope="module", autouse=True)
def image():
    try:
        found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0
    except FileNotFoundError:
        found = False
    if not found:
        pytest.skip(f"no Docker image {IMAGE}; see README.md")


def in_container(sandbox, code):
    return subprocess.run(
        ["docker", "exec", sandbox.container, "python", "-c", code], capture_output=True, text=True
    )


def test_actions_run_on_the_library():
    with Sandbox(IMAGE) as sandbox:
        assert sandbox.call("read", path=UTILS)["total"] > 1000


def test_action_errors_come_back_as_runner_errors():
    with Sandbox(IMAGE) as sandbox, pytest.raises(RunnerError) as caught:
        sandbox.call("read", path="nope.py")
    assert caught.value.kind == "not_found"


def test_large_edits_get_through():
    with Sandbox(IMAGE) as sandbox:
        text = "# " + "é" * 300_000 + "\n"
        sandbox.call("write", files={UTILS: text}, editable="src/requests")
        assert sandbox.call("snapshot", directory="src/requests")["files"][UTILS] == text


def test_each_sandbox_starts_fresh():
    with Sandbox(IMAGE) as sandbox:
        sandbox.call("write", files={UTILS: ""}, editable="src/requests")
    with Sandbox(IMAGE) as sandbox:
        assert sandbox.call("read", path=UTILS)["total"] > 1000


def test_there_is_no_network():
    with Sandbox(IMAGE) as sandbox:
        done = in_container(sandbox, "import socket; socket.create_connection(('1.1.1.1', 443), 5)")
    assert "unreachable" in done.stderr


def test_the_container_is_removed_afterwards():
    with Sandbox(IMAGE) as sandbox:
        pass
    assert subprocess.run(["docker", "inspect", sandbox.container], capture_output=True).returncode != 0


def test_a_missing_image_is_a_sandbox_error():
    with pytest.raises(SandboxError, match="distillcode/nope"):
        Sandbox("distillcode/nope").__enter__()


def test_a_container_that_dies_is_a_sandbox_error_not_the_models_mistake():
    with Sandbox(IMAGE) as sandbox:
        subprocess.run(["docker", "kill", sandbox.container], capture_output=True, check=True)
        with pytest.raises(SandboxError):
            tools.run_tool(sandbox, "src/requests", "read_file", {"path": UTILS})


def test_a_planted_bug_can_be_repaired_and_graded():
    target = dataclasses.replace(REQUESTS, tests=("tests/test_utils.py", "tests/test_structures.py"))
    bug = Edit(UTILS, "value = value[1:-1]", "value = value[1:]")
    task = build_task(target, "requests-1", [bug])
    with open_task(task, target) as workspace:
        assert not grade(task, target, workspace.solution()).resolved
        fix = {"path": UTILS, "old": bug.new, "new": bug.old}
        assert tools.run_tool(workspace.sandbox, target.source_dir, "edit_file", fix).ok
        assert grade(task, target, workspace.solution()).resolved
