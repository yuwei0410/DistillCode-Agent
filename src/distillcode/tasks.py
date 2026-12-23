"""Repair tasks: a library with a planted bug, and a grader the agent cannot fool.

A task records which tests the bug breaks and which must keep passing. Only the
source files the agent changed are graded, in a new container with the original
tests, so nothing else the agent did can affect its score.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass

from .container.runner import RunnerError
from .sandbox import Sandbox

MAX_STATEMENT_FAILURES = 3


class TaskError(ValueError):
    """The bug or solution cannot be used."""


@dataclass(frozen=True)
class Target:
    """A library to plant bugs in."""

    name: str
    image: str
    source_dir: str  # the only directory the agent may edit
    tests: tuple[str, ...]
    timeout: int = 300  # seconds for the whole test suite

    def open(self) -> Sandbox:
        return Sandbox(self.image)


REQUESTS = Target("requests", "distillcode/requests", "src/requests", ("tests",))


@dataclass(frozen=True)
class Edit:
    """Replace `old`, which occurs once in the file, with `new`."""

    path: str
    old: str
    new: str


@dataclass(frozen=True)
class Task:
    id: str
    target: str
    bug: list[Edit]
    statement: str  # what the agent is told
    must_fix: list[str]  # tests the bug breaks
    must_keep: list[str]  # tests that pass with and without the bug

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> Task:
        fields = json.loads(text)
        fields["bug"] = [Edit(**edit) for edit in fields["bug"]]
        return cls(**fields)


@dataclass(frozen=True)
class Grade:
    still_failing: list[str]
    newly_broken: list[str]
    status: str  # how the test run ended

    @property
    def resolved(self) -> bool:
        return self.status == "finished" and not self.still_failing and not self.newly_broken


class Workspace:
    """A sandbox with the bug planted, ready for the agent."""

    def __init__(self, sandbox, target: Target):
        self.sandbox = sandbox
        self._target = target
        self._start = self._files()

    def _files(self) -> dict[str, str]:
        return self.sandbox.call("snapshot", directory=self._target.source_dir)["files"]

    def solution(self) -> dict[str, str]:
        """The source files the agent has changed, with their new contents."""
        return {path: text for path, text in self._files().items() if self._start.get(path) != text}


@contextmanager
def _open_with_edits(target: Target, edits: list[Edit]):
    with target.open() as sandbox:
        try:
            for edit in edits:
                sandbox.call("edit", editable=target.source_dir, **asdict(edit))
        except RunnerError as error:
            raise TaskError(f"cannot plant the bug: {error}") from error
        yield sandbox


@contextmanager
def open_task(task: Task, target: Target):
    with _open_with_edits(target, task.bug) as sandbox:
        yield Workspace(sandbox, target)


def _run_suite(target: Target, sandbox) -> dict:
    return sandbox.call("test", targets=list(target.tests), timeout=target.timeout)


def _passed(run: dict) -> set[str]:
    return {test for test, outcome in run["outcomes"].items() if outcome == "passed"}


def passing_tests(target: Target) -> set[str]:
    """The tests that pass when no bug is planted."""
    with target.open() as sandbox:
        run = _run_suite(target, sandbox)
    if run["status"] != "finished":
        raise TaskError(f"the suite of {target.name} {run['status']} without any bug planted")
    return _passed(run)


def build_task(target: Target, id: str, bug: list[Edit], healthy: set[str] | None = None) -> Task:
    """Plant a bug and find out what it breaks.

    Pass the result of `passing_tests` as `healthy` when building many tasks.
    """
    if healthy is None:
        healthy = passing_tests(target)
    with _open_with_edits(target, bug) as sandbox:
        run = _run_suite(target, sandbox)
    if run["status"] != "finished":
        raise TaskError(f"with the bug planted, the test suite {run['status']}")
    must_keep = healthy & _passed(run)
    must_fix = healthy - must_keep
    if not must_fix:
        raise TaskError("no test notices this bug")
    if not must_keep:
        raise TaskError("this bug breaks every test")
    return Task(id, target.name, bug, _statement(must_fix, run), sorted(must_fix), sorted(must_keep))


def _statement(must_fix: set[str], run: dict) -> str:
    failures = [f for f in run["failures"] if f["test"] in must_fix]
    text = [f"{len(must_fix)} test(s) that should pass are failing. Fix the source code."]
    for failure in failures[:MAX_STATEMENT_FAILURES]:
        text += ["", failure["test"], failure["error"]]
    return "\n".join(text)


def grade(task: Task, target: Target, solution: dict[str, str]) -> Grade:
    with _open_with_edits(target, task.bug) as sandbox:
        try:
            sandbox.call("write", files=solution, editable=target.source_dir)
        except RunnerError as error:
            raise TaskError(f"cannot grade this solution: {error}") from error
        run = _run_suite(target, sandbox)
    passed = _passed(run)
    return Grade(
        still_failing=[test for test in task.must_fix if test not in passed],
        newly_broken=[test for test in task.must_keep if test not in passed],
        status=run["status"],
    )
