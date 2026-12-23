"""The four tools the model can call, and the text it gets back.

Every reply is short plain text: tool output is most of what the model reads,
and the small model has to be trained on a free GPU with limited memory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .container.runner import RunnerError

MAX_TEXT = 8000
MAX_SHOWN_FAILURES = 5
TEST_TIMEOUT = 120  # seconds


def _schema(name: str, description: str, required: list[str], /, **properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


SCHEMAS = [
    _schema(
        "read_file",
        "Read part of a file, with line numbers. Long files come back in pieces.",
        ["path"],
        path={"type": "string", "description": "Path from the repository root."},
        start={"type": "integer", "description": "First line to read. Default 1."},
        end={"type": "integer", "description": "Last line to read."},
    ),
    _schema(
        "find_symbol",
        "Find where functions, methods and classes are defined.",
        ["name"],
        name={"type": "string", "description": "All or part of a name, such as 'get' or 'Session.get'."},
    ),
    _schema(
        "edit_file",
        "Replace text in a source file. The old text must occur exactly once. Tests are read-only.",
        ["path", "old", "new"],
        path={"type": "string", "description": "Path from the repository root."},
        old={"type": "string", "description": "Exact text to replace, without line numbers."},
        new={"type": "string", "description": "Text to put in its place. Empty to delete."},
    ),
    _schema(
        "run_tests",
        "Run tests and show what fails.",
        ["targets"],
        targets={
            "type": "array",
            "items": {"type": "string"},
            "description": "Test files or single tests, such as 'tests/test_a.py::test_b'.",
        },
    ),
]
_PARAMETERS = {s["function"]["name"]: s["function"]["parameters"] for s in SCHEMAS}
_MAY_BE_EMPTY = {"new"}


@dataclass(frozen=True)
class Observation:
    """A tool's reply. `error` is None, or a short name for what went wrong."""

    text: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _parse(name: str, arguments: dict | str) -> tuple[dict, str | None]:
    """The arguments, and what is wrong with the call (None if nothing)."""
    if name not in _PARAMETERS:
        return {}, f"there is no tool named {name}; the tools are {', '.join(_PARAMETERS)}"
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError as error:
            return {}, f"the arguments are not valid JSON: {error}"
    if not isinstance(arguments, dict):
        return {}, "the arguments must be a JSON object"

    properties = _PARAMETERS[name]["properties"]
    for key in _PARAMETERS[name]["required"]:
        if key not in arguments:
            return {}, f"missing {key}"
    for key, value in arguments.items():
        if key not in properties:
            return {}, f"unknown argument {key}; {name} takes {', '.join(properties)}"
        kind = properties[key]["type"]
        if kind == "integer" and type(value) is not int:
            return {}, f"{key} must be an integer"
        if kind == "string" and not isinstance(value, str):
            return {}, f"{key} must be a string"
        if kind == "array" and not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
            return {}, f"{key} must be a list of strings"
        if kind != "integer" and not value and key not in _MAY_BE_EMPTY:
            return {}, f"{key} must not be empty"
    return arguments, None


def run_tool(sandbox, editable: str, name: str, arguments: dict | str) -> Observation:
    """Carry out one tool call from the model.

    Mistakes by the model come back as an Observation it can learn from. A
    broken sandbox raises SandboxError instead: that is not the model's doing,
    and must not end up in its training data or its score.
    """
    parsed, problem = _parse(name, arguments)
    if problem:
        return Observation(f"Invalid call: {problem}", "invalid_call")
    try:
        observation = _TOOLS[name](sandbox, editable, parsed)
    except RunnerError as error:
        observation = Observation(f"Error: {error}", error.kind)
    return Observation(_shorten(observation.text), observation.error)


def _shorten(text: str) -> str:
    if len(text) <= MAX_TEXT:
        return text
    note = "\n(cut short)"
    return text[: MAX_TEXT - len(note)] + note


def _read_file(sandbox, editable, arguments) -> Observation:
    found = sandbox.call("read", **arguments)
    first = found["start"]
    last = first + len(found["lines"]) - 1
    text = [f"{found['path']}, lines {first}-{last} of {found['total']}"]
    text += [f"{number}: {line}" for number, line in enumerate(found["lines"], first)]
    if found["next"]:
        text.append(f"(more: continue with start={found['next']})")
    return Observation("\n".join(text))


def _find_symbol(sandbox, editable, arguments) -> Observation:
    found = sandbox.call("find", **arguments)
    text = [f"{m['path']}:{m['start']}-{m['end']}  {m['name']}  {m['signature']}" for m in found["matches"]]
    if found["count"] > len(text):
        text.append(f"({found['count']} matches; showing {len(text)}. Use a longer name.)")
    if found["unparsed"]:
        text.append(f"(not searched, invalid Python: {', '.join(found['unparsed'][:5])})")
    if not found["matches"]:
        return Observation("\n".join([f"No definition matches {arguments['name']}", *text]), "not_found")
    return Observation("\n".join(text))


def _edit_file(sandbox, editable, arguments) -> Observation:
    return Observation(sandbox.call("edit", editable=editable, **arguments)["diff"])


def _run_tests(sandbox, editable, arguments) -> Observation:
    run = sandbox.call("test", timeout=TEST_TIMEOUT, **arguments)
    if run["status"] == "timed_out":
        during = f" while running {run['running']}" if run["running"] else ""
        return Observation(f"Stopped after {TEST_TIMEOUT} seconds{during}", "timed_out")
    if run["status"] == "crashed":
        during = f" while running {run['running']}" if run["running"] else ""
        return Observation(f"The test process died{during}\n{run['output']}", "crashed")

    outcomes = list(run["outcomes"].values())
    counts = {kind: outcomes.count(kind) for kind in ("passed", "failed", "skipped")}
    text = [", ".join(f"{count} {kind}" for kind, count in counts.items())]
    for failure in run["failures"][:MAX_SHOWN_FAILURES]:
        text += ["", f"FAILED {failure['test']}", failure["error"], *failure["frames"][-5:]]
    hidden = [failure["test"] for failure in run["failures"][MAX_SHOWN_FAILURES:]]
    if hidden:
        text += ["", f"Also failed: {', '.join(hidden[:10])}" + (", ..." if len(hidden) > 10 else "")]
    if counts["failed"]:
        return Observation("\n".join(text), "tests_failed")
    if not counts["passed"]:
        return Observation("\n".join(text), "nothing_ran")
    return Observation("\n".join(text))


_TOOLS = {
    "read_file": _read_file,
    "find_symbol": _find_symbol,
    "edit_file": _edit_file,
    "run_tests": _run_tests,
}
