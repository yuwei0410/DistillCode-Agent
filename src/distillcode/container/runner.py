"""Runs inside the sandbox container: reads, searches, edits and tests the repo.

One JSON request on stdin, one JSON answer on stdout. Standard library only,
because the container holds nothing but Python and the target library.
"""

from __future__ import annotations

import ast
import difflib
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_READ_LINES = 200
MAX_READ_CHARS = 6000
MAX_MATCHES = 20
SKIP_DIRS = {".git", "__pycache__", "build", "dist", "node_modules", ".venv", "venv"}


class RunnerError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


# --- paths -----------------------------------------------------------------


def _resolve(root: Path, path: str) -> Path:
    root = root.resolve()
    full = (root / path).resolve()
    if path.startswith("-") or ".." in Path(path).parts or not full.is_relative_to(root):
        raise RunnerError("bad_path", f"{path} is not a path inside the repository")
    return full


def _existing_file(root: Path, path: str) -> Path:
    full = _resolve(root, path)
    if not full.is_file():
        raise RunnerError("not_found", f"there is no file {path}")
    return full


def _require_editable(root: Path, path: str, editable: str) -> Path:
    full = _resolve(root, path)
    if not full.is_relative_to(_resolve(root, editable)):
        raise RunnerError("read_only", f"{path} is read-only; only files in {editable} can be edited")
    return full


def _python_files(top: Path):
    for folder, dirs, names in os.walk(top):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(names):
            if name.endswith(".py"):
                yield Path(folder, name)


# --- read ------------------------------------------------------------------


def read(root: Path, path: str, start: int = 1, end: int | None = None) -> dict:
    lines = _existing_file(root, path).read_text("utf-8", "replace").splitlines()
    if not lines:
        return {"path": path, "start": 1, "lines": [], "total": 0, "next": None}
    if start < 1 or start > len(lines) or (end is not None and end < start):
        raise RunnerError(
            "bad_range", f"cannot read lines {start} to {end or 'end'}: {path} has {len(lines)} lines"
        )
    last = min(end or len(lines), len(lines), start + MAX_READ_LINES - 1)
    chosen, size = [], 0
    for line in lines[start - 1 : last]:
        if chosen and size + len(line) > MAX_READ_CHARS:
            break
        chosen.append(line[:MAX_READ_CHARS])
        size += len(line)
    following = start + len(chosen)
    return {
        "path": path,
        "start": start,
        "lines": chosen,
        "total": len(lines),
        "next": following if following <= len(lines) else None,
    }


# --- find ------------------------------------------------------------------


def _definitions(node: ast.AST, prefix: str = ""):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield prefix + child.name, child
            yield from _definitions(child, f"{prefix}{child.name}.")
        else:
            yield from _definitions(child, prefix)


def _signature(node) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(base) for base in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    keyword = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{keyword} {node.name}({ast.unparse(node.args)})"


def find(root: Path, name: str) -> dict:
    exact, partial, unparsed = [], [], []
    root = root.resolve()
    for file in _python_files(root):
        path = file.relative_to(root).as_posix()
        try:
            tree = ast.parse(file.read_text("utf-8", "replace"))
        except (SyntaxError, ValueError):
            unparsed.append(path)
            continue
        for qualified, node in _definitions(tree):
            if name.lower() not in qualified.lower():
                continue
            match = {
                "name": qualified,
                "path": path,
                "start": node.lineno,
                "end": node.end_lineno,
                "signature": _signature(node),
            }
            is_exact = name in (qualified, node.name)
            (exact if is_exact else partial).append(match)
    matches = exact + partial
    return {"matches": matches[:MAX_MATCHES], "count": len(matches), "unparsed": unparsed}


# --- edit ------------------------------------------------------------------


def _syntax_error(text: str) -> str | None:
    try:
        ast.parse(text)
    except SyntaxError as error:
        return f"line {error.lineno}: {error.msg}"
    except ValueError as error:
        return str(error)
    return None


def edit(root: Path, path: str, old: str, new: str, editable: str) -> dict:
    """Replace `old`, which must occur exactly once, with `new`."""
    _require_editable(root, path, editable)
    file = _existing_file(root, path)
    before = file.read_bytes().decode("utf-8")
    count = before.count(old)
    if count == 0:
        raise RunnerError(
            "no_match",
            f"that text is not in {path}; copy it exactly, with its indentation and without line numbers",
        )
    if count > 1:
        lines, position = [], before.find(old)
        while position != -1 and len(lines) < 10:
            lines.append(str(before.count("\n", 0, position) + 1))
            position = before.find(old, position + len(old))
        raise RunnerError(
            "ambiguous",
            f"that text occurs {count} times in {path}, at lines {', '.join(lines)}; include more lines around it",
        )
    after = before.replace(old, new)
    problem = _syntax_error(after) if path.endswith(".py") else None
    if problem:
        raise RunnerError("syntax_error", f"not applied: {path} would no longer be valid Python ({problem})")
    file.write_bytes(after.encode("utf-8"))
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), path, path, lineterm="", n=2)
    return {"path": path, "diff": "\n".join(diff)}


# --- test ------------------------------------------------------------------


def test(root: Path, targets: list[str], timeout: int = 120) -> dict:
    """Run pytest and report each test's outcome, as recorded by report_plugin."""
    for target in targets:
        if not _resolve(root, target.split("::")[0]).exists():
            raise RunnerError("not_found", f"there is no test file {target.split('::')[0]}")

    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder, "report.jsonl")
        report.touch()
        log = Path(folder, "output.txt")
        with log.open("wb") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "pytest", "--tb=short", "-p", "no:cacheprovider",
                 "-p", "report_plugin", "--rootdir", str(root), "--", *targets],
                cwd=root,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={
                    **os.environ,
                    "DISTILLCODE_REPORT": str(report),
                    "PYTHONPATH": str(Path(__file__).parent),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONHASHSEED": "0",
                },
            )
            try:
                process.wait(timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                # Also ends anything the tests left running in the background.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        events = []
        for line in report.read_text("utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass  # a line cut short when the process was killed
        tail = log.read_text("utf-8", "replace")[-1500:]

    outcomes, failures, running, exit_code = {}, [], None, None
    for event in events:
        if "running" in event:
            running = event["running"]
        elif "outcome" in event:
            outcomes[event["test"]] = event["outcome"]
            if event["outcome"] == "failed":
                failures.append({key: event[key] for key in ("test", "error", "frames")})
        else:
            exit_code = event["exit_code"]

    if timed_out:
        status = "timed_out"
    elif exit_code is None:
        status = "crashed"
    elif exit_code == 4:  # pytest could not find one of the targets
        raise RunnerError("not_found", f"pytest could not find that test: {tail.strip()[-300:]}")
    else:
        status, running = "finished", None
    return {
        "status": status,
        "running": running,
        "outcomes": outcomes,
        "failures": failures,
        "output": tail if status == "crashed" else "",
    }


# --- files in and out ------------------------------------------------------


def snapshot(root: Path, directory: str) -> dict:
    root = root.resolve()
    return {
        "files": {
            file.relative_to(root).as_posix(): file.read_bytes().decode("utf-8", "replace")
            for file in _python_files(_resolve(root, directory))
        }
    }


def write(root: Path, files: dict[str, str], editable: str) -> dict:
    resolved = {_require_editable(root, path, editable): text for path, text in files.items()}
    for file, text in resolved.items():
        file.write_bytes(text.encode("utf-8"))
    return {"written": len(resolved)}


ACTIONS = {"read": read, "find": find, "edit": edit, "test": test, "snapshot": snapshot, "write": write}


def main() -> None:
    request = json.load(sys.stdin)
    try:
        result = ACTIONS[request["action"]](Path(request["root"]), **request["args"])
        answer = {"result": result}
    except RunnerError as error:
        answer = {"error": error.kind, "message": str(error)}
    json.dump(answer, sys.stdout)


if __name__ == "__main__":
    main()
