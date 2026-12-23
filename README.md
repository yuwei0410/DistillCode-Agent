# DistillCode-Agent

A code-repair agent whose successful runs train a small open model to repair code.

**Status:** the foundation is done: sandbox, tools, tasks and grader. The agent loop
comes next. See [plan.md](plan.md).

## Setup

You need Python 3.10 or later and Docker, on Linux, macOS or WSL2.

```bash
docker build -t distillcode/requests targets/requests
```

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

`pytest -m "not docker"` runs only the tests that need no Docker.

## Example

Plant a bug in `requests`, repair it with the agent's tools, and grade the repair:

```python
from distillcode.tasks import REQUESTS, Edit, build_task, grade, open_task
from distillcode.tools import run_tool

path = "src/requests/utils.py"
bug = Edit(path, old="value = value[1:-1]", new="value = value[1:]")
task = build_task(REQUESTS, "requests-1", [bug])  # runs the full test suite twice
print(task.statement)

with open_task(task, REQUESTS) as workspace:
    fix = {"path": path, "old": bug.new, "new": bug.old}
    print(run_tool(workspace.sandbox, REQUESTS.source_dir, "edit_file", fix).text)
    solution = workspace.solution()

print(grade(task, REQUESTS, solution).resolved)  # True
```

## Layout

| Path | What it does |
|:--|:--|
| `targets/requests/` | Docker image of the library that gets repaired |
| `src/distillcode/sandbox.py` | Starts and removes the sealed container |
| `src/distillcode/container/` | Code that runs inside the container |
| `src/distillcode/tools.py` | The four tools the model can call |
| `src/distillcode/tasks.py` | Building tasks and grading repairs |

## Known limits

- The grader runs the agent's code in the same process as the tests, so code written
  to attack pytest itself could still fool it. Read a sample of accepted runs.
- The agent can search for definitions but not for arbitrary text.
