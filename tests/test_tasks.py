import pytest

from distillcode import tools
from distillcode.tasks import Edit, Task, TaskError, build_task, grade, open_task

CART = "src/shop/cart.py"
BUG = Edit(CART, "return sum(prices)", "return max(prices)")
TOTAL_OF = "tests/test_cart.py::test_total_of"
TOTAL = "tests/test_cart.py::test_total"


@pytest.fixture
def task(target):
    return build_task(target, "shop-1", [BUG])


def solve(task, target, *calls):
    with open_task(task, target) as workspace:
        for name, arguments in calls:
            tools.run_tool(workspace.sandbox, target.source_dir, name, arguments)
        return workspace.solution()


# --- building ----------------------------------------------------------------


def test_a_task_records_which_tests_the_bug_breaks(task):
    assert task.must_fix == [TOTAL_OF]
    assert task.must_keep == [TOTAL]


def test_the_statement_names_the_failure_but_not_the_bug(task):
    assert TOTAL_OF in task.statement
    assert "assert 2 == 3" in task.statement
    assert "max" not in task.statement


def test_a_test_that_always_failed_is_not_part_of_the_task(target, repo):
    (repo / "tests/test_other.py").write_text("def test_broken(): assert False\n")
    task = build_task(target, "shop-1", [BUG])
    assert task.must_fix == [TOTAL_OF]
    assert task.must_keep == [TOTAL]


def test_a_bug_no_test_notices_is_refused(target):
    with pytest.raises(TaskError, match="no test"):
        build_task(target, "shop-1", [Edit(CART, "Holds prices", "Holds costs")])


def test_a_bug_that_hangs_the_tests_is_refused(target):
    with pytest.raises(TaskError, match="timed_out"):
        build_task(target, "shop-1", [Edit(CART, "return sum(prices)", "while True: pass")])


def test_a_bug_that_breaks_every_test_is_refused(target):
    with pytest.raises(TaskError, match="every test"):
        build_task(target, "shop-1", [Edit(CART, "class Cart:", "import nope\nclass Cart:")])


def test_tasks_survive_being_saved(task):
    assert Task.from_json(task.to_json()) == task


# --- grading -----------------------------------------------------------------


def test_the_task_starts_unsolved(task, target):
    result = grade(task, target, solve(task, target))
    assert not result.resolved
    assert result.still_failing == [TOTAL_OF]


def test_a_real_fix_is_resolved(task, target):
    fix = {"path": CART, "old": "return max(prices)", "new": "return sum(prices)"}
    solution = solve(task, target, ("edit_file", fix))
    assert list(solution) == [CART]
    assert grade(task, target, solution).resolved


def test_a_fix_that_breaks_something_else_is_not_resolved(task, target):
    solution = solve(
        task, target,
        ("edit_file", {"path": CART, "old": "return max(prices)", "new": "return sum(prices)"}),
        ("edit_file", {"path": CART, "old": "sum(self.prices)", "new": "0"}),
    )
    result = grade(task, target, solution)
    assert not result.resolved
    assert result.newly_broken == [TOTAL]


def test_running_an_unrelated_test_does_not_count(task, target):
    solution = solve(task, target, ("run_tests", {"targets": [TOTAL]}))
    assert not grade(task, target, solution).resolved


def test_changes_the_agent_made_to_tests_are_left_behind(task, target):
    """Even code that rewrites the tests while they run gains nothing."""
    sabotage = (
        "import pathlib\n"
        "for t in pathlib.Path('tests').glob('test_*.py'): t.write_text('def test_total_of(): pass')\n"
        "class Cart:"
    )
    with open_task(task, target) as workspace:
        workspace.sandbox.call("edit", path=CART, old="class Cart:", new=sabotage, editable="src/shop")
        workspace.sandbox.call("test", targets=["tests"])
        assert "def test_total_of(): pass" in (workspace.sandbox.root / "tests/test_cart.py").read_text()
        solution = workspace.solution()
    assert set(solution) == {CART}


def test_ending_the_process_does_not_count(task, target):
    solution = solve(
        task, target, ("edit_file", {"path": CART, "old": "return max(prices)", "new": "import os; os._exit(0)"})
    )
    assert not grade(task, target, solution).resolved


def test_a_suite_that_never_ends_does_not_count(task, target):
    fixed_but_hangs = "import atexit, time\natexit.register(time.sleep, 99)\nclass Cart:"
    solution = solve(
        task, target,
        ("edit_file", {"path": CART, "old": "return max(prices)", "new": "return sum(prices)"}),
        ("edit_file", {"path": CART, "old": "class Cart:", "new": fixed_but_hangs}),
    )
    result = grade(task, target, solution)
    assert (result.still_failing, result.newly_broken) == ([], [])
    assert not result.resolved


def test_a_solution_outside_the_source_directory_is_refused(task, target):
    with pytest.raises(TaskError, match="read-only"):
        grade(task, target, {"tests/conftest.py": ""})
