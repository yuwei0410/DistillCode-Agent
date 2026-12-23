"""The code that runs inside the container, exercised here on a small local repo."""

import json
import subprocess
import sys

import pytest

from distillcode.container import runner
from distillcode.container.runner import RunnerError

CART = "src/shop/cart.py"


def fails_with(kind, call, *args, **kwargs):
    with pytest.raises(RunnerError) as caught:
        call(*args, **kwargs)
    assert caught.value.kind == kind
    return str(caught.value)


# --- paths -----------------------------------------------------------------


@pytest.mark.parametrize("path", ["../secret.txt", "/etc/passwd", "src/../../secret.txt"])
def test_paths_outside_the_repo_are_refused(repo, path):
    fails_with("bad_path", runner.read, repo, path=path)


def test_symlink_out_of_the_repo_is_refused(repo):
    (repo / "link.txt").symlink_to(repo.parent / "secret.txt")
    fails_with("bad_path", runner.read, repo, path="link.txt")


# --- read ------------------------------------------------------------------


def test_read_returns_the_requested_lines(repo):
    result = runner.read(repo, path=CART, start=7, end=9)
    assert result["lines"][0] == "    def add(self, price):"
    assert len(result["lines"]) == 3
    assert result["next"] == 10


def test_read_stops_at_the_line_cap_and_says_where_to_continue(repo):
    (repo / "long.py").write_text("x = 1\n" * 1000)
    result = runner.read(repo, path="long.py")
    assert len(result["lines"]) == runner.MAX_READ_LINES
    assert result["next"] == runner.MAX_READ_LINES + 1
    assert result["total"] == 1000


def test_read_stops_at_the_character_cap(repo):
    (repo / "wide.py").write_text(("y" * 500 + "\n") * 100)
    result = runner.read(repo, path="wide.py")
    assert sum(map(len, result["lines"])) <= runner.MAX_READ_CHARS
    assert result["next"] == len(result["lines"]) + 1


def test_read_to_the_end_has_nothing_next(repo):
    assert runner.read(repo, path=CART)["next"] is None


def test_read_shortens_a_single_enormous_line(repo):
    (repo / "blob.py").write_text("z" * 50_000)
    result = runner.read(repo, path="blob.py")
    assert len(result["lines"][0]) <= runner.MAX_READ_CHARS
    assert result["next"] is None


def test_read_past_the_end_reports_the_length(repo):
    assert "16 lines" in fails_with("bad_range", runner.read, repo, path=CART, start=99)


def test_read_missing_file(repo):
    fails_with("not_found", runner.read, repo, path="src/shop/nope.py")


# --- find ------------------------------------------------------------------


def test_find_lists_exact_matches_before_partial_ones(repo):
    names = [m["name"] for m in runner.find(repo, name="total")["matches"]]
    assert names == ["Cart.total", "total_of", "test_total", "test_total_of"]


def test_find_reports_where_the_definition_is(repo):
    match = runner.find(repo, name="Cart.add")["matches"][0]
    assert (match["path"], match["start"], match["end"]) == (CART, 7, 9)
    assert match["signature"] == "def add(self, price)"


def test_find_caps_the_matches_but_counts_them_all(repo):
    (repo / "many.py").write_text("".join(f"def many_{i}(): pass\n" for i in range(60)))
    result = runner.find(repo, name="many_")
    assert len(result["matches"]) == runner.MAX_MATCHES
    assert result["count"] == 60


def test_find_skips_files_that_do_not_parse_and_names_them(repo):
    (repo / "src/shop/broken.py").write_text("def total(:\n")
    result = runner.find(repo, name="total_of")
    assert result["unparsed"] == ["src/shop/broken.py"]
    assert result["count"] == 2


# --- edit ------------------------------------------------------------------


def test_edit_replaces_the_text(repo):
    result = runner.edit(
        repo, path=CART, old="return sum(prices)", new="return max(prices)", editable="src/shop"
    )
    assert "return max(prices)" in (repo / CART).read_text()
    assert "-    return sum(prices)" in result["diff"]


def test_edit_refuses_files_outside_the_editable_directory(repo):
    before = (repo / "tests/test_cart.py").read_text()
    fails_with(
        "read_only", runner.edit, repo, path="tests/test_cart.py",
        old="== 5", new="== 6", editable="src/shop",
    )
    assert (repo / "tests/test_cart.py").read_text() == before


def test_edit_is_not_fooled_by_a_similar_directory_name(repo):
    (repo / "src/shop_extra").mkdir()
    (repo / "src/shop_extra/a.py").write_text("a = 1\n")
    fails_with(
        "read_only", runner.edit, repo, path="src/shop_extra/a.py",
        old="1", new="2", editable="src/shop",
    )


def test_edit_reports_text_that_is_not_there(repo):
    fails_with("no_match", runner.edit, repo, path=CART, old="nope", new="x", editable="src")


def test_edit_reports_the_lines_of_an_ambiguous_match(repo):
    message = fails_with(
        "ambiguous", runner.edit, repo, path=CART, old="return sum(", new="return max(", editable="src"
    )
    assert "12, 16" in message


def test_edit_that_breaks_the_syntax_is_not_written(repo):
    before = (repo / CART).read_text()
    message = fails_with(
        "syntax_error", runner.edit, repo, path=CART,
        old="def total_of(prices):", new="def total_of(prices:", editable="src",
    )
    assert "line 15" in message
    assert (repo / CART).read_text() == before


# --- test ------------------------------------------------------------------


def test_passing_tests(repo):
    result = runner.test(repo, targets=["tests"])
    assert result["status"] == "finished"
    assert result["outcomes"] == {
        "tests/test_cart.py::test_total": "passed",
        "tests/test_cart.py::test_total_of": "passed",
        "tests/test_cart.py::test_skipped": "skipped",
    }


def test_failing_test_reports_error_and_only_the_repo_frames(repo):
    (repo / CART).write_text((repo / CART).read_text().replace("sum(prices)", "int('x')"))
    failure, = runner.test(repo, targets=["tests"])["failures"]
    assert failure["test"] == "tests/test_cart.py::test_total_of"
    assert "ValueError: invalid literal" in failure["error"]
    assert failure["frames"] == [
        "tests/test_cart.py:11: in test_total_of | assert total_of([1, 2]) == 3",
        "src/shop/cart.py:16: in total_of | return int('x')",
    ]


def test_import_failure_is_reported_as_a_failure(repo):
    (repo / CART).write_text("import does_not_exist\n")
    result = runner.test(repo, targets=["tests"])
    assert result["outcomes"] == {"tests/test_cart.py": "failed"}
    assert "does_not_exist" in result["failures"][0]["error"]


def test_code_that_exits_the_process_is_a_crash_not_a_pass(repo):
    (repo / CART).write_text((repo / CART).read_text().replace("return sum(prices)", "import os; os._exit(0)"))
    result = runner.test(repo, targets=["tests"])
    assert result["status"] == "crashed"
    assert result["running"] == "tests/test_cart.py::test_total_of"


def test_endless_loop_times_out_and_names_the_test(repo):
    (repo / CART).write_text((repo / CART).read_text().replace("return sum(prices)", "while True: pass"))
    result = runner.test(repo, targets=["tests"], timeout=3)
    assert result["status"] == "timed_out"
    assert result["running"] == "tests/test_cart.py::test_total_of"


def test_unknown_test_name_is_reported(repo):
    fails_with("not_found", runner.test, repo, targets=["tests/test_cart.py::test_nope"])


def test_missing_test_file_is_reported(repo):
    fails_with("not_found", runner.test, repo, targets=["tests/test_nope.py"])


def test_options_cannot_be_passed_as_targets(repo):
    fails_with("bad_path", runner.test, repo, targets=["--co"])


def test_running_tests_leaves_the_repo_clean(repo):
    before = sorted(repo.rglob("*"))
    runner.test(repo, targets=["tests"])
    assert sorted(repo.rglob("*")) == before


# --- files in and out ------------------------------------------------------


def test_snapshot_returns_the_source_files(repo):
    files = runner.snapshot(repo, directory="src/shop")["files"]
    assert set(files) == {"src/shop/__init__.py", CART}
    assert files[CART] == (repo / CART).read_text()


def test_write_puts_files_back(repo):
    runner.write(repo, files={CART: "x = 1\n"}, editable="src/shop")
    assert (repo / CART).read_text() == "x = 1\n"


def test_write_refuses_anything_outside_the_editable_directory(repo):
    before = (repo / CART).read_text()
    fails_with(
        "read_only", runner.write, repo,
        files={CART: "x = 1\n", "tests/conftest.py": ""}, editable="src/shop",
    )
    assert (repo / CART).read_text() == before


# --- command line ----------------------------------------------------------


def run_cli(request):
    done = subprocess.run(
        [sys.executable, runner.__file__], input=json.dumps(request), capture_output=True, text=True
    )
    return json.loads(done.stdout)


def test_cli_answers_with_the_result(repo):
    answer = run_cli({"action": "read", "root": str(repo), "args": {"path": CART}})
    assert answer["result"]["total"] == 16


def test_cli_answers_with_the_error_kind(repo):
    answer = run_cli({"action": "read", "root": str(repo), "args": {"path": "nope"}})
    assert answer["error"] == "not_found"
    assert "nope" in answer["message"]
