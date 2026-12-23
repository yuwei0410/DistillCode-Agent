import json

import pytest

from distillcode import tools

CART = "src/shop/cart.py"


@pytest.fixture
def use(sandbox):
    def call(name, arguments):
        return tools.run_tool(sandbox, "src/shop", name, arguments)

    return call


def test_schemas_describe_every_tool():
    names = [schema["function"]["name"] for schema in tools.SCHEMAS]
    assert names == ["read_file", "find_symbol", "edit_file", "run_tests"]


# --- malformed calls: the "tool syntax error" metric -------------------------


@pytest.mark.parametrize(
    "name, arguments, complaint",
    [
        ("open_file", {}, "no tool named open_file"),
        ("read_file", "{not json", "not valid JSON"),
        ("read_file", "[1]", "must be a JSON object"),
        ("read_file", {}, "missing path"),
        ("read_file", {"path": CART, "lines": 3}, "unknown argument lines"),
        ("read_file", {"path": CART, "start": "5"}, "start must be an integer"),
        ("read_file", {"path": CART, "start": True}, "start must be an integer"),
        ("read_file", {"path": 7}, "path must be a string"),
        ("find_symbol", {"name": ""}, "name must not be empty"),
        ("run_tests", {"targets": "tests"}, "targets must be a list of strings"),
        ("run_tests", {"targets": [1]}, "targets must be a list of strings"),
        ("run_tests", {"targets": []}, "targets must not be empty"),
    ],
)
def test_malformed_calls_are_explained(use, name, arguments, complaint):
    result = use(name, arguments)
    assert not result.ok
    assert result.error == "invalid_call"
    assert complaint in result.text


def test_arguments_may_arrive_as_json_text(use):
    assert use("read_file", json.dumps({"path": CART})).ok


def test_a_well_formed_call_that_fails_is_not_a_malformed_call(use):
    result = use("read_file", {"path": "nope.py"})
    assert (result.ok, result.error) == (False, "not_found")


# --- what the model sees -----------------------------------------------------


def test_read_shows_numbered_lines(use):
    assert use("read_file", {"path": CART, "start": 15, "end": 16}).text == (
        "src/shop/cart.py, lines 15-16 of 16\n"
        "15: def total_of(prices):\n"
        "16:     return sum(prices)"
    )


def test_read_says_how_to_continue(use):
    text = use("read_file", {"path": CART, "start": 1, "end": 3}).text
    assert text.endswith("(more: continue with start=4)")


def test_find_shows_one_line_per_definition(use):
    assert use("find_symbol", {"name": "Cart.add"}).text == (
        "src/shop/cart.py:7-9  Cart.add  def add(self, price)"
    )


def test_find_without_matches_fails(use):
    result = use("find_symbol", {"name": "checkout"})
    assert (result.ok, result.error) == (False, "not_found")


def test_edit_shows_the_diff(use):
    result = use("edit_file", {"path": CART, "old": "sum(prices)", "new": "max(prices)"})
    assert result.ok
    assert "+    return max(prices)" in result.text


def test_edit_can_delete_text(use):
    assert use("edit_file", {"path": CART, "old": '    """Holds prices."""\n', "new": ""}).ok


def test_edit_cannot_touch_tests(use):
    result = use("edit_file", {"path": "tests/conftest.py", "old": "import", "new": "import"})
    assert (result.ok, result.error) == (False, "read_only")


def test_passing_tests_are_counted(use):
    result = use("run_tests", {"targets": ["tests"]})
    assert result.ok
    assert result.text == "2 passed, 0 failed, 1 skipped"


def test_failing_tests_show_the_error_and_where(use):
    use("edit_file", {"path": CART, "old": "sum(prices)", "new": "max(prices)"})
    result = use("run_tests", {"targets": ["tests"]})
    assert (result.ok, result.error) == (False, "tests_failed")
    assert result.text.startswith("1 passed, 1 failed, 1 skipped")
    assert "FAILED tests/test_cart.py::test_total_of" in result.text
    assert "assert 2 == 3" in result.text
    assert "tests/test_cart.py:11: in test_total_of" in result.text


def test_only_skipped_tests_is_not_a_success(use):
    result = use("run_tests", {"targets": ["tests/test_cart.py::test_skipped"]})
    assert (result.ok, result.error) == (False, "nothing_ran")


def test_hanging_test_is_named(sandbox, monkeypatch):
    monkeypatch.setattr(tools, "TEST_TIMEOUT", 3)
    tools.run_tool(sandbox, "src/shop", "edit_file", {"path": CART, "old": "return sum(prices)", "new": "while True: pass"})
    result = tools.run_tool(sandbox, "src/shop", "run_tests", {"targets": ["tests"]})
    assert result.error == "timed_out"
    assert "tests/test_cart.py::test_total_of" in result.text


def test_many_failures_stay_within_the_size_limit(use, repo):
    body = "".join(f"def test_{i}():\n    assert {'x' * 900!r} == {i}\n" for i in range(80))
    (repo / "tests/test_many.py").write_text(body)
    result = use("run_tests", {"targets": ["tests/test_many.py"]})
    assert "80 failed" in result.text
    assert len(result.text) <= tools.MAX_TEXT


def test_a_huge_edit_stays_within_the_size_limit(use):
    new = "".join(f"value_{i} = {i}\n" for i in range(5000))
    result = use("edit_file", {"path": CART, "old": "def total_of(", "new": new + "def total_of("})
    assert result.ok
    assert len(result.text) <= tools.MAX_TEXT
