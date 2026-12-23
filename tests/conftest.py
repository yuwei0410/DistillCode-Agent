import itertools
import shutil
import textwrap

import pytest

from distillcode.container import runner
from distillcode.tasks import Target

CART = '''\
class Cart:
    """Holds prices."""

    def __init__(self):
        self.prices = []

    def add(self, price):
        self.prices.append(price)
        return self

    def total(self):
        return sum(self.prices)


def total_of(prices):
    return sum(prices)
'''

TEST_CART = '''\
import pytest

from shop.cart import Cart, total_of


def test_total():
    assert Cart().add(2).add(3).total() == 5


def test_total_of():
    assert total_of([1, 2]) == 3


@pytest.mark.skip
def test_skipped():
    pass
'''


@pytest.fixture
def repo(tmp_path):
    """A tiny library with passing tests, laid out like a real target."""
    root = tmp_path / "repo"
    (root / "src/shop").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "src/shop/__init__.py").write_text("")
    (root / "src/shop/cart.py").write_text(CART)
    (root / "tests/conftest.py").write_text(
        textwrap.dedent(
            """\
            import pathlib, sys
            sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
            """
        )
    )
    (root / "tests/test_cart.py").write_text(TEST_CART)
    (tmp_path / "secret.txt").write_text("outside")
    return root


class LocalSandbox:
    """The sandbox interface without Docker: the real runner on a local copy."""

    def __init__(self, root):
        self.root = root

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def call(self, action, **args):
        return runner.ACTIONS[action](self.root, **args)


@pytest.fixture
def sandbox(repo):
    return LocalSandbox(repo)


@pytest.fixture
def target(repo, tmp_path):
    """The tiny library as a repair target; every sandbox gets its own copy."""
    copies = itertools.count()

    class LocalTarget(Target):
        def open(self):
            return LocalSandbox(shutil.copytree(repo, tmp_path / f"copy{next(copies)}"))

    return LocalTarget(name="shop", image="unused", source_dir="src/shop", tests=("tests",), timeout=4)
