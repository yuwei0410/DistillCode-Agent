"""Pytest plugin that records each test's outcome as one JSON line.

Lines are written as tests run, so a run that hangs or dies still shows which
test was running. An exit code alone cannot be trusted: a run where every test
is skipped, or where the code under test ends the process, also exits with 0.
"""

import json
import os

_failed_or_skipped = set()


def _write(**event):
    with open(os.environ["DISTILLCODE_REPORT"], "a", encoding="utf-8") as file:
        file.write(json.dumps(event) + "\n")


def _describe(report):
    """The error message, and the traceback lines that are in the repository."""
    longrepr = report.longrepr
    crash = getattr(longrepr, "reprcrash", None)
    error = crash.message[:1000] if crash else str(longrepr)[-1000:]
    frames = []
    for entry in getattr(getattr(longrepr, "reprtraceback", None), "reprentries", []):
        place = getattr(entry, "reprfileloc", None)
        if place is None or place.path.startswith(("/", "..")):
            continue
        code = next((line.strip() for line in entry.lines if not line.startswith("E")), "")
        frames.append(f"{place.path}:{place.lineno}: {place.message} | {code}")
    return error, frames


def _record_failure(report):
    error, frames = _describe(report)
    _write(test=report.nodeid, outcome="failed", error=error, frames=frames)


def pytest_runtest_logstart(nodeid):
    _write(running=nodeid)


def pytest_runtest_logreport(report):
    if report.failed:
        _failed_or_skipped.add(report.nodeid)
        _record_failure(report)
    elif report.skipped:
        _failed_or_skipped.add(report.nodeid)
        _write(test=report.nodeid, outcome="skipped")
    elif report.when == "teardown" and report.nodeid not in _failed_or_skipped:
        _write(test=report.nodeid, outcome="passed")


def pytest_collectreport(report):
    if report.failed:
        _record_failure(report)


def pytest_sessionfinish(exitstatus):
    _write(exit_code=int(exitstatus))
