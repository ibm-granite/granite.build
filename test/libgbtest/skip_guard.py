# SPDX-License-Identifier: Apache-2.0

"""``--fail-if-all-skipped``: fail a pytest session in which nothing ran.

A build test skips when a requirement is unmet (``requires`` in its buildtest.yaml:
a missing secret or env var, a CI host). pytest counts a session of only skips as
a success, so a CI job driving build tests (e.g. a downstream repo's
``make buildtests``) would go green without building anything. With this option
the session fails when no test passed and at least one skipped, and the summary
says so. A skip next to a pass (e.g. ``test_runner_cancellation`` skipped because
the spec's ``tests:`` lists only ``runner``) is normal and does not fail.

Registered by ``test/conftest.py`` when the option is given; gbtest and
``steps/downstream.mk`` pass it by default.
"""

import pytest

OPTION = "--fail-if-all-skipped"


class SkipGuard:
    """Count passes and skips, and fail the session if every test skipped."""

    def __init__(self) -> None:
        self.passed = 0
        self.skipped = 0

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Count one test phase's outcome (setup, call or teardown)."""
        if report.skipped:
            self.skipped += 1
        elif report.passed and report.when == "call":
            self.passed += 1

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        """Turn an all-skipped success into a failure."""
        if exitstatus != pytest.ExitCode.OK or self.passed or not self.skipped:
            return
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(
                f"{OPTION}: all {self.skipped} test(s) skipped and none passed; "
                "see the skip reasons above (pass --allow-skips to gbtest or "
                "BUILDTEST_ALLOW_SKIPS=true to make to accept this)",
                red=True,
            )
