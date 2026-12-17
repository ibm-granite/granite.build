## Files that Python packages ship as launchers, templates or test data

The scan reports some files inside Python packages as packages of their own, with no
license text: setuptools' and distlib's Windows launchers (`setuptools/*.exe`,
`distlib/*.exe`, "Simple Launcher"), setuptools' `my-test-package` (test data under
`pkg_resources/tests/data`) and pre-commit's empty Lua rockspec template
(`pre-commit-package`), where present. Each is part of the package it sits in, under
that package's license, whose text is in that package's `.dist-info`.
