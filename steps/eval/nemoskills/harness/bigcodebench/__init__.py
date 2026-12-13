# SPDX-License-Identifier: Apache-2.0
"""granite.build's stand-in for the ``bigcodebench`` package in the job venv.

ns's ``eval_bigcodebench`` imports ``bigcodebench.evaluate``; this package answers
that import (on the venv's path through a ``.pth`` the nemoskills images write), and
its ``evaluate`` grades in the image's own BigCodeBench env
(``granite_evals.benchmarks.bigcodebench_grader``). It is not BigCodeBench.
"""
