#!/usr/bin/env python3
"""Isolated-mode launcher for Nyxia's runtime regression infrastructure.

Usage:
    python3 -I tools/regression.py --self-test
    python3 -I tools/regression.py <subcommand> [options]

Runs with Python 3 standard library only and works under ``-I`` (isolated mode).
"""

from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path
from typing import Sequence

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_ERROR = 2


def run_self_test(*, verbosity: int = 2) -> int:
    """Discover and execute all ``tools/regression/tests/test_*.py`` modules."""
    tests_dir = _TOOLS_DIR / "regression" / "tests"
    if not tests_dir.is_dir():
        print(f"error: tests directory not found: {tests_dir}", file=sys.stderr)
        return EXIT_ERROR

    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=str(tests_dir),
        pattern="test_*.py",
        top_level_dir=str(_TOOLS_DIR),
    )
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    if result.testsRun == 0:
        print("error: no regression self-tests discovered", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_PASS if result.wasSuccessful() else EXIT_FAIL


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if args and args[0] == "--self-test":
        return run_self_test()

    try:
        regression_cli = importlib.import_module("regression.cli")
    except ModuleNotFoundError as exc:
        if exc.name in ("regression.cli", "cli"):
            print(
                "regression.py: full CLI (regression.cli) is not yet installed; "
                "use --self-test in Stage 1.",
                file=sys.stderr,
            )
            return EXIT_ERROR
        raise

    return int(regression_cli.main(args))


if __name__ == "__main__":
    raise SystemExit(main())
