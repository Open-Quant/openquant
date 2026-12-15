"""Offline regression tests: python -m unittest discover -s notebooks/python/scripts."""

import errno
import io
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import run_notebooks as runner


class NotebookFailureReportTests(unittest.TestCase):
    def test_startup_failure_names_notebook_and_keeps_report_red(self):
        paths = [Path("01_startup.ipynb"), Path("02_ok.ipynb")]

        def execute(path, _out, *, timeout, env):
            if path == paths[0]:
                raise OSError(errno.EADDRINUSE, "Address already in use")

        for jobs in (1, 2):
            with (
                self.subTest(jobs=jobs),
                patch.object(runner, "_warm_matplotlib"),
                patch.object(runner, "execute_notebook", execute),
                # Exercise result collection without starting Jupyter or relying on fork.
                patch.object(runner, "ProcessPoolExecutor", ThreadPoolExecutor),
                redirect_stdout(io.StringIO()) as output,
            ):
                results = runner.execute_all(paths, None, Path("figures"), 1, jobs)
                self.assertEqual([(r.name, r.status) for r in results], [
                    ("01_startup.ipynb", "failed"), ("02_ok.ipynb", "ok"),
                ])
                self.assertEqual(runner._report(results), 1)
                self.assertIn("--- 01_startup.ipynb: failed", output.getvalue())
                self.assertIn("OSError:", output.getvalue())
                self.assertIn("Address already in use", output.getvalue())
