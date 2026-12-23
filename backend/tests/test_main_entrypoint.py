import os
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


class MainEntrypointTests(unittest.TestCase):
    def _run_entrypoint(self, arguments):
        project_root = Path(__file__).resolve().parents[2]
        with (
            patch.object(sys, "argv", ["main.py", *arguments]),
            patch(
                "zoho_hybrid_pipeline.pipeline.main",
                return_value=0,
            ) as pipeline_main,
            self.assertRaises(SystemExit) as exit_context,
        ):
            runpy.run_path(
                str(project_root / "main.py"),
                run_name="__main__",
            )
        self.assertEqual(exit_context.exception.code, 0)
        return pipeline_main

    def test_no_arguments_starts_continuous_watch_mode(self):
        pipeline_main = self._run_entrypoint([])
        pipeline_main.assert_called_once_with(["--watch"])

    def test_explicit_arguments_are_preserved_for_one_time_runs(self):
        pipeline_main = self._run_entrypoint(["--limit", "1"])
        pipeline_main.assert_called_once_with(["--limit", "1"])

    def test_blas_thread_limits_are_set_for_the_pipeline(self):
        project_root = Path(__file__).resolve().parents[2]
        with (
            patch.dict(
                os.environ,
                {
                    "OMP_NUM_THREADS": "32",
                    "MKL_NUM_THREADS": "32",
                    "OPENBLAS_NUM_THREADS": "32",
                    "NUMEXPR_NUM_THREADS": "32",
                },
            ),
            patch.object(sys, "argv", ["main.py", "--limit", "1"]),
            patch("zoho_hybrid_pipeline.pipeline.main", return_value=0),
        ):
            with self.assertRaises(SystemExit):
                runpy.run_path(
                    str(project_root / "main.py"),
                    run_name="__main__",
                )
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "2")
            self.assertEqual(os.environ["MKL_NUM_THREADS"], "2")
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "1")
            self.assertEqual(os.environ["NUMEXPR_NUM_THREADS"], "1")


if __name__ == "__main__":
    unittest.main()
