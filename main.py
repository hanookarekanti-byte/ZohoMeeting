"""Compatibility launcher for the backend ingestion worker."""

import os
import sys
import importlib.util
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

BACKEND_ROOT = Path(__file__).resolve().parent / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

BACKEND_MAIN_PATH = BACKEND_ROOT / "main.py"
BACKEND_MAIN_SPEC = importlib.util.spec_from_file_location(
    "_meetingiq_backend_main",
    BACKEND_MAIN_PATH,
)
if BACKEND_MAIN_SPEC is None or BACKEND_MAIN_SPEC.loader is None:
    raise ImportError("Unable to load the backend entry point")
BACKEND_MAIN = importlib.util.module_from_spec(BACKEND_MAIN_SPEC)
BACKEND_MAIN_SPEC.loader.exec_module(BACKEND_MAIN)
backend_main = BACKEND_MAIN.main


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if not arguments:
        arguments = ["--watch"]
    raise SystemExit(backend_main(arguments))
