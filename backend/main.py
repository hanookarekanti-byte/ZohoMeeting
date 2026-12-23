
"""Continuous entry point for the complete Zoho meeting assistant pipeline."""

import os
import sys

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from zoho_hybrid_pipeline.pipeline import main


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if not arguments:
        arguments = ["--watch"]
    raise SystemExit(main(arguments))
