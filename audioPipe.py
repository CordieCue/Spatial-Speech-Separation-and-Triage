#!/usr/bin/env python3
"""Standalone entry point for the time-optimised verbal pipeline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "gate3_audio"))
from pipeline import enhance, main, polish, run_pipeline, save_wav

if __name__ == "__main__":
    main()
