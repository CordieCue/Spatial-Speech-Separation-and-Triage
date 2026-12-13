#!/usr/bin/env python3
"""Entry point for the time-optimised Pico recorder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "gate3_audio"))
from gate3_audio.pico_driver import main, record_array

if __name__ == "__main__":
    main()
