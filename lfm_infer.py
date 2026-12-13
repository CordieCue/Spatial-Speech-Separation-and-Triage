#!/usr/bin/env python3
"""Entry point for transcript triage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "gate3_audio"))
from gate3_audio.lfm_infer import Triage, main

if __name__ == "__main__":
    main()
