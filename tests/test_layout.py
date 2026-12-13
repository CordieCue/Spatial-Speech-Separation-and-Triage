"""Smoke checks for the reorganized package and its original commands."""

import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class LayoutTest(unittest.TestCase):
    def test_compatibility_commands(self):
        for script in ("audioPipe.py", "lfm_infer.py", "pico_driver.py"):
            with self.subTest(script=script):
                result = subprocess.run(
                    [sys.executable, script, "--help"], cwd=ROOT,
                    text=True, capture_output=True, check=True,
                )
                self.assertIn("usage:", result.stdout)

    def test_model_paths_follow_source_layout(self):
        from audioPipe import run_pipeline
        from lfm_infer import Triage
        from pipeline import HERE
        from sepformer import SAVE_DIR
        from transcribe import WHISPER, SAVE_DIR as WHISPER_DIR
        from diarize import MODEL_DIR

        self.assertTrue(callable(run_pipeline))
        self.assertEqual(HERE, ROOT / "gate3_audio")
        self.assertEqual(MODEL_DIR, HERE / "pretrained_models/nemotron-3-diarization")
        self.assertEqual(SAVE_DIR, HERE / "pretrained_models/sepformer-wham16k-enhancement")
        self.assertEqual(WHISPER_DIR / f"{WHISPER}.pt", HERE / "pretrained_models/whisper/large-v3-turbo-ft-v15.pt")
        self.assertTrue(callable(Triage))


if __name__ == "__main__":
    unittest.main()
