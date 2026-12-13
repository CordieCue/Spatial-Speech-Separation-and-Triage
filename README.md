# Spatial Speech Separation and Triage

Standalone extraction of the active verbal branch in an upstream Gate-3 research pipeline, `time-optimised` at `b8d37f5`. The pipeline follows the casualty's face instead of assuming a fixed forward microphone direction. Model checkpoints, recordings, and private evaluation data are not included.

## Pipeline

1. Capture eight-channel Pico audio or load a WAV. Apply WPE dereverberation and NVIDIA Nemotron 3 diarization.
2. Estimate each speaker's direction with noise-subtracted, SNR-weighted SRP-PHAT. Select the speaker within ±12° of the target azimuth. `--locate` estimates that target from a YOLO11m-pose face and the FCB camera intrinsics; `--target x y z` supplies it directly. With neither, the target is straight ahead at 2 m.
3. Build a GSC noise reference, run MVDR with covariance from off-target speakers, enhance with SepFormer, and run a final RTF-MVDR. A second diarization pass can rescue a quiet target speaker; off-target-only spans are muted.
4. Apply a 100 Hz high-pass filter and de-esser. Fine-tuned Whisper `large-v3-turbo-ft-v15` transcribes the result, and fine-tuned LFM2.5-350M produces verbal alertness and structured injury fields.

The rover integration adapter is [gate3_audio/audioPipe.py](gate3_audio/audioPipe.py). The standalone CLI is [audioPipe.py](audioPipe.py). The detailed source behavior is described in [gate3_audio/README_audioNulling.md](gate3_audio/README_audioNulling.md).

## Setup

Create a Python environment and install [requirements.txt](requirements.txt). Use PyTorch and torchaudio wheels compatible with your machine. Place model checkpoints under `gate3_audio/pretrained_models/`: Nemotron diarization, the fine-tuned Whisper checkpoint, LFM2.5-350M triage, and optionally YOLO11m-pose for camera steering. SepFormer can download its SpeechBrain checkpoint on first run. The expected paths are defined in [diarize.py](gate3_audio/diarize.py), [transcribe.py](gate3_audio/transcribe.py), [lfm_infer.py](gate3_audio/lfm_infer.py), and [face_target.py](gate3_audio/face_target.py).

```bash
python audioPipe.py --audio recording.wav --target 0.3 0.1 2.2 --out runs/example
python audioPipe.py --audio recording.wav --locate frame.jpg --out runs/example
python audioPipe.py --locate --sec 10 --ignore 2
python lfm_infer.py "My left arm is injured."
python pico_driver.py --help
```

`--locate` without a filename captures a camera frame on rover hardware. The camera mount, its intrinsics, microphone wiring, and model weights must match the deployed hardware. A failed face lookup falls back to `--target`, then straight ahead. Each run saves the source audio, processing stages, speaker and gate metadata, final audio, transcript, and triage JSON; face steering also saves its frame and face evidence.

This is research software and its triage labels are not clinically validated. The upstream repository did not include a license file; no license is claimed for this extracted code.
