# Spatial Speech Separation and Triage

Standalone extraction of the active verbal branch in an upstream Gate-3 research pipeline, `time-optimised` at `b8d37f5`. The pipeline follows the casualty's face instead of assuming a fixed forward microphone direction. Model checkpoints, recordings, and private evaluation data are not included.

![Data flow of one verbal take](docs/audio-flow.svg)

## Pipeline

1. Capture eight-channel Pico audio or load a WAV. Apply WPE dereverberation and NVIDIA Nemotron 3 diarization.
2. Estimate each speaker's direction with noise-subtracted, SNR-weighted SRP-PHAT. Select the speaker within ±12° of the target azimuth. `--locate` estimates that target from a YOLO11m-pose face and the FCB camera intrinsics; `--target x y z` supplies it directly. With neither, the target is straight ahead at 2 m.
3. Build a GSC noise reference, run MVDR with covariance from off-target speakers, enhance with SepFormer, and run a final RTF-MVDR. A second diarization pass can rescue a quiet target speaker; off-target-only spans are muted.
4. Apply a 100 Hz high-pass filter and de-esser. Fine-tuned Whisper `large-v3-turbo-ft-v15` transcribes the result, and fine-tuned LFM2.5-350M produces verbal alertness and structured injury fields.

Steering, in short: YOLO11m-pose finds the casualty, and their face pixel goes through the camera's calibrated lens to give a direction. The beamformers aim there, and only a voice within ±12° of that direction is transcribed. [examples/README.md](examples/README.md#how-the-steering-works) walks through it with real frames.

![Steering for take 03](examples/03_right_calf_injury/steering.png)

Face steering accepts frames from the FCB camera or, when the FCB delivers no frames, from a backup Logitech C920. Each camera uses its own intrinsics, lens distortion, rotation and mounting offset, so a face seen by either one gives the same target point. See the 2026-11-09 entry in [TELEOPS_CHANGES.md](gate3_audio/TELEOPS_CHANGES.md).

The rover integration adapter is [gate3_audio/audioPipe.py](gate3_audio/audioPipe.py). The standalone CLI is [audioPipe.py](audioPipe.py). The detailed source behavior is described in [gate3_audio/README_audioNulling.md](gate3_audio/README_audioNulling.md).

## Examples

Six real field takes are in [examples/](examples/README.md). Each one has the audio after every stage, the direction gate's record, the Whisper transcript and the unedited LFM output. The table gives the correct triage for each take, hand-labelled from the transcript, and whether the LFM got it right on the rover; its exact output is in each take's `triage.json`. Angles are each voice's direction measured by SRP-PHAT, with 0° straight ahead.

| Take | Voices found (direction) | Transcript (Whisper, verbatim) | Correct triage (hand label) | LFM2.5-350M on the rover |
| --- | --- | --- | --- | --- |
| [01](examples/01_three_injuries_named) | 1 (casualty at +3.8°) | My right hand is burnt my left leg has a cut my chest is burnt too with it | NORMAL · ArmRight Burn, LegLeft Open, TorsoFront Burn | ✅ correct |
| [02](examples/02_second_speaker_nulled) | 2 (casualty at −1.0°; other at −36.2°, nulled; 2.77 s muted) | My leg it hurts please help my leg I can't stand up I need help please | NORMAL · leg injury (side and type not said) | ❌ missed the leg (output No Region / No Injury) |
| [03](examples/03_right_calf_injury) | 2 (casualty at −0.8°; other at +93.2°, nulled; 0.67 s muted) | I'm starting to get out of my right leg out of my right calf | NORMAL · LegRight injury (type unclear from the transcript) | ⚠️ region right; type `Closed` unverified |
| [04](examples/04_knee_and_hand_injuries) | 2 (casualty at +0.5°; other at +55.2°, nulled; 0.85 s muted) | I scraped my knee my right knee hurt and I burned my left hand my left hand it | NORMAL · LegRight Open, ArmLeft Burn | ✅ correct |
| [05](examples/05_confused_speech_abnormal) | 2 (casualty at +3.8°; other at +89.8°, nulled; 1.76 s muted) | it hurts here what's going on ah it hurts here here | ABNORMAL · no injury named | ✅ correct |
| [06](examples/06_injury_type_not_said) | 2 (casualty at +9.8°; other at +122.0°, nulled; 2.18 s muted) | I can't move my leg my left leg it's injured please help | NORMAL · LegLeft injury (type not said) | ❌ missed the left leg (output No Region / No Injury) |

![Stages of take 02](examples/02_second_speaker_nulled/overview.png)

## Training

[training/](training/README.md) has the scripts that fine-tuned the LFM2.5-350M triage model (versions up to v20) and the Whisper LoRA. The rover's `large-v3-turbo-ft-v15` comes from run v15. There is also a SepFormer LoRA experiment that was not deployed. Scripts only: no data or weights.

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
