# Examples

Six real verbal takes, recorded by the rover in the field during testing. Each take is one answer to the spoken question *"Describe your injuries, be specific about locations and tell us as much as you can."* The microphones recorded for 10 seconds after the prompt.

Each transcript and triage result is exactly what the pipeline produced on the rover at the time. None of them has been edited or re-run. Where Whisper misheard a word or the LFM's answer is debatable, the notes below say so.

## What each folder holds

| File | What it is |
| --- | --- |
| `overview.png` | The take at a glance: who spoke from which direction, a spectrogram after every stage, the transcript and the LFM result |
| `audio/1_raw_mic1.mp3` | Microphone 1 of the eight, as recorded, with a 100 Hz high-pass for listening |
| `audio/2_wpe.mp3` | After WPE dereverberation (reference mic) |
| `audio/3_gsc.mp3` | After the GSC beamformer |
| `audio/4_mvdr.mp3` | After the RTF-MVDR, with a null on the other speakers |
| `audio/5_sepformer.mp3` | After SepFormer enhancement |
| `audio/6_final_mvdr.mp3` | After the final RTF-MVDR steered by SepFormer's mask |
| `audio/7_whisper_input.mp3` | What Whisper heard: the final audio after muting, the high-pass and the de-esser |
| `transcript.txt` | Whisper's transcript |
| `triage_v20.json` | The final LFM, v20, run on the same transcript |
| `triage.json` | What the rover's LFM checkpoint output at the time of recording: its input, raw replies for both steps, and the parsed result |
| `direction_gate.json` | The direction gate's record: look direction, each speaker's direction and confidence, diarization segments, tracks, interferers, muting and the face that steered it |
| `prompt.txt` | Which prompt was played and when the recording ran |
| `steering.png` | How the microphones were aimed: the camera frame, the casualty YOLO11m-pose picked, the face point, and that direction against every voice the array heard (takes 02–06) |
| `steering_frame.jpg` | The annotated camera frame on its own, at full resolution |

The MP3s are mono, 16 kHz and 48 kbit/s. Each one is loudness-normalised so you can listen to it, which means levels can't be compared between stages. The spectrograms in `overview.png` are each scaled to their own peak too. Muted stretches show as black gaps in stage 7; the figure shades them in blue.

## How the steering works

The microphone array does not know where the casualty is, but the camera does. At the start of each take, the rover finds the casualty's face in a camera frame and turns it into a direction for the microphones:

1. **Find the casualty.** YOLO11m-pose finds every person in the frame. The casualty is the highest scorer: the lower their feet are in the picture and the wider their box, the higher the score, minus their distance from the picture's centre. A bystander at the edge of the frame loses to the person in front of the rover.
2. **Find the face.** The face point is the average of the visible nose, eye and ear keypoints. If none is visible, the middle of the shoulders is used, and the result is flagged.
3. **Turn the pixel into a direction.** The pixel goes through the calibration of whichever camera took the frame: focal lengths, optical centre and lens distortion. It also accounts for how that camera is rotated and where it sits relative to the microphone ring. The FCB camera is mounted sideways at the ring's centre. The backup C920 is upright, 6.5 cm above the ring and 3.5 cm in front of it. The result is an azimuth and elevation, and a target point 2 m along that ray.
4. **Steer and gate.** The STFT beamformers are steered at that point. Every diarized voice is located independently by SRP-PHAT. The voice within ±12° of the face is the casualty. Every other voice gets a null in both MVDRs and is muted wherever it talks alone.

If no face is found, the rover falls back to a given `--target`, then to straight ahead at 2 m. In `steering.png` the dashed red line is the face direction and the green wedge is the gate. The dots are the voices, coloured by whether they were kept or nulled. Faces are blurred in the published frames. The rover itself saw them unblurred.

![Steering for take 03](03_right_calf_injury/steering.png)

## The takes

### 01 · Three injuries named

![](01_three_injuries_named/overview.png)

- One speaker, at +3.8°, with the face at +3.1°, so the gate opened as `main` and nothing was muted.
- This take was steered by the rover's earlier face check: one pixel, (672, 312), in an upright 1080×1920 frame. No camera frame was saved, so there is no steering image.
- Transcript: *"My right hand is burnt my left leg has a cut my chest is burnt too with it"*.
- The LFM returned **NORMAL** with `ArmRight Burn`, `LegLeft Open` and `TorsoFront Burn`. Each named injury maps to the right region and type: a hand goes to the arm region, and a cut is an open wound.
- The trailing *"with it"* is a mishear at the end of the take and has no effect on the result.

### 02 · Second speaker nulled

![](02_second_speaker_nulled/overview.png)

<details><summary>Steering: voice at −1.0°, from a face at −3.3° in the FCB frame</summary>

![](02_second_speaker_nulled/steering.png)

</details>

- Two speakers: the casualty at −1.0°, inside the ±12° window, and another voice at −36.2°.
- The −36.2° speaker was marked an interferer. Both MVDRs put a null toward it, and 2.77 s where it talked alone were muted.
- Transcript: *"My leg it hurts please help my leg I can't stand up I need help please"*.
- **Final LFM (v20):** NORMAL with `No Region` / `No Injury`, the same as the rover at the time. The casualty says their leg hurts and they can't stand, but not which leg and not an injury. The model is trained to list only injuries that are described, not pain.

### 03 · Right calf injury

![](03_right_calf_injury/overview.png)

<details><summary>Steering: voice at −0.8°, from a face at −0.8° in the backup C920 frame</summary>

![](03_right_calf_injury/steering.png)

</details>

- The casualty was at −0.8° and a second voice at +93.2°. The second voice was nulled, and 0.67 s was muted.
- Transcript: *"I'm starting to get out of my right leg out of my right calf"*.
- The LFM returned **NORMAL** with `LegRight Closed`.
- **Final LFM (v20):** NORMAL with `LegRight Closed`, the same as the rover at the time. The start of the sentence doesn't read cleanly, so the type can't be checked against the transcript.

### 04 · Knee and hand injuries

![](04_knee_and_hand_injuries/overview.png)

<details><summary>Steering: voice at +0.5°, from a face at −2.7° in the FCB frame</summary>

![](04_knee_and_hand_injuries/steering.png)

</details>

- The casualty was at +0.5° and a second speaker at +55.2°. The second speaker was nulled, and 0.85 s was muted.
- Transcript: *"I scraped my knee my right knee hurt and I burned my left hand my left hand it"*.
- The LFM returned **NORMAL** with `LegRight Open` and `ArmLeft Burn`: a scrape is an open wound, and a burnt hand is a burn to the arm region.

### 05 · Confused speech scored ABNORMAL

![](05_confused_speech_abnormal/overview.png)

<details><summary>Steering: voice at +3.8°, from a face at +9.5° in the backup C920 frame</summary>

![](05_confused_speech_abnormal/steering.png)

</details>

- The casualty was at +3.8° and a second speaker at +89.8°. The second speaker was nulled, and 1.76 s was muted.
- Transcript: *"it hurts here what's going on ah it hurts here here"*.
- The LFM returned **ABNORMAL**: confused speech and cries that never name an injury. That is how the alertness classes are defined.
- The injury step still ran (the rover always runs it) and found nothing to report.

### 06 · Injury type not said

![](06_injury_type_not_said/overview.png)

<details><summary>Steering: voice at +9.8°, from a face at +6.3° in the backup C920 frame</summary>

![](06_injury_type_not_said/steering.png)

</details>

- The casualty was at +9.8°, near the edge of the window but inside it. A second speaker at +122.0° was nulled, and 2.18 s was muted.
- Transcript: *"I can't move my leg my left leg it's injured please help"*.
- **Final LFM (v20):** NORMAL with **`LegLeft Closed`** (`triage_v20.json`). The casualty names the left leg and says it is injured, and v20 reports it. It picks Closed as the type, because none was said.
- The rover's earlier checkpoint, at the time of recording, returned `No Region` / `No Injury` here. v20 was trained on more examples like this one (`training/lfm/v20_data/`).

## What to look out for

- **The direction gate shows most in the last row.** Stages 1–6 keep every sound, attenuated. Only stage 7 drops whole stretches, and only where a speaker outside the window talks alone. Compare `2_wpe.mp3` with `7_whisper_input.mp3` in examples 02, 05 and 06.
- **SepFormer is aggressive.** On its own (stage 5) it removes background well but can thin the voice. The final MVDR re-uses SepFormer's mask to steer, but takes the audio from the microphones again, which brings back natural speech. Example 01 shows this most clearly.
- **The gate uses azimuth only.** Elevation is recorded but not tested, so someone standing behind and above the casualty in the same direction would still be heard.
