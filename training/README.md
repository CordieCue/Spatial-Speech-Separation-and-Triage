# Training

These are the scripts that fine-tuned the two models the verbal branch runs on the rover: the **LFM2.5-350M** triage model and the **Whisper** transcriber. There is also one SpeechBrain SepFormer experiment that was not deployed.

The scripts are copied as they were used on the training machine. The only changes are scrubbed paths (see below). They are scripts only. Training data, recorded takes, checkpoints and evaluation outputs are not included, so the scripts will not run until you supply your own data in the layout they expect.

## LFM2.5-350M triage: `lfm/`

The model reads the triage question and the transcript, then answers in two steps, as [`gate3_audio/lfm_infer.py`](../gate3_audio/lfm_infer.py) does on the rover:

1. **Verbal alertness:** `{"verbal_alertness": "NORMAL" | "ABNORMAL"}`. `ABSENT/NOT TESTABLE` is decided by the direction gate, not the model.
2. **Injuries:** `{"injury_regions": [...], "injury_types": [...]}`, as aligned lists over 7 regions (Head, TorsoFront, TorsoBack, ArmRight/Left, LegRight/Left) and 4 types (Amputation, Open, Closed, Burn). Only injuries of a known type are listed. A body part that only hurts, is trapped or is numb is left out.

**Recipe** ([`train.py`](lfm/train.py), shared by every version):
- Full fine-tune of `LiquidAI/LFM2.5-350M`, starting from the base model each time.
- fp32 weights with bf16 autocast.
- 2 epochs, lr 2e-5 with AdamW, warm-up then cosine decay.
- Batch 4 with 2 accumulation steps.
- Prompts are built by [`common.py`](lfm/common.py).
- [`train_v6.py`](lfm/train_v6.py) adds accuracy checkpoints. At set intervals the bf16 weights run through the rover's two-step `predict` on the validation split, and the top-k by accuracy are kept, as well as the lowest-loss weights.

**Version history:**

| Script | What changed |
| --- | --- |
| `train.py` | The base recipe, early versions |
| `train_v6.py` | Accuracy-ranked checkpoints (the "v13 recipe" used from then on) |
| `v16_specific/train_v16.py`, `train_v17.py` | Tried two separate models, one for verbal and one for injuries. `build_v16.py` filters out ambiguous kinds; `soundalikes.py` adds Whisper sound-alike variants ("write arm" for "right arm") |
| `v18_hand/train_v18.py`, `train_v18b.py` | Adds hand-written left/right and burn examples |
| `train_v19.py`, `train_v19f.py` | Back to a single model on the large dataset, plus the sound-alikes and hand-written examples. `v19f` also drops the ambiguous kinds |
| `train_v20.py` | The last run. Same recipe; data built by `v20_data/build_v20.py`: the large set minus the ambiguous kinds, plus 600 sound-alikes, 139 hand-written and 170 "cracked English" examples |

**v20 result:** 98.3% of the 352 validation examples fully right (346/352), with verbal alertness 100%, at step 2250. This is also the lowest-loss checkpoint.

The deployment folders on the training machine hold an LFM checkpoint dated 20 October that matches none of these run folders, and the rover's current checkpoint could not be checked from here. So don't assume v20 is what the rover runs.

**Data and evaluation scripts:**
- [`gen_examples_v3.py`](lfm/gen_examples_v3.py), `_v4`, `_v5`, `new_examples_100.py` and `_200.py` generate synthetic casualty responses aimed at observed failure patterns, such as a side named late, lists of regions, and negations.
- The written test sets: `stress_examples.py`, `stress_v2_examples.py`, `stress_v4_examples.py`, plus `mci_test_examples.py` and `mci2_test_examples.py` for mass-casualty scenes.
- [`eval_suite.py`](lfm/eval_suite.py) runs every evaluation for one model folder into one table.
- [`infer.py`](lfm/infer.py) does two-step inference and `--eval`.
- `plot_loss.py` draws the loss curves.

```bash
cd training/lfm
python train_v20.py --out lfm2.5-350m-triage-v20      # needs v20_data/*.json and splits_v2/
python eval_suite.py --model lfm2.5-350m-triage-v20-step2250 --outdir eval_suite_v20
python infer.py "My left arm is burnt and my right leg is bleeding."
```

## Whisper: `whisper/`

[`train_lora.py`](whisper/train_lora.py) LoRA-fine-tunes Whisper on the pipeline's own enhanced takes: the final audio the rover actually transcribes, primed with the triage question. The method is described in the script's docstring:
- The optimiser, schedule and SpecAugment follow the Whisper paper.
- Punctuation-only tokens get no loss.
- Upper and lower case count as the same word.
- Audio augmentation runs on the fly: speed, gain, noise, reverb, EQ and shift.
- Similar sentences are always kept in the same split.

The rover's default checkpoint, `large-v3-turbo-ft-v15` (see [`transcribe.py`](../gate3_audio/transcribe.py)), comes from run **v15** of this script:
- Base model: Whisper large-v3-turbo.
- LoRA rank 16 on encoder blocks 30–31 and all 4 decoder blocks; 0.82 M trainable parameters out of 808 M.
- 55 recorded takes: 45 for training and 10 held out for evaluation.
- Each epoch also included 150 LibriSpeech clips mixed with battlefield noise (`--extra`), with 50 more held out.
- 8 epochs.

On the 10 held-out takes, word error rate went from **8.8%** for the stock model to **6.2%** at the best evaluation point (epoch 3.5). On the held-out noisy LibriSpeech clips it went from 5.4% to 4.4% at that point, and stayed between 3.9% and 4.6% at every save. Which save was exported as the rover's checkpoint is not recorded here. The earlier default, `small.en-lora-v12`, came from the same script.

[`compare_models.py`](whisper/compare_models.py) scores checkpoints the way the pipeline decodes them: greedy decoding, as on the rover's TensorRT engines, and beam 5.

```bash
cd training/whisper   # an example command in the shape of v15
python train_lora.py --model pretrained_models/whisper/large-v3-turbo.pt --epochs 8 \
    --extra data/war_noise_librispeech/train.jsonl --extra-eval data/war_noise_librispeech/val.jsonl
```

`train_lora.py` expects the takes under `../runs/**/label.txt`, with the pipeline's `output.wav` beside each one.

## SepFormer LoRA: `sepformer_lora/` (experiment, not deployed)

[`finetune_sepformer_lora.py`](sepformer_lora/finetune_sepformer_lora.py) puts LoRA on the attention layers of `speechbrain/sepformer-wham16k-enhancement`. It trains the model to output only the loudest speaker from a mixture of up to two quieter speakers plus WHAM! noise, using negative SI-SNR as the loss. The deployed pipeline uses the stock SpeechBrain checkpoint, not this one.

## Changes made when copying

- Interpreter paths were changed to `python`. Dataset locations now point to `data/...`: `data/verbal_llm_test`, `data/war_noise_librispeech`, `data/LibriLoud/wav16k`.
- Backup copies of scripts and an empty `main.py` were left out.
- `v16_specific/make_review.py` was left out because it embeds transcripts of real recorded takes.
- Notes like *the user: "…"* in the docstrings are the original developers' notes on why a version was made. They are left as written.
