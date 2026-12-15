#!/usr/bin/env python3
"""Compare Whisper checkpoints the way the pipeline uses them, on a run's held-out takes and an extra held-out set.

    .venv/bin/python compare_models.py --split runs/v12_small_en_eval10/splits.json \
        --extra-eval data/war_noise_librispeech/val.jsonl  NAME=PATH [NAME=PATH ...]

Takes (the split's eval takes, their final output.wav), primed with the triage question as the pipeline primes
Whisper, decoded two ways: greedy without timestamps (the rover's TensorRT engines) and transcribe() at temperature 0
with beam 5 and teleops' compression-ratio filter (teleops' verbal_nulling). The extra set (LibriSpeech in war noise)
greedy without a prompt. WER: Whisper's English normaliser, corpus level."""
import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
import whisper
from whisper.normalizers import EnglishTextNormalizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUESTION = ("What is your condition, describe any injuries you have on your head, "
            "torso, arms, or legs. Be specific about the location and nature of the injury")
NORM = EnglishTextNormalizer()
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def errors(r, h):
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[-1]


def wer(refs, hyps):
    pairs = [(NORM(r).split(), NORM(h).split()) for r, h in zip(refs, hyps)]
    return sum(errors(r, h) for r, h in pairs) / max(1, sum(len(r) for r, _ in pairs)), sum(errors(r, h) for r, h in pairs), sum(len(r) for r, _ in pairs)


def load(path):
    x, sr = sf.read(path, dtype="float32")
    x = torch.from_numpy(x if x.ndim == 1 else x.mean(1))
    assert sr == 16000, path
    return x * (0.9 / x.abs().max().clamp_min(1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--extra-eval")
    ap.add_argument("models", nargs="+", metavar="NAME=PATH")
    a = ap.parse_args()
    ev = json.load(open(a.split))["eval"]
    takes = [(t["take"], t["text"], load(ROOT / "runs" / t["take"] / t["final"])) for t in ev]
    extra = []
    if a.extra_eval:
        base = Path(a.extra_eval).resolve().parent
        extra = [(r["id"], r["text"], load(base / r["path"])) for r in map(json.loads, open(a.extra_eval))
                 if r.get("class") == "speech_war_noise"]
    rows, hyps_all = [], {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        t0 = time.time()
        m = whisper.load_model(path, device=DEV)
        n_mels = m.dims.n_mels
        greedy = whisper.DecodingOptions(language="en", without_timestamps=True, fp16=DEV == "cuda",
                                         prompt=QUESTION)
        plain = whisper.DecodingOptions(language="en", without_timestamps=True, fp16=DEV == "cuda")
        mel = lambda x: whisper.log_mel_spectrogram(whisper.pad_or_trim(x), n_mels).to(DEV)
        g = [whisper.decode(m, mel(x), greedy).text for _, _, x in takes]
        b = []
        for _, _, x in takes:
            res = m.transcribe(x.to(DEV), language="en", fp16=DEV == "cuda", temperature=0.0, beam_size=5,
                               initial_prompt=QUESTION)
            b.append("".join(s["text"] for s in res["segments"] if s["compression_ratio"] <= 2.4).strip())
        e = [whisper.decode(m, mel(x), plain).text for _, _, x in extra]
        refs = [t for _, t, _ in takes]
        wg, wb, we = wer(refs, g), wer(refs, b), wer([t for _, t, _ in extra], e) if extra else (float("nan"), 0, 0)
        rows.append((name, wg, wb, we, time.time() - t0))
        hyps_all[name] = {"greedy": g, "beam5": b}
        print(f"{name:28s} takes greedy+prompt {100*wg[0]:5.1f}% ({wg[1]}/{wg[2]})  beam5+prompt {100*wb[0]:5.1f}% ({wb[1]}/{wb[2]})  "
              f"noise clips {100*we[0]:5.1f}%  [{time.time() - t0:.0f} s]", flush=True)
        del m
        torch.cuda.empty_cache()
    out = HERE / "runs" / "compare_turbo.json"
    out.write_text(json.dumps({"takes": [t for t, _, _ in takes], "labels": [r for _, r, _ in takes], "hyps": hyps_all,
                               "rows": [dict(name=n, takes_greedy=g[0], takes_beam5=b[0], noise=e[0]) for n, g, b, e, _ in rows]}, indent=1))
    print("hypotheses:", out)


if __name__ == "__main__":
    main()
