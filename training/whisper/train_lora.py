#!/usr/bin/env python3
"""LoRA fine-tune of Whisper base.en on the array's enhanced takes.

    python whisper_ft/train_lora.py                    # defaults below
    python whisper_ft/train_lora.py --epochs 5 --lr 1e-4 --rank 16

Data: every runs/**/label.txt with the final pipeline's audio beside it, peak-
normalised to 0.9 like transcribe.py does.  An empty label is kept: its target is
<|endoftext|> straight after the prompt (no transcript).  Takes come in two layouts:
  - audioPipe runs: output.wav is audioPipe's, final/output.wav the final pipeline's
  - final-pipeline runs (5_mvdr_final.wav present): output.wav is the final one

Split (train / eval / test, kept in splits.json):
  - eval and test each get HELD_EMPTY empty-label takes and HELD_SPEECH labelled ones
  - held-out speech comes from SPEECH_SESSIONS, whose labels were not copied from
    a transcript; held-out blank-label takes come from every session
  - takes whose texts nearly match (label, or the stored transcript of an empty
    take) are grouped and kept in one split, so no test sentence is trained on
Eval and test use the final pipeline's audio, which is what is deployed.  Eval is
scored every iteration; test only before training and after it.  With --no-test
the test takes train too and eval is the only hold-out.

Training data per epoch, about 1.5x the real clips (--aug-frac 0.5):
  - every clean clip: audioPipe's output.wav (audioPipe runs only) and the final
    pipeline's output
  - augmented versions of the final pipeline's output for a random --aug-frac x
    (number of clean clips) training takes, redrawn each epoch
Only the final audio is augmented; no intermediate stage is trained on.

Recipe, following the Whisper paper (Radford et al. 2022, sec. 2.4 + App. F):
  - 16 kHz audio, 80-channel log-Mel on a 30 s window (pad_or_trim); 128 channels for large-v3 / turbo
  - AdamW, beta1 0.9, beta2 0.98, eps 1e-6, weight decay 0.1
  - gradient-norm clipping at 1.0, linear warmup then linear decay to zero
  - mixed precision; SpecAugment for regularisation (as used for the v2 models)
  - English-only model: <|startoftranscript|><|notimestamps|> text <|endoftext|>
  - punctuation-only tokens get no loss (MASK_PUNCT): the labels punctuate the
    same sentence differently, and WER ignores punctuation anyway
  - a word is also right in the other case (CASE_TWINS): " My" and " my" are
    different tokens, and which one follows a clause depends on the punctuation
  - eval WER after Whisper's EnglishTextNormalizer, greedy decoding
The paper's base-model LR is 1e-3; we stay an order of magnitude below it.

LoRA (rank 16) is placed only on attention query/value projections of the
decoder self- and cross-attention and of the top encoder blocks; everything else
is frozen.  Waveform augmentation (speed, gain, coloured noise, synthetic reverb,
band-limiting EQ, shift) and SpecAugment run on the fly.

Writes into --out (default: runs/<timestamp>/ in this folder):
    learningcurve.png         loss vs iteration, rewritten every iteration; red dots
                              mark weight saves; the title holds the eval WER
    metrics.jsonl             one line per iteration
    splits.json               train / eval / test takes
    test_results.json         test scores and hypotheses: stock, final and best-eval weights
    test_set/                 each test take's input wav (<take>.wav), the final weights'
                              transcript (<take>.txt), and summary.tsv with the label and
                              all three models' transcripts
    checkpoints/ep{E}_it{I}_lora.pt     LoRA weights only (every half epoch)
    checkpoints/ep{E}_it{I}_merged.pt   full model (fp16), loads with whisper.load_model()
"""

import argparse
import collections
import csv
import json
import math
import random
import shutil
import time
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio.functional as AF
import whisper
from whisper.normalizers import EnglishTextNormalizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SR = 16000
PEAK = 0.9                  # input peak, as in transcribe.py
HELD_EMPTY = 4              # empty-label takes in eval and in test, each (--held-empty)
HELD_SPEECH = 8             # labelled takes in eval and in test, each (--held-speech)
SPEECH_SESSIONS = ("20261010", "20261020")      # labels not copied from a transcript
SAME_TEXT = 0.8             # share of the shorter text found in order in the longer: same sentence
N_MELS = 80                 # log-Mel channels; set from the loaded model (large-v3 / turbo: 128)
EXTRA_EVAL_CHUNK = 10       # clips per decoding batch when scoring the --extra-eval set
MASK_PUNCT = True           # no loss on punctuation-only target tokens (",", ".", "?", " -", ...)
CASE_TWINS = True           # a target word also counts in the other case, when that is one token

# AdamW and schedule, from the paper's App. F
BETAS = (0.9, 0.98)
ADAM_EPS = 1e-6
WEIGHT_DECAY = 0.1
MAX_GRAD_NORM = 1.0
WARMUP_FRAC = 0.1           # of all iterations

# LoRA placement: (encoder blocks, decoder blocks, projections).  None = chosen from the
# model's size: the top ENC_TOP encoder blocks (4, 5 of base.en's six; 10, 11 of small.en's
# twelve) and every decoder block.
ENC_BLOCKS = None
DEC_BLOCKS = None
ENC_TOP = 2
PROJECTIONS = ("query", "value")

# augmentation
SPEEDS = (0.9, 0.95, 1.0, 1.05, 1.1)    # speed perturbation factors
GAIN_DB = 6.0               # +- random gain after normalisation
P_NOISE, SNR_DB = 0.5, (5.0, 30.0)      # additive white / pink / brown noise
P_REVERB, RT60 = 0.3, (0.15, 0.6)       # synthetic exponential-decay RIR, s
P_EQ = 0.3                  # random low-pass (2.5-7 kHz) or high-pass (80-400 Hz)
MAX_SHIFT = 1.0             # s of leading silence
FREQ_MASKS, FREQ_WIDTH = 2, 10      # SpecAugment, mel bins
TIME_MASKS, TIME_WIDTH = 2, 40      # SpecAugment, 10 ms frames


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) B A x, with W frozen and B initialised to zero."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        delta = self.drop(x) @ self.A.to(x.dtype).T @ self.B.to(x.dtype).T
        return self.base(x) + self.scale * delta

    def merged_weight(self):
        return self.base.weight + self.scale * (self.B @ self.A).to(self.base.weight.dtype)


def add_lora(model, rank, alpha, dropout):
    """Freeze ``model`` and wrap the selected projections; returns {name: LoRALinear}."""
    for p in model.parameters():
        p.requires_grad_(False)
    n_enc, n_dec = len(model.encoder.blocks), len(model.decoder.blocks)
    enc_blocks = ENC_BLOCKS if ENC_BLOCKS is not None else tuple(range(n_enc - ENC_TOP, n_enc))
    dec_blocks = DEC_BLOCKS if DEC_BLOCKS is not None else tuple(range(n_dec))
    print(f"==> LoRA on encoder blocks {list(enc_blocks)} of {n_enc} and decoder blocks {list(dec_blocks)} of {n_dec}")
    targets = [(f"encoder.blocks.{i}.attn", model.encoder.blocks[i].attn) for i in enc_blocks]
    for i in dec_blocks:
        blk = model.decoder.blocks[i]
        targets += [(f"decoder.blocks.{i}.attn", blk.attn), (f"decoder.blocks.{i}.cross_attn", blk.cross_attn)]
    wrapped = {}
    for name, attn in targets:
        for proj in PROJECTIONS:
            lora = LoRALinear(getattr(attn, proj), rank, alpha, dropout).to(DEVICE)
            setattr(attn, proj, lora)
            wrapped[f"{name}.{proj}"] = lora
    return wrapped


def merged_state_dict(model, wrapped):
    """State dict in the original layout (no LoRA modules), deltas folded in."""
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith((".A", ".B")):
            continue
        sd[k.replace(".base.", ".")] = v.detach().half().cpu()
    for name, lora in wrapped.items():
        sd[f"{name}.weight"] = lora.merged_weight().detach().half().cpu()
    return sd


def find_takes():
    """Every take with a label.txt and the final pipeline's audio, as dicts.

    ap / final: audioPipe's and the final pipeline's output, relative to the take
    (ap is None for final-pipeline runs).  probe: the text used to group takes --
    the label, or for an empty label the transcript stored with the take.
    """
    takes = []
    for lab in sorted((ROOT / "runs").rglob("label.txt")):
        d = lab.parent
        rel = d.relative_to(ROOT / "runs")
        if rel.parts[0] == "examples" or "final" in rel.parts:
            continue
        if (d / "5_mvdr_final.wav").exists():
            ap, final = None, "output.wav"
        else:
            ap = "output.wav" if (d / "output.wav").exists() else None
            final = "final/output.wav"
        if not (d / final).exists():
            continue
        text = lab.read_text().strip()
        tx = d / "transcript.txt"
        takes.append({"take": str(rel), "session": rel.parts[0][:8], "text": text, "ap": ap,
                      "final": final, "probe": text or (tx.read_text().strip() if tx.exists() else "")})
    return takes


def same_sentence_groups(takes):
    """Takes grouped by union-find on near-identical probe texts."""
    norm = EnglishTextNormalizer()
    words = [norm(t["probe"]).split() for t in takes]
    parent = list(range(len(takes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(takes)):
        for j in range(i):
            a, b = words[i], words[j]
            if a and b and common_subsequence(a, b) / min(len(a), len(b)) >= SAME_TEXT:
                parent[root(i)] = root(j)
    groups = {}
    for i, t in enumerate(takes):
        groups.setdefault(root(i), []).append(t)
    return list(groups.values())


def allocate(n, counts):
    """Split n over the keys of counts in proportion (largest remainder)."""
    total = sum(counts.values())
    share = {k: n * c / total for k, c in counts.items()}
    out = {k: int(s) for k, s in share.items()}
    for k in sorted(share, key=lambda k: share[k] - out[k], reverse=True)[:n - sum(out.values())]:
        out[k] += 1
    return out


def split(takes, seed, held_empty=HELD_EMPTY, held_speech=HELD_SPEECH):
    """(train, eval, test) lists of takes, group by group; see the module docstring."""
    def kind(t):
        if not t["text"]:
            return ("empty", t["session"])
        return ("speech", t["session"]) if t["session"] in SPEECH_SESSIONS else None

    kinds = collections.Counter(kind(t) for t in takes if kind(t))
    quota = (allocate(held_empty, {k: n for k, n in kinds.items() if k[0] == "empty"})
             | allocate(held_speech, {k: n for k, n in kinds.items() if k[0] == "speech"}))
    groups = same_sentence_groups(takes)
    random.Random(seed).shuffle(groups)
    held = {"eval": collections.Counter(), "test": collections.Counter()}
    out = {"train": [], "eval": [], "test": []}
    for i, g in enumerate(groups):
        need = collections.Counter(kind(t) for t in g)
        dest = "train"
        if None not in need:
            for s in (("eval", "test") if i % 2 == 0 else ("test", "eval")):
                if all(held[s][k] + n <= quota.get(k, 0) for k, n in need.items()):
                    dest = s
                    held[s].update(need)
                    break
        out[dest] += g
    return out["train"], out["eval"], out["test"]


def load_audio(rel, view="output.wav"):
    """A take's view (runs/<rel>/<view>), or with rel "ext" the wav at the absolute path view (--extra clips)."""
    x, sr = sf.read(Path(view) if rel == "ext" else ROOT / "runs" / rel / view, dtype="float32")
    x = torch.from_numpy(x).to(DEVICE)
    if x.dim() > 1:
        x = x.mean(1)
    if sr != SR:
        x = AF.resample(x, sr, SR)
    return x * (PEAK / x.abs().max().clamp_min(1e-9))


def coloured_noise(n, kind):
    """Unit-power white, pink (1/f) or brown (1/f^2) noise, (n,)."""
    w = torch.randn(n, device=DEVICE)
    if kind != "white":
        f = torch.fft.rfftfreq(n, device=DEVICE).clamp_min(1.0 / n)
        w = torch.fft.irfft(torch.fft.rfft(w) / (f.sqrt() if kind == "pink" else f), n)
    return w / w.pow(2).mean().sqrt()


def reverb(x):
    """Convolve with a synthetic RIR: direct path plus exponentially decaying noise."""
    rt60 = random.uniform(*RT60)
    t = torch.arange(int(rt60 * SR), device=DEVICE) / SR
    rir = torch.randn_like(t) * torch.exp(-6.9 * t / rt60) * random.uniform(0.1, 0.4)
    rir[0] = 1.0
    y = torch.fft.irfft(torch.fft.rfft(x, 2 * len(x)) * torch.fft.rfft(rir, 2 * len(x)), 2 * len(x))
    return y[:len(x)]


def augment(x):
    """Random speed, reverb, EQ, gain, coloured noise and leading shift on a (N,) clip."""
    s = random.choice(SPEEDS)
    if s != 1.0:
        x = AF.resample(x, int(SR * s), SR)
    if random.random() < P_REVERB:
        x = reverb(x)
    if random.random() < P_EQ:
        x = (AF.lowpass_biquad(x, SR, random.uniform(2500, 7000)) if random.random() < 0.5
             else AF.highpass_biquad(x, SR, random.uniform(80, 400)))
    x = x * (PEAK / x.abs().max().clamp_min(1e-9)) * 10 ** (random.uniform(-GAIN_DB, GAIN_DB) / 20)
    if random.random() < P_NOISE:
        snr = random.uniform(*SNR_DB)
        kind = random.choice(("white", "pink", "brown"))
        x = x + coloured_noise(len(x), kind) * x.pow(2).mean().sqrt() * 10 ** (-snr / 20)
    if random.random() < 0.5:
        x = torch.cat([x.new_zeros(int(random.uniform(0, MAX_SHIFT) * SR)), x])
    return x.clamp(-1.0, 1.0)


def spec_augment(mel, frames):
    """Frequency and time masks on an (80, 3000) log-Mel, filled with its mean."""
    mel = mel.clone()
    fill = mel.mean()
    for _ in range(FREQ_MASKS):
        w = random.randint(0, FREQ_WIDTH)
        f0 = random.randint(0, mel.shape[0] - w)
        mel[f0:f0 + w] = fill
    for _ in range(TIME_MASKS):
        w = random.randint(0, TIME_WIDTH)
        t0 = random.randint(0, max(0, frames - w))
        mel[:, t0:t0 + w] = fill
    return mel


def to_mel(x):
    return whisper.log_mel_spectrogram(whisper.pad_or_trim(x), N_MELS, device=DEVICE)


_PUNCT_IDS = {}


def punct_ids(tok):
    """Ids of the text tokens that are nothing but punctuation, cached per tokenizer."""
    if id(tok) not in _PUNCT_IDS:
        ids = set()
        for i in range(tok.eot):
            text = tok.decode([i]).strip()
            if text and all(unicodedata.category(c).startswith("P") for c in text):
                ids.add(i)
        _PUNCT_IDS[id(tok)] = ids
    return _PUNCT_IDS[id(tok)]


_CASE_TWINS = {}


def case_twins(tok):
    """{token id: id of the same word in the other case}, for words that are one token either way."""
    if id(tok) not in _CASE_TWINS:
        twins = {}
        for i in range(tok.eot):
            text = tok.decode([i])
            word = text[1:]
            if not text.startswith(" ") or not word or not word.replace("'", "").isalpha():
                continue
            first = word[0].lower() if word[0].isupper() else word[0].upper()
            ids = tok.encode(" " + first + word[1:])
            if len(ids) == 1 and ids[0] != i:
                twins[i] = ids[0]
        _CASE_TWINS[id(tok)] = twins
    return _CASE_TWINS[id(tok)]


def make_batch(items, audio, tok):
    """Mels (B, N_MELS, 3000), decoder inputs, targets and their case twins (B, L), -100 = none.

    items: (audio key, label, augment?) triples.
    """
    sot = list(tok.sot_sequence_including_notimestamps)
    mels, seqs = [], []
    for key, text, aug in items:
        x = audio[key]
        if aug:
            x = augment(x)
        mel = to_mel(x)
        if aug:
            mel = spec_augment(mel, min(3000, x.shape[0] // 160))
        mels.append(mel)
        seqs.append(tok.encode(" " + text) if text else [])
    n = max(len(s) for s in seqs) + len(sot)
    inp = torch.full((len(items), n), tok.eot, dtype=torch.long)
    tgt = torch.full((len(items), n), -100, dtype=torch.long)
    alt = torch.full((len(items), n), -100, dtype=torch.long)
    punct = punct_ids(tok) if MASK_PUNCT else set()
    twins = case_twins(tok) if CASE_TWINS else {}
    for i, s in enumerate(seqs):
        full = sot + s + [tok.eot]
        inp[i, :len(full) - 1] = torch.tensor(full[:-1])
        tgt[i, len(sot) - 1:len(full) - 1] = torch.tensor([-100 if t in punct else t for t in full[len(sot):]])
        alt[i, len(sot) - 1:len(full) - 1] = torch.tensor([twins.get(t, -100) for t in full[len(sot):]])
    return torch.stack(mels), inp.to(DEVICE), tgt.to(DEVICE), alt.to(DEVICE)


def loss_on(model, mel, inp, tgt, alt):
    """Mean cross-entropy over the targets; a target with a case twin is credited for either."""
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
        logits = model(mel, inp)
    logp = logits.float().log_softmax(-1)
    lp = logp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    lp_alt = logp.gather(-1, alt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    lp = torch.where(alt >= 0, torch.logaddexp(lp, lp_alt), lp)
    return -lp[tgt >= 0].mean()


def word_errors(r, h):
    """Levenshtein distance between two word lists."""
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(h)]


def common_subsequence(a, b):
    """Length of the longest common subsequence of two word lists."""
    d = [0] * (len(b) + 1)
    for aw in a:
        prev = 0
        for j, bw in enumerate(b, 1):
            prev, d[j] = d[j], prev + 1 if aw == bw else max(d[j], d[j - 1])
    return d[len(b)]


def wer(refs, hyps):
    """Corpus WER after Whisper's normaliser; words said on an empty label count as insertions."""
    norm = EnglishTextNormalizer()
    pairs = [(norm(r).split(), norm(h).split()) for r, h in zip(refs, hyps)]
    return sum(word_errors(r, h) for r, h in pairs) / max(1, sum(len(r) for r, _ in pairs))


def load_extra(jsonl, cls):
    """[(key, text, False)] for the rows of a dataset jsonl of class cls (data/war_noise_librispeech: path relative
    to the jsonl's folder, text = the cased, punctuated transcript); key ("ext", absolute wav path)."""
    base = Path(jsonl).resolve().parent
    rows = [json.loads(line) for line in open(jsonl)]
    return [(("ext", str(base / r["path"])), r["text"], False) for r in rows if r.get("class") == cls]


def score(items, hyps):
    """WER over the labelled takes only, plus how the blank-label takes went.

    A blank-label take has no reference words, so anything said on it would count
    as insertions against nothing and push WER past 100 %; it is scored apart:
    blank_ok = blank-label takes the model left blank, dropped = labelled takes it
    wrongly left blank.
    """
    refs = [t for _, t, _ in items]
    speech = [(r, h) for r, h in zip(refs, hyps) if r]
    return {"wer": wer([r for r, _ in speech], [h for _, h in speech]),
            "blank_ok": sum(not r and not h.strip() for r, h in zip(refs, hyps)),
            "n_blank": sum(not r for r in refs),
            "dropped": sum(not h.strip() for _, h in speech)}


@torch.no_grad()
def evaluate(model, items, audio, tok):
    """(loss, score dict, hypotheses), greedy decoding without timestamps."""
    model.eval()
    mel, inp, tgt, alt = make_batch(items, audio, tok)
    loss = loss_on(model, mel, inp, tgt, alt).item()
    opts = whisper.DecodingOptions(language="en", without_timestamps=True, fp16=False)
    hyps = [r.text for r in whisper.decode(model, mel, opts)]
    model.train()
    return loss, score(items, hyps), hyps


def plot(path, hist, saves, title):
    it = [h["iter"] for h in hist]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(it, [h["train_loss"] for h in hist], color="tab:blue", lw=1, alpha=0.5, label="train loss")
    k = 5
    sm = [sum(h["train_loss"] for h in hist[max(0, i - k + 1):i + 1]) / min(k, i + 1) for i in range(len(hist))]
    ax.plot(it, sm, color="tab:blue", lw=2, label=f"train loss ({k}-iter mean)")
    ax.plot(it, [h["eval_loss"] for h in hist], color="tab:orange", lw=2, label="eval loss")
    if saves:
        ax.scatter([s[0] for s in saves], [s[1] for s in saves], color="red", s=40, zorder=5,
                   label="weights saved")
    ax.set_xlabel("iteration")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "pretrained_models/whisper/base.en.pt"))
    p.add_argument("--out", default=str(HERE / "runs" / time.strftime("%Y%m%d-%H%M%S")))
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4, help="peak LR (paper's base model: 1e-3)")
    p.add_argument("--aug-frac", type=float, default=0.5,
                   help="augmented clips per epoch, as a fraction of the clean clips (0.5 -> 1.5x data)")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plan", action="store_true", help="print the split and exit")
    p.add_argument("--no-test", action="store_true",
                   help="no test split: its takes train too, eval is the only hold-out")
    p.add_argument("--split", metavar="SPLITS_JSON",
                   help="reuse the train/eval/test takes of an earlier run (labels are re-read)")
    p.add_argument("--held-speech", type=int, default=HELD_SPEECH,
                   help=f"labelled takes held out for eval (and for test), default {HELD_SPEECH}")
    p.add_argument("--extra", metavar="JSONL",
                   help="extra training clips, every epoch beside the takes: the rows of --extra-class in this "
                        "dataset jsonl (e.g. data/war_noise_librispeech/train.jsonl: LibriSpeech in war noise)")
    p.add_argument("--extra-eval", metavar="JSONL",
                   help="the same for an extra held-out set, scored at every save point (not used to pick the best)")
    p.add_argument("--extra-class", default="speech_war_noise", help="the class taken from --extra / --extra-eval")
    p.add_argument("--merged", choices=("all", "best"), default="all",
                   help="write the full merged model at every save (all) or only when the eval improves (best); "
                        "the LoRA weights are written at every save either way (large-v3 merged: ~3 GB each)")
    p.add_argument("--held-empty", type=int, default=HELD_EMPTY,
                   help=f"empty-label takes held out for eval (and for test), default {HELD_EMPTY}")
    return p.parse_args()


def reuse_split(takes, path):
    """The same takes per split as in ``path``, with today's labels; new takes go to train."""
    old = json.load(open(path))
    by = {t["take"]: t for t in takes}
    named = {k: [t["take"] for t in old[k]] for k in ("train", "eval", "test")}
    seen = {n for v in named.values() for n in v}
    new = [t for t in takes if t["take"] not in seen]
    if new:
        print(f"==> {len(new)} take(s) not in {path} go to train: {[t['take'] for t in new]}")
    return ([by[n] for n in named["train"] if n in by] + new,
            [by[n] for n in named["eval"] if n in by],
            [by[n] for n in named["test"] if n in by])


def print_split(train, ev, test):
    for name, ts in (("train", train), ("eval", ev), ("test", test)):
        c = collections.Counter((t["session"], "empty" if not t["text"] else "speech") for t in ts)
        print(f"  {name:5s} {len(ts):3d} takes  " + "  ".join(f"{s}/{k}:{n}" for (s, k), n in sorted(c.items())))
    for name, ts in (("eval", ev), ("test", test)):
        for t in ts:
            print(f"    {name} {t['take']:28s} {t['text'][:60] or '<empty>  (audio: ' + t['probe'][:40] + ')'}")


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    takes = find_takes()
    train_takes, ev_takes, test_takes = (reuse_split(takes, args.split) if args.split
                                         else split(takes, args.seed, args.held_empty, args.held_speech))
    if args.no_test:
        train_takes, test_takes = train_takes + test_takes, []
    print(f"==> {len(takes)} takes")
    print_split(train_takes, ev_takes, test_takes)
    if args.plan:
        return
    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "splits.json").write_text(json.dumps({"train": train_takes, "eval": ev_takes, "test": test_takes,
                                                 "aug_frac": args.aug_frac}, indent=1) + "\n")

    clean = [((t["take"], v), t["text"], False) for t in train_takes for v in (t["ap"], t["final"]) if v]
    n_aug = round(args.aug_frac * len(clean))
    ev = [((t["take"], t["final"]), t["text"], False) for t in ev_takes]
    test = [((t["take"], t["final"]), t["text"], False) for t in test_takes]
    extra = load_extra(args.extra, args.extra_class) if args.extra else []
    extra_ev = load_extra(args.extra_eval, args.extra_class) if args.extra_eval else []
    audio = {key: load_audio(*key) for key, _, _ in clean + ev + test + extra + extra_ev}
    if extra or extra_ev:
        print(f"==> extra ({args.extra_class}): {len(extra)} training clips every epoch, {len(extra_ev)} held out")
    print(f"==> train: {len(clean)} clean clips + {n_aug} augmented final-audio clips = "
          f"{len(clean) + n_aug} examples per epoch ({(len(clean) + n_aug) / len(clean):.2f}x); "
          f"eval {len(ev)}, test {len(test)} takes on {DEVICE}")

    model = whisper.load_model(args.model, device=DEVICE)
    global N_MELS
    N_MELS = model.dims.n_mels
    # multilingual models (large-v3, turbo): English + transcribe in the start sequence, and the model's own
    # language count (large-v3 has 100; the default 99 shifts every special token by one)
    tok = whisper.tokenizer.get_tokenizer(multilingual=model.is_multilingual, num_languages=model.num_languages,
                                          language="en", task="transcribe")
    wrapped = add_lora(model, args.rank, args.alpha, args.dropout)
    params = [p for m in wrapped.values() for p in (m.A, m.B)]
    print(f"==> LoRA r={args.rank} on {len(wrapped)} projections: "
          f"{sum(p.numel() for p in params) / 1e6:.2f} M trainable of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

    steps_per_epoch = math.ceil((len(clean) + len(extra) + n_aug) / args.batch)
    total = steps_per_epoch * args.epochs
    warmup = max(1, round(WARMUP_FRAC * total))
    save_at = {round(k * steps_per_epoch / 2) for k in range(1, 2 * args.epochs + 1)}
    opt = torch.optim.AdamW(params, lr=args.lr, betas=BETAS, eps=ADAM_EPS, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total - s) / (total - warmup)))

    def held_out(items):
        if not items:
            return {}
        loss, s, hyps = evaluate(model, items, audio, tok)
        return s | {"loss": loss, "hyps": {k[0]: h for (k, _, _), h in zip(items, hyps)}}

    def summary(s):
        return (f"WER {100 * s['wer']:.1f}% (labelled takes), blank-label takes left blank "
                f"{s['blank_ok']}/{s['n_blank']}, labelled takes wrongly left blank {s['dropped']}")

    # LoRA's B starts at zero, so this is the stock model
    results = {"stock": held_out(test)}
    base_loss, base, _ = evaluate(model, ev, audio, tok)
    print(f"==> stock model: eval loss {base_loss:.3f}, {summary(base)}"
          + (f"; test {summary(results['stock'])}" if test_takes else ""))
    base_wer = base["wer"]

    def extra_wer():
        hyps = []
        for i in range(0, len(extra_ev), EXTRA_EVAL_CHUNK):
            hyps += evaluate(model, extra_ev[i:i + EXTRA_EVAL_CHUNK], audio, tok)[2]
        return score(extra_ev, hyps)["wer"]
    if extra_ev:
        print(f"==> stock model on the extra held-out set: WER {100 * extra_wer():.1f}%", flush=True)
    hist, saves, it, best = [], [], 0, None
    log = open(out / "metrics.jsonl", "w", buffering=1)
    model.train()
    t0 = time.time()
    for epoch in range(args.epochs):
        picks = (random.sample(train_takes, n_aug) if n_aug <= len(train_takes)
                 else random.choices(train_takes, k=n_aug))
        epoch_items = clean + extra + [((t["take"], t["final"]), t["text"], True) for t in picks]
        order = random.sample(epoch_items, len(epoch_items))
        for b in range(steps_per_epoch):
            items = order[b * args.batch:(b + 1) * args.batch]
            mel, inp, tgt, alt = make_batch(items, audio, tok)
            loss = loss_on(model, mel, inp, tgt, alt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM).item()
            opt.step()
            sched.step()
            it += 1

            ev_loss, ev_s, hyps = evaluate(model, ev, audio, tok)
            ev_wer = ev_s["wer"]
            rec = {"iter": it, "epoch": round(it / steps_per_epoch, 3), "train_loss": loss.item(),
                   "eval_loss": ev_loss, "eval_wer": ev_wer, "eval_blank_ok": ev_s["blank_ok"],
                   "eval_dropped": ev_s["dropped"], "lr": sched.get_last_lr()[0],
                   "grad_norm": gnorm, "sec": round(time.time() - t0, 1)}
            if extra_ev and it in save_at:
                rec["extra_eval_wer"] = extra_wer()
            hist.append(rec)
            log.write(json.dumps(rec) + "\n")

            if it in save_at:
                tag = f"ep{it / steps_per_epoch:.1f}_it{it:04d}"
                torch.save({"config": vars(args) | {"enc_blocks": ENC_BLOCKS, "dec_blocks": DEC_BLOCKS,
                                                    "projections": PROJECTIONS},
                            "lora": {n: {"A": m.A.detach().cpu(), "B": m.B.detach().cpu()}
                                     for n, m in wrapped.items()}},
                           out / "checkpoints" / f"{tag}_lora.pt")
                improved = best is None or (ev_wer, ev_loss) < best[0]
                if args.merged == "all" or improved:
                    torch.save({"dims": model.dims.__dict__, "model_state_dict": merged_state_dict(model, wrapped)},
                               out / "checkpoints" / f"{tag}_merged.pt")
                saves.append((it, loss.item()))
                if improved:
                    best = ((ev_wer, ev_loss), tag, {n: (m.A.detach().clone(), m.B.detach().clone())
                                                     for n, m in wrapped.items()})
                print(f"    saved checkpoints/{tag}_*.pt   eval hyp[0]: {hyps[0]!r}"
                      + (f"   extra held-out WER {100 * rec['extra_eval_wer']:.1f}%" if "extra_eval_wer" in rec else ""))

            print(f"it {it:4d}/{total}  ep {rec['epoch']:.2f}  loss {loss.item():.3f}  "
                  f"eval {ev_loss:.3f}  WER {100 * ev_wer:.1f}%  "
                  f"blank-label left blank {ev_s['blank_ok']}/{ev_s['n_blank']}  lr {rec['lr']:.2e}", flush=True)
            plot(out / "learningcurve.png", hist, saves,
                 f"Whisper {Path(args.model).stem} LoRA r={args.rank} - eval WER {100 * ev_wer:.1f}% "
                 f"(start {100 * base_wer:.1f}%) on labelled takes\n"
                 f"blank-label takes left blank {ev_s['blank_ok']}/{ev_s['n_blank']}, "
                 f"iter {it}/{total}, epoch {rec['epoch']:.2f}")
    print(f"==> done in {time.time() - t0:.0f} s; best eval WER {100 * best[0][0]:.1f}% at {best[1]}")
    if not test_takes:
        return

    results["final"] = held_out(test) | {"checkpoint": tag}
    with torch.no_grad():
        for n, (A, B) in best[2].items():
            wrapped[n].A.copy_(A)
            wrapped[n].B.copy_(B)
    results["best_eval"] = held_out(test) | {"checkpoint": best[1], "eval_wer": best[0][0]}
    (out / "test_results.json").write_text(json.dumps(results, indent=1) + "\n")
    for k in ("stock", "final", "best_eval"):
        print(f"==> test, {k:9s} {results[k].get('checkpoint', ''):14s} {summary(results[k])}")

    # the test set as heard and as transcribed by the final weights
    ts = out / "test_set"
    ts.mkdir(exist_ok=True)
    with open(ts / "summary.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["take", "label", "final", "best_eval", "stock"])
        for t in test_takes:
            name = t["take"].replace("/", "__")
            shutil.copy(ROOT / "runs" / t["take"] / t["final"], ts / f"{name}.wav")
            (ts / f"{name}.txt").write_text(results["final"]["hyps"][t["take"]] + "\n")
            w.writerow([t["take"], t["text"]] + [results[k]["hyps"][t["take"]] for k in ("final", "best_eval", "stock")])
    print(f"==> test set: {len(test_takes)} wavs + transcripts in {ts}")


if __name__ == "__main__":
    main()
