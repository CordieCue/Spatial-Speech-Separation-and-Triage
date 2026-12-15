#!/usr/bin/env python3
"""LoRA fine-tuning of SepFormer (speechbrain/sepformer-wham16k-enhancement) on LibriLoud.

The model learns to output the dominant speaker ONLY (LibriLoud `s1`) from a
mixture of that speaker, 0-2 quieter background speakers and WHAM! noise.

Only low-rank adapters on the SepFormer blocks of the masknet are trained
(masknet.dual_mdl: 2 dual-path blocks x (8 intra + 8 inter) transformer layers).
The encoder, decoder and every pretrained weight stay frozen. Loss: negative SI-SNR.

LoRA is applied as a weight parametrization, W' = W + (alpha / rank) * B @ A, so it
also reaches the packed Q/K/V projection (in_proj_weight) and out_proj of
torch.nn.MultiheadAttention. Those weights are read directly instead of through
nn.Linear.forward, which is why module-wrapping LoRA (SpeechBrain's AdaptedModel,
peft on nn.Linear) skips attention.

Usage:
  python finetune_sepformer_lora.py --run-dir runs/r8                    # train (resumes if interrupted)
  python finetune_sepformer_lora.py --run-dir runs/r8 --eval test        # evaluate the best checkpoint
  python finetune_sepformer_lora.py --run-dir runs/pretrained --eval test --no-lora   # baseline

Run directory:
  learning_curve.png           training loss per iteration (redrawn every --plot-every
                               iterations) with cv loss at each validation
  checkpoints/lora_step<N>.pt  LoRA weights every --save-every iterations (usable
                               with --eval ... --checkpoint)
  last.pt                      full training state, used to resume (every --save-every
                               iterations and after each validation)
  best_lora.pt                 LoRA weights + config with the best cv SI-SNRi
  model/                       best model with LoRA merged into the weights, loadable with
                               SepformerSeparation.from_hparams(source="<run-dir>/model")
  log.txt                      training and validation log
  eval_<split>.csv             per-mixture results of --eval
"""

import argparse
import csv
import json
import math
import os
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from speechbrain.inference.separation import SepformerSeparation
from torch import nn
from torch.nn.utils import parametrize
from torch.utils.data import DataLoader, Dataset

LORA_TARGETS = ("qkv", "out", "ffn")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/LibriLoud/wav16k"),
                   help="folder with libriloud_{train,cv,test}.csv")
    p.add_argument("--model", default="speechbrain/sepformer-wham16k-enhancement",
                   help="Hugging Face repo or local folder of a SpeechBrain SepFormer")

    lora = p.add_argument_group("LoRA")
    lora.add_argument("--rank", type=int, default=8)
    lora.add_argument("--alpha", type=float, default=16.0)
    lora.add_argument("--targets", nargs="+", choices=LORA_TARGETS, default=list(LORA_TARGETS),
                      help="qkv: attention in-projection, out: attention out-projection, "
                           "ffn: both feed-forward linears")

    train = p.add_argument_group("training")
    train.add_argument("--segment", type=float, default=5.0, help="training crop length in seconds")
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--epochs", type=float, default=2.0,
                       help="passes over the training set, one random crop per mixture each")
    train.add_argument("--max-steps", type=int, default=None, help="overrides --epochs")
    train.add_argument("--lr", type=float, default=5e-4)
    train.add_argument("--min-lr-ratio", type=float, default=0.05,
                       help="cosine decay ends at lr * this")
    train.add_argument("--warmup-steps", type=int, default=500)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--grad-clip", type=float, default=5.0)
    train.add_argument("--num-workers", type=int, default=8)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--log-every", type=int, default=100)
    train.add_argument("--plot-every", type=int, default=5,
                       help="iterations between learning_curve.png redraws")
    train.add_argument("--save-every", type=int, default=1000,
                       help="iterations between LoRA weight snapshots in checkpoints/")
    train.add_argument("--valid-every", type=int, default=2000, help="steps between validations")
    train.add_argument("--valid-items", type=int, default=1000,
                       help="fixed random cv subset used for validation (0 = all of cv)")

    ev = p.add_argument_group("evaluation")
    ev.add_argument("--eval", choices=["test"], default=None,
                    help="only evaluate on this split (full length, every mixture)")
    ev.add_argument("--checkpoint", type=Path, default=None,
                    help="LoRA checkpoint for --eval (default: <run-dir>/best_lora.pt)")
    ev.add_argument("--no-lora", action="store_true", help="--eval the pretrained model as is")
    return p.parse_args()


# --------------------------------------------------------------------------- LoRA

class LoRA(nn.Module):
    """Parametrization adding a trainable low-rank update to a frozen weight."""

    def __init__(self, weight, rank, alpha):
        super().__init__()
        out_features, in_features = weight.shape
        self.A = nn.Parameter(weight.new_empty(rank, in_features))
        self.B = nn.Parameter(weight.new_zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, weight):
        return weight + self.scale * (self.B @ self.A)


def lora_sites(dual_mdl, targets):
    """(module, weight name) pairs inside the SepFormer blocks to adapt."""
    sites = []
    for name, module in dual_mdl.named_modules():
        if isinstance(module, nn.MultiheadAttention):
            if "qkv" in targets:
                assert module._qkv_same_embed_dim, "expected a packed in_proj_weight"
                sites.append((module, "in_proj_weight"))
            if "out" in targets:
                sites.append((module.out_proj, "weight"))
        elif isinstance(module, nn.Linear) and ".pos_ffn." in name and "ffn" in targets:
            sites.append((module, "weight"))
    return sites


def add_lora(masknet, rank, alpha, targets):
    for module, attr in lora_sites(masknet.dual_mdl, targets):
        parametrize.register_parametrization(module, attr, LoRA(getattr(module, attr), rank, alpha))


def lora_state_dict(masknet):
    return {k: v.detach().cpu() for k, v in masknet.named_parameters() if v.requires_grad}


def merged_state_dict(masknet):
    """masknet state dict with LoRA folded in, keyed like the pretrained masknet.ckpt."""
    merged = {}
    for name, value in masknet.state_dict().items():
        if ".parametrizations." not in name:
            merged[name] = value
        elif name.endswith(".original"):
            prefix, attr = name[: -len(".original")].split(".parametrizations.")
            merged[f"{prefix}.{attr}"] = getattr(masknet.get_submodule(prefix), attr).detach().clone()
    return merged


# --------------------------------------------------------------------------- model

def use_fused_attention(module):
    """Make every torch MultiheadAttention skip returning attention weights.

    SpeechBrain asks for them (need_weights=True) but SBTransformerBlock discards
    them. Without them torch uses the fused scaled_dot_product_attention kernel,
    which is faster and does not keep the attention maps for backward.
    """
    for mha in module.modules():
        if isinstance(mha, nn.MultiheadAttention):
            forward = mha.forward
            mha.forward = lambda *a, _fwd=forward, need_weights=True, **kw: _fwd(
                *a, need_weights=False, **kw)


def load_pretrained(model, device):
    if Path(model).is_dir():
        source = Path(model)
    else:
        source = Path(snapshot_download(model, allow_patterns=["hyperparams.yaml", "*.ckpt"]))
    sb_device = f"cuda:{device.index or 0}" if device.type == "cuda" else str(device)
    sep = SepformerSeparation.from_hparams(source=str(source), savedir=str(source),
                                           run_opts={"device": sb_device})
    assert sep.hparams.num_spks == 1, "expected a single-output (enhancement) SepFormer"
    encoder, masknet, decoder = sep.mods.encoder, sep.mods.masknet, sep.mods.decoder
    for p in [*encoder.parameters(), *masknet.parameters(), *decoder.parameters()]:
        p.requires_grad_(False)
    use_fused_attention(masknet)
    return source, encoder, masknet, decoder


def separate(encoder, masknet, decoder, mix):
    """Same computation as SepformerSeparation.separate_batch for one output. mix: (B, T)."""
    feats = encoder(mix)
    est = decoder(feats * masknet(feats)[0])
    T = mix.shape[1]
    return F.pad(est, (0, T - est.shape[1])) if est.shape[1] < T else est[:, :T]


def si_snr(est, ref, lengths, eps=1e-8):
    """Per-item SI-SNR in dB over the first lengths[i] samples. est, ref: (B, T)."""
    mask = (torch.arange(est.shape[1], device=est.device)[None] < lengths[:, None]).float()
    n = lengths[:, None].float()
    est = (est - (est * mask).sum(1, keepdim=True) / n) * mask
    ref = (ref - (ref * mask).sum(1, keepdim=True) / n) * mask
    proj = (est * ref).sum(1, keepdim=True) / ((ref ** 2).sum(1, keepdim=True) + eps) * ref
    return 10 * torch.log10((proj ** 2).sum(1) / (((est - proj) ** 2).sum(1) + eps) + eps)


# --------------------------------------------------------------------------- data

def read_manifest(path):
    with open(path) as f:
        return [(r["ID"], r["mix_wav"], r["s1_wav"]) for r in csv.DictReader(f)]


class Crops(Dataset):
    """Random fixed-length crops; the crop of item i in epoch e is fixed by (seed, e, i)."""

    def __init__(self, items, segment, seed):
        self.items, self.segment, self.seed = items, segment, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, key):
        idx, epoch = key
        _, mix_path, s1_path = self.items[idx]
        n = sf.info(mix_path).frames
        rng = np.random.default_rng([self.seed, epoch, idx])
        start = int(rng.integers(max(n - self.segment, 0) + 1))
        mix = sf.read(mix_path, start=start, frames=self.segment, dtype="float32")[0]
        s1 = sf.read(s1_path, start=start, frames=self.segment, dtype="float32")[0]
        return torch.from_numpy(mix), torch.from_numpy(s1)


def pad_collate(batch):
    lengths = torch.tensor([len(m) for m, _ in batch])
    T = int(lengths.max())
    mix = torch.stack([F.pad(m, (0, T - len(m))) for m, _ in batch])
    s1 = torch.stack([F.pad(s, (0, T - len(s))) for _, s in batch])
    return mix, s1, lengths


class FullLength(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        utt_id, mix_path, s1_path = self.items[idx]
        mix = sf.read(mix_path, dtype="float32")[0]
        s1 = sf.read(s1_path, dtype="float32")[0]
        return utt_id, torch.from_numpy(mix), torch.from_numpy(s1)


# --------------------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate(model, items, device, num_workers, desc=None):
    encoder, masknet, decoder = model
    masknet.eval()
    loader = DataLoader(FullLength(items), batch_size=None, num_workers=num_workers)
    results = []
    for utt_id, mix, s1 in loader:
        mix, s1 = mix[None].to(device), s1[None].to(device)
        est = separate(encoder, masknet, decoder, mix)
        lengths = torch.tensor([mix.shape[1]], device=device)
        sisnr_in = si_snr(mix, s1, lengths).item()
        sisnr_out = si_snr(est, s1, lengths).item()
        results.append({"ID": utt_id, "si_snr_in": sisnr_in, "si_snr_out": sisnr_out,
                        "si_snri": sisnr_out - sisnr_in})
        if desc and len(results) % 500 == 0:
            print(f"{desc}: {len(results)}/{len(items)}", flush=True)
    return results


def run_eval(args, device):
    model_source, *model = load_pretrained(args.model, device)
    masknet = model[1]
    if args.no_lora:
        tag = "pretrained (no LoRA)"
    else:
        ckpt_path = args.checkpoint or args.run_dir / "best_lora.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu")
        add_lora(masknet, **ckpt["lora_config"])
        missing, unexpected = masknet.load_state_dict(ckpt["lora"], strict=False)
        assert not unexpected and not any(k.endswith((".A", ".B")) for k in missing)
        masknet.to(device)
        tag = f"{ckpt_path} (step {ckpt['step']})"

    items = read_manifest(args.data / f"libriloud_{args.eval}.csv")
    results = evaluate(model, items, device, args.num_workers, desc=args.eval)

    # break down by number of background speakers when the mixing metadata is around
    meta = args.data.parent / "metadata" / f"{args.eval}_mixing.csv"
    n_interf = {}
    if meta.exists():
        with open(meta) as f:
            n_interf = {r["mixture_ID"]: int(r["n_interferers"]) for r in csv.DictReader(f)}
    for r in results:
        r["n_interferers"] = n_interf.get(r["ID"], "")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.run_dir / f"eval_{args.eval}.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ID", "n_interferers", "si_snr_in", "si_snr_out", "si_snri"])
        writer.writeheader()
        writer.writerows(results)

    print(f"\n{args.eval}: {tag}")
    groups = {"all": results}
    for k in sorted({r["n_interferers"] for r in results} - {""}):
        groups[f"{k} background spk"] = [r for r in results if r["n_interferers"] == k]
    for name, rs in groups.items():
        print(f"  {name:>17}: n={len(rs):5d}  SI-SNR in {np.mean([r['si_snr_in'] for r in rs]):6.2f}  "
              f"out {np.mean([r['si_snr_out'] for r in rs]):6.2f}  "
              f"SI-SNRi {np.mean([r['si_snri'] for r in rs]):6.2f} dB")
    print(f"per-mixture results: {out_csv}")


# --------------------------------------------------------------------------- training

def export_model(run_dir, model_source, masknet):
    """Write a SpeechBrain-loadable model folder with LoRA merged into the masknet."""
    out = run_dir / "model"
    out.mkdir(exist_ok=True)
    for name in ("hyperparams.yaml", "encoder.ckpt", "decoder.ckpt"):
        shutil.copyfile(model_source / name, out / name)  # follows HF cache symlinks
    torch.save(merged_state_dict(masknet), out / "masknet.ckpt")


def plot_learning_curve(path, history, window=100):
    """Training loss per iteration (raw and moving average) plus cv loss at each validation."""
    fig, ax = plt.subplots(figsize=(10, 5))
    if history["train"]:
        steps, losses = np.array(history["train"]).T
        ax.plot(steps, losses, lw=0.5, alpha=0.35, color="C0", label="train loss per iteration")
        w = min(window, max(1, len(losses) // 5))  # shorter early on, so the average is visible
        ax.plot(steps[w - 1:], np.convolve(losses, np.ones(w) / w, "valid"), lw=1.5, color="C0",
                label=f"train loss, {w}-iteration moving average")
    if history["valid"]:
        steps, losses = np.array(history["valid"]).T
        ax.plot(steps, losses, "o-", color="C1", label="cv loss (full utterances)")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss = −SI-SNR (dB)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    tmp = path.with_suffix(".tmp.png")  # write then rename, so viewers never see a partial file
    fig.savefig(tmp, dpi=110)
    plt.close(fig)
    os.replace(tmp, path)


def train(args, device):
    run_dir = args.run_dir
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / "log.txt", "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    torch.manual_seed(args.seed)
    model_source, encoder, masknet, decoder = load_pretrained(args.model, device)
    lora_config = {"rank": args.rank, "alpha": args.alpha, "targets": args.targets}
    add_lora(masknet, **lora_config)
    masknet.to(device)
    params = [p for p in masknet.parameters() if p.requires_grad]
    n_frozen = sum(p.numel() for m in (encoder, masknet, decoder) for p in m.parameters()
                   if not p.requires_grad)

    sr = 16000
    train_items = read_manifest(args.data / "libriloud_train.csv")
    cv_items = read_manifest(args.data / "libriloud_cv.csv")
    if 0 < args.valid_items < len(cv_items):
        pick = np.random.default_rng(args.seed).choice(len(cv_items), args.valid_items, replace=False)
        cv_items = [cv_items[i] for i in sorted(pick)]
    train_set = Crops(train_items, int(args.segment * sr), args.seed)

    steps_per_epoch = len(train_items) // args.batch_size
    total_steps = args.max_steps or int(args.epochs * steps_per_epoch)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    def lr_factor(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    step, best = 0, -math.inf
    history = {"train": [], "valid": []}  # (iteration, loss) pairs for learning_curve.png
    if (run_dir / "last.pt").exists():
        state = torch.load(run_dir / "last.pt", map_location="cpu")
        if state["lora_config"] != lora_config:
            raise SystemExit(f"{run_dir}/last.pt was trained with LoRA {state['lora_config']}, "
                             f"not {lora_config}; use another --run-dir")
        masknet.load_state_dict(state["lora"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, best, history = state["step"], state["best"], state["history"]
        log(f"resumed from {run_dir}/last.pt at step {step} (best cv SI-SNRi {best:.2f} dB)")
    else:
        log(f"args: {json.dumps({k: str(v) for k, v in vars(args).items()})}")
        log(f"LoRA on {len(lora_sites(masknet.dual_mdl, args.targets))} weights "
            f"({', '.join(args.targets)}), rank {args.rank}, alpha {args.alpha}: "
            f"{sum(p.numel() for p in params):,} trainable / {n_frozen:,} frozen parameters")
        log(f"{len(train_items)} training mixtures, {steps_per_epoch} steps/epoch, "
            f"{total_steps} steps total; validating on {len(cv_items)} cv mixtures")

    def lora_checkpoint(**extra):
        return {"lora": lora_state_dict(masknet), "lora_config": lora_config, "step": step, **extra}

    def save_last():
        torch.save(lora_checkpoint(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                   best=best, history=history), run_dir / "last.pt")

    def validate():
        nonlocal best
        results = evaluate((encoder, masknet, decoder), cv_items, device, args.num_workers)
        sisnri = float(np.mean([r["si_snri"] for r in results]))
        sisnr = float(np.mean([r["si_snr_out"] for r in results]))
        history["valid"].append((step, -sisnr))
        improved = sisnri > best
        if improved:
            best = sisnri
            torch.save(lora_checkpoint(cv_si_snri=sisnri), run_dir / "best_lora.pt")
            export_model(run_dir, model_source, masknet)
        log(f"step {step}: cv SI-SNR {sisnr:.2f} dB, SI-SNRi {sisnri:.2f} dB"
            + ("  (new best, saved)" if improved else f"  (best {best:.2f})"))
        save_last()  # keeps `best` in the resume state in sync with best_lora.pt

    if step == 0:
        validate()  # pretrained baseline: LoRA starts as an exact no-op (B = 0)
        plot_learning_curve(run_dir / "learning_curve.png", history)

    running, n_running, n_skipped, t0 = 0.0, 0, 0, time.time()
    while step < total_steps:
        epoch, offset = divmod(step, steps_per_epoch)
        order = np.random.default_rng([args.seed, epoch]).permutation(len(train_items))
        order = order[: steps_per_epoch * args.batch_size][offset * args.batch_size:]
        loader = DataLoader(train_set, batch_size=args.batch_size,
                            sampler=[(int(i), epoch) for i in order], collate_fn=pad_collate,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True)
        masknet.train()
        for mix, s1, lengths in loader:
            mix, s1, lengths = mix.to(device), s1.to(device), lengths.to(device)
            est = separate(encoder, masknet, decoder, mix)
            loss = -si_snr(est, s1, lengths).mean()

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                optimizer.step()
                value = loss.item()
                running += value
                n_running += 1
                history["train"].append((step + 1, value))  # step is incremented below
            else:
                n_skipped += 1
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1

            if step % args.log_every == 0:
                elapsed = time.time() - t0
                log(f"step {step}/{total_steps} (epoch {step / steps_per_epoch:.2f}): "
                    f"loss {running / max(n_running, 1):.3f}, lr {scheduler.get_last_lr()[0]:.2e}, "
                    f"{args.log_every / elapsed:.2f} steps/s"
                    + (f", {n_skipped} non-finite skipped" if n_skipped else ""))
                running, n_running, n_skipped, t0 = 0.0, 0, 0, time.time()
            validated = step % args.valid_every == 0 or step == total_steps
            if validated:
                validate()
                masknet.train()
                t0 = time.time()
            if step % args.save_every == 0:
                torch.save(lora_checkpoint(), run_dir / "checkpoints" / f"lora_step{step:07d}.pt")
                if not validated:
                    save_last()
            if step % args.plot_every == 0 or validated:
                plot_learning_curve(run_dir / "learning_curve.png", history)
            if step >= total_steps:
                break

    log(f"done. best cv SI-SNRi {best:.2f} dB -> {run_dir}/best_lora.pt, {run_dir}/model/; "
        f"learning curve: {run_dir}/learning_curve.png")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.eval:
        run_eval(args, device)
    else:
        train(args, device)


if __name__ == "__main__":
    main()
