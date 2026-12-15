#!/usr/bin/env python3
"""Fine-tune LFM2.5-350M on the two triage tasks (verbal alertness, injury extraction).

Full fine-tune, fp32 weights with bf16 autocast. The batch is kept small and gradients are
accumulated; the GPU memory cap keeps an overshoot from taking the whole machine down
(unified memory).
The val loss is computed every --eval-every steps and at each epoch end; the weights with the
lowest val loss so far are what is saved in --out. Train and val losses go to <out>.history.json
(plot with plot_loss.py).
A checkpoint (weights, optimizer, position in the epoch, loss history) is written every
--save-every steps and at each epoch end; rerunning the same command picks up from it.
Usage: python train.py [--epochs 2] [--lr 2e-5] [--bs 4] [--accum 2] [--eval-every 100]
                       [--save-every 200] [--no-resume]
"""
import argparse
import collections
import json
import math
import os
import random
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import common as C

HERE = os.path.dirname(os.path.abspath(__file__))


def make_splits(path, seed, val_frac=0.05, test_frac=0.05):
    """Stratified by verbal alertness; written once so evaluation stays comparable."""
    out = os.path.join(HERE, "splits")
    if all(os.path.exists(os.path.join(out, f"{s}.json")) for s in ("train", "val", "test")):
        return {s: json.load(open(os.path.join(out, f"{s}.json"))) for s in ("train", "val", "test")}
    data = json.load(open(path))
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for e in data:
        by[e["label"]["verbal_alertness"]].append(e)
    splits = {"train": [], "val": [], "test": []}
    for items in by.values():
        rng.shuffle(items)
        nv, nt = max(1, round(len(items) * val_frac)), max(1, round(len(items) * test_frac))
        splits["val"] += items[:nv]
        splits["test"] += items[nv:nv + nt]
        splits["train"] += items[nv + nt:]
    os.makedirs(out, exist_ok=True)
    for s, items in splits.items():
        rng.shuffle(items)
        json.dump(items, open(os.path.join(out, f"{s}.json"), "w"), indent=2, ensure_ascii=False)
    return splits


def make_v2_splits(base, path):
    """Split membership and verbal labels from the original splits, injury labels of NORMAL
    examples from examples_v2.txt (blank-line separated JSON objects). NORMAL examples missing
    from it get injury fields None: they train step 1 but not step 2. Examples of
    examples_v2.txt that are not in the original splits are added to train (verbal label from
    their "verbal_alertness" field, NORMAL if absent), or to val when they have "split": "val";
    test stays unchanged."""
    out = os.path.join(HERE, C.SPLITS_DIR)
    if all(os.path.exists(os.path.join(out, f"{s}.json")) for s in ("train", "val", "test")):
        return {s: json.load(open(os.path.join(out, f"{s}.json"))) for s in ("train", "val", "test")}
    v2 = {e["response"]: e for e in map(json.loads, re.split(r"\n\s*\n", open(path).read().strip()))}
    splits = {}
    for s, items in base.items():
        splits[s] = []
        for e in items:
            label = dict(e["label"])
            if label["verbal_alertness"] == "NORMAL":
                n = v2.get(e["response"], {})
                label["injury_regions"] = n.get("injury_regions")
                label["injury_types"] = n.get("injury_types")
            splits[s].append(dict(e, label=label))
    known = {e["response"] for items in base.values() for e in items}
    for r, n in v2.items():
        if r not in known:
            splits[n.get("split", "train")].append({"question": C.QUESTION, "response": r, "label": {
                "verbal_alertness": n.get("verbal_alertness", "NORMAL"),
                "injury_regions": n["injury_regions"], "injury_types": n["injury_types"]}})
    os.makedirs(out, exist_ok=True)
    for s, items in splits.items():
        json.dump(items, open(os.path.join(out, f"{s}.json"), "w"), indent=2, ensure_ascii=False)
    return splits


def to_samples(examples):
    """Every example trains step 1; NORMAL ones with injury labels train step 2."""
    out = []
    for e in examples:
        out.append((C.SYS_VERBAL, e["response"], C.verbal_target(e["label"])))
        if e["label"]["verbal_alertness"] == "NORMAL" and e["label"]["injury_regions"] is not None:
            out.append((C.SYS_INJURY, e["response"], C.injury_target(e["label"])))
    return out


def encode(tok, samples):
    enc = []
    for system, response, target in samples:
        p = tok(C.prompt_text(tok, system, response), add_special_tokens=False)["input_ids"]
        t = tok(target + tok.eos_token, add_special_tokens=False)["input_ids"]
        enc.append((p + t, [-100] * len(p) + t))
    return enc


def batches(enc, bs, pad_id, rng=None, skip=0):
    idx = list(range(len(enc)))
    groups = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if rng:
        # shuffle, then sort by length inside windows so a batch holds similar lengths
        rng.shuffle(idx)
        win = bs * 64
        idx = [j for i in range(0, len(idx), win)
               for j in sorted(idx[i:i + win], key=lambda j: len(enc[j][0]))]
        groups = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        rng.shuffle(groups)
    for group in groups[skip:]:
        chunk = [enc[j] for j in group]
        n = max(len(x) for x, _ in chunk)
        ids = torch.full((len(chunk), n), pad_id, dtype=torch.long)
        lab = torch.full((len(chunk), n), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for k, (x, y) in enumerate(chunk):
            ids[k, :len(x)] = torch.tensor(x)
            lab[k, :len(y)] = torch.tensor(y)
            att[k, :len(x)] = 1
        yield ids.cuda(), att.cuda(), lab.cuda()


@torch.no_grad()
def evaluate(model, enc, bs, pad_id):
    model.eval()
    tot, n = 0.0, 0
    for ids, att, lab in batches(enc, bs, pad_id):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        k = (lab != -100).sum().item()
        tot += loss.item() * k
        n += k
    model.train()
    return tot / n


def save_ckpt(path, model, opt, sched, **pos):
    """Written to a temp file first so a kill mid-write leaves the previous checkpoint intact."""
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), **pos}, path + ".tmp")
    os.replace(path + ".tmp", path)


def save_weights(model, tok, out):
    """bf16 copy of the fp32 training weights, saved without touching the model being trained.
    Tied tensors (lm_head = embed_tokens) are saved once, as save_pretrained does."""
    sd, seen = {}, set()
    for k, v in model.state_dict().items():
        if v.data_ptr() not in seen:
            seen.add(v.data_ptr())
            sd[k] = v.detach().to(torch.bfloat16)
    model.save_pretrained(out, state_dict=sd)
    tok.save_pretrained(out)
    cfg = json.load(open(os.path.join(out, "config.json")))
    cfg["dtype"] = "bfloat16"   # written from the fp32 model otherwise
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "examples_all.txt"))
    ap.add_argument("--injury-data", default=os.path.join(HERE, "examples_v2.txt"))
    ap.add_argument("--out", default=os.path.join(HERE, C.MODEL_DIR))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--mem-frac", type=float, default=0.3, help="cap on GPU (unified) memory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=100, help="optimizer steps between val losses")
    ap.add_argument("--save-every", type=int, default=200, help="optimizer steps between checkpoints")
    ap.add_argument("--no-resume", action="store_true", help="ignore an existing checkpoint")
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.manual_seed(args.seed)
    splits = make_v2_splits(make_splits(args.data, args.seed), args.injury_data)
    print({s: len(v) for s, v in splits.items()})

    tok = AutoTokenizer.from_pretrained(C.BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(C.BASE_MODEL, dtype=torch.float32).cuda()
    # targets end with the chat end token; the inherited default is <|endoftext|>
    model.generation_config.eos_token_id = tok.eos_token_id
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.0f}M")

    train = encode(tok, to_samples(splits["train"]))
    val = encode(tok, to_samples(splits["val"]))
    print(f"train samples {len(train)}  val samples {len(val)}  "
          f"max len {max(len(x) for x, _ in train)}")

    per_epoch = math.ceil(len(train) / args.bs)
    steps = math.ceil(per_epoch / args.accum) * args.epochs
    warmup = int(0.05 * steps)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))

    ckpt = args.out + ".ckpt"
    start_epoch, start_i, step = 0, 0, 0
    # train: (step, mean loss of that optimizer step), val: (step, val loss), best: (step, val loss)
    history = {"train": [], "val": [], "best": None, "epoch_ends": [], "steps": steps}
    if os.path.exists(ckpt) and not args.no_resume:
        state = torch.load(ckpt, map_location="cpu")
        assert state["steps"] == steps, "checkpoint is from a run with a different schedule"
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_epoch, start_i, step = state["epoch"], state["i"], state["step"]
        history = state.get("history", history)
        del state
        print(f"resumed from {ckpt}: epoch {start_epoch + 1}, step {step}/{steps}", flush=True)

    def validate():
        """Val loss at the current step; new best weights are saved to args.out."""
        if history["val"] and history["val"][-1][0] == step:
            return
        v = evaluate(model, val, args.bs, tok.pad_token_id)
        history["val"].append((step, v))
        if history["best"] is None or v < history["best"][1]:
            history["best"] = (step, v)
            save_weights(model, tok, args.out)
        print(f"step {step}/{steps}  val loss {v:.4f}  best {history['best'][1]:.4f} "
              f"at step {history['best'][0]}", flush=True)
        json.dump(history, open(args.out + ".history.json", "w"))

    model.train()
    t0, run, nrun = time.time(), 0.0, 0
    step_loss, nmicro = 0.0, 0
    for epoch in range(start_epoch, args.epochs):
        skip = start_i if epoch == start_epoch else 0
        # seeded per epoch so a resumed run replays the same batch order
        rng = random.Random(args.seed * 1000 + epoch)
        for i, (ids, att, lab) in enumerate(
                batches(train, args.bs, tok.pad_token_id, rng, skip), skip + 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            (loss / args.accum).backward()
            run += loss.item() / args.accum
            step_loss, nmicro = step_loss + loss.item(), nmicro + 1
            if i % args.accum and i != per_epoch:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            nrun += 1
            history["train"].append((step, step_loss / nmicro))
            step_loss, nmicro = 0.0, 0
            if step % 50 == 0:
                print(f"step {step}/{steps}  loss {run / nrun:.4f}  "
                      f"lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)
                run, nrun = 0.0, 0
            if step % args.eval_every == 0:
                validate()
            if step % args.save_every == 0:
                save_ckpt(ckpt, model, opt, sched, epoch=epoch, i=i, step=step, steps=steps,
                          history=history)
        print(f"epoch {epoch + 1} done", flush=True)
        history["epoch_ends"].append(step)
        validate()
        save_ckpt(ckpt, model, opt, sched, epoch=epoch + 1, i=0, step=step, steps=steps,
                  history=history)

    print(f"saved {args.out}: weights from step {history['best'][0]}/{steps} "
          f"(val loss {history['best'][1]:.4f})")


if __name__ == "__main__":
    main()
