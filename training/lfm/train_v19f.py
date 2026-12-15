#!/usr/bin/env python3
"""v19 FILTERED (2026-11-09, the user: "remove them again but train one model for both"): = train_v19.py, but the
training data go through the v16 removals (v16_specific/build_v16.why: unknown-type, body part without injury,
"X is fine" negations, self-corrections, red colour) - NOT the v16 3,000 quantity cut. Val = the full 490 (as v13).

v19 (2026-11-09, the user: "go back to the large dataset and train a single model for normal abnormal and trauma
assessment"): EXACT copy of train_v6.py (the v13 recipe: from the base model, same prompts / batching / loss / AdamW +
warm-up/cosine / 2 epochs / lr 2e-5 / top-k accuracy checkpoints). Only the data differ: splits_v2/{train,val}.json are
READ (never rewritten), and train gets + the 600 Whisper sound-alikes (v16_specific/data/injury_train.json, "swapped")
+ the 155 hand-written examples (v18_hand/train_hand.txt). Val = splits_v2/val.json (490) as for v13.

  python train_v19.py --out lfm2.5-350m-triage-v19 (this file: train_v19f.py)

train_v6.py docstring follows.
train.py + ACCURACY checkpoints (2026-11-03, v6): the same fine-tune (train.py's own data, splits, batching,
loss, optimizer and schedule, same defaults), plus every --acc-every optimizer steps and at each epoch end:

  - the weights are copied to bf16 (exactly what save_weights writes and infer.py loads) and the val split is run
    through infer.Triage.predict (the two-step pipeline the rover runs: step 1, step 2 only on NORMAL)
  - val accuracy = examples fully right (step 1, and step 2 when the gold is NORMAL with injury labels; NORMAL
    examples without injury labels count on step 1 only - infer.py --eval's rule)
  - the TOP --top-k by val accuracy (ties: lower val loss, then the earlier step) are kept as
    <out>-step<N>/ ; one that drops out of the top k is deleted. <out>.top.json lists them, ranked.

train.py's val LOSS is still computed every --eval-every steps; the lowest-loss weights go to <out>-bestloss/.
Resume: rerunning the same command continues from <out>.ckpt (top-k state included).

  python train_v6.py --out lfm2.5-350m-triage-v6
"""
import argparse
import json
import math
import os
import random
import shutil
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import common as C
import infer
import train as T

HERE = os.path.dirname(os.path.abspath(__file__))


def val_accuracy(model, eval_model, tok, val_items, v6_responses):
    """bf16 copy of the training weights -> the deployed two-step predict on every val example."""
    with torch.no_grad():
        sd = model.state_dict()
        eval_model.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=True)
    t = infer.Triage.__new__(infer.Triage)       # infer's predict / parsing, without loading weights again
    t.tok, t.model = tok, eval_model
    ok = {"all": [0, 0], "old": [0, 0], "v6": [0, 0]}
    verbal_ok = 0
    for e in val_items:
        gold = C.two_step_gold(e["label"])
        pred = t.predict(e["response"])
        v = pred["verbal_alertness"] == gold["verbal_alertness"]
        verbal_ok += v
        if gold["verbal_alertness"] == "NORMAL" and gold["injury_regions"] is None:
            right = v                              # no injury labels: step 1 only
        else:
            right = pred == gold
        for g in ("all", "v6" if e["response"] in v6_responses else "old"):
            ok[g][0] += right
            ok[g][1] += 1
    return {"acc": ok["all"][0] / ok["all"][1], "right": ok["all"], "old": ok["old"], "v6": ok["v6"],
            "verbal": verbal_ok / len(val_items)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "examples_all.txt"))
    ap.add_argument("--injury-data", default=os.path.join(HERE, "examples_v2.txt"))
    ap.add_argument("--v6-examples", default=os.path.join(HERE, "examples_v6_generated.txt"),
                    help="only to report the new examples' share of the val accuracy separately")
    ap.add_argument("--out", default=os.path.join(HERE, "lfm2.5-350m-triage-v19"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--mem-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=100, help="optimizer steps between val losses")
    ap.add_argument("--acc-every", type=int, default=250, help="optimizer steps between val accuracies")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    args.out = os.path.abspath(args.out)

    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.manual_seed(args.seed)
    splits = {s: json.load(open(os.path.join(HERE, "splits_v2", f"{s}.json"))) for s in ("train", "val", "test")}
    import sys
    sys.path.insert(0, os.path.join(HERE, "v18_hand"))
    import load_hand as H
    sound = [e for e in json.load(open(os.path.join(HERE, "v16_specific", "data", "injury_train.json"))) if "swapped" in e]
    hand = H.load("train_hand.txt")
    held = {e["response"] for e in splits["val"] + splits["test"] + H.load("test_hand.txt")}
    held |= {e["response"] for e in json.load(open(os.path.join(HERE, "v16_specific", "data", "test_real.json")))}
    assert not held & {e["response"] for e in sound + hand}, "a val/test sentence is in the added data"
    print(f"large dataset {len(splits['train'])} + {len(sound)} sound-alikes + {len(hand)} hand-written", flush=True)
    sys.path.insert(0, os.path.join(HERE, "v16_specific"))
    from build_v16 import why                  # the SAME v16 filters (filters.why_out + red colour + self-correction)
    import collections
    allx = splits["train"] + sound + hand
    c = collections.Counter(why(e) or "kept" for e in allx)
    print("filtered out (v16 rules, no quantity cut):", dict(c), flush=True)
    splits["train"] = [e for e in allx if not why(e)]
    print({s: len(v) for s, v in splits.items()}, flush=True)
    import re
    v6 = {json.loads(b)["response"] for b in re.split(r"\n\s*\n", open(args.v6_examples).read().strip())}

    tok = AutoTokenizer.from_pretrained(C.BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(C.BASE_MODEL, dtype=torch.float32).cuda()
    model.generation_config.eos_token_id = tok.eos_token_id
    eval_model = AutoModelForCausalLM.from_pretrained(C.BASE_MODEL, dtype=torch.bfloat16).cuda().eval()
    eval_model.generation_config.eos_token_id = tok.eos_token_id
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.0f}M", flush=True)

    train = T.encode(tok, T.to_samples(splits["train"]))
    val = T.encode(tok, T.to_samples(splits["val"]))
    print(f"train samples {len(train)}  val samples {len(val)}  max len {max(len(x) for x, _ in train)}  "
          f"val examples {len(splits['val'])} ({sum(e['response'] in v6 for e in splits['val'])} new v6)", flush=True)

    per_epoch = math.ceil(len(train) / args.bs)
    steps = math.ceil(per_epoch / args.accum) * args.epochs
    warmup = int(0.05 * steps)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))

    ckpt = args.out + ".ckpt"
    start_epoch, start_i, step = 0, 0, 0
    history = {"train": [], "val": [], "acc": [], "best": None, "top": [], "epoch_ends": [], "steps": steps}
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

    def dump():
        json.dump(history, open(args.out + ".history.json", "w"))
        json.dump([dict(rank=i + 1, **t) for i, t in enumerate(history["top"])], open(args.out + ".top.json", "w"),
                  indent=1)

    def val_loss():
        if history["val"] and history["val"][-1][0] == step:
            return history["val"][-1][1]
        v = T.evaluate(model, val, args.bs, tok.pad_token_id)
        history["val"].append((step, v))
        if history["best"] is None or v < history["best"][1]:
            history["best"] = (step, v)
            T.save_weights(model, tok, args.out + "-bestloss")
        print(f"step {step}/{steps}  val loss {v:.4f}  best {history['best'][1]:.4f} at step {history['best'][0]}",
              flush=True)
        dump()
        return v

    def accuracy():
        if history["acc"] and history["acc"][-1]["step"] == step:
            return
        t0 = time.time()
        r = val_accuracy(model, eval_model, tok, splits["val"], v6)
        r.update(step=step, val_loss=val_loss())
        history["acc"].append(r)
        key = lambda x: (-x["acc"], x["val_loss"], x["step"])
        top = sorted(history["top"] + [r], key=key)
        keep, drop = top[:args.top_k], top[args.top_k:]
        if r in keep:
            T.save_weights(model, tok, f"{args.out}-step{step}")
        for d in drop:
            p = f"{args.out}-step{d['step']}"
            if os.path.isdir(p):
                shutil.rmtree(p)
        history["top"] = keep
        model.train()
        print(f"step {step}/{steps}  VAL ACCURACY {r['acc']:.4f} ({r['right'][0]}/{r['right'][1]})  "
              f"old {r['old'][0]}/{r['old'][1]}  new-v6 {r['v6'][0]}/{r['v6'][1]}  verbal {r['verbal']:.4f}  "
              f"({time.time() - t0:.0f}s)  top: " + ", ".join(f"{x['step']}:{x['acc']:.4f}" for x in keep), flush=True)
        dump()

    model.train()
    t0, run, nrun = time.time(), 0.0, 0
    step_loss, nmicro = 0.0, 0
    for epoch in range(start_epoch, args.epochs):
        skip = start_i if epoch == start_epoch else 0
        rng = random.Random(args.seed * 1000 + epoch)
        for i, (ids, att, lab) in enumerate(T.batches(train, args.bs, tok.pad_token_id, rng, skip), skip + 1):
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
                print(f"step {step}/{steps}  loss {run / nrun:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                      f"{time.time() - t0:.0f}s", flush=True)
                run, nrun = 0.0, 0
            if step % args.eval_every == 0:
                val_loss()
            if step % args.acc_every == 0:
                accuracy()
            if step % args.save_every == 0:
                T.save_ckpt(ckpt, model, opt, sched, epoch=epoch, i=i, step=step, steps=steps, history=history)
        print(f"epoch {epoch + 1} done", flush=True)
        history["epoch_ends"].append(step)
        val_loss()
        accuracy()
        T.save_ckpt(ckpt, model, opt, sched, epoch=epoch + 1, i=0, step=step, steps=steps, history=history)

    print("TOP by val accuracy: " + "; ".join(f"#{i + 1} step {x['step']} acc {x['acc']:.4f} loss {x['val_loss']:.4f}"
                                             f" -> {args.out}-step{x['step']}" for i, x in enumerate(history["top"])))


if __name__ == "__main__":
    main()
