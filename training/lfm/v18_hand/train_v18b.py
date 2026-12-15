#!/usr/bin/env python3
"""v18b (2026-11-07; = train_v18.py but all 600 sound-alikes kept in, not sampled)
v18 (2026-11-07, the user: hand-written left/right + burn examples, "add it up in the current dataset"):
v17-step1350 trained a little further (copy of v16_specific/train_v17.py), ONE model as before (same prompts of common.py, same train.py batching / loss / save), on:
  - the 155 hand-written examples of train_hand.txt, --hand-rep times each
  - + --replay random examples of the current data (splits_v2/train.json + the 600 sound-alikes), so nothing is forgotten
Every example trains step 1 (verbal); NORMAL ones with injury labels also train step 2 (train.to_samples).
Val = splits_v2/val.json (490, v13's own) + the 60 sound-alike copies of data/injury_val.json, through the rover's
two-step infer.Triage.predict. Top --top-k by val accuracy kept as <out>-step<N>/.

  python train_v18.py --out ../lfm2.5-350m-triage-v18"""
import argparse, json, math, os, random, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.dirname(HERE)
V16 = os.path.join(UP, "v16_specific")
sys.path.insert(0, UP)
sys.path.insert(0, HERE)
import load_hand as H
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import common as C
import infer
import train as T


def right(t, e):
    L = e["label"]
    p = t.predict(e["response"])
    if p["verbal_alertness"] != L["verbal_alertness"]:
        return False
    if L["verbal_alertness"] == "NORMAL" and L.get("injury_regions") is not None:
        return [p["injury_regions"], p["injury_types"]] == [L["injury_regions"], L["injury_types"]]
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=os.path.join(UP, "lfm2.5-350m-triage-v17-step1350"))
    ap.add_argument("--hand-rep", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replay", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--mem-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--acc-every", type=int, default=150)
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()
    args.out = os.path.abspath(args.out)
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    sound = [e for e in json.load(open(os.path.join(V16, "data", "injury_train.json"))) if "swapped" in e]
    old_train = json.load(open(os.path.join(UP, "splits_v2", "train.json")))
    hand = H.load("train_hand.txt")
    replay = rng.sample(old_train, args.replay) + sound   # v18b: ALL 600 sound-alikes every epoch (v18 sampled ~180 -> straffle forgotten)
    val = json.load(open(os.path.join(UP, "splits_v2", "val.json")))
    val_sound = [e for e in json.load(open(os.path.join(V16, "data", "injury_val.json"))) if "swapped" in e]
    test = {e["response"] for e in json.load(open(os.path.join(UP, "splits_v2", "test.json")))}
    test |= {e["response"] for e in json.load(open(os.path.join(V16, "data", "test_real.json")))}
    test |= {e["response"] for e in H.load("test_hand.txt")}
    assert not test & {e["response"] for e in hand + replay}, "a test sentence is in the training data"
    items = hand * args.hand_rep + replay
    print(f"train: {len(hand)} hand x{args.hand_rep} + {len(replay)} replay;  val: {len(val)} v13 + {len(val_sound)} sound-alike",
          flush=True)

    tok = AutoTokenizer.from_pretrained(args.init)
    model = AutoModelForCausalLM.from_pretrained(args.init, dtype=torch.float32).cuda()
    model.generation_config.eos_token_id = tok.eos_token_id
    eval_model = AutoModelForCausalLM.from_pretrained(args.init, dtype=torch.bfloat16).cuda().eval()
    eval_model.generation_config.eos_token_id = tok.eos_token_id
    params = [p for p in model.parameters() if p.requires_grad]
    train = T.encode(tok, T.to_samples(items))
    per_epoch = math.ceil(len(train) / args.bs)
    steps = math.ceil(per_epoch / args.accum) * args.epochs
    warmup = int(0.05 * steps)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))
    top, hist = [], []

    def accuracy(step):
        t0 = time.time()
        with torch.no_grad():
            eval_model.load_state_dict({k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, strict=True)
        t = infer.Triage.__new__(infer.Triage)
        t.tok, t.model = tok, eval_model
        a = sum(right(t, e) for e in val)
        b = sum(right(t, e) for e in val_sound)
        r = {"step": step, "v13_val": a, "sound_val": b, "acc": (a + b) / (len(val) + len(val_sound))}
        hist.append(r)
        nonlocal top
        allr = sorted(top + [r], key=lambda x: (-x["acc"], x["step"]))
        keep, drop = allr[:args.top_k], allr[args.top_k:]
        if r in keep:
            T.save_weights(model, tok, f"{args.out}-step{step}")
        for d in drop:
            p = f"{args.out}-step{d['step']}"
            if os.path.isdir(p):
                shutil.rmtree(p)
        top = keep
        json.dump({"acc": hist, "top": top}, open(args.out + ".history.json", "w"), indent=1)
        model.train()
        print(f"step {step}/{steps}  VAL v13 {a}/{len(val)}  sound-alike {b}/{len(val_sound)}  ({time.time() - t0:.0f}s)"
              "  top: " + ", ".join(f"{x['step']}:{x['acc']:.4f}" for x in top), flush=True)

    accuracy(0)          # v13 itself, as the baseline
    model.train()
    step, run, nrun, t0 = 0, 0.0, 0, time.time()
    for epoch in range(args.epochs):
        brng = random.Random(args.seed * 1000 + epoch)
        for i, (ids, att, lab) in enumerate(T.batches(train, args.bs, tok.pad_token_id, brng), 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            (loss / args.accum).backward()
            run += loss.item() / args.accum
            if i % args.accum and i != per_epoch:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1; nrun += 1
            if step % 50 == 0:
                print(f"step {step}/{steps}  loss {run / nrun:.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s",
                      flush=True)
                run, nrun = 0.0, 0
            if step % args.acc_every == 0:
                accuracy(step)
        print(f"epoch {epoch + 1} done", flush=True)
        if step % args.acc_every:
            accuracy(step)
    print("TRAINING DONE  top: " + ", ".join(f"{x['step']}:{x['acc']:.4f}" for x in top), flush=True)


if __name__ == "__main__":
    main()
