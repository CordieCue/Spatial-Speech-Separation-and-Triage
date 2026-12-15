#!/usr/bin/env python3
"""v16 (2026-11-07, the user): TWO models, one task each - the same fine-tune as train_v6.py (LFM2.5-350M, the same
system prompts of common.py, batching, loss, AdamW + warm-up/cosine, bf16 checkpoints) on data/ (build_v16.py):

  --task verbal   SYS_VERBAL -> {"verbal_alertness"}            data/verbal_{train,val}.json
  --task injury   SYS_INJURY -> {"injury_regions", "injury_types"}   data/injury_{train,val}.json (NORMAL only)

Every --acc-every steps the bf16 weights answer the val set through infer.Triage.verbal() / .injuries() (exactly
the rover's step 1 / step 2); the top --top-k by val accuracy are kept as <out>-step<N>/ (<out>.top.json).
Resume: the same command continues from <out>.ckpt.

  python train_v16.py --task verbal --out ../lfm2.5-350m-verbal-v16
  python train_v16.py --task injury --out ../lfm2.5-350m-injury-v16"""
import argparse, json, math, os, random, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import common as C
import infer
import train as T


def samples(task, items):
    out = []
    for e in items:
        L = e["label"]
        if task == "verbal":
            out.append((C.SYS_VERBAL, e["response"], C.verbal_target(L)))
        elif L["verbal_alertness"] == "NORMAL" and L.get("injury_regions") is not None:
            out.append((C.SYS_INJURY, e["response"], C.injury_target(L)))
    return out


def val_accuracy(task, model, eval_model, tok, items):
    with torch.no_grad():
        sd = model.state_dict()
        eval_model.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=True)
    t = infer.Triage.__new__(infer.Triage)
    t.tok, t.model = tok, eval_model
    ok = {"all": [0, 0], "variant": [0, 0], "orig": [0, 0]}
    for e in items:
        L = e["label"]
        if task == "verbal":
            right = t.verbal(e["response"]) == L["verbal_alertness"]
        else:
            if L.get("injury_regions") is None:
                continue
            right = list(t.injuries(e["response"])) == [L["injury_regions"], L["injury_types"]]
        for g in ("all", "variant" if "swapped" in e else "orig"):
            ok[g][0] += right
            ok[g][1] += 1
    return {"acc": ok["all"][0] / max(1, ok["all"][1]), "right": ok["all"], "orig": ok["orig"], "variant": ok["variant"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("verbal", "injury"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--mem-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--acc-every", type=int, default=150)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()
    args.out = os.path.abspath(args.out)
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.manual_seed(args.seed)
    D = os.path.join(HERE, "data")
    split = {s: json.load(open(os.path.join(D, f"{args.task}_{s}.json"))) for s in ("train", "val")}
    tok = AutoTokenizer.from_pretrained(C.BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(C.BASE_MODEL, dtype=torch.float32).cuda()
    model.generation_config.eos_token_id = tok.eos_token_id
    eval_model = AutoModelForCausalLM.from_pretrained(C.BASE_MODEL, dtype=torch.bfloat16).cuda().eval()
    eval_model.generation_config.eos_token_id = tok.eos_token_id
    params = [p for p in model.parameters() if p.requires_grad]
    train = T.encode(tok, samples(args.task, split["train"]))
    val = T.encode(tok, samples(args.task, split["val"]))
    print(f"task {args.task}: train samples {len(train)}  val samples {len(val)}  max len {max(len(x) for x, _ in train)}",
          flush=True)
    per_epoch = math.ceil(len(train) / args.bs)
    steps = math.ceil(per_epoch / args.accum) * args.epochs
    warmup = int(0.05 * steps)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))
    ckpt = args.out + ".ckpt"
    start_epoch, start_i, step = 0, 0, 0
    history = {"train": [], "val": [], "acc": [], "best": None, "top": [], "epoch_ends": [], "steps": steps,
               "task": args.task}
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location="cpu")
        assert state["steps"] == steps, "checkpoint is from a run with a different schedule"
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        start_epoch, start_i, step = state["epoch"], state["i"], state["step"]
        history = state.get("history", history)
        del state
        print(f"resumed: epoch {start_epoch + 1}, step {step}/{steps}", flush=True)

    def dump():
        json.dump(history, open(args.out + ".history.json", "w"))
        json.dump([dict(rank=i + 1, **t) for i, t in enumerate(history["top"])], open(args.out + ".top.json", "w"), indent=1)

    def val_loss():
        if history["val"] and history["val"][-1][0] == step:
            return history["val"][-1][1]
        v = T.evaluate(model, val, args.bs, tok.pad_token_id)
        history["val"].append((step, v))
        if history["best"] is None or v < history["best"][1]:
            history["best"] = (step, v)
        print(f"step {step}/{steps}  val loss {v:.4f}  best {history['best'][1]:.4f} at step {history['best'][0]}", flush=True)
        dump()
        return v

    def accuracy():
        if history["acc"] and history["acc"][-1]["step"] == step:
            return
        t0 = time.time()
        r = val_accuracy(args.task, model, eval_model, tok, split["val"])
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
        print(f"step {step}/{steps}  VAL ACCURACY {r['acc']:.4f} ({r['right'][0]}/{r['right'][1]})  orig {r['orig'][0]}/"
              f"{r['orig'][1]}  sound-alike {r['variant'][0]}/{r['variant'][1]}  ({time.time() - t0:.0f}s)  top: "
              + ", ".join(f"{x['step']}:{x['acc']:.4f}" for x in keep), flush=True)
        dump()

    model.train()
    t0, run, nrun, step_loss, nmicro = time.time(), 0.0, 0, 0.0, 0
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
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1; nrun += 1
            history["train"].append((step, step_loss / nmicro))
            step_loss, nmicro = 0.0, 0
            if step % 50 == 0:
                print(f"step {step}/{steps}  loss {run / nrun:.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s",
                      flush=True)
                run, nrun = 0.0, 0
            if step % args.eval_every == 0:
                val_loss()
            if step % args.acc_every == 0:
                accuracy()
            if step % args.save_every == 0:
                T.save_ckpt(ckpt, model, opt, sched, epoch=epoch, i=i, step=step, steps=steps, history=history)
        print(f"epoch {epoch + 1} done", flush=True)
        history["epoch_ends"].append(step)
        val_loss(); accuracy()
        T.save_ckpt(ckpt, model, opt, sched, epoch=epoch + 1, i=0, step=step, steps=steps, history=history)
    print("TRAINING DONE  top: " + ", ".join(f"{x['step']}:{x['acc']:.4f}" for x in history["top"]), flush=True)


if __name__ == "__main__":
    main()
