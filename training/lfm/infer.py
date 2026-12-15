#!/usr/bin/env python3
"""Two-step triage inference with the fine-tuned LFM2.5-350M (or the earlier Qwen3.5-0.8B via --model).

Step 1 classifies verbal alertness. Only if it is NORMAL does step 2 extract injury
regions and types; otherwise both injury fields are "N/A".

  python infer.py "My left arm's gone after the crash."     one response
  python infer.py                                           read responses from stdin, one per line
  python infer.py --eval splits_v2/test.json                score against a labelled file
"""
import argparse
import collections
import json
import os
import sys
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

import common as C

HERE = os.path.dirname(os.path.abspath(__file__))


class Triage:
    def __init__(self, model_dir=os.path.join(HERE, C.MODEL_DIR)):
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        # the Qwen3.5 checkpoints are saved as image-text models, LFM2.5 as a plain causal LM
        arch = AutoConfig.from_pretrained(model_dir).architectures[0]
        cls = (AutoModelForImageTextToText if arch.endswith("ForConditionalGeneration")
               else AutoModelForCausalLM)
        self.model = cls.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()

    @torch.no_grad()
    def _generate(self, system, response, max_new_tokens):
        ids = self.tok(C.prompt_text(self.tok, system, response), add_special_tokens=False,
                       return_tensors="pt").to("cuda")
        # stop on the chat end token the targets were trained with, not the config default
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  eos_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}

    def verbal(self, response):
        """Step 1. An empty response is ABSENT/NOT TESTABLE by definition; an answer that is
        not a valid category falls back to ABNORMAL."""
        if not response.strip():
            return C.ABSENT
        v = self._generate(C.SYS_VERBAL, response, 24).get("verbal_alertness")
        return v if v in C.ALERTNESS else "ABNORMAL"

    def injuries(self, response):
        """Step 2. Drops any pair that is not an allowed region/type, and any region listed
        again after its first pair; nothing left is No Region / No Injury."""
        out = self._generate(C.SYS_INJURY, response, 128)
        regions, types = out.get("injury_regions"), out.get("injury_types")
        if not isinstance(regions, list) or not isinstance(types, list):
            regions, types = [], []
        pairs = [(r, t) for r, t in zip(regions, types) if r in C.REGIONS and t in C.TYPES]
        pairs = [p for i, p in enumerate(pairs) if p[0] not in [r for r, _ in pairs[:i]]]
        if not pairs:
            return [C.NO_REGION], [C.NO_INJURY]
        return [r for r, _ in pairs], [t for _, t in pairs]

    def predict(self, response):
        verbal = self.verbal(response)
        if verbal != "NORMAL":
            return {"verbal_alertness": verbal,
                    "injury_regions": C.NOT_ASSESSED, "injury_types": C.NOT_ASSESSED}
        regions, types = self.injuries(response)
        return {"verbal_alertness": verbal, "injury_regions": regions, "injury_types": types}


def evaluate(triage, path, show):
    data = json.load(open(path))
    per = collections.defaultdict(lambda: [0, 0])
    full = inj_ok = inj_n = verbal_only = 0
    wrong = []
    t0 = time.time()
    for e in data:
        gold, pred = C.two_step_gold(e["label"]), triage.predict(e["response"])
        gv = gold["verbal_alertness"]
        per[gv][1] += 1
        per[gv][0] += pred["verbal_alertness"] == gv
        # NORMAL examples without step 2 labels only count towards step 1
        if gv == "NORMAL" and gold["injury_regions"] is None:
            verbal_only += 1
            continue
        if gv == "NORMAL" and pred["verbal_alertness"] == "NORMAL":
            inj_n += 1
            inj_ok += (pred["injury_regions"], pred["injury_types"]) == \
                      (gold["injury_regions"], gold["injury_types"])
        if pred == gold:
            full += 1
        else:
            wrong.append((e["response"], gold, pred))
    n = len(data)
    print(f"examples: {n}   {(time.time() - t0) / n * 1000:.0f} ms per example")
    print(f"step 1 verbal accuracy: {sum(c for c, _ in per.values())}/{n} "
          f"= {sum(c for c, _ in per.values()) / n:.3f}")
    for k in C.ALERTNESS:
        if k in per:
            print(f"   {k:13s} {per[k][0]}/{per[k][1]}")
    print(f"step 2 injury exact match (NORMAL, step 1 correct): {inj_ok}/{inj_n} "
          f"= {inj_ok / max(1, inj_n):.3f}")
    print(f"end-to-end exact match: {full}/{n - verbal_only} = {full / max(1, n - verbal_only):.3f}"
          + (f"   ({verbal_only} NORMAL examples without injury labels scored on step 1 only)"
             if verbal_only else ""))
    for r, g, p in wrong[:show]:
        print(f"\n  response: {r!r}\n  gold: {json.dumps(g)}\n  pred: {json.dumps(p)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("response", nargs="?")
    ap.add_argument("--model", default=os.path.join(HERE, C.MODEL_DIR))
    ap.add_argument("--eval", metavar="FILE")
    ap.add_argument("--show", type=int, default=20, help="wrong predictions to print with --eval")
    args = ap.parse_args()

    triage = Triage(args.model)
    if args.eval:
        evaluate(triage, args.eval, args.show)
    elif args.response is not None:
        print(json.dumps(triage.predict(args.response)))
    else:
        for line in sys.stdin:
            print(json.dumps(triage.predict(line.rstrip("\n"))), flush=True)


if __name__ == "__main__":
    main()
