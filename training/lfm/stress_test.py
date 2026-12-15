#!/usr/bin/env python3
"""Strict output-format check plus accuracy on hand-written stress examples.

infer.py repairs bad output silently (unparseable step 1 -> "N/A", invalid injury pairs dropped),
so this looks at the raw generated text instead.

  python stress_test.py                     stress_examples.py
  python stress_test.py --set stress_v2_examples   another example module (writes <set>_results.json)
  python stress_test.py --test              also format-check every raw output on splits/test.json
"""
import argparse
import collections
import importlib
import json
import os

import torch

import common as C
from infer import Triage

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def raw(t, system, response, max_new_tokens):
    """Generated text exactly as infer.py sees it, and whether the model stopped by itself."""
    ids = t.tok(C.prompt_text(t.tok, system, response), add_special_tokens=False,
                return_tensors="pt").to("cuda")
    out = t.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                           eos_token_id=t.tok.eos_token_id)
    new = out[0][ids.input_ids.shape[1]:]
    stopped = len(new) > 0 and new[-1].item() == t.tok.eos_token_id
    return t.tok.decode(new, skip_special_tokens=True), stopped, ids.input_ids.shape[1], len(new)


def check_verbal(text, stopped):
    """Problems with a step 1 output; empty list means it is exactly the trained format."""
    if not stopped:
        return ["no end token within the token limit"]
    try:
        o = json.loads(text)
    except json.JSONDecodeError:
        return ["not JSON"]
    bad = []
    if not isinstance(o, dict) or list(o) != ["verbal_alertness"]:
        return ["wrong keys"]
    if o["verbal_alertness"] not in C.ALERTNESS:
        bad.append("category not allowed")
    if text != json.dumps(o):
        bad.append("extra text or spacing")
    return bad


def check_injury(text, stopped):
    if not stopped:
        return ["no end token within the token limit"]
    try:
        o = json.loads(text)
    except json.JSONDecodeError:
        return ["not JSON"]
    if not isinstance(o, dict) or list(o) != ["injury_regions", "injury_types"]:
        return ["wrong keys"]
    r, ty = o["injury_regions"], o["injury_types"]
    if not isinstance(r, list) or not isinstance(ty, list):
        return ["fields are not arrays"]
    bad = []
    if len(r) != len(ty):
        bad.append("arrays not aligned")
    if (r, ty) != ([C.NO_REGION], [C.NO_INJURY]):
        if any(x not in C.REGIONS for x in r):
            bad.append("region not allowed")
        if any(x not in C.TYPES for x in ty):
            bad.append("type not allowed")
        if not r:
            bad.append("empty instead of No Region")
    if text != json.dumps(o):
        bad.append("extra text or spacing")
    return bad


def run(t, response):
    """Both steps raw. Step 2 always runs so it can be judged apart from step 1."""
    vt, vs, plen, _ = raw(t, C.SYS_VERBAL, response, 24)
    it, istop, _, ilen = raw(t, C.SYS_INJURY, response, 128)
    rec = {"verbal_raw": vt, "verbal_format": check_verbal(vt, vs), "prompt_tokens": plen,
           "injury_raw": it, "injury_format": check_injury(it, istop), "injury_tokens": ilen}
    if not istop:
        rec["injury_raw_512"], rec["injury_512_stopped"] = raw(t, C.SYS_INJURY, response, 512)[:2]
    try:
        rec["verbal"] = json.loads(vt).get("verbal_alertness")
    except Exception:
        rec["verbal"] = None
    # step 2 is only part of the pipeline when step 1 says NORMAL
    if rec["verbal"] != "NORMAL":
        rec["injury_format"] = []
    try:
        o = json.loads(it)
        rec["pairs"] = list(zip(o["injury_regions"], o["injury_types"]))
    except Exception:
        rec["pairs"] = None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--set", default="stress_examples", help="module holding EXAMPLES")
    ap.add_argument("--out")
    args = ap.parse_args()
    EXAMPLES = importlib.import_module(args.set).EXAMPLES
    if args.out is None:
        args.out = os.path.join(HERE, "stress_results.json" if args.set == "stress_examples"
                                else f"{args.set}_results.json")
    t = Triage()

    if args.test:
        data = json.load(open(os.path.join(HERE, C.SPLITS_DIR, "test.json")))
        bad = collections.Counter()
        for e in data:
            r = run(t, e["response"])
            bad["verbal"] += bool(r["verbal_format"])
            if r["verbal"] == "NORMAL":
                bad["injury_n"] += 1
                bad["injury"] += bool(r["injury_format"])
        print(f"test set format: step 1 malformed {bad['verbal']}/{len(data)}, "
              f"step 2 malformed {bad['injury']}/{bad['injury_n']} (run when step 1 says NORMAL)")

    results = []
    for tier, tag, response, verbal, regions, types in EXAMPLES:
        r = run(t, response)
        r.update(tier=tier, tag=tag, response=response, gold_verbal=verbal,
                 gold_pairs=None if regions is None else list(zip(regions, types)))
        r["verbal_ok"] = None if verbal is None else r["verbal"] == verbal
        if r["gold_pairs"] is None:
            r["injury_exact"] = r["injury_set"] = None
        else:
            got = [tuple(p) for p in r["pairs"]] if r["pairs"] is not None else None
            gold = [tuple(p) for p in r["gold_pairs"]]
            r["injury_exact"] = got == gold
            r["injury_set"] = got is not None and sorted(got) == sorted(gold)
        results.append(r)
    json.dump(results, open(args.out, "w"), indent=1, ensure_ascii=False)

    print(f"\n{'tier':12s} {'n':>3s}  {'step1':>7s}  {'step2 exact':>11s}  {'any order':>9s}  "
          f"{'end-to-end':>10s}  malformed(s1/s2)")
    for tier in list(dict.fromkeys(r["tier"] for r in results)) + ["all"]:
        rs = [r for r in results if tier in (r["tier"], "all")]
        v = [r["verbal_ok"] for r in rs if r["verbal_ok"] is not None]
        i = [r for r in rs if r["injury_exact"] is not None]
        # end to end: step 1 right, and step 2 right whenever the pipeline would run it
        e = [r["verbal_ok"] and (r["injury_exact"] if r["gold_verbal"] == "NORMAL" else True)
             for r in rs if r["verbal_ok"] is not None
             and not (r["gold_verbal"] == "NORMAL" and r["injury_exact"] is None)]
        print(f"{tier:12s} {len(rs):3d}  {sum(v):3d}/{len(v):<3d}  "
              f"{sum(r['injury_exact'] for r in i):5d}/{len(i):<5d}  "
              f"{sum(r['injury_set'] for r in i):4d}/{len(i):<4d}  {sum(e):5d}/{len(e):<4d}  "
              f"{sum(bool(r['verbal_format']) for r in rs)}/{sum(bool(r['injury_format']) for r in rs)}")

    print("\n=== every example that is wrong, malformed, or has no firm gold ===")
    for r in results:
        probe = r["verbal_ok"] is None or (r["gold_verbal"] == "NORMAL" and r["injury_exact"] is None)
        wrong = r["verbal_ok"] is False or r["injury_exact"] is False
        fmt = r["verbal_format"] or r["injury_format"]
        if not (probe or wrong or fmt):
            continue
        flags = [f for f, c in (("WRONG-STEP1", r["verbal_ok"] is False),
                                ("WRONG-STEP2", r["injury_exact"] is False and not r["injury_set"]),
                                ("ORDER-ONLY", r["injury_exact"] is False and r["injury_set"]),
                                ("FORMAT", bool(fmt)), ("probe", probe)) if c]
        resp = r["response"] if len(r["response"]) < 150 else r["response"][:70] + " ... " + r["response"][-60:]
        print(f"\n[{r['tier']}/{r['tag']}] {' '.join(flags)}\n  response: {resp!r}  ({r['prompt_tokens']} prompt tokens)")
        print(f"  step 1 raw: {r['verbal_raw']!r}   gold: {r['gold_verbal']}  {r['verbal_format'] or ''}")
        print(f"  step 2 raw: {r['injury_raw']!r}  ({r['injury_tokens']} tokens) {r['injury_format'] or ''}")
        if r["gold_pairs"] is not None:
            print(f"  step 2 gold: {json.dumps({'injury_regions': [p[0] for p in r['gold_pairs']], 'injury_types': [p[1] for p in r['gold_pairs']]})}")
        if "injury_raw_512" in r:
            print(f"  step 2 with 512 tokens (stopped={r['injury_512_stopped']}): {r['injury_raw_512'][:400]!r}")


if __name__ == "__main__":
    main()
