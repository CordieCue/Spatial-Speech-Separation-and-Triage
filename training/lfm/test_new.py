#!/usr/bin/env python3
"""Score the fine-tuned model on a labelled file, by difficulty and category, with a strict check
of the raw output format.

  python test_new.py new_examples_200.json
"""
import collections
import json
import sys

import common as C
from infer import Triage
from stress_test import run


def main():
    path = sys.argv[1]
    data = json.load(open(path))
    t = Triage()
    rows = []
    for e in data:
        gold = C.two_step_gold(e["label"])
        r = run(t, e["response"])            # raw text of both steps and its format problems
        pred = t.predict(e["response"])      # what the pipeline returns
        rows.append(dict(e, gold=gold, pred=pred, raw=r,
                         v_ok=pred["verbal_alertness"] == gold["verbal_alertness"], ok=pred == gold,
                         set_ok=pred["verbal_alertness"] == gold["verbal_alertness"] and (
                             gold["verbal_alertness"] != "NORMAL" or
                             sorted(zip(pred["injury_regions"], pred["injury_types"])) ==
                             sorted(zip(gold["injury_regions"], gold["injury_types"])))))
    json.dump(rows, open(path.replace(".json", "_results.json"), "w"), indent=1, ensure_ascii=False)

    def table(title, key, order=None):
        groups = collections.defaultdict(list)
        for r in rows:
            groups[key(r)].append(r)
        print(f"\n{title:26s} {'n':>4s} {'step 1':>9s} {'end to end':>11s}")
        for k in (order or sorted(groups)):
            g = groups.get(k, [])
            if g:
                print(f"{k:26s} {len(g):4d} {sum(r['v_ok'] for r in g):5d}/{len(g):<3d} {sum(r['ok'] for r in g):7d}/{len(g):<3d}")

    n = len(rows)
    normal = [r for r in rows if r["gold"]["verbal_alertness"] == "NORMAL" and r["v_ok"]]
    print(f"examples: {n}")
    print(f"step 1 verbal accuracy: {sum(r['v_ok'] for r in rows)}/{n}")
    print(f"step 2 injury exact match (NORMAL, step 1 correct): {sum(r['ok'] for r in normal)}/{len(normal)}")
    print(f"end-to-end exact match: {sum(r['ok'] for r in rows)}/{n}   (ignoring order: {sum(r['set_ok'] for r in rows)}/{n})")
    print(f"malformed raw output: step 1 {sum(bool(r['raw']['verbal_format']) for r in rows)}/{n}, "
          f"step 2 {sum(bool(r['raw']['injury_format']) for r in rows)}/{sum(r['raw']['verbal'] == 'NORMAL' for r in rows)}")
    table("by verbal class", lambda r: r["gold"]["verbal_alertness"], C.ALERTNESS)
    table("by difficulty", lambda r: r["difficulty"], ["easy", "medium", "hard", "very hard"])
    table("by category", lambda r: r["category"])

    print("\n=== failures ===")
    for r in rows:
        if r["ok"] and not (r["raw"]["verbal_format"] or r["raw"]["injury_format"]):
            continue
        g, p = r["gold"], r["pred"]
        why = "STEP1" if not r["v_ok"] else ("ORDER" if r["set_ok"] else "STEP2") if not r["ok"] else "FORMAT"
        print(f"\n[{r['difficulty']}/{r['category']}] {why}  {r['response']!r}")
        print(f"  gold: {g['verbal_alertness']}  {list(zip(g['injury_regions'], g['injury_types'])) if isinstance(g['injury_regions'], list) else ''}")
        print(f"  pred: {p['verbal_alertness']}  {list(zip(p['injury_regions'], p['injury_types'])) if isinstance(p['injury_regions'], list) else ''}")
        if r["raw"]["verbal_format"] or r["raw"]["injury_format"]:
            print(f"  raw: {r['raw']['verbal_raw']!r} {r['raw']['verbal_format']} | {r['raw']['injury_raw']!r} {r['raw']['injury_format']}")


if __name__ == "__main__":
    main()
