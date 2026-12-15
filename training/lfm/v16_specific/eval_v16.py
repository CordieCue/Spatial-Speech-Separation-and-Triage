"""v16 test: the two models as the rover would run them (verbal model; the injury model only on NORMAL) vs one
older single model (v13), on data/test_real.json (the rover takes) and data/test_old_filtered.json.
  python eval_v16.py VERBAL_DIR INJURY_DIR [--old ../lfm2.5-350m-triage-v13-step4250]"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch
import common as C
import infer


def run(name, verbal, injury, items, show):
    ok_v = ok_full = n_inj = ok_inj = 0
    bad = []
    for e in items:
        L = e["label"]
        gold = C.two_step_gold(L)
        v = verbal.verbal(e["response"])
        if v == "NORMAL":
            r, t = injury.injuries(e["response"])
            pred = dict(verbal_alertness=v, injury_regions=r, injury_types=t)
        else:
            pred = dict(verbal_alertness=v, injury_regions=C.NOT_ASSESSED, injury_types=C.NOT_ASSESSED)
        ok_v += v == L["verbal_alertness"]
        if L["verbal_alertness"] == "NORMAL" and L.get("injury_regions") is None:
            ok_full += v == "NORMAL"
            continue
        if L["verbal_alertness"] == "NORMAL":
            n_inj += 1
            ok_inj += v == "NORMAL" and [pred["injury_regions"], pred["injury_types"]] == [L["injury_regions"], L["injury_types"]]
        right = pred == gold
        ok_full += right
        if not right:
            bad.append((e["response"], gold, pred))
    n = len(items)
    print(f"  {name:28} verbal {ok_v}/{n}   injuries {ok_inj}/{n_inj}   end-to-end {ok_full}/{n} = {ok_full / n:.1%}")
    for r, g, p in bad[:show]:
        print(f"      x {r[:110]}\n        gold {g['verbal_alertness']} {g['injury_regions']} {g['injury_types']}\n"
              f"        pred {p['verbal_alertness']} {p['injury_regions']} {p['injury_types']}")
    return ok_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("verbal"); ap.add_argument("injury")
    ap.add_argument("--old", default=os.path.join(os.path.dirname(HERE), "lfm2.5-350m-triage-v13-step4250"))
    ap.add_argument("--show", type=int, default=12)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.1)
    V, I, O = infer.Triage(a.verbal), infer.Triage(a.injury), infer.Triage(a.old)
    for f in ("test_real", "test_old_filtered"):
        items = json.load(open(os.path.join(HERE, "data", f + ".json")))
        print(f"\n== {f} ({len(items)})")
        run("v16 (verbal + injury)", V, I, items, a.show)
        run(os.path.basename(a.old), O, O, items, a.show)


if __name__ == "__main__":
    main()
