#!/usr/bin/env python3
"""Every evaluation of this folder, for ANY model folder, into one directory + one summary table (2026-11-03, v6).

The existing scripts are run unchanged: infer.py --eval (test split, mci / mci2 / mci_clean sets) and stress_test.py
(stress / stress_v2 / stress_v4 / mci / mci2 example modules; it always loads the default model folder, so it is run
with infer.Triage's default model folder pointed at --model, in its own process). Plus the 2026-11-03 held-out
stress tests (data/verbal_llm_test: test_sentences / test_round2 / test_round3).

  python eval_suite.py --model lfm2.5-350m-triage --outdir eval_suite_v5
  python eval_suite.py --model <v6 folder> --outdir eval_suite_<name>
  python eval_suite.py --compare eval_suite_v5 eval_suite_<name> ...   (table of several runs)
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
HELD = os.path.expanduser("data/verbal_llm_test")
INFER_SETS = [("test", os.path.join("splits_v2", "test.json")), ("mci", "mci_test.json"),
              ("mci2", "mci2_test.json"), ("mci_clean", "mci_test_clean.json")]
STRESS_SETS = ["stress_examples", "stress_v2_examples", "stress_v4_examples", "mci_test_examples",
               "mci2_test_examples"]
HELD_SETS = ["test_sentences", "test_round2", "test_round3"]


def run(cmd, out_txt):
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    with open(out_txt, "w") as f:
        p = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT, env=env)
    if p.returncode:
        raise SystemExit(f"FAILED ({p.returncode}): {' '.join(cmd)} -> {out_txt}")
    return open(out_txt).read()


def frac(s):
    a, b = s.split("/")
    return int(a), int(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--outdir")
    ap.add_argument("--compare", nargs="+", help="summary.json folders to put side by side")
    args = ap.parse_args()
    if args.compare:
        return compare(args.compare)
    model = os.path.abspath(os.path.join(HERE, args.model))
    out = os.path.abspath(os.path.join(HERE, args.outdir))
    os.makedirs(out, exist_ok=True)
    summary = {"model": model}

    for name, path in INFER_SETS:
        t = run([PY, "infer.py", "--model", model, "--eval", path, "--show", "100"], os.path.join(out, f"infer_{name}.txt"))
        m = {k: frac(re.search(p, t).group(1)) for k, p in (
            ("step1", r"step 1 verbal accuracy: (\d+/\d+)"), ("step2", r"step 2 injury exact match.*?: (\d+/\d+)"),
            ("e2e", r"end-to-end exact match: (\d+/\d+)"))}
        summary[f"infer:{name}"] = m
        print(f"infer {name:10s} {m}", flush=True)

    for s in STRESS_SETS:
        code = (f"import sys; sys.argv = ['stress_test.py', '--set', {s!r}, '--out', {os.path.join(out, s + '_results.json')!r}]\n"
                f"import infer; infer.Triage.__init__.__defaults__ = ({model!r},)\n"
                "import stress_test; stress_test.main()")
        t = run([PY, "-c", code], os.path.join(out, f"stress_{s}.txt"))
        row = re.search(r"^all\s+\d+\s+(\d+/\d+)\s+(\d+/\d+)\s+(\d+/\d+)\s+(\d+/\d+)", t, re.M)
        m = {"step1": frac(row.group(1)), "step2": frac(row.group(2)), "e2e": frac(row.group(4))}
        summary[f"stress:{s}"] = m
        print(f"stress {s:20s} {m}", flush=True)

    for s in HELD_SETS:
        t = run([PY, os.path.join(HELD, "run_test.py"), os.path.join(HELD, s + ".json"), "--model", model,
                 "--outdir", os.path.join(out, "held_out")], os.path.join(out, f"held_{s}.txt"))
        row = re.search(r"^TOTAL\s+(\d+/\d+)\s+(\d+/\d+)\s+(\d+/\d+)", t, re.M)
        m = {"step1": frac(row.group(1)), "step2": frac(row.group(2)), "e2e": frac(row.group(3))}
        summary[f"held:{s}"] = m
        print(f"held {s:16s} {m}", flush=True)

    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    compare([out])


def compare(dirs):
    runs = [json.load(open(os.path.join(HERE, d, "summary.json"))) for d in dirs]
    keys = [k for k in runs[0] if k != "model"]
    names = [os.path.basename(d.rstrip("/")) for d in dirs]
    print(f"\n{'set (end-to-end exact)':28s}" + "".join(f"{n[-18:]:>20s}" for n in names))
    for k in keys:
        cells = []
        for r in runs:
            a, b = r[k]["e2e"]
            cells.append(f"{a}/{b} {100 * a / max(1, b):5.1f}%")
        print(f"{k:28s}" + "".join(f"{c:>20s}" for c in cells))
    tot = [(sum(r[k]["e2e"][0] for k in keys), sum(r[k]["e2e"][1] for k in keys)) for r in runs]
    print(f"{'ALL':28s}" + "".join(f"{f'{a}/{b} {100 * a / b:5.1f}%':>20s}" for a, b in tot))


if __name__ == "__main__":
    main()
