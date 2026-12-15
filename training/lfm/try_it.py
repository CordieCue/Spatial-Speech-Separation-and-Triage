#!/usr/bin/env python3
"""Type a casualty response, see what the fine-tuned model returns.

  python try_it.py                                  interactive: one response per line
  python try_it.py "My left arm is broken."         one response, then exit

Interactive mode: press Enter on an empty line to test an empty response; type q or press Ctrl-D to quit.
"""
import json
import sys
import time

import common as C
from infer import Triage


def show(triage, response):
    t0 = time.time()
    out = triage.predict(response)
    print(f"  verbal alertness : {out['verbal_alertness']}")
    if isinstance(out["injury_regions"], list):
        if out["injury_regions"] and out["injury_regions"] != [C.NO_REGION]:
            for region, kind in zip(out["injury_regions"], out["injury_types"]):
                print(f"  injury           : {region:10s} {kind}")
        else:
            print("  injury           : none of a known type (No Region / No Injury)")
    else:
        print("  injury           : not assessed (step 2 only runs when verbal alertness is NORMAL)")
    print(f"  json             : {json.dumps(out)}")
    print(f"  time             : {(time.time() - t0) * 1000:.0f} ms\n")


def main():
    print("loading model...", flush=True)
    triage = Triage()
    if len(sys.argv) > 1:
        show(triage, " ".join(sys.argv[1:]))
        return
    print("Type a casualty response and press Enter. Empty line = empty response. q or Ctrl-D to quit.\n")
    while True:
        try:
            response = input("casualty response> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if response.strip().lower() in ("q", "quit", "exit"):
            break
        show(triage, response)


if __name__ == "__main__":
    main()
