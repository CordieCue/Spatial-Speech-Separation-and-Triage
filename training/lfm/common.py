"""Prompts and label formats shared by train.py and infer.py.

Two tasks are trained into one model, selected by the system prompt:
  step 1 (verbal): question + casualty response -> {"verbal_alertness": ...}
  step 2 (injury): question + casualty response -> {"injury_regions": [...], "injury_types": [...]}
Step 2 only runs when step 1 says NORMAL.

Step 2 follows the labels of examples_v2.txt: only injuries of a known type are listed (trapped,
pinned, numb or pain-only regions are left out), and no listed injury is written as
["No Region"] / ["No Injury"].
"""
import json

BASE_MODEL = "LiquidAI/LFM2.5-350M"
MODEL_DIR = "lfm2.5-350m-triage"
SPLITS_DIR = "splits_v2"

QUESTION = ("What is your condition, describe any injuries you have on your head, "
            "torso, arms, or legs. Be specific about the location and nature of the injury")

# NOT TESTABLE (face injury) cannot be told from ABSENT by audio; vision separates the two
ABSENT = "ABSENT/NOT TESTABLE"
ALERTNESS = ["NORMAL", "ABNORMAL", ABSENT]
REGIONS = ["Head", "TorsoFront", "TorsoBack", "ArmRight", "ArmLeft", "LegRight", "LegLeft"]
TYPES = ["Amputation", "Open", "Closed", "Burn"]
NO_REGION, NO_INJURY = "No Region", "No Injury"

# what the injury fields hold when the casualty is not verbally NORMAL
NOT_ASSESSED = "N/A"

SYS_VERBAL = (
    "You are a triage assistant. Read the question and the casualty's response, then classify "
    "the casualty's verbal alertness as exactly one of:\n"
    "NORMAL - coherent speech about their condition or injuries, even if short, repeated or "
    "cried out in pain\n"
    "ABNORMAL - confused or irrelevant speech, cries or pleas that say nothing about an "
    "injury, or sounds and filler words with no interpretable content\n"
    "ABSENT/NOT TESTABLE - no response at all\n"
    'Answer with JSON only: {"verbal_alertness": "<category>"}'
)

SYS_INJURY = (
    "You are a triage assistant. Read the question and the casualty's response, then extract the "
    "injuries.\n"
    "Regions: Head, TorsoFront, TorsoBack, ArmRight, ArmLeft, LegRight, LegLeft\n"
    "Types: Amputation, Open, Closed, Burn\n"
    "List regions in order of first mention, right before left, front before back. Each region "
    "is listed once, even if the casualty says it again and again. An arm or leg named without a "
    "side is the right one; plural or both means right and left. Leave out "
    "regions described as uninjured, and regions whose injury type is unknown (trapped, pinned, "
    "numb or only hurting). The two arrays must be aligned. If no injury is left, answer "
    '{"injury_regions": ["No Region"], "injury_types": ["No Injury"]}.\n'
    'Answer with JSON only: {"injury_regions": [...], "injury_types": [...]}'
)


def user_message(response):
    return f"Question: {QUESTION}\nCasualty response: {json.dumps(response, ensure_ascii=False)}"


def messages(system, response):
    return [{"role": "system", "content": system},
            {"role": "user", "content": user_message(response)}]


def prompt_text(tok, system, response):
    return tok.apply_chat_template(messages(system, response), tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def verbal_target(label):
    return json.dumps({"verbal_alertness": label["verbal_alertness"]})


def injury_target(label):
    return json.dumps({"injury_regions": label["injury_regions"],
                       "injury_types": label["injury_types"]})


def two_step_gold(label):
    """The label the two-step pipeline is expected to output for a dataset label."""
    if label["verbal_alertness"] == "NORMAL":
        return dict(label)
    return {"verbal_alertness": label["verbal_alertness"],
            "injury_regions": NOT_ASSESSED, "injury_types": NOT_ASSESSED}
