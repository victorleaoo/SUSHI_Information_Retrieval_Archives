"""What GEPA changed in each instruction, compared with the hand-written one.

For every arm and split, the optimized instruction is split into sentences: '    ' marks a sentence
kept verbatim from the hand-written instruction, '  + ' a new or rewritten one. Capitalized terms
that are new and also appear in topics GEPA saw (train + val of that split) are flagged with '!',
as possible leakage of topic-specific entities into the prompt.

Writes to data/llm_calls_luna/programs/:
  <arm>_hw.txt              the hand-written instruction of each arm
  instruction_diff.txt      the sentence-level comparison of the 9 runs

Usage (project root):
  python -m src.dspy_experiments.optimization.check_instructions
"""
import json
import os
import re

from src.dspy_experiments.common import LUNA_ROOT, load_json, load_topics
from src.dspy_experiments.optimization.query_programs import ARMS, PROGRAMS_DIR, instruction_of

REPORT_PATH = os.path.join(PROGRAMS_DIR, "instruction_diff.txt")


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def names(text):                                   # capitalized terms: candidate entities
    return set(re.findall(r"\b[A-Z][\w-]+(?:\s+[A-Z][\w-]+)*", text))


def main():
    topics = {t["ID"]: t for t in load_topics()}
    splits = load_json(os.path.join(LUNA_ROOT, "folds.json"), None)["splits"]
    out = []
    for arm, (cls, _) in ARMS.items():
        hw = instruction_of(cls())
        with open(os.path.join(PROGRAMS_DIR, f"{arm}_hw.txt"), "w", encoding="utf-8") as f:
            f.write(hw.strip() + "\n")
        for split in ("A", "B", "ALL"):
            path = os.path.join(PROGRAMS_DIR, f"{arm}_{split}.txt")
            if not os.path.exists(path):
                out.append(f"\n=== {arm}_{split}: (not run)")
                continue
            with open(path, encoding="utf-8") as f:
                text = f.read()
            seen = splits[split]["train"] + splits[split]["val"]   # topics this run's GEPA saw
            out.append(f"\n=== {arm}_{split}: {len(sentences(hw))} -> {len(sentences(text))} sentences")
            for s in sentences(text):
                out.append(("    " if s in hw else "  + ") + s)    # + = new or rewritten
            for n in sorted(names(text) - names(hw)):
                hits = [t for t in seen if n.lower() in json.dumps(topics[t]).lower()]
                if hits:
                    out.append(f"  ! '{n}' also appears in {len(hits)} topic(s) GEPA saw: {hits[:4]}")
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(out).lstrip("\n") + "\n")
    print(f"wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
