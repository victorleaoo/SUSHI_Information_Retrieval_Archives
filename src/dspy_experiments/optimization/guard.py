"""Step 5: the guard, run on every candidate instruction after a GEPA run.

No detail specific to a research topic may reach the folder instruction: the reflection model reads
the split's topics and the catalogue text of their relevant folders, and an instruction that repeats
them can score well without generalizing. A candidate fails when it has
  - an SNC code with a numeric subdivision from this collection ("POL 23-9", "DEF 19"); bare primary
    subjects ("POL") are allowed, the collection context names them,
  - a word from the title of one of the split's topics (train + val): "submarines", "sorghum",
    "Alagoas" (a plural and its singular count as one word), or
  - a three-word phrase that also occurs in the split's topics or in the catalogue text (label,
    meaning, scope note) of their relevant folders.
What counts as general, and so never fails: anything in the hand-written instruction, the signature's
field descriptions or the collection context; words and phrases in the catalogue text of COMMON or
more folders; words in COMMON or more of the hand-written descriptions of hw/ (the describing model's
own vocabulary, written without any topic) or in 3 or more of the 45 topics; phrases with fewer than
two content words. The hand-written instruction (candidate 0) therefore always passes.

  python -m src.dspy_experiments.optimization.guard <instruction .txt> --split A
"""
import argparse
import collections
import os
import re

from src.dspy_experiments.common import (CTX, LUNA_ROOT, PROJECT_ROOT, build_folder_fields, load_folders,
                                         load_json, load_topics)
from src.dspy_experiments.optimization.folder_scorer import STOPWORDS, content_words

COMMON = 20     # used by this many folders (1.5% of 1,336): general vocabulary of the collection
TOPICS_COMMON = 3
SNC_SHAPE = re.compile(r"\b([A-Z]{1,5}) (\d+(?:-\d+)*)\b")
HW_FOLDERS = os.path.join(LUNA_ROOT, "hw", "folder_label_augmentation", "2_folder_context", "folders.json")


def phrases(text):
    """Lower-cased word trigrams with at least two content words."""
    words = [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 1]
    return {" ".join(g) for g in zip(words, words[1:], words[2:])
            if sum(w not in STOPWORDS for w in g) >= 2}


def terms(text):
    """Content words, a trailing plural 's' folded ('submarines' -> 'submarine')."""
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in content_words(text)}


def catalogue_text(folder):
    f = build_folder_fields(folder)
    return " ".join(x for x in (f["folder_label"], f["parent_expanded_snc"], f["scope_note"]) if x)


class Guard:
    def __init__(self):
        self.topics = {t["ID"]: t for t in load_topics()}
        folders = load_folders()
        texts = {fid: catalogue_text(f) for fid, f in folders.items()}
        self.catalogue = {fid: phrases(t) for fid, t in texts.items()}
        uses = collections.Counter(p for ps in self.catalogue.values() for p in ps)
        self.common = {p for p, n in uses.items() if n >= COMMON}
        hw = load_json(HW_FOLDERS, None)["folders"]
        in_topics = collections.Counter(w for t in self.topics.values()
                                        for w in terms(f"{t.get('TITLE', '')} {t.get('DESCRIPTION', '')}"))
        word_uses = [collections.Counter(w for t in texts.values() for w in terms(t)),
                     collections.Counter(w for e in hw.values() for w in terms(
                         " ".join([e["parsed"]["core_themes"]] + e["parsed"]["related_concepts"])))]
        self.common_words = ({w for c in word_uses for w, n in c.items() if n >= COMMON}
                             | {w for w, n in in_topics.items() if n >= TOPICS_COMMON})
        self.codes = {f["snc"] for f in folders.values() if re.search(r"\d", f.get("snc") or "")}

    def codes_in(self, text):
        return {f"{a} {b}" for a, b in SNC_SHAPE.findall(text or "") if f"{a} {b}" in self.codes}

    def check(self, instruction, topic_ids, qrels, signature):
        """{"ok", "codes", "words", "phrases"}: what the instruction takes from these topics and their relevant folders."""
        fixed = " ".join([signature.instructions, CTX] +
                         [str((f.json_schema_extra or {}).get("desc", "")) for f in signature.fields.values()])
        titles, seen = set(), set()
        for t in topic_ids:
            topic = self.topics[t]
            titles |= terms(topic.get("TITLE"))
            seen |= phrases(" ".join(topic.get(k) or "" for k in ("TITLE", "DESCRIPTION", "NARRATIVE")))
            for fid, grade in qrels.get(t, {}).items():
                if grade > 0:
                    seen |= self.catalogue.get(fid, set())
        codes = sorted(self.codes_in(instruction) - self.codes_in(signature.instructions))
        words = sorted((terms(instruction) & titles) - terms(fixed) - self.common_words)
        copied = sorted((phrases(instruction) & seen) - phrases(fixed) - self.common)
        return {"ok": not codes and not words and not copied, "codes": codes, "words": words, "phrases": copied}


if __name__ == "__main__":
    from src.dspy_experiments.optimization.scorer import load_folder_qrels
    from src.dspy_experiments.signatures import DescribeFolder

    ap = argparse.ArgumentParser(description="Check one instruction against a split's topics.")
    ap.add_argument("instruction_file")
    ap.add_argument("--split", default="ALL", choices=["A", "B", "ALL"])
    args = ap.parse_args()
    split = load_json(os.path.join(LUNA_ROOT, "folds.json"), None)["splits"][args.split]
    with open(os.path.join(PROJECT_ROOT, args.instruction_file), encoding="utf-8") as f:  # cwd is src/ by now
        text = f.read()
    print(Guard().check(text, split["train"] + split["val"], load_folder_qrels(), DescribeFolder))
