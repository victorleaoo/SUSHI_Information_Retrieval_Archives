"""Step 4: the three query arms as DSPy programs, their examples, and save/load helpers.

Each program returns `expansion`: exactly the text run_generator.py builds from the saved JSON
(build_augmentation_text 'DOC' / 'FL', build_core_themes_augmentation_text), so the score GEPA
optimizes is the score the final runs will get. It also returns `instruction`, the instruction it
ran with, so the run log can tie every output to the candidate that produced it.
"""
import os

import dspy

from src.dspy_experiments.common import CTX, LUNA_ROOT, QUERY_TYPE_FIELDS, build_query_text, load_topics
from src.dspy_experiments.signatures import (CODE_LIST, MEANING, CoreThemes, HypotheticalDocuments,
                                             PredictFiling)

QFS = ("T", "TD", "TDN")
PROGRAMS_DIR = os.path.join(LUNA_ROOT, "programs")


class DocsArm(dspy.Module):                        # HyDE-docs (Prompt 1) -> 'DOC'
    def __init__(self):
        super().__init__()
        self.docs = dspy.Predict(HypotheticalDocuments)

    def forward(self, information_need):
        p = self.docs(collection_context=CTX, information_need=information_need)
        passages = [x for x in (p.passages or [])[:3] if x]
        return dspy.Prediction(expansion=". ".join(passages), passages=passages,
                               instruction=self.docs.signature.instructions)


class FilingArm(dspy.Module):                      # Filing (Prompt 2) -> 'FL'
    def __init__(self):
        super().__init__()
        self.filing = dspy.Predict(PredictFiling)

    def forward(self, information_need):
        p = self.filing(collection_context=CTX, information_need=information_need, code_list=CODE_LIST)
        codes = list(p.snc_codes or [])
        labels = " ".join(MEANING[c] for c in codes if c in MEANING)
        terms = ", ".join(p.subject_terms or [])
        return dspy.Prediction(expansion=" ".join(x for x in (labels, terms) if x),
                               snc_codes=codes, subject_terms=list(p.subject_terms or []),
                               instruction=self.filing.signature.instructions)


class CoreThemesArm(dspy.Module):                  # Core Themes -> 'CT'
    def __init__(self):
        super().__init__()
        self.ct = dspy.Predict(CoreThemes)

    def forward(self, information_need):
        p = self.ct(collection_context=CTX, information_need=information_need)
        related = ", ".join(p.related_concepts or [])
        return dspy.Prediction(expansion=" ".join(x for x in (p.core_themes or "", related) if x),
                               core_themes=p.core_themes, related_concepts=list(p.related_concepts or []),
                               instruction=self.ct.signature.instructions)


# arm name -> (program class, its arm name in generate_query_side.ARMS)
ARMS = {"filing": (FilingArm, "folder_label"),
        "core_themes": (CoreThemesArm, "core_themes"),
        "docs": (DocsArm, "documents")}

_TOPICS = {t["ID"]: t for t in load_topics()}


def make_examples(topic_ids):
    """One example per topic and formulation. Only information_need reaches the program;
    topic_id and qf are for the metric."""
    return [dspy.Example(topic_id=t, qf=qf,
                         information_need=build_query_text(_TOPICS[t], QUERY_TYPE_FIELDS[qf]))
            .with_inputs("information_need")
            for t in topic_ids for qf in QFS]


def the_predictor(program):
    (_, predictor), = program.named_predictors()
    return predictor


def instruction_of(program):
    return the_predictor(program).signature.instructions


def program_inputs(arm, information_need):
    """The predictor's inputs for one information need, as the program passes them."""
    inputs = {"collection_context": CTX, "information_need": information_need}
    return {**inputs, "code_list": CODE_LIST} if arm == "filing" else inputs


def program_path(arm, split):
    return os.path.join(PROGRAMS_DIR, f"{arm}_{split}.json")


def load_program(arm, split):
    """Step 6 entry point: the optimized program for one arm and split (A, B or ALL)."""
    program = ARMS[arm][0]()
    program.load(program_path(arm, split))
    return program
