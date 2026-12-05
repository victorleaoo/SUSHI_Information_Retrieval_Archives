"""The "own-only FL-ev" folder side (reports/analysis/reanalysis_e2b.md §7, suggestion 6): no LLM call.

Per seed and folder: the hw FL-ev description when its evidence is the folder's own sampled documents, else the hw
FL-aug description (the classification-only text). It separates "grounding helps" from "borrowed grounding hurts":
with borrowed evidence FL-ev is never faithful in the audit (0 of 18), and on W FL-ev − FL-aug is −0.019 on the
seeds whose sample holds no relevant document. Every sampled document belongs to an own-evidence folder, so W's doc
side is FL-ev's; the two differ in the ALLFL rankers and W's ALLFL ColBERT partner.

Prediction, fixed before the first run (2026-11-04): own-only FL-ev ≥ FL-ev on W (order fix, the plan's W FL-ev
retrieval), and within ±0.01 of FL-ev on ALLFL b and e, over T/TD/TDN × {BASE, CT}.

Writes data/llm_calls_luna/hw_ownonly/folder_label_augmentation_with_evidence/2_folder_context/seed_<s>.json, read by
running_experiments' FLEVOWN table. Each record keeps its source's fields and adds own_only_source (FL-ev or FL-aug).

Usage (project root): python3 -m src.dspy_experiments.generation.own_only
"""
import glob
import os
import re
from collections import Counter
from datetime import datetime

from src.dspy_experiments.common import LUNA_ROOT, PROJECT_ROOT, evidence_path, folder_desc_path, load_json, log, save_json

HW = os.path.join(LUNA_ROOT, "hw")
OUT = os.path.join(LUNA_ROOT, "hw_ownonly")


def main():
    flaug = load_json(folder_desc_path(HW), None)["folders"]
    paths = sorted(glob.glob(os.path.join(os.path.dirname(evidence_path(HW, 1)), "seed_*.json")))
    for path in paths:
        seed = int(re.search(r"seed_(\d+)\.json$", path).group(1))
        flev = load_json(path, None)
        folders, used = {}, Counter()
        for fid, rec in flev["folders"].items():
            own = rec.get("evidence_source") == "own"
            folders[fid] = {**(rec if own else flaug[fid]), "own_only_source": "FL-ev" if own else "FL-aug"}
            used[folders[fid]["own_only_source"]] += 1
        meta = {k: v for k, v in flev.items() if k not in ("folders", "usage")}
        out = evidence_path(OUT, seed)
        save_json(out, {**meta, "derived_at": datetime.now().isoformat(timespec="seconds"),
                        "derived_from": [os.path.relpath(path, PROJECT_ROOT),
                                         os.path.relpath(folder_desc_path(HW), PROJECT_ROOT)],
                        "rule": "FL-ev where evidence_source is own, else FL-aug", "folders": folders})
        log(f"seed {seed}: {used['FL-ev']} FL-ev, {used['FL-aug']} FL-aug -> {os.path.relpath(out, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
