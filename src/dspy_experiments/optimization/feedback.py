"""Step 4: the GEPA metric. Returns the scorer's number plus feedback in archival terms.

The feedback tells the reflection model what the expansion did to retrieval: the change in
score, which relevant folders are still missed and which wrong folders came first (by their
catalogue wording), and for Filing, the codes chosen against the codes of the relevant folders.
It only ever describes the example being scored, which is always a topic of the current split.
How to turn it into a general instruction is asked once, in the reflection prompt (reflection.py).

With a RunTrace, every call (score or feedback) is also written to its metric_calls.jsonl.
"""
import collections

import dspy

from src.dspy_experiments.common import load_folders, normalize_field

MAX_LISTED = 5
# What each arm is optimized for (decided by mechanism, before any optimization):
#   docs        -> "w": HyDE writes document-like text to match documents; the label-only run has none
#   filing      -> "score" = (W + B) / 2: label vocabulary, meant for both runs
#   core_themes -> "score" = (W + B) / 2: mixed vocabulary, meant for both runs
OBJECTIVE = {"docs": "w", "filing": "score", "core_themes": "score"}


def make_metric(scorer, arm, run_trace=None):
    key = OBJECTIVE[arm]
    folders = load_folders()

    def label(folder_id):
        """Catalogue wording of one folder: subject meaning, scope note and dates."""
        info = folders.get(folder_id, {})
        parts = [info.get("label_parent_expanded") or info.get("label") or folder_id]
        scope = normalize_field(info.get("scope_truncated"))
        if scope:
            parts.append(scope[:100])
        start, end = normalize_field(info.get("date")), normalize_field(info.get("endDate"))
        if start and start != "Unknown":
            parts.append(f"{start} to {end}")
        return ", ".join(parts)

    def labels(folder_ids):
        counts = collections.Counter(label(f) for f in folder_ids)
        shown = [f'"{x}"' + (f" (x{n})" if n > 1 else "") for x, n in counts.most_common(MAX_LISTED)]
        return "; ".join(shown) if shown else "none"

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        expansion = (getattr(pred, "expansion", "") or "").strip()
        r = scorer.score(gold.topic_id, gold.qf, expansion)
        base = scorer.score(gold.topic_id, gold.qf, "")             # cached after the first call
        if pred_name is None:                       # evaluation: GEPA only needs the number
            if run_trace:
                run_trace.metric_call("score", gold, pred, key, r, base)
            return dspy.Prediction(score=r[key], feedback="")

        relevant = scorer.relevant(gold.topic_id)
        tops = list(r["w_top10"].values())
        majority = len(tops) // 2 + 1                               # 3 of 5 seeds
        missed = [f for f in relevant if sum(f in top for top in tops) < majority]
        found = [f for f in relevant if f not in missed]
        wrong = sorted({f for top in tops for f in top[:5]
                        if f not in relevant and sum(f in t[:5] for t in tops) >= majority})

        delta = r[key] - base[key]
        effect = ("improved" if delta > 0.005 else "hurt" if delta < -0.005 else "did not change")
        parts = ("" if key == "w" else           # docs: scored on W only, so B is not shown
                 f" Document-based run {base['w']:.3f} -> {r['w']:.3f}; label-only run "
                 f"{base['allfl_bm25']:.3f} -> {r['allfl_bm25']:.3f}.")
        fb = [f"Retrieval score {r[key]:.3f} against {base[key]:.3f} for the plain query: "
              f"the expansion {effect} retrieval ({delta:+.3f}).{parts}",
              f"Relevant folders found in the top 10: {labels(found)}.",
              f"Relevant folders still missed: {labels(missed)}.",
              f"Non-relevant folders ranked in the top 5: {labels(wrong)}."]
        if hasattr(pred, "snc_codes"):
            right = sorted({folders.get(f, {}).get("snc") for f in relevant} - {None, "Unknown"})
            hit = sorted(set(pred.snc_codes) & set(right))
            fb.append(f"Codes chosen: {list(pred.snc_codes)}. The relevant folders are filed under "
                      f"{right}; {len(hit)} of them chosen.")
        if not expansion:
            fb.append("The output was empty or could not be parsed, so nothing was added to the query.")
        feedback = " ".join(fb)
        if run_trace:
            run_trace.metric_call("feedback", gold, pred, key, r, base, feedback)
        return dspy.Prediction(score=r[key], feedback=feedback)

    return metric
