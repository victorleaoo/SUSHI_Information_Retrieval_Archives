"""
run_picker.py
-------------
The run picker (two rows of filters in the order of the run name) and the run card.

Baselines: Family → Sample → Query → Retrieval config → Protocol. LLM runs: Family → Sample → Query → Query text →
Training document search → Score propagation → Folder label search → Folder text (elements 1, 2, 3-4, 5 and 6; the folder
text is the letter in elements 4 and 6).
Each filter offers the values present among the runs that match every filter before it, so the last filter
always leaves exactly one run.
"""

import hashlib
from typing import Dict, List, Optional, Tuple

import streamlit as st

import llm_registry as reg
import utils_runs as ur

LEGACY_SLOTS = ["family", "sample", "qf", "config", "protocol"]
LUNA_SLOTS = ["family", "sample", "qf", "query", "docs", "propagation", "ranker", "text"]

SLOT_TITLES = {"family": "Family", "sample": "Sample", "qf": "Query", "config": "Retrieval config",
               "protocol": "Protocol", "query": "Query text", "docs": "Training document search",
               "propagation": "Score propagation", "ranker": "Folder label search", "text": "Folder text"}

_ORDER = {
    "family": list(reg.FAMILY),
    "qf": list(reg.QF),
    "sample": ["U5", "K5", "U1", "U2", "U3", "U4", "A-"],
    "config": reg.CONFIG_ORDER,
    "protocol": list(reg.PROTOCOL),
    "query": list(reg.QUERY),
    "docs": ["W.TO*S", "-"],
    "propagation": reg.PROPAGATION,
    "ranker": list(reg.RANKER),
    "text": list(reg.TEXT),
}


def slot_value(info: ur.RunInfo, slot: str):
    return info.family if slot == "family" else info.slots.get(slot)


def _sort_key(slot: str, value):
    order = _ORDER.get(slot, [])
    return (0, order.index(value), "") if value in order else (1, 0, str(value))


def format_value(slot: str, value) -> str:
    """A slot value as the filters and the card show it: its label, then its code in the run name."""
    if slot == "family":
        return reg.FAMILY.get(value, value)
    if slot in ("sample", "qf"):
        return str(value)
    if slot == "config":
        return f"{reg.describe_config(value)} ({value})"
    if slot == "protocol":
        return reg.PROTOCOL.get(value, value)
    if slot == "docs":
        return f"{reg.describe_docs(value)} ({'-.----' if value == '-' else value})"
    if slot == "propagation":
        return f"{reg.describe_propagation(value)} ({value})"
    return f"{reg.SLOT_LABELS[slot].get(value, value)} ({'--' if slot == 'ranker' and value == '-' else value})"


def slots_for(family: str) -> List[str]:
    return LEGACY_SLOTS if family == "legacy" else LUNA_SLOTS


def filter_chain(runs: Dict[str, ur.RunInfo], selections: Dict) -> Tuple[List[Tuple[str, list, object]], List[str]]:
    """Pure filter logic. Returns ([(slot, options, chosen), ...], names of the runs left).
    A selection that is not among a slot's options is replaced by the first option."""
    candidates = list(runs.values())
    steps = []
    slot_list = LUNA_SLOTS
    i = 0
    while i < len(slot_list):
        slot = slot_list[i]
        options = sorted({slot_value(r, slot) for r in candidates}, key=lambda v: _sort_key(slot, v))
        if not options:
            break
        chosen = selections.get(slot)
        if chosen not in options:
            chosen = options[0]
        steps.append((slot, options, chosen))
        candidates = [r for r in candidates if slot_value(r, slot) == chosen]
        if slot == "family":
            slot_list = slots_for(chosen)
        i += 1
    return steps, [r.name for r in candidates]


def _selections(key: str, default: Optional[str], runs: Dict[str, ur.RunInfo]) -> Dict:
    """The picker's chosen slot values, kept in session state apart from the widgets (a keyed selectbox
    forgets its value when its options change; the picker keeps any value that is still valid)."""
    state_key = f"{key}__sel"
    if state_key not in st.session_state:
        info = runs.get(default) if default else None
        st.session_state[state_key] = ({s: slot_value(info, s) for s in slots_for(info.family)} if info else {})
    return st.session_state[state_key]


def _widget_key(key: str, slot: str, options: list) -> str:
    """One widget per (slot, option list): a new option list makes a new widget, created at the stored value."""
    digest = hashlib.md5(repr(options).encode()).hexdigest()[:8]
    return f"{key}_{slot}_{digest}"


def run_picker(key: str, default: Optional[str] = None) -> Optional[str]:
    """A row of slot filters; returns the selected run name (or None if there are no runs)."""
    runs = ur.scan_runs()
    if not runs:
        st.error("No valid run folders found.")
        return None
    sel = _selections(key, default, runs)

    # Draw the widgets one at a time: each widget's value narrows the next one's options. A stored value
    # that an upstream change made invalid is reset to the first option.
    candidates = list(runs.values())
    family_options = sorted({slot_value(r, "family") for r in candidates}, key=lambda v: _sort_key("family", v))
    if sel.get("family") not in family_options:
        sel["family"] = family_options[0]
    slot_list = slots_for(sel["family"])
    row1 = st.columns([1.6, 0.6, 0.6, 3])               # the baselines have their config in the wide cell
    row2 = st.columns([3, 2] if sel["family"] == "legacy" else [2, 2.4, 1.6, 2])
    cells = list(row1) + list(row2)
    for i, slot in enumerate(slot_list):
        options = sorted({slot_value(r, slot) for r in candidates}, key=lambda v: _sort_key(slot, v))
        if sel.get(slot) not in options:
            sel[slot] = options[0]
        with cells[i]:
            value = st.selectbox(SLOT_TITLES[slot], options, index=options.index(sel[slot]),
                                 key=_widget_key(key, slot, options),
                                 format_func=lambda v, s=slot: format_value(s, v))
        if value != sel[slot]:
            sel[slot] = value
            if slot == "family":                      # the slot list changes: draw again
                st.rerun()
        candidates = [r for r in candidates if slot_value(r, slot) == value]

    if len(candidates) != 1:
        st.warning(f"{len(candidates)} runs match these filters.")
        return candidates[0].name if candidates else None
    name = candidates[0].name
    st.code(name, language=None)
    return name


# ──────────────────────────────────────────────────────────────────────────────
# Run card
# ──────────────────────────────────────────────────────────────────────────────
def _weights(settings: Dict) -> str:
    """The weights of an LLM run, from its info.json: BM25F's (weight, normalization) per field, and folder label search's."""
    parts = []
    if settings.get("bm25f_w_c"):
        names = {"title": "title", "ocr": "OCR", "folderlabel": "folder text", "summary": "summary"}
        parts.append("BM25F (weight, normalization): " + ", ".join(
            f"{names.get(f, f)} ({w:g}, {c:g})" for f, (w, c) in settings["bm25f_w_c"].items()))
    if settings.get("final_weight") is not None:
        parts.append(f"folder label search: {settings['final_weight']:g} (training document search: 1)")
    return " · ".join(parts)


def render_run_card(name: Optional[str]):
    """The run's slots and weights in plain language."""
    if not name:
        return
    info = ur.run_info(name)
    if info is None:
        return
    s = info.slots
    with st.container(border=True):
        lines = [f"**Sample:** {reg.SAMPLE.get(s['sample'], '')} (`{s['sample']}`) · "
                 f"**Query:** {reg.QF.get(s['qf'], '')} (`{s['qf']}`)"]
        for slot in slots_for(info.family)[3:]:
            lines.append(f"**{SLOT_TITLES[slot]}:** {format_value(slot, s[slot])}")
        if info.family == "luna":
            weights = _weights(ur.load_info_json(name))
            if weights:
                lines.append(f"**Weights:** {weights}")
            if s["text"] == "d" and s["ranker"] == "-":
                lines.append("**Note:** the texts `m`, `s` and `n` would give this same run, because folders with sampled "
                             "documents never borrow.")
        if info.seed_independent:
            lines.append("**Seeds:** seed-independent (paired by topic in the significance test)")
        st.markdown("  \n".join(lines))
        if info.family == "luna":
            st.caption("Details, prompts and examples: 🤖 LLM Experiments page")
