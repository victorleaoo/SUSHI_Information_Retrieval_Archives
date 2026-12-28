"""
run_picker.py
-------------
The run picker (a row of filters following the run-name slots) and the run card.

Family → Sample → Query fields → (legacy) Retrieval config → Protocol | (luna) Query text → Retrieval config →
Folder text (the order of the run name: elements 1, 2 and 3-6; the folder text is the letter in elements 4 and 6).
Reranker is offered only when reranked runs are on disk.
Each filter offers the values present among the runs that match every filter before it, so the last filter
always leaves exactly one run.
"""

import hashlib
from typing import Dict, List, Optional, Tuple

import streamlit as st

import llm_registry as reg
import run_names as rn
import utils_runs as ur

LEGACY_SLOTS = ["family", "sample", "qf", "config", "protocol"]
LUNA_SLOTS = ["family", "sample", "qf", "query", "config", "table", "reranker"]

SLOT_TITLES = {"family": "Family", "sample": "Sample", "qf": "Query", "config": "Retrieval config",
               "protocol": "Protocol", "table": "Folder text", "query": "Query text", "reranker": "Reranker"}

_ORDER = {
    "family": list(reg.FAMILY),
    "qf": list(reg.QF),
    "sample": ["U5", "K5", "U1", "U2", "U3", "U4", "A-"],
    "config": [rn.evia_config(c) for c in reg.CONFIG_ORDER],
    "table": list(reg.TABLE),
    "reranker": list(reg.RERANKER),
    "protocol": list(reg.PROTOCOL),
}
_COLUMN_ORDER = list(reg.COLUMN)
_QUERY_SET_ORDER = list(reg.QUERY_SET)


def slot_value(info: ur.RunInfo, slot: str):
    if slot == "family":
        return info.family
    if slot == "query":                           # the LLM query text as one choice: (column, query_set)
        return (info.slots.get("column"), info.slots.get("query_set"))
    return info.slots.get(slot)


def _sort_key(slot: str, value):
    if slot == "query":
        col, qs = value
        return (_COLUMN_ORDER.index(col) if col in _COLUMN_ORDER else 99,
                _QUERY_SET_ORDER.index(qs) if qs in _QUERY_SET_ORDER else 99, "")
    if slot == "config":                          # legacy configs are written s--2, luna's internal ones s---2
        value = rn.evia_config(value) if value and value.count(".") == 3 else value
    order = _ORDER.get(slot, [])
    return (0, order.index(value), "") if value in order else (1, 0, str(value))


def format_value(slot: str, value, family: str = "luna") -> str:
    if slot == "family":
        return f"{reg.FAMILY.get(value, value)}"
    if slot in ("sample", "qf"):
        return str(value)
    if slot == "config":
        return f"{reg.describe_config(value)} ({reg.config_code(value, family)})"
    if slot == "query":
        return f"{reg.describe_query_text(*value)} ({reg.query_text_code(*value)})"
    if slot == "protocol":
        return reg.PROTOCOL.get(value, value)
    label = reg.SLOT_LABELS.get(slot, {}).get(value, value)
    code = reg.name_code(slot, value)
    return label if code is None else f"{label} ({code})"


def slots_for(family: str, runs: Dict[str, ur.RunInfo]) -> List[str]:
    if family == "legacy":
        return LEGACY_SLOTS
    reranked = any(r.slots.get("reranker") for r in runs.values())
    return [s for s in LUNA_SLOTS if s != "reranker" or reranked]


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
            slot_list = slots_for(chosen, runs)
        i += 1
    return steps, [r.name for r in candidates]


def _selections(key: str, default: Optional[str], runs: Dict[str, ur.RunInfo]) -> Dict:
    """The picker's chosen slot values, kept in session state apart from the widgets (a keyed selectbox
    forgets its value when its options change; the picker keeps any value that is still valid)."""
    state_key = f"{key}__sel"
    if state_key not in st.session_state:
        info = runs.get(default) if default else None
        st.session_state[state_key] = ({s: slot_value(info, s) for s in slots_for(info.family, runs)} if info else {})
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
    slot_list = slots_for(sel["family"], runs)
    row1 = st.columns([1.6, 0.6, 0.6, 3])               # legacy: config in the wide cell, protocol below
    row2 = st.columns([3, 2, 1] if len(slot_list) > 6 else [3, 2]) if len(slot_list) > 4 else []
    cells = list(row1) + list(row2)
    for i, slot in enumerate(slot_list):
        options = sorted({slot_value(r, slot) for r in candidates}, key=lambda v: _sort_key(slot, v))
        if sel.get(slot) not in options:
            sel[slot] = options[0]
        with cells[i]:
            value = st.selectbox(SLOT_TITLES[slot], options, index=options.index(sel[slot]),
                                 key=_widget_key(key, slot, options),
                                 format_func=lambda v, s=slot, f=sel["family"]: format_value(s, v, f))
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
def render_run_card(name: Optional[str]):
    """Decoded slots of the run, with the registry's one-line aim for each LLM slot."""
    if not name:
        return
    info = ur.run_info(name)
    if info is None:
        return
    s = info.slots
    with st.container(border=True):
        cfg = s.get("config")
        lines = [f"**Sample:** `{s.get('sample')}` · **Query:** `{s.get('qf')}`",
                 f"**Retrieval config:** {reg.describe_config(cfg)} "
                 f"(`{reg.config_code(cfg, info.family, s.get('table'))}`)"]
        if info.family == "legacy":
            lines.append(f"**Protocol:** {reg.PROTOCOL.get(s.get('protocol'), s.get('protocol'))}")
        else:
            for slot in ("query", "table") + (("reranker",) if s.get("reranker") else ()):
                lines.append(f"**{SLOT_TITLES[slot]}:** {format_value(slot, slot_value(info, slot))}")
            if s.get("sample") == "K5":
                lines.append(f"**Note:** {reg.SAMPLE['K5']}: FL-ev evidence drawn from the uneven sample")
            if s.get("reranker"):
                first = ur.load_info_json(name).get("first_stage")
                if first:
                    lines.append(f"**First stage:** `{first}`")
        if info.seed_independent:
            lines.append("**Seeds:** seed-independent (paired by topic in the significance test)")
        st.markdown("  \n".join(lines))
        if info.family == "luna":
            st.caption("Details, prompts and examples: 🤖 LLM Experiments page")
