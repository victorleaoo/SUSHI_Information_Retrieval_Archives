"""Step 4: trace files for one GEPA run, so it can be followed while it runs and read afterwards.

Everything goes to data/llm_calls_luna/programs/run_logs/{run name}/ (appended on resume):

  events.log          timeline: run start/resume, GEPA's own iteration log (proposals, minibatch and
                      validation scores, new best), one line per reflection, end summary
  task_prompt.json    the seed instruction's fully rendered task prompt (the messages the task model
                      receives), for the first training example
  instructions.jsonl  every instruction the task model ran with, once per id (id = sha1 of the text)
  metric_calls.jsonl  every metric call: mode ('score' or 'feedback'), topic, formulation,
                      instruction id, model output, expansion, scores against the plain query, and
                      in 'feedback' mode the exact feedback text the reflection model reads
  reflections.jsonl   every reflection call: the full prompt GEPA sent and the reply, which holds
                      the proposed instruction
  candidates.md       written at the end: every candidate with its parents, validation score
                      and full instruction, best first
"""
import hashlib
import json
import logging
import os
import threading
from datetime import datetime

from dspy.utils.callback import BaseCallback

from src.dspy_experiments.common import log
from src.dspy_experiments.optimization.query_programs import PROGRAMS_DIR

RUN_LOGS_DIR = os.path.join(PROGRAMS_DIR, "run_logs")
GEPA_LOGGER = "dspy.teleprompt.gepa"     # DSPy's GEPA logs its iterations here


def instruction_id(text):
    return hashlib.sha1((text or "").strip().encode("utf-8")).hexdigest()[:10]


def now():
    return datetime.now().isoformat(timespec="seconds")


class ReflectionRecorder(BaseCallback):
    """Records every call of the LM it is attached to (the reflection LM): prompt and reply."""

    def __init__(self, trace):
        self.trace = trace
        self.pending = {}
        self.n = 0

    def on_lm_start(self, call_id, instance, inputs):
        self.pending[call_id] = (now(), inputs)

    def on_lm_end(self, call_id, outputs, exception=None):
        started, inputs = self.pending.pop(call_id, (None, {}))
        prompt = inputs.get("prompt") or inputs.get("messages")
        with self.trace.lock:
            self.n += 1
            n = self.n
        self.trace.append("reflections.jsonl", {
            "n": n, "started": started, "ended": now(), "prompt": prompt, "outputs": outputs,
            "exception": repr(exception) if exception else None})
        size = len(prompt) if isinstance(prompt, str) else len(json.dumps(prompt, default=str))
        self.trace.event(f"reflection #{n}: prompt {size:,} chars"
                         + (f", FAILED: {exception!r}" if exception else ""))


class RunTrace:
    def __init__(self, name):
        self.name = name
        self.dir = os.path.join(RUN_LOGS_DIR, name)
        os.makedirs(self.dir, exist_ok=True)
        self.lock = threading.Lock()
        self.seen = set()
        path = os.path.join(self.dir, "instructions.jsonl")
        if os.path.exists(path):                   # resumed run: keep ids already written
            with open(path, encoding="utf-8") as f:
                self.seen = {json.loads(line)["id"] for line in f if line.strip()}
        self.reflections = ReflectionRecorder(self)
        self._handler = None
        self._lm = None

    # ------------------------------------------------------------------ writing
    def path(self, filename):
        return os.path.join(self.dir, filename)

    def append(self, filename, record):
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self.lock, open(self.path(filename), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def write(self, filename, text):
        with open(self.path(filename), "w", encoding="utf-8") as f:
            f.write(text)

    def event(self, message):
        """A line on the console (the .out file) and in events.log."""
        log(f"{self.name}: {message}")
        with self.lock, open(self.path("events.log"), "a", encoding="utf-8") as f:
            f.write(f"[{now()}] {message}\n")

    def instruction(self, text):
        """Id of an instruction; its text is written to instructions.jsonl the first time."""
        iid = instruction_id(text)
        with self.lock:
            new = iid not in self.seen
            self.seen.add(iid)
        if new:
            self.append("instructions.jsonl", {"id": iid, "first_seen": now(), "text": text})
        return iid

    def metric_call(self, mode, gold, pred, objective, result, base, feedback=None):
        outputs = {k: v for k, v in dict(pred.items() if hasattr(pred, "items") else {}).items()
                   if k not in ("expansion", "instruction")}
        self.append("metric_calls.jsonl", {
            "time": now(), "mode": mode, "topic_id": gold.topic_id, "qf": gold.qf,
            "instruction_id": self.instruction(getattr(pred, "instruction", "") or ""),
            "objective": objective, "score": round(result[objective], 4),
            "plain_score": round(base[objective], 4) if base else None,
            "w": round(result["w"], 4), "allfl_bm25": round(result["allfl_bm25"], 4),
            "outputs": outputs, "expansion": getattr(pred, "expansion", ""), "feedback": feedback})

    # ------------------------------------------------------------------ attach / detach
    def start(self, reflection_lm):
        """Route GEPA's iteration log to events.log and record every reflection call."""
        self._handler = logging.FileHandler(self.path("events.log"), encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("[%(asctime)s] gepa: %(message)s", "%Y-%m-%dT%H:%M:%S"))
        logging.getLogger(GEPA_LOGGER).addHandler(self._handler)
        self._lm = reflection_lm
        reflection_lm.callbacks.append(self.reflections)

    def stop(self):
        if self._handler is not None:
            logging.getLogger(GEPA_LOGGER).removeHandler(self._handler)
            self._handler.close()
            self._handler = None
        if self._lm is not None and self.reflections in self._lm.callbacks:
            self._lm.callbacks.remove(self.reflections)

    # ------------------------------------------------------------------ end of run
    def candidates_md(self, cands, parents, chosen):
        lines = [f"# {self.name}: GEPA candidates, best validation score first\n",
                 f"Chosen: candidate {chosen}. Candidate 0 is the hand-written instruction.\n"]
        for c in cands:
            mark = " (CHOSEN)" if c["candidate"] == chosen else ""
            lines += [f"## Candidate {c['candidate']}{mark}: val {c['val_score']:.4f}\n",
                      f"- parents: {parents[c['candidate']]}",
                      f"- found at metric call: {c['found_at_call']}",
                      f"- instruction id: {c['instruction_id']}",
                      "",
                      "```text", c["instruction"].strip(), "```\n"]
        self.write("candidates.md", "\n".join(lines))
