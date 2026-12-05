import json
import sys

from run_generator import RunGenerator
from run_new_experiments import CONFIGS, TOFS_FIELDS

kwargs = next(c for c in CONFIGS if c["suffix"] == "L.TOFS.mx--2.-")["kwargs"]
for qf in ("T", "TD", "TDN"):
    gen = RunGenerator(searching_fields=[TOFS_FIELDS], query_fields=[qf], **kwargs)
    with open(f"check_refactor_{qf}_{sys.argv[1]}.json", "w") as f:
        json.dump(gen.run_single_seed(1, TOFS_FIELDS, qf), f)
