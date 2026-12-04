"""Generate the simulated logs and produce the readout in reports/."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from readout.report import build  # noqa: E402
from readout.simulate import simulate  # noqa: E402

raw, truth = simulate()
(ROOT / "data").mkdir(exist_ok=True)
raw.to_csv(ROOT / "data" / "ab_logs_simulated.csv", index=False)
(ROOT / "data" / "injected_defects.json").write_text(json.dumps(truth, indent=2))
s = build(pd.read_csv(ROOT / "data" / "ab_logs_simulated.csv", dtype={"timestamp": str}), ROOT / "reports")
print(len(raw), "raw rows")
print(json.dumps(truth, indent=1))
print(s["audit"].to_string())
print(s["decision"], s["clean"]["abs_lift"], s["clean"]["abs_ci"], s["naive"]["abs_lift"], s["naive"]["p_value"], s["outage_windows"])
