"""Apply the pre-registered model-selection rule (docs/PROGRESS.md) to validation results.

Rule: c* = lowest validation CER among E01-E03; pick the model with the fewest parameters whose CER <= c* + 1.0 pp.
Writes evaluation/selection.json.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ["E01_nawa_4m", "E02_nawa_8m", "E03_nawa_12m"]


def main() -> None:
    voc = json.loads((ROOT / "experiments" / "E05_voc_gan" / "meta.json").read_text())["generator_params"]
    rows = []
    for c in CANDIDATES:
        s = json.loads((ROOT / "evaluation" / "results_val" / c / "summary.json").read_text())
        meta = json.loads((ROOT / "experiments" / c / "meta.json").read_text())
        rows.append({"exp": c, "val_cer": s["all"]["cer"]["mean"], "val_cer_ci95": s["all"]["cer"]["ci95"],
                     "val_utmos": s["all"]["utmos"]["mean"], "params": meta["inference_params"] + voc})
    best = min(r["val_cer"] for r in rows)
    eligible = [r for r in rows if r["val_cer"] <= best + 0.01]
    chosen = min(eligible, key=lambda r: r["params"])
    names = {"E01_nawa_4m": "Nawa-4M", "E02_nawa_8m": "Nawa-8M", "E03_nawa_12m": "Nawa-12M"}
    out = {"rule": "smallest model with validation CER <= best + 1.0 percentage point", "candidates": rows,
           "best_val_cer": best, "selected": chosen["exp"],
           "macros": {"SelectedName": names[chosen["exp"]], "SelectedParams": f"{chosen['params'] / 1e6:.2f}M"}}
    (ROOT / "evaluation" / "selection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
