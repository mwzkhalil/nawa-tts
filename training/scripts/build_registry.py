"""Collect a machine-readable experiment registry from experiments/*/ and evaluation/results/*/.

python scripts/build_registry.py  ->  experiments/registry.json, experiments/registry.csv
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PLAN = {
    "E00": ("OmniVoice teacher recordings (reference)", None),
    "E01": ("Nawa-4M acoustic model (+ shared vocoder)", "configs/nawa_4m.yaml"),
    "E02": ("Nawa-8M acoustic model (+ shared vocoder)", "configs/nawa_8m.yaml"),
    "E03": ("Nawa-12M acoustic model (+ shared vocoder)", "configs/nawa_12m.yaml"),
    "E04": ("Vocoder, spectral losses only", "configs/base.yaml"),
    "E05": ("Vocoder, spectral + adversarial (init from E04)", "configs/base.yaml"),
    "E06": ("Nawa-8M without pitch/energy conditioning", "configs/experiments/E06_no_variance.yaml"),
    "E07": ("Nawa-8M without speaker embeddings", "configs/experiments/E07_no_speaker.yaml"),
    "E08": ("Nawa-8M with aspirate-merged tokens", "configs/experiments/E08_aspirate_tokens.yaml"),
    "E09": ("Final selected model, ONNX FP32", None),
    "E10": ("Final selected model, ONNX INT8", None),
}


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def main() -> None:
    rows = []
    for eid, (desc, cfg) in PLAN.items():
        row = {"id": eid, "description": desc, "config": cfg, "status": "not run"}
        exp_dirs = sorted((ROOT / "experiments").glob(f"{eid}_*"))
        if exp_dirs:
            d = exp_dirs[0]
            meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
            log = read_jsonl(d / "train_log.jsonl")
            train = [r for r in log if r.get("split") == "train"]
            val = [r for r in log if r.get("split") == "val"]
            last = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
            target = (last.get("train_acoustic", {}).get("steps") if eid not in ("E04", "E05")
                      else last.get("train_vocoder", {}).get("spectral" if eid == "E04" else "gan", {}).get("steps"))
            step = train[-1]["step"] if train else 0
            row.update(
                exp_dir=str(d.relative_to(ROOT)), seed=meta.get("seed"), git_commit=meta.get("git_commit"),
                dataset="mahwizzzz/sig", manifest_version=meta.get("manifest_version"), device=meta.get("device"),
                torch=meta.get("torch"), steps_done=step, steps_target=target,
                status="complete" if target and step >= target else ("running" if step else "started"),
                params_inference=meta.get("inference_params") or meta.get("generator_params"),
                checkpoint=str((d / ("best.pt" if (d / "best.pt").exists() else "last.pt")).relative_to(ROOT)),
                best_val_mel=min((v["mel"] for v in val if "mel" in v), default=None),
                last_val=val[-1] if val else None,
            )
        res = sorted((ROOT / "evaluation" / "results").glob(f"{eid}*/summary.json"))
        if res:
            row["evaluations"] = [str(p.relative_to(ROOT)) for p in res]
            if eid in ("E00", "E09", "E10"):
                row["status"] = "complete"
        rows.append(row)
    out = {"host": socket.gethostname(), "experiments": rows}
    (ROOT / "experiments").mkdir(exist_ok=True)
    (ROOT / "experiments" / "registry.json").write_text(json.dumps(out, indent=1, default=str))
    pd.DataFrame([{k: v for k, v in r.items() if k != "last_val"} for r in rows]).to_csv(
        ROOT / "experiments" / "registry.csv", index=False)
    print(pd.DataFrame(rows)[["id", "status", "steps_done", "params_inference", "best_val_mel"]].to_string()
          if "steps_done" in pd.DataFrame(rows) else rows)


if __name__ == "__main__":
    main()
