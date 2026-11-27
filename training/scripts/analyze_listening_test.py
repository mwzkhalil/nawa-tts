"""Unblind and score the listening test: MOS per system and speaker with bootstrap 95% CIs, paired differences.
Standard library only.

python scripts/analyze_listening_test.py [listening_test/nawa_mos_scores.csv]
-> evaluation/listening_test/{summary.json, ratings_unblinded.csv}, evaluation/listening_test/table_mos.{csv,tex}
"""

from __future__ import annotations

import csv
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"teacher": "OmniVoice teacher", "nawa4m": "Nawa-4M (PyTorch)", "nawa4m_int8": "Nawa-4M INT8 ONNX",
          "nawa8m": "Nawa-8M (PyTorch)"}


def boot(x: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(x, k=len(x))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "listening_test" / "nawa_mos_scores.csv"
    key = json.loads((ROOT / "listening_test" / "KEY_DO_NOT_OPEN.json").read_text())["clips"]
    ratings = []
    for r in csv.DictReader(open(src, encoding="utf-8")):
        if r["score"].strip():
            k = key[r["clip"]]
            ratings.append({"order": int(r["order"]), "clip": r["clip"], "score": float(r["score"]), **k})
    out = {"n_ratings": len(ratings), "n_sentences": len({r["key"] for r in ratings}), "n_listeners": 1,
           "listener": "author, blinded to system identity", "scale": "naturalness 1-5", "systems": {}}
    rows = []
    for s, label in LABELS.items():
        for grp in ("both", "female", "male"):
            v = [r["score"] for r in ratings if r["system"] == s and (grp == "both" or r["speaker"] == grp)]
            if not v:
                continue
            lo, hi = boot(v)
            out["systems"].setdefault(s, {})[grp] = {"mos": statistics.fmean(v), "ci95": [lo, hi], "n": len(v)}
            rows.append([label, grp, str(len(v)), f"{statistics.fmean(v):.2f} [{lo:.2f}, {hi:.2f}]"])
    by = {}
    for r in ratings:
        by.setdefault(r["key"], {})[r["system"]] = r["score"]

    def paired(a: str, b: str) -> dict | None:
        d = [v[a] - v[b] for v in by.values() if a in v and b in v]
        if not d:
            return None
        lo, hi = boot(d)
        return {"mean_diff": statistics.fmean(d), "ci95": [lo, hi], "n": len(d)}

    out["paired_vs_teacher"] = {s: paired(s, "teacher") for s in ("nawa4m", "nawa4m_int8", "nawa8m")}
    out["int8_vs_fp32"] = paired("nawa4m_int8", "nawa4m")
    out["nawa8m_vs_nawa4m"] = paired("nawa8m", "nawa4m")

    res = ROOT / "evaluation" / "listening_test"
    res.mkdir(parents=True, exist_ok=True)
    with open(res / "ratings_unblinded.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ratings[0]))
        w.writeheader()
        w.writerows(sorted(ratings, key=lambda r: r["order"]))
    (res / "summary.json").write_text(json.dumps(out, indent=1))

    tab = ROOT / "evaluation" / "listening_test"
    head = ["System", "Speaker", "Ratings", "MOS [95% CI]"]
    with open(tab / "table_mos.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([head] + rows)
    esc = lambda s: s.replace("%", r"\%").replace("_", r"\_")  # noqa: E731
    note = (f"One listener (the author), blinded to system identity, {out['n_sentences']} test sentences per "
            "system; intervals reflect sentence sampling only, not listener variability.")
    tex = [r"\begin{table}[!htbp]", r"\centering", r"\small",
           r"\caption{Blinded single-listener naturalness ratings (1--5) on matched test sentences.}",
           r"\label{tab:mos}", r"\begin{tabular}{llrl}", r"\toprule", " & ".join(esc(h) for h in head) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(c) for c in row) + r" \\" for row in rows]
    tex += [r"\bottomrule", r"\end{tabular}", rf"\par\smallskip\parbox{{\linewidth}}{{\footnotesize {note}}}",
            r"\end{table}"]
    (tab / "table_mos.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
