"""Build evaluation/samples/: matched teacher / Nawa (PyTorch) / Nawa (INT8 ONNX) test renditions for both voices,
plus out-of-domain FLEURS examples, with an index of the texts. Also writes the teacher reference audio used by
the spectrogram figure into evaluation/results/E00_teacher/audio/.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]
from nawa_train.common import load_manifest, shard_dir  # noqa: E402
from nawa_train.stream import load_fixed  # noqa: E402

from nawa.tokenizer import UrduTokenizer  # noqa: E402

RES = ROOT / "evaluation" / "results"
OUT = ROOT / "evaluation" / "samples"


def main(n_ids: int = 4) -> None:
    sel = "E01_nawa_4m"
    per = pd.read_csv(RES / sel / "per_utt.csv")
    ids = sorted(per["id"].unique())[:: max(1, len(per["id"].unique()) // n_ids)][:n_ids]
    m = load_manifest(str(ROOT / "data_cache"))
    df = m[m["id"].isin(ids)].sort_values(["gender", "id"])
    refs = load_fixed(df, shard_dir(), str(ROOT / "data_cache"),
                      UrduTokenizer.load(ROOT / "assets" / "tokenizer_grapheme.json"))
    (RES / "E00_teacher" / "audio").mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    rows = []
    for u in refs:
        name = u.key.replace("/", "_")
        sf.write(RES / "E00_teacher" / "audio" / f"{name}.wav", u.wav, 22050)
        text = df.set_index("key").loc[u.key, "text_norm"]
        for sys_name, src in (("teacher", RES / "E00_teacher" / "audio" / f"{name}.wav"),
                              ("nawa4m_pytorch", RES / sel / "audio" / f"{name}.wav"),
                              ("nawa4m_int8_onnx", RES / "E10_onnx_int8" / "audio" / f"{name}.wav"),
                              ("nawa8m_pytorch", RES / "E02_nawa_8m" / "audio" / f"{name}.wav")):
            if src.exists():
                dst = OUT / f"{name}__{sys_name}.wav"
                shutil.copy2(src, dst)
                rows.append({"file": dst.name, "split": "test", "speaker": u.key.split("/")[0], "system": sys_name,
                             "text": text})
    ood = ROOT / "evaluation" / "results_ood" / sel / "audio"
    ood_per = pd.read_csv(ROOT / "evaluation" / "results_ood" / sel / "per_utt.csv")
    for f in sorted(ood.glob("*.wav")) if ood.exists() else []:
        spk, uid = f.stem.split("_", 1)
        dst = OUT / f"fleurs_{f.name}"
        shutil.copy2(f, dst)
        ref = ood_per[(ood_per["id"].astype(str) == uid) & (ood_per["speaker"] == spk)]["ref_text"]
        rows.append({"file": dst.name, "split": "fleurs_ood", "speaker": spk, "system": "nawa4m_pytorch",
                     "text": ref.iloc[0] if len(ref) else ""})
    pd.DataFrame(rows).to_csv(OUT / "index.csv", index=False)
    print(len(rows), "samples written to", OUT)


if __name__ == "__main__":
    main()
