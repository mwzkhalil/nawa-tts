"""Assemble a self-contained release (no teacher, no aligner) and export ONNX graphs.

python scripts/export_release.py --acoustic experiments/E02_nawa_8m/best.pt \
    --vocoder experiments/E05_voc_gan/last.pt --out exports/nawa_8m
Produces: acoustic.pt, vocoder.pt, tokenizer.json, config.json, nawa_fp32.onnx,
nawa_int8.onnx (dynamic weight quantisation, per channel) and nawa_fp16.onnx when
onnxconverter-common is installed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]
from nawa.model.acoustic import AcousticConfig, NawaAcoustic  # noqa: E402
from nawa.model.vocoder import NawaVocoder, VocoderConfig  # noqa: E402
from nawa.tokenizer import UrduTokenizer  # noqa: E402


class EndToEnd(nn.Module):
    def __init__(self, acoustic: NawaAcoustic, vocoder: NawaVocoder) -> None:
        super().__init__()
        self.acoustic, self.vocoder = acoustic, vocoder

    def forward(self, tokens: torch.Tensor, speaker: torch.Tensor, pace: torch.Tensor) -> torch.Tensor:
        mel, _ = self.acoustic.infer(tokens, speaker, pace=pace)
        return self.vocoder(mel)


def load_acoustic(path: str) -> tuple[NawaAcoustic, dict, UrduTokenizer]:
    st = torch.load(path, map_location="cpu", weights_only=False)
    cfg = st["cfg"]
    stats = json.loads((ROOT / cfg["data"]["dir"] / "stats.json").read_text())
    m = dict(cfg["model"])
    m.update(vocab_size=len(st["vocab"]),
             logf0_mean=[stats["f0"]["female"]["logf0_mean"], stats["f0"]["male"]["logf0_mean"]],
             logf0_std=[stats["f0"]["female"]["logf0_std"], stats["f0"]["male"]["logf0_std"]],
             energy_mean=stats["energy"]["mean"], energy_std=stats["energy"]["std"])
    model = NawaAcoustic(AcousticConfig(**m))
    model.load_state_dict(st["model"])
    return model.eval(), m, UrduTokenizer(st["vocab"], st["strategy"])


def load_vocoder(path: str) -> tuple[NawaVocoder, dict]:
    st = torch.load(path, map_location="cpu", weights_only=False)
    vc = dict(st["cfg"]["vocoder"])
    v = NawaVocoder(VocoderConfig(**vc))
    v.load_state_dict(st["gen"])
    return v.eval(), vc


def export_onnx(model: nn.Module, path: Path, tok: UrduTokenizer) -> None:
    tokens = torch.tensor([tok.encode("پاکستان ایک خوبصورت ملک ہے۔")])
    args = (tokens, torch.tensor([0]), torch.tensor([1.0]))
    torch.onnx.export(model, args, str(path), input_names=["tokens", "speaker", "pace"], output_names=["audio"],
                      dynamic_axes={"tokens": {1: "n_tokens"}, "audio": {1: "n_samples"}}, opset_version=17,
                      dynamo=False)


def fp16_weight_storage(src: Path, dst: Path, min_elems: int = 1024) -> None:
    """Store large FP32 initializers as FP16 and cast them back to FP32 at load time.

    Computation stays in FP32 (CPUs have no fast FP16 path), so this variant measures the effect of halving
    weight precision on storage and quality without changing operator types.
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(src))
    g = m.graph
    new_inits, casts = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= min_elems:
            h = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
            new_inits.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=onnx.TensorProto.FLOAT,
                                          name=init.name + "__cast"))
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acoustic", required=True)
    ap.add_argument("--vocoder", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    acoustic, acfg, tok = load_acoustic(args.acoustic)
    vocoder, vcfg = load_vocoder(args.vocoder)
    sd = {k: v for k, v in acoustic.state_dict().items() if not k.startswith("aligner.")}
    torch.save({"model": sd, "config": acfg}, out / "acoustic.pt")
    torch.save({"model": vocoder.state_dict(), "config": vcfg}, out / "vocoder.pt")
    tok.save(out / "tokenizer.json")
    n_ac, n_voc = acoustic.inference_parameters(), sum(p.numel() for p in vocoder.parameters())
    info = {"sample_rate": 22050, "speakers": {"female": 0, "male": 1}, "acoustic_params": n_ac,
            "vocoder_params": n_voc, "total_params": n_ac + n_voc, "acoustic_checkpoint": args.acoustic,
            "vocoder_checkpoint": args.vocoder, "tokenizer": tok.strategy}
    e2e = EndToEnd(acoustic, vocoder).eval()
    export_onnx(e2e, out / "nawa_fp32.onnx", tok)
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(out / "nawa_fp32.onnx"), str(out / "nawa_int8.onnx"), weight_type=QuantType.QInt8,
                     per_channel=True)
    fp16_weight_storage(out / "nawa_fp32.onnx", out / "nawa_fp16.onnx")
    info["files"] = {p.name: p.stat().st_size for p in sorted(out.iterdir()) if p.is_file()}
    (out / "config.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
