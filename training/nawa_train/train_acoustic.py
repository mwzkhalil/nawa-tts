"""Stage 1: train the speaker-conditioned acoustic model with a jointly learned aligner.

python -m nawa_train.train_acoustic --config configs/nawa_8m.yaml --exp E02_nawa_8m
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import torch
from torch.utils.data import DataLoader

from nawa.model.acoustic import AcousticConfig, NawaAcoustic, describe_parameters
from nawa.model.audio import LogMel
from nawa_train.common import (
    ROOT,
    JsonlLogger,
    cosine_lr,
    latest_checkpoint,
    load_manifest,
    load_stats,
    load_tokenizer,
    save_checkpoint,
    shard_dir,
    to_device,
)
from nawa_train.config import git_commit, load_config, seed_everything
from nawa_train.stream import AcousticStream, collate_acoustic, load_fixed


def build_model(cfg: dict, vocab: int, stats: dict) -> NawaAcoustic:
    m = dict(cfg["model"])
    m.update(vocab_size=vocab,
             logf0_mean=[stats["f0"]["female"]["logf0_mean"], stats["f0"]["male"]["logf0_mean"]],
             logf0_std=[stats["f0"]["female"]["logf0_std"], stats["f0"]["male"]["logf0_std"]],
             energy_mean=stats["energy"]["mean"], energy_std=stats["energy"]["std"])
    return NawaAcoustic(AcousticConfig(**m))


@torch.no_grad()
def validate(model: NawaAcoustic, batches: list[dict], device: torch.device) -> dict[str, float]:
    model.eval()
    acc: dict[str, float] = {}
    for b in batches:
        _, losses = model(to_device(b, device), bin_weight=1.0)
        for k, v in losses.items():
            if v.dim() == 0:
                acc[k] = acc.get(k, 0.0) + float(v) / len(batches)
    model.train()
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    tc = cfg["train_acoustic"]
    seed_everything(cfg["seed"])
    exp_dir = ROOT / "experiments" / args.exp
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = str(ROOT / cfg["data"]["dir"])
    manifest, stats = load_manifest(data_dir), load_stats(data_dir)
    tok = load_tokenizer(cfg["data"]["tokenizer"])
    shards = shard_dir()
    train_df = manifest[manifest["split"] == "train"]
    if tc.get("max_train_utts"):
        train_df = train_df.sample(n=min(len(train_df), tc["max_train_utts"]), random_state=cfg["seed"])
    val_df = manifest[manifest["split"] == "val"].groupby("gender").head(tc["n_val"] // 2)

    model = build_model(cfg, len(tok), stats).to(device)
    n_inf = model.inference_parameters()
    print(f"inference params {n_inf:,}  groups {describe_parameters(model)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], betas=(0.9, 0.98), weight_decay=1e-6)

    step = 0
    best = float("inf")
    ck = latest_checkpoint(exp_dir)
    if ck:
        st = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, best = st["step"], st.get("best", best)
        print(f"resumed from {ck} at step {step}", flush=True)

    ds = AcousticStream(train_df, shards, data_dir, tok, seed=cfg["seed"] + step,
                        max_frames=tc["max_frames"], max_batch=tc["max_batch"])
    loader = DataLoader(ds, batch_size=None, num_workers=tc["workers"], prefetch_factor=4, persistent_workers=True,
                        pin_memory=True)
    mel_fn = LogMel()
    val_utts = load_fixed(val_df, shards, data_dir, tok)
    val_batches = [collate_acoustic(val_utts[i : i + 16], mel_fn) for i in range(0, len(val_utts), 16)]

    meta = {"exp": args.exp, "config_path": args.config, "overrides": args.overrides, "seed": cfg["seed"],
            "git_commit": git_commit(), "dataset": "mahwizzzz/sig", "manifest_version": stats.get("manifest_version"),
            "n_train_utts": len(train_df), "inference_params": n_inf,
            "param_groups": describe_parameters(model), "device": torch.cuda.get_device_name() if device.type == "cuda"
            else platform.processor(), "torch": torch.__version__}
    (exp_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    logger = JsonlLogger(exp_dir / "train_log.jsonl")
    model.train()
    t0 = time.time()
    it = iter(loader)
    skipped = 0
    while step < tc["steps"]:
        batch = to_device(next(it), device)
        lr = cosine_lr(step, tc["lr"], tc["warmup"], tc["steps"])
        for g in opt.param_groups:
            g["lr"] = lr
        bw = 0.0 if step < tc["bin_start"] else min(1.0, (step - tc["bin_start"]) / tc["bin_ramp"])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, parts = model(batch, bin_weight=bw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        if torch.isfinite(gn) and torch.isfinite(loss):
            opt.step()
        else:  # skip the update and record it rather than corrupting Adam moments
            skipped += 1
        step += 1
        if step % tc["log_every"] == 0:
            logger.log(step=step, split="train", lr=lr, loss=float(loss.detach()), grad_norm=float(gn), bin_w=bw,
                       **{k: float(v) for k, v in parts.items() if v.dim() == 0},
                       frames=int(batch["mel_lens"].sum()), skipped=skipped, sps=round(tc["log_every"] / (time.time() - t0), 2))
            print(f"step {step} loss {float(loss):.3f} mel {float(parts['mel']):.3f} "
                  f"dur {float(parts['dur']):.3f} align {float(parts['align']):.3f}", flush=True)
            t0 = time.time()
        if step % tc["eval_every"] == 0 or step == tc["steps"]:
            v = validate(model, val_batches, device)
            logger.log(step=step, split="val", **v)
            print(f"[val] step {step} {json.dumps({k: round(x, 4) for k, x in v.items()})}", flush=True)
            if v["mel"] < best:
                best = v["mel"]
                save_checkpoint(exp_dir / "best.pt", model=model.state_dict(), step=step, val=v, cfg=cfg,
                                vocab=tok.symbols, strategy=tok.strategy)
            save_checkpoint(exp_dir / "last.pt", model=model.state_dict(), opt=opt.state_dict(), step=step,
                            best=best, cfg=cfg, vocab=tok.symbols, strategy=tok.strategy)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
