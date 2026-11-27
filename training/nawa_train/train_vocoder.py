"""Stages 2-3: train the compact vocoder on teacher waveforms.

Stage ``spectral``: log-mel L1 + multi-resolution STFT only (experiment E04).
Stage ``gan``: continues from the spectral checkpoint and adds multi-period and
multi-resolution critics with least-squares and feature-matching losses (E05).

python -m nawa_train.train_vocoder --config configs/base.yaml --exp E04_voc_spectral --stage spectral
python -m nawa_train.train_vocoder --config configs/base.yaml --exp E05_voc_gan --stage gan \
    --init experiments/E04_voc_spectral/last.pt
"""

from __future__ import annotations

import argparse
import json
import time

import soundfile as sf
import torch
from torch.utils.data import DataLoader

from nawa.model.audio import LogMel
from nawa.model.vocoder import NawaVocoder, VocoderConfig
from nawa_train.common import (
    ROOT,
    JsonlLogger,
    latest_checkpoint,
    load_manifest,
    load_stats,
    load_tokenizer,
    save_checkpoint,
    shard_dir,
    to_device,
)
from nawa_train.config import git_commit, load_config, seed_everything
from nawa_train.discriminators import (
    Critics,
    discriminator_loss,
    feature_matching_loss,
    generator_adv_loss,
)
from nawa_train.losses import MelLoss, MultiResolutionSTFTLoss
from nawa_train.stream import VocoderStream, load_fixed


@torch.no_grad()
def validate(gen: NawaVocoder, utts: list, mel_fn: LogMel, mel_loss: MelLoss, stft_loss: MultiResolutionSTFTLoss,
             device: torch.device, out_dir=None) -> dict[str, float]:
    gen.eval()
    tot = {"val_mel": 0.0, "val_stft": 0.0}
    for i, u in enumerate(utts):
        wav = torch.from_numpy(u.wav).to(device)[None]
        mel = mel_fn(wav)
        y = gen(mel)
        ref = wav[:, : y.shape[1]]
        tot["val_mel"] += float(mel_loss(y, ref)) / len(utts)
        tot["val_stft"] += float(stft_loss(y, ref)) / len(utts)
        if out_dir is not None and i < 4:
            out_dir.mkdir(parents=True, exist_ok=True)
            sf.write(out_dir / f"{u.key.replace('/', '_')}.wav", y[0].float().cpu().numpy(), 22050)
    gen.train()
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--stage", choices=["spectral", "gan"], required=True)
    ap.add_argument("--init", default=None, help="generator checkpoint to start from (gan stage)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    vc = cfg["train_vocoder"]
    sc = vc[args.stage]
    seed_everything(cfg["seed"])
    exp_dir = ROOT / "experiments" / args.exp
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data_dir = str(ROOT / cfg["data"]["dir"])
    manifest, stats = load_manifest(data_dir), load_stats(data_dir)
    tok = load_tokenizer(cfg["data"]["tokenizer"])
    shards = shard_dir()
    train_df = manifest[manifest["split"] == "train"]
    val_df = manifest[manifest["split"] == "val"].groupby("gender").head(vc["n_val"] // 2)

    gen = NawaVocoder(VocoderConfig(**cfg["vocoder"])).to(device)
    n_gen = sum(p.numel() for p in gen.parameters())
    critics = Critics().to(device) if args.stage == "gan" else None
    opt_g = torch.optim.AdamW(gen.parameters(), lr=sc["lr"], betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(critics.parameters(), lr=sc["lr"], betas=(0.8, 0.99)) if critics else None
    mel_fn, mel_loss, stft_loss = LogMel().to(device), MelLoss().to(device), MultiResolutionSTFTLoss().to(device)

    step = 0
    ck = latest_checkpoint(exp_dir)
    if ck:
        st = torch.load(ck, map_location=device, weights_only=False)
        gen.load_state_dict(st["gen"])
        opt_g.load_state_dict(st["opt_g"])
        if critics:
            critics.load_state_dict(st["critics"])
            opt_d.load_state_dict(st["opt_d"])
        step = st["step"]
        print(f"resumed {ck} step {step}", flush=True)
    elif args.init:
        init = torch.load(args.init, map_location=device, weights_only=False)
        gen.load_state_dict(init["gen"])
        if critics is not None and "critics" in init:  # continuing an adversarial run keeps its critics
            critics.load_state_dict(init["critics"])
            print("initialised critics from the same checkpoint", flush=True)
        print(f"initialised generator from {args.init}", flush=True)

    meta = {"exp": args.exp, "stage": args.stage, "init": args.init, "seed": cfg["seed"], "git_commit": git_commit(),
            "manifest_version": stats.get("manifest_version"), "generator_params": n_gen,
            "critic_params": sum(p.numel() for p in critics.parameters()) if critics else 0,
            "device": torch.cuda.get_device_name(), "torch": torch.__version__, "overrides": args.overrides}
    (exp_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)

    ds = VocoderStream(train_df, shards, data_dir, tok, seed=cfg["seed"] + step,
                       segment=sc.get("segment", vc["segment"]),
                       batch_size=sc.get("batch_size", vc["batch_size"]))
    loader = DataLoader(ds, batch_size=None, num_workers=vc["workers"], prefetch_factor=4, persistent_workers=True,
                        pin_memory=True)
    val_utts = load_fixed(val_df, shards, data_dir, tok)
    logger = JsonlLogger(exp_dir / "train_log.jsonl")
    sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=sc.get("lr_decay", 1.0), last_epoch=-1)
    it = iter(loader)
    t0 = time.time()
    while step < sc["steps"]:
        b = to_device(next(it), device)
        wav = b["wav"]
        y_hat = gen(b["mel"])
        wav = wav[:, : y_hat.shape[1]]
        l_mel = mel_loss(y_hat, wav)
        l_stft = stft_loss(y_hat, wav)
        logs = {"mel": float(l_mel), "stft": float(l_stft)}
        if critics is None:
            loss_g = l_mel + l_stft
        else:
            amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=sc.get("bf16_critics", False))
            with amp:
                real_o, _ = critics(wav)
                fake_o, _ = critics(y_hat.detach())
            loss_d = discriminator_loss([o.float() for o in real_o], [o.float() for o in fake_o])
            if not torch.isfinite(loss_d):
                raise FloatingPointError(f"non-finite critic loss at step {step}")
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(critics.parameters(), 10.0)
            opt_d.step()
            with torch.no_grad(), amp:
                _, real_f = critics(wav)
            with amp:
                fake_o, fake_f = critics(y_hat)
            l_adv = generator_adv_loss([o.float() for o in fake_o])
            l_fm = feature_matching_loss([[f.float() for f in fs] for fs in real_f],
                                         [[f.float() for f in fs] for fs in fake_f])
            loss_g = sc["w_mel"] * l_mel + sc["w_stft"] * l_stft + l_adv + sc["w_fm"] * l_fm
            logs.update(adv=float(l_adv), fm=float(l_fm), d=float(loss_d))
        if not torch.isfinite(loss_g):
            raise FloatingPointError(f"non-finite generator loss at step {step}")
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        gn = torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
        opt_g.step()
        step += 1
        if step % 1000 == 0:
            sched_g.step()
        if step % vc["log_every"] == 0:
            logger.log(step=step, split="train", loss_g=float(loss_g), grad_norm=float(gn),
                       lr=opt_g.param_groups[0]["lr"], sps=round(vc["log_every"] / (time.time() - t0), 2), **logs)
            print(f"step {step} " + " ".join(f"{k} {v:.3f}" for k, v in logs.items()), flush=True)
            t0 = time.time()
        if step % vc["eval_every"] == 0 or step == sc["steps"]:
            v = validate(gen, val_utts, mel_fn, mel_loss, stft_loss, device, exp_dir / "samples" / f"{step:07d}")
            logger.log(step=step, split="val", **v)
            print(f"[val] step {step} {v}", flush=True)
            state = {"gen": gen.state_dict(), "opt_g": opt_g.state_dict(), "step": step, "cfg": cfg, "val": v}
            if critics:
                state.update(critics=critics.state_dict(), opt_d=opt_d.state_dict())
            save_checkpoint(exp_dir / "last.pt", **state)
            if step % vc["keep_every"] == 0:
                save_checkpoint(exp_dir / f"gen_{step:07d}.pt", gen=gen.state_dict(), step=step, cfg=cfg, val=v)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
