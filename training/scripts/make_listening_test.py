"""Build a blinded MOS listening test (naturalness, 1-5) as a self-contained offline web page.

Clips are copied under random names, presented in a seeded random order without system labels, and the
answer key is written to a separate file that the listener must not open before finishing.

python scripts/make_listening_test.py --n-per-speaker 10
-> listening_test/index.html, listening_test/audio/*.wav, listening_test/KEY_DO_NOT_OPEN.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]
RES = ROOT / "evaluation" / "results"
SYSTEMS = {  # label in the key -> results directory
    "teacher": "E00_teacher",
    "nawa4m": "E01_nawa_4m",
    "nawa4m_int8": "E10_onnx_int8",
    "nawa8m": "E02_nawa_8m",
}
OUT = ROOT / "listening_test"


def teacher_audio(keys: list[str]) -> None:
    from nawa_train.common import load_manifest, shard_dir
    from nawa_train.stream import load_fixed

    from nawa.tokenizer import UrduTokenizer

    m = load_manifest(str(ROOT / "data_cache"))
    df = m[m["key"].isin(keys)]
    out = RES / "E00_teacher" / "audio"
    out.mkdir(parents=True, exist_ok=True)
    for u in load_fixed(df, shard_dir(), str(ROOT / "data_cache"),
                        UrduTokenizer.load(ROOT / "assets" / "tokenizer_grapheme.json")):
        sf.write(out / f"{u.key.replace('/', '_')}.wav", u.wav, 22050)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Nawa listening test</title>
<style>
body{font-family:system-ui,sans-serif;max-width:820px;margin:24px auto;padding:0 16px;color:#222;background:#fff}
.item{border:1px solid #ddd;border-radius:8px;padding:12px;margin:10px 0}.item.done{background:#f3f8f3}
.text{font-size:1.25em;direction:rtl;text-align:right;margin:6px 0 10px}
label{margin-right:14px;cursor:pointer}audio{width:100%}
.bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #eee;z-index:2}
button{font-size:1em;padding:8px 14px}</style></head><body>
<h1>Nawa listening test</h1>
<p>Rate the <b>naturalness</b> of each clip: how much it sounds like a natural human speaker. Do not rate the
content. Use headphones, a fixed volume, and one sitting if possible. You may replay clips.</p>
<p><b>5</b> excellent (completely natural) &middot; <b>4</b> good &middot; <b>3</b> fair &middot;
<b>2</b> poor &middot; <b>1</b> bad (very unnatural)</p>
<div class="bar"><span id="prog"></span> &nbsp; <button onclick="dl()">Download scores (CSV)</button></div>
<div id="items"></div>
<script>
const ITEMS = __ITEMS__;
const KEY = "nawa_mos_v1";
let S = {}; try { S = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
function save(){ try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) {} prog(); }
function prog(){ const n = Object.keys(S).length; document.getElementById("prog").textContent =
  n + " / " + ITEMS.length + " rated"; }
const box = document.getElementById("items");
ITEMS.forEach((it, i) => {
  const d = document.createElement("div"); d.className = "item" + (S[it.clip] ? " done" : "");
  let r = ""; for (let v = 1; v <= 5; v++) r += `<label><input type="radio" name="${it.clip}" value="${v}"
    ${S[it.clip] == v ? "checked" : ""}> ${v}</label>`;
  d.innerHTML = `<b>${i + 1}.</b><div class="text">${it.text}</div>
    <audio controls preload="none" src="audio/${it.clip}.wav"></audio><div>${r}</div>`;
  d.querySelectorAll("input").forEach(x => x.onchange = () => { S[it.clip] = +x.value; d.className = "item done"; save(); });
  box.appendChild(d);
});
prog();
function dl(){
  const rows = ["order,clip,score"].concat(ITEMS.map((it, i) => `${i + 1},${it.clip},${S[it.clip] || ""}`));
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([rows.join("\\n")], {type: "text/csv"}));
  a.download = "nawa_mos_scores.csv"; a.click();
}
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-speaker", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    per = pd.read_csv(RES / "E01_nawa_4m" / "per_utt.csv")
    rng = random.Random(args.seed)
    ids = sorted(per["id"].unique())
    rng.shuffle(ids)
    f_ids, m_ids = ids[: args.n_per_speaker], ids[args.n_per_speaker: 2 * args.n_per_speaker]
    keys = [f"female/{i}" for i in f_ids] + [f"male/{i}" for i in m_ids]
    teacher_audio(keys)
    from nawa.normalize import UrduNormalizer  # noqa: F401  (texts already normalised in per_utt)
    texts = dict(zip(per["key"], per["ref_text"], strict=True))
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "audio").mkdir(parents=True)
    items, key = [], {}
    for k in keys:
        for label, d in SYSTEMS.items():
            src = RES / d / "audio" / f"{k.replace('/', '_')}.wav"
            if not src.exists():
                raise FileNotFoundError(src)
            clip = hashlib.sha1(f"{args.seed}|{k}|{label}".encode()).hexdigest()[:10]
            shutil.copy2(src, OUT / "audio" / f"{clip}.wav")
            items.append({"clip": clip, "text": texts[k]})
            key[clip] = {"key": k, "speaker": k.split("/")[0], "system": label}
    rng.shuffle(items)
    (OUT / "index.html").write_text(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)),
                                    encoding="utf-8")
    (OUT / "KEY_DO_NOT_OPEN.json").write_text(json.dumps({"seed": args.seed, "systems": SYSTEMS, "clips": key},
                                                         indent=1))
    print(f"{len(items)} clips, {len(keys)} sentences x {len(SYSTEMS)} systems -> {OUT}")


if __name__ == "__main__":
    main()
