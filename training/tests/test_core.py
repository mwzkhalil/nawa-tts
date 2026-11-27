"""Unit tests for the Nawa frontend, tokenizer, splits, aligner, model shapes, losses and export."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from nawa_train.manifest import FilterConfig, text_split

from nawa.model.acoustic import AcousticConfig, NawaAcoustic, length_regulate
from nawa.model.aligner import _mas, beta_binomial_prior_torch, forward_sum_loss
from nawa.model.vocoder import ISTFT, NawaVocoder, VocoderConfig
from nawa.normalize import UrduNormalizer, number_to_urdu
from nawa.tokenizer import UrduTokenizer, split_units

N = UrduNormalizer()


# ---------------------------------------------------------------- normalisation
def test_arabic_codepoints_are_canonicalised() -> None:
    assert N("كيا") == "کیا"  # Arabic kaf/yeh -> Urdu keheh/farsi yeh
    assert N("وه") == "وہ"  # Arabic heh -> heh goal
    assert N("ﷲ") == "اللہ"  # ligature expanded by NFKC


def test_aspirated_and_retroflex_letters_survive() -> None:
    s = "بھائی ٹھنڈا ڈھول گھر"
    assert N(s) == s


def test_diacritics_removed_and_punctuation_reduced() -> None:
    assert N("مُجرم") == "مجرم"
    assert N("کیا؟  ہاں!!  (جی)") == "کیا؟ ہاں! جی"
    assert N("پاکستان ایک خوبصورت ملک ہے.") == "پاکستان ایک خوبصورت ملک ہے۔"


@pytest.mark.parametrize("n,words", [(0, "صفر"), (11, "گیارہ"), (49, "انچاس"), (99, "ننانوے"), (100, "ایک سو"),
                                     (2026, "دو ہزار چھبیس"), (150000, "ایک لاکھ پچاس ہزار"),
                                     (12000000, "ایک کروڑ بیس لاکھ")])
def test_number_words(n: int, words: str) -> None:
    assert number_to_urdu(n) == words


def test_digits_expanded_in_text() -> None:
    assert N("سال ۲۰۲۶ میں") == "سال دو ہزار چھبیس میں"
    assert N("3.5") == "تین اعشاریہ پانچ"


def test_latin_is_dropped() -> None:
    assert N("hello دنیا") == "دنیا"


# ---------------------------------------------------------------- tokenizer
def test_aspirate_strategy_merges_digraphs() -> None:
    assert split_units("بھائی", "aspirate") == ["بھ", "ا", "ئ", "ی"]
    assert split_units("بھائی", "grapheme") == ["ب", "ھ", "ا", "ئ", "ی"]
    assert split_units("ھا", "aspirate") == ["ھ", "ا"]  # no base consonant


def test_tokenizer_roundtrip(tmp_path) -> None:
    tok = UrduTokenizer.build(["کھانا کھاؤ", "بھائی"] * 3, "aspirate", min_count=1)
    ids = tok.encode("کھانا")
    assert tok.decode(ids) == "کھانا"
    tok.save(tmp_path / "t.json")
    assert UrduTokenizer.load(tmp_path / "t.json").symbols == tok.symbols
    assert tok.encode("ژ") == [tok.unk_id]


# ---------------------------------------------------------------- splits
def test_split_is_function_of_normalized_text() -> None:
    cfg = FilterConfig()
    texts = [f"جملہ نمبر {i}" for i in range(3000)]
    splits = [text_split(N(t), cfg) for t in texts]
    assert {"train", "val", "test"} <= set(splits)
    # parallel female/male copies of a sentence always share a split
    assert all(text_split(N(t), cfg) == s for t, s in zip(texts, splits))
    frac = pd.Series(splits).value_counts(normalize=True)
    assert 0.003 < frac["test"] < 0.02


# ---------------------------------------------------------------- alignment
def test_mas_is_monotonic_and_covers_all_tokens() -> None:
    rng = np.random.default_rng(0)
    la = np.log(rng.random((40, 9)) + 1e-3)
    path = _mas(la)
    assert path.sum(1).tolist() == [1] * 40  # one token per frame
    idx = path.argmax(1)
    assert idx[0] == 0 and idx[-1] == 8 and np.all(np.diff(idx) >= 0) and np.all(np.diff(idx) <= 1)


def test_prior_rows_sum_to_one() -> None:
    p = beta_binomial_prior_torch(torch.tensor([7, 4]), torch.tensor([30, 12]), 30, 7)
    assert torch.allclose(p[0].sum(1), torch.ones(30), atol=1e-4)
    assert torch.allclose(p[1, :12].sum(1), torch.ones(12), atol=1e-4)
    assert p[1, 12:].abs().sum() == 0


def test_forward_sum_loss_finite() -> None:
    lp = torch.log_softmax(torch.randn(2, 1, 20, 6), -1)
    loss = forward_sum_loss(lp, torch.tensor([6, 4]), torch.tensor([20, 15]))
    assert torch.isfinite(loss)


# ---------------------------------------------------------------- model
def tiny_model(**kw) -> NawaAcoustic:
    cfg = AcousticConfig(vocab_size=20, d_model=32, n_heads=2, ffn_dim=64, enc_layers=1, dec_layers=1,
                         predictor_dim=32, **kw)
    return NawaAcoustic(cfg)


def fake_batch(B: int = 2) -> dict:
    tl, ml = torch.tensor([6, 4]), torch.tensor([30, 18])
    tokens = torch.zeros(B, 6, dtype=torch.long)
    tokens[0, :6] = torch.arange(2, 8)
    tokens[1, :4] = torch.arange(2, 6)
    mel = torch.randn(B, 80, 30)
    f0 = torch.rand(B, 30) * 200 + 100
    return {"tokens": tokens, "token_lens": tl, "mel": mel, "mel_lens": ml, "f0": f0, "speaker": torch.tensor([0, 1])}


@pytest.mark.parametrize("kw", [{}, {"use_variance": False}, {"use_speaker": False}])
def test_training_forward_shapes_and_durations(kw) -> None:
    m = tiny_model(**kw)
    loss, parts = m(fake_batch(), bin_weight=1.0)
    loss.backward()
    assert parts["mel_pred"].shape == (2, 80, 30)
    # MAS durations sum to the mel length of each utterance
    assert parts["durations"].sum(1).tolist() == [30.0, 18.0]


def test_speaker_conditioning_changes_output() -> None:
    torch.manual_seed(0)
    m = tiny_model().eval()
    t = torch.tensor([[2, 3, 4, 5]])
    d = torch.tensor([[3.0, 2.0, 4.0, 1.0]])
    a, _ = m.infer(t, torch.tensor([0]), durations=d)
    b, _ = m.infer(t, torch.tensor([1]), durations=d)
    assert a.shape == (1, 80, 10)
    assert not torch.allclose(a, b)


def test_length_regulate() -> None:
    h = torch.arange(3).float()[None, :, None]
    out = length_regulate(h, torch.tensor([2, 0, 3]))
    assert out[0, :, 0].tolist() == [0, 0, 2, 2, 2]


# ---------------------------------------------------------------- vocoder
def test_istft_matches_torch() -> None:
    x = torch.randn(2, 256 * 40)
    w = torch.hann_window(1024)
    spec = torch.stft(x, 1024, 256, 1024, w, center=True, return_complex=True)
    y = ISTFT(1024, 256)(spec.real, spec.imag)
    ref = torch.istft(spec, 1024, 256, 1024, w, center=True)
    n = min(y.shape[1], ref.shape[1])
    assert torch.allclose(y[:, 1024:n - 1024], ref[:, 1024:n - 1024], atol=1e-4)


def test_vocoder_output_length() -> None:
    v = NawaVocoder(VocoderConfig(dim=32, intermediate=64, layers=1))
    assert v(torch.randn(1, 80, 11)).shape == (1, 2560)


def test_onnx_export_runs(tmp_path) -> None:
    ort = pytest.importorskip("onnxruntime")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_release import EndToEnd

    m = EndToEnd(tiny_model().eval(), NawaVocoder(VocoderConfig(dim=32, intermediate=64, layers=1)).eval()).eval()
    args = (torch.tensor([[2, 3, 4, 5, 6]]), torch.tensor([1]), torch.tensor([1.0]))
    torch.onnx.export(m, args, str(tmp_path / "m.onnx"), input_names=["tokens", "speaker", "pace"],
                      output_names=["audio"], dynamic_axes={"tokens": {1: "n"}, "audio": {1: "s"}}, opset_version=17,
                      dynamo=False)
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"))
    out = sess.run(None, {"tokens": np.array([[2, 3, 4]], dtype=np.int64), "speaker": np.array([0], dtype=np.int64),
                          "pace": np.array([1.0], dtype=np.float32)})[0]
    with torch.no_grad():
        ref = m(torch.tensor([[2, 3, 4]]), torch.tensor([0]), torch.tensor([1.0])).numpy()
    assert out.shape == ref.shape
    assert np.allclose(out, ref, atol=1e-3)


def test_self_attention_matches_torch_mha() -> None:
    from nawa.model.acoustic import SelfAttention

    torch.manual_seed(0)
    ref = torch.nn.MultiheadAttention(32, 2, batch_first=True).eval()
    mine = SelfAttention(32, 2, 0.0).eval()
    mine.load_state_dict(ref.state_dict())  # identical parameter names
    x = torch.randn(2, 7, 32)
    mask = torch.tensor([[True] * 7, [True] * 4 + [False] * 3])
    a, _ = ref(x, x, x, key_padding_mask=~mask, need_weights=False)
    b = mine(x, key_padding_mask=~mask)
    assert torch.allclose(a[mask], b[mask], atol=1e-5)
