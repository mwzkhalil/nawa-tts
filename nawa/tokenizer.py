"""Grapheme tokenizers for normalized Urdu text.

Two strategies are provided:

* ``grapheme``: one token per Unicode character of the normalized text.
* ``aspirate``: identical, except that a consonant followed by do-chashmi he
  (``ھ``) is merged into a single token (e.g. ``کھ``, ``بھ``, ``ٹھ``). Urdu
  aspirated stops are single phonemes written as two letters, so this hybrid
  representation exposes them to the model as atomic units without relying on
  an unverified grapheme-to-phoneme system.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

PAD, UNK = "<pad>", "<unk>"
SPECIALS = [PAD, UNK]
ASPIRATED_BASES = set("بپتٹجچدڈڑکگلمنرو")
DO_CHASHMI = "ھ"


def split_units(text: str, strategy: str) -> list[str]:
    if strategy == "grapheme":
        return list(text)
    if strategy == "aspirate":
        units: list[str] = []
        for c in text:
            if c == DO_CHASHMI and units and units[-1] in ASPIRATED_BASES:
                units[-1] = units[-1] + c
            else:
                units.append(c)
        return units
    raise ValueError(f"unknown tokenization strategy: {strategy!r}")


class UrduTokenizer:
    def __init__(self, symbols: list[str], strategy: str = "grapheme") -> None:
        if symbols[: len(SPECIALS)] != SPECIALS:
            raise ValueError("symbol table must start with <pad>, <unk>")
        self.symbols = symbols
        self.strategy = strategy
        self.stoi = {s: i for i, s in enumerate(symbols)}

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self.symbols)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(u, self.unk_id) for u in split_units(text, self.strategy)]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.symbols[i] for i in ids if i > 1)

    @classmethod
    def build(cls, texts: Iterable[str], strategy: str = "grapheme", min_count: int = 3) -> UrduTokenizer:
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(split_units(t, strategy))
        symbols = SPECIALS + sorted(s for s, c in counts.items() if c >= min_count)
        return cls(symbols, strategy)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"strategy": self.strategy, "symbols": self.symbols}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> UrduTokenizer:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["symbols"], d["strategy"])
