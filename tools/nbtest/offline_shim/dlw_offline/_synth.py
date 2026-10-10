"""Deterministic synthetic text used by every fake."""
from __future__ import annotations

import random

from . import registry as R


def rng(*key) -> random.Random:
    return random.Random("|".join(map(str, key)))


def sentence(r: random.Random, n_words: int | None = None, label: int | None = None,
             n_labels: int = 2) -> str:
    """A fake sentence. If `label` is given, sprinkle words that make the
    class learnable (positive/negative words for 2 classes, topic words
    for more)."""
    n = n_words or r.randint(6, 16)
    words = [r.choice(R.NEUTRAL_WORDS) for _ in range(n)]
    if label is not None:
        if n_labels == 2:
            pool = R.POS_WORDS if label == 1 else R.NEG_WORDS
        else:
            pool = R.TOPIC_WORDS.get(label % 4, R.NEUTRAL_WORDS)
            words.append(f"cls{label}")  # a class-specific marker token
        for _ in range(max(1, n // 4)):
            words.insert(r.randrange(len(words) + 1), r.choice(pool))
    s = " ".join(words)
    return s[0].upper() + s[1:] + "."


def paragraph(r: random.Random, n_sent: int | None = None, **kw) -> str:
    return " ".join(sentence(r, **kw) for _ in range(n_sent or r.randint(3, 6)))


def corpus(n_lines: int = 2000, seed: str = "corpus") -> str:
    """A Shakespeare-ish plain-text corpus: speaker lines and prose."""
    r = rng(seed)
    out = []
    for i in range(n_lines // 4):
        out.append(r.choice(R.NAMES).upper() + ":")
        out.append(sentence(r))
        out.append(sentence(r))
        out.append("")
    return "\n".join(out) + "\n"


def tokenizer_corpus() -> list[str]:
    r = rng("tok")
    lines = [sentence(r, label=r.randint(0, 1)) for _ in range(600)]
    lines += [sentence(r, label=r.randint(0, 3), n_labels=4) for _ in range(200)]
    lines += [" ".join(R.POS_WORDS + R.NEG_WORDS + R.NEUTRAL_WORDS + R.NAMES)]
    for words in R.TOPIC_WORDS.values():
        lines.append(" ".join(words))
    lines.append("0 1 2 3 4 5 6 7 8 9 10 100 2024 2025 2026 , . ! ? ; : ' \" ( ) - %")
    lines.append("summarize: translate English to German: translate English to French: question: context:")
    return lines
