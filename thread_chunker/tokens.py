"""Pluggable token counters. A counter is any callable str -> int.

CharEstimator: dependency-free estimate, chars / chars_per_token * safety, rounded up. Default 4.0 chars/token with
a 1.6 safety factor (= 2.5 chars/token). Forum text measured about 2.7 chars/token on one reference tokenizer
(Qwen3.5-4B), so a bare chars/4 would undercount by about 1.5x and overfill chunks. Measure your own model.

HFTokenizerCounter: exact counts from a Hugging Face tokenizer.json via the `tokenizers` package (optional).
`reference_counter()` loads the tokenizer.json named by $THREAD_CHUNKER_REF_TOKENIZER.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

REF_TOKENIZER_ENV = "THREAD_CHUNKER_REF_TOKENIZER"


def ref_tokenizer_path() -> Path | None:
    value = os.environ.get(REF_TOKENIZER_ENV)
    return Path(value) if value else None


class CharEstimator:
    def __init__(self, chars_per_token: float = 4.0, safety: float = 1.6):
        if chars_per_token <= 0 or safety <= 0:
            raise ValueError("chars_per_token and safety must be > 0")
        self.chars_per_token, self.safety = chars_per_token, safety
        self.name = f"chars/{chars_per_token:g}*{safety:g}"

    def __call__(self, text: str) -> int:
        return math.ceil(len(text) / self.chars_per_token * self.safety)


class HFTokenizerCounter:
    def __init__(self, tokenizer_json: str | Path):
        from tokenizers import Tokenizer  # optional dependency; ImportError is the caller's signal
        self.path = Path(tokenizer_json)
        self._tok = Tokenizer.from_file(str(self.path))
        self.name = f"hf:{self.path.parent.name[:12]}"

    def __call__(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False).ids)


def reference_counter() -> HFTokenizerCounter:
    """Exact counter for the tokenizer.json at $THREAD_CHUNKER_REF_TOKENIZER. Raises FileNotFoundError when the
    variable is unset or the file is missing, ImportError without `tokenizers` (never a silent fallback: a caller
    that wants the estimator asks for it)."""
    path = ref_tokenizer_path()
    if path is None:
        raise FileNotFoundError(f"set {REF_TOKENIZER_ENV} to a tokenizer.json path")
    if not path.exists():
        raise FileNotFoundError(str(path))
    return HFTokenizerCounter(path)
