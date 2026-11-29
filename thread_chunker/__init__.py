"""thread_chunker: split long forum threads along the reply tree for per-chunk LLM extraction."""
from .adapters import from_redditbench_canonical
from .core import (
    DEFAULT_BUDGET_TOKENS,
    Chunk,
    ChunkPlan,
    Item,
    MergeResult,
    PostTooLargeError,
    chunk_thread,
    default_render,
    merge_signals,
    unit_key,
)
from .tokens import CharEstimator, HFTokenizerCounter, reference_counter

__version__ = "0.1.1"
__all__ = [
    "DEFAULT_BUDGET_TOKENS",
        "CharEstimator",
    "Chunk",
    "ChunkPlan",
    "HFTokenizerCounter",
    "Item",
    "MergeResult",
    "PostTooLargeError",
    "__version__",
    "chunk_thread",
    "default_render",
    "from_redditbench_canonical",
    "merge_signals",
    "reference_counter",
    "unit_key",
]
