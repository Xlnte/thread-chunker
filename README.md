# thread_chunker

Split a long forum thread along its **reply tree**, so that an LLM extractor can read it in pieces without ever
cutting a reply chain, then merge the per-piece results. Pure Python, no dependencies (`tokenizers` optional).

## What a chunk is

- The original post (title + body, as the caller renders it) **opens every chunk**.
- Then whole top-level comment subtrees (a comment with all its descendants), first-fit packed in canonical order
  until the budget (default 24,000 tokens, counting the caller's fixed prompt overhead) is reached.
- A subtree larger than the budget is split **at its child subtrees**, recursively. Each piece carries its ancestor
  chain as *context*, so every root-to-leaf chain still sits whole inside one chunk. Context items repeat;
  ownership does not: every comment is **owned** by exactly one chunk (`Chunk.owned_ids`).
- A single comment larger than the budget stays whole and is flagged (`oversize_ids`); a chain whose ancestors plus
  one leaf exceed the budget stays whole and is flagged (`chain_over_ids`). Both mark the chunk `over_budget`.
  **Nothing is ever truncated.**
- Orphans (parent not in the thread) become top-level (`orphan_ids`); parent cycles are broken (`cycle_ids`).
  `parent_id=None` means top-level, so a thread with no parent data is chunked flat in the given order.
- Deterministic: same input order and texts -> same chunks (`ChunkPlan.signature()`).
- A thread that fits the budget comes back as one chunk with `plan.chunked == False`.

## Use

```python
import thread_chunker as tc

post = tc.Item("p1", "op", "Title\nbody")
comments = [tc.Item("c1", "u1", "...", "p1"), tc.Item("c2", "u2", "...", "c1")]
plan = tc.chunk_thread(post, comments, budget_tokens=24000, overhead_tokens=900)   # CharEstimator by default
for ch in plan.chunks:
    results.append(extract(ch.items))          # one model call per chunk
merged = tc.merge_signals(results)             # first occurrence of (source_item_id, normalised quote) wins
```

Token counters are any `str -> int` callable:

| Counter | Use |
|---|---|
| `CharEstimator()` | default, `ceil(chars / 4 * 1.6)` = 2.5 chars/token. Deliberately high: forum text measured about 2.7 chars/token on one reference tokenizer. Measure your own model. |
| `HFTokenizerCounter(path)` | exact counts from a `tokenizer.json` (needs `tokenizers`) |
| `reference_counter()` | the `tokenizer.json` named by `THREAD_CHUNKER_REF_TOKENIZER` |

`from_redditbench_canonical(dict)` converts a canonical thread dict (see its docstring) into `(post, comments)`.

## Install

```bash
pip install "thread_chunker @ git+https://github.com/Xlnte/thread-chunker.git@main"
```

Requires Python 3.10 or later.

## Test

```bash
pip install -e ".[test]"
pytest
```

The tests use synthetic threads only (`tests/synthetic.py`).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
