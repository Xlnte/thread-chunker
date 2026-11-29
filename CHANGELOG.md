# Changelog

## 0.1.1
- Parent-cycle breaking walks each unreached node up to the loop and breaks the loop at its member earliest in
  input order, so a comment hanging below a cycle keeps its parent and chain.
- `THREAD_CHUNKER_REF_TOKENIZER` selects the reference tokenizer for `reference_counter()`.

## 0.1.0
- First release: `chunk_thread`, `merge_signals`, `unit_key`, `CharEstimator`, `HFTokenizerCounter`,
  `reference_counter`, `from_redditbench_canonical`.
