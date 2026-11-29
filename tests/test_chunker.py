"""thread_chunker tests. Pure, no network, no model calls."""
import random

import pytest
from synthetic import load

from thread_chunker import (
    CharEstimator,
    Item,
    PostTooLargeError,
    chunk_thread,
    from_redditbench_canonical,
    merge_signals,
    unit_key,
)

GIANT = ("SYN-ORPHANS", "SYN-DEEP", "SYN-WIDE")
SMALL = "SYN-SMALL"


def words(n, tag="w"):
    return " ".join(f"{tag}{i}" for i in range(n))


def count_words(text):  # 1 token per whitespace word: makes budgets easy to reason about in synthetic tests
    return len(text.split())


def render(it):
    return it.body


POST = Item("op", "alice", words(10, "p"))


def chain_ok(plan, post, comments):
    """Every item a chunk holds has its whole ancestor chain (up to the post) in the same chunk."""
    parent = {c.id: c.parent_id for c in comments}
    for ch in plan.chunks:
        ids = {it.id for it in ch.items}
        assert ch.items[0].id == post.id
        for i in ids - {post.id}:
            p = parent[i]
            while p is not None and p != post.id and p in parent and p not in plan.orphan_ids:
                assert p in ids, f"chunk {ch.index}: {i} present but ancestor {p} missing"
                if p in plan.cycle_ids:          # its parent link was broken: it is a root now
                    break
                p = parent[p]


def owned_partition(plan, comments):
    seen = []
    for ch in plan.chunks:
        seen.extend(ch.owned_ids)
    assert sorted(seen) == sorted(c.id for c in comments), "every comment owned by exactly one chunk"
    assert len(seen) == len(set(seen))


def context_after_owner(plan):
    """A context item never appears in a chunk before the chunk that owns it (first-fit packing guarantees it:
    the owner's piece was placed first and needs no more room than any piece that carries it as context). This is
    what makes merge_signals' first-chunk-wins rule equal to owning-chunk-wins."""
    owner = {i: ch.index for ch in plan.chunks for i in ch.owned_ids}
    for ch in plan.chunks:
        for i in ch.context_ids:
            assert owner[i] < ch.index, f"chunk {ch.index}: context {i} precedes its owner chunk {owner[i]}"


# ---------------------------------------------------------------- synthetic trees
def tree():
    # a(30) -> a1(30) -> a1x(30) ; a -> a2(30) ; b(30) ; c(30) -> c1(30)
    spec = [("a", None), ("a1", "a"), ("a1x", "a1"), ("a2", "a"), ("b", None), ("c", None), ("c1", "c")]
    return [Item(i, "u", words(30, i), p or "op") for i, p in spec]


def test_whole_thread_fits_is_one_chunk_not_chunked():
    cs = tree()
    plan = chunk_thread(POST, cs, budget_tokens=10_000, count_tokens=count_words, render=render)
    assert not plan.chunked and len(plan.chunks) == 1
    assert [it.id for it in plan.chunks[0].items] == ["op"] + [c.id for c in cs]


def test_subtrees_never_split_when_they_fit():
    cs = tree()
    # post 10 + sep; subtrees: a = 4*31=124, b = 31, c = 62 ; avail 130 -> a | b+c
    plan = chunk_thread(POST, cs, budget_tokens=141, count_tokens=count_words, render=render, sep_tokens=1)
    assert plan.chunked
    assert [[it.id for it in ch.items] for ch in plan.chunks] == [["op", "a", "a1", "a1x", "a2"],
                                                                  ["op", "b", "c", "c1"]]
    assert plan.split_root_ids == [] and plan.oversize_ids == []
    owned_partition(plan, cs)
    chain_ok(plan, POST, cs)


def test_post_repeated_in_every_chunk():
    cs = tree()
    plan = chunk_thread(POST, cs, budget_tokens=80, count_tokens=count_words, render=render, sep_tokens=1)
    assert len(plan.chunks) > 1
    assert all(ch.items[0] == POST for ch in plan.chunks)


def test_budget_respected_unless_flagged():
    cs = tree()
    for budget in (75, 80, 100, 141, 200):
        plan = chunk_thread(POST, cs, budget_tokens=budget, count_tokens=count_words, render=render, sep_tokens=1)
        for ch in plan.chunks:
            assert ch.tokens <= budget or ch.over_budget
            if ch.over_budget:
                assert ch.oversize_ids or ch.chain_over_ids, "an over-budget chunk must name why"
        owned_partition(plan, cs)
        chain_ok(plan, POST, cs)


def test_oversize_subtree_split_at_children_keeps_chains_whole():
    cs = tree()
    # avail = 110-11 = 99: subtree a (124) cannot fit -> split at its children; a1 subtree with context a = 93 fits
    plan = chunk_thread(POST, cs, budget_tokens=110, count_tokens=count_words, render=render, sep_tokens=1)
    assert plan.split_root_ids == ["a"] and plan.chain_over_ids == [] and plan.oversize_ids == []
    assert all(ch.tokens <= 110 for ch in plan.chunks)
    chain_ok(plan, POST, cs)
    owned_partition(plan, cs)
    holder = {i: ch for ch in plan.chunks for i in ch.owned_ids}
    assert holder["a2"] is not holder["a"]
    assert "a" in {it.id for it in holder["a2"].items}, "ancestor repeated as context"
    assert "a" in holder["a2"].context_ids


def test_chain_longer_than_budget_kept_whole_and_flagged():
    cs = tree()
    # avail = 69: chain a -> a1 -> a1x costs 93; never cut, so its chunk runs over budget and is flagged
    plan = chunk_thread(POST, cs, budget_tokens=80, count_tokens=count_words, render=render, sep_tokens=1)
    assert plan.split_root_ids == ["a", "a1"]
    assert plan.chain_over_ids == ["a1x"] and plan.oversize_ids == []
    ch = next(c for c in plan.chunks if "a1x" in c.owned_ids)
    assert ch.over_budget and [it.id for it in ch.items] == ["op", "a", "a1", "a1x"]
    chain_ok(plan, POST, cs)
    owned_partition(plan, cs)


def test_single_comment_larger_than_budget_stays_whole_and_flagged():
    big = Item("big", "u", words(500, "x"), "op")
    cs = [Item("s", "u", words(5), "op"), big, Item("big-r", "u", words(5), "big")]
    plan = chunk_thread(POST, cs, budget_tokens=100, count_tokens=count_words, render=render, sep_tokens=1)
    assert plan.oversize_ids == ["big"]
    ch = next(c for c in plan.chunks if "big" in c.owned_ids)
    assert ch.over_budget and ch.items[1].body == big.body  # body intact, never cut
    owned_partition(plan, cs)
    chain_ok(plan, POST, cs)


def test_determinism_same_input_same_chunks():
    th = load("SYN-ORPHANS")
    post, cs = from_redditbench_canonical(th)
    a = chunk_thread(post, cs, budget_tokens=24_000, count_tokens=CharEstimator())
    b = chunk_thread(post, list(cs), budget_tokens=24_000, count_tokens=CharEstimator())
    assert a.signature() == b.signature()
    assert [[it.id for it in ch.items] for ch in a.chunks] == [[it.id for it in ch.items] for ch in b.chunks]


def test_chunk_items_keep_canonical_order():
    th = load("SYN-DEEP")
    post, cs = from_redditbench_canonical(th)
    pos = {c.id: k for k, c in enumerate(cs)}
    plan = chunk_thread(post, cs, budget_tokens=24_000, count_tokens=CharEstimator())
    for ch in plan.chunks:
        order = [pos[it.id] for it in ch.items[1:]]
        assert order == sorted(order)


def test_orphans_become_roots_and_are_recorded():
    cs = [Item("x", "u", words(5), "gone"), Item("y", "u", words(5), "x"), Item("z", "u", words(5), "op")]
    plan = chunk_thread(POST, cs, budget_tokens=1000, count_tokens=count_words, render=render)
    assert plan.orphan_ids == ["x"]
    owned_partition(plan, cs)


def test_parent_cycle_is_broken_not_looped():
    cs = [Item("p", "u", words(5), "q"), Item("q", "u", words(5), "p"), Item("r", "u", words(5), "op")]
    plan = chunk_thread(POST, cs, budget_tokens=1000, count_tokens=count_words, render=render)
    assert plan.cycle_ids == ["p"]
    owned_partition(plan, cs)


def test_node_hanging_off_a_cycle_keeps_its_chain_and_is_not_a_cycle_id():
    """d replies to b; a<->b is the cycle. d is listed first: it must NOT be the node broken (it is not on the
    cycle) and must keep b (and a) as context when the budget forces a split."""
    cs = [Item("d", "u", words(5), "b"), Item("a", "u", words(5), "b"), Item("b", "u", words(5), "a"),
          Item("r", "u", words(5), "op")]
    plan = chunk_thread(POST, cs, budget_tokens=1000, count_tokens=count_words, render=render)
    assert plan.cycle_ids == ["a"], "break the cycle at its first member in input order, never at a hanger-on"
    small = chunk_thread(POST, cs, budget_tokens=27, count_tokens=count_words, render=render)   # avail 16 < a+b+d
    assert small.cycle_ids == ["a"]
    owned_partition(small, cs)
    chain_ok(small, POST, cs)
    d_chunk = next(ch for ch in small.chunks if "d" in ch.owned_ids)
    assert {"a", "b"} <= {it.id for it in d_chunk.items}, "d's chain (b under a) travels with d"


def test_three_node_cycle_broken_once_at_first_member_in_input_order():
    cs = [Item("b", "u", words(5), "a"), Item("c", "u", words(5), "b"), Item("a", "u", words(5), "c")]
    plan = chunk_thread(POST, cs, budget_tokens=1000, count_tokens=count_words, render=render)
    assert plan.cycle_ids == ["b"]
    owned_partition(plan, cs)
    assert [it.id for it in plan.chunks[0].items[1:]] == ["b", "c", "a"], "b -> c -> a stays a chain under b"


def test_none_parent_means_top_level_flat_thread():
    cs = [Item(f"c{i}", "u", words(20), None) for i in range(10)]
    plan = chunk_thread(POST, cs, budget_tokens=60, count_tokens=count_words, render=render, sep_tokens=1)
    owned_partition(plan, cs)
    assert all(ch.tokens <= 60 for ch in plan.chunks)
    assert plan.orphan_ids == [] and plan.split_root_ids == []


def test_duplicate_comment_ids_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        chunk_thread(POST, [Item("a", "u", "x", "op"), Item("a", "u", "y", "op")], budget_tokens=100,
                     count_tokens=count_words, render=render)


def test_comment_id_equal_post_id_rejected():
    with pytest.raises(ValueError):
        chunk_thread(POST, [Item("op", "u", "x", None)], budget_tokens=100, count_tokens=count_words, render=render)


def test_post_alone_over_budget_raises():
    with pytest.raises(PostTooLargeError):
        chunk_thread(Item("op", "a", words(200)), tree(), budget_tokens=100, count_tokens=count_words, render=render)


def test_overhead_counts_against_budget():
    cs = tree()
    plan = chunk_thread(POST, cs, budget_tokens=500, count_tokens=count_words, render=render, overhead_tokens=300,
                        sep_tokens=1)
    assert all(ch.tokens <= 500 for ch in plan.chunks)
    assert len(plan.chunks) == 2


def test_randomised_trees_invariants():
    rnd = random.Random(20261014)
    for trial in range(200):
        n = rnd.randint(1, 60)
        cs = []
        for i in range(n):
            parent = "op" if not cs or rnd.random() < 0.3 else rnd.choice(cs).id
            cs.append(Item(f"c{i}", "u", words(rnd.randint(1, 40)), parent))
        budget = rnd.randint(30, 400)
        plan = chunk_thread(POST, cs, budget_tokens=budget, count_tokens=count_words, render=render, sep_tokens=1)
        owned_partition(plan, cs)
        chain_ok(plan, POST, cs)
        context_after_owner(plan)
        for ch in plan.chunks:
            assert ch.tokens <= budget or ch.over_budget, (trial, ch.index)
        again = chunk_thread(POST, cs, budget_tokens=budget, count_tokens=count_words, render=render, sep_tokens=1)
        assert again.signature() == plan.signature()


# ---------------------------------------------------------------- large synthetic threads
@pytest.mark.parametrize("cid", GIANT)
def test_giant_threads(cid):
    th = load(cid)
    post, cs = from_redditbench_canonical(th)
    plan = chunk_thread(post, cs, budget_tokens=24_000, count_tokens=CharEstimator())
    assert plan.chunked and len(plan.chunks) >= 2
    owned_partition(plan, cs)
    chain_ok(plan, post, cs)
    context_after_owner(plan)
    for ch in plan.chunks:
        assert ch.items[0].id == post.id and ch.items[0].body == post.body
        assert ch.tokens <= 24_000 or ch.over_budget


def test_orphans_recorded():
    post, cs = from_redditbench_canonical(load("SYN-ORPHANS"))
    plan = chunk_thread(post, cs, budget_tokens=24_000, count_tokens=CharEstimator())
    assert len(plan.orphan_ids) == 5


def test_small_thread_one_chunk():
    post, cs = from_redditbench_canonical(load(SMALL))
    plan = chunk_thread(post, cs, budget_tokens=24_000, count_tokens=CharEstimator())
    assert not plan.chunked and len(plan.chunks) == 1 and len(plan.chunks[0].items) == len(cs) + 1


def test_adapter_strips_reddit_prefixes_and_keeps_order():
    th = load(SMALL)
    post, cs = from_redditbench_canonical(th)
    assert not post.id.startswith("t3_") and all(not c.id.startswith("t1_") for c in cs)
    assert all(c.parent_id is None or not c.parent_id.startswith(("t1_", "t3_")) for c in cs)
    assert [c.id for c in cs] == [c["id"][3:] for c in sorted(th["comments"], key=lambda c: c["ordinal"])]
    assert post.body.startswith(th["post"]["title"])  # title + body


# ---------------------------------------------------------------- merge
def sig(sid, claim, **kw):
    return {"source_item_id": sid, "revenue_claim_text": claim, **kw}


def test_unit_key_normalises():
    assert unit_key(sig("a", "  $4K  MRR ")) == unit_key(sig("a", "$4k mrr"))
    assert unit_key(sig("a", None)) == ("a", "")


def test_merge_dedupes_by_item_and_quote_first_wins():
    per_chunk = [[sig("op", "$4k MRR", n=1), sig("c1", None, n=2)],
                 [sig("op", "$4k  mrr", n=3), sig("c9", "$10 per job", n=4)],
                 [sig("op", "$9k a year", n=5)]]
    res = merge_signals(per_chunk)
    assert [s["n"] for s in res.signals] == [1, 2, 4, 5]
    assert res.duplicates == 1


def test_merge_recall_any_chunk_counts():
    res = merge_signals([[], [], [sig("c7", "$1 a day")]])
    assert len(res.signals) == 1


def test_reference_tokenizer_path_honours_env_override(monkeypatch, tmp_path):
    from thread_chunker import tokens
    monkeypatch.setenv(tokens.REF_TOKENIZER_ENV, str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError, match="missing.json"):
        tokens.reference_counter()
    monkeypatch.delenv(tokens.REF_TOKENIZER_ENV)
    assert tokens.ref_tokenizer_path() is None
    with pytest.raises(FileNotFoundError, match=tokens.REF_TOKENIZER_ENV):
        tokens.reference_counter()


def test_estimator_is_pluggable_and_conservative_vs_chars_over_4():
    est = CharEstimator()
    assert est("a" * 400) > 100  # safety factor
    assert CharEstimator(chars_per_token=4.0, safety=1.0)("a" * 400) == 100
