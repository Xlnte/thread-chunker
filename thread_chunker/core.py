"""Reply-tree chunking for long forum threads.

Design:
  * A chunk = the original post + whole top-level comment subtrees (a comment with all its descendants), packed
    up to a token budget. A reply chain is never cut.
  * A subtree larger than the budget is split at its child subtrees, recursively. Each piece carries its ancestor
    chain (root comment ... parent) as CONTEXT, so every root-to-leaf chain still sits whole inside one chunk.
    Context items are repeated; ownership is not: every comment is OWNED by exactly one chunk.
  * A single comment larger than the budget stays whole and is flagged (`oversize_ids`); a chain whose ancestors
    plus one leaf exceed the budget also stays whole and is flagged (`chain_over_ids`). Both mark the chunk
    `over_budget`. Nothing is ever truncated.
  * Every chunk starts with the original post.
  * Deterministic: output depends only on the input order and texts. No set/dict iteration order reaches output.

Packing is first-fit in canonical (depth-first pre-order) order: each piece goes into the first chunk that still
has room, else a new chunk. Items inside a chunk are emitted in canonical order.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

DEFAULT_BUDGET_TOKENS = 24_000


@dataclass(frozen=True)
class Item:
    """One message. `parent_id` None or equal to the post id = top-level comment."""
    id: str
    author: str | None
    body: str
    parent_id: str | None = None


def default_render(it: Item) -> str:
    """Default line format: `[id] (by author) body`."""
    return f"[{it.id}] (by {it.author or 'unknown'}) {it.body}"


@dataclass
class Chunk:
    index: int
    items: list[Item]            # post first, then comments in canonical order
    owned_ids: list[str]         # comments this chunk is responsible for (partition across chunks)
    context_ids: list[str]       # ancestors repeated here only so a chain stays whole (owned by another chunk)
    tokens: int                  # overhead + post + every item in this chunk, by the plan's counter
    over_budget: bool = False
    oversize_ids: list[str] = field(default_factory=list)
    chain_over_ids: list[str] = field(default_factory=list)


@dataclass
class ChunkPlan:
    chunks: list[Chunk]
    chunked: bool                # False = whole thread fits the budget (one chunk, identical to no chunking)
    budget_tokens: int
    total_tokens: int            # whole-thread estimate: overhead + post + every comment once
    split_root_ids: list[str]    # subtree roots that had to be split at their children
    oversize_ids: list[str]      # single comments larger than the room left after the post
    chain_over_ids: list[str]    # leaves whose ancestor chain + self exceed the room (kept whole)
    orphan_ids: list[str]        # parent id not in the thread -> treated as top-level
    cycle_ids: list[str]         # parent links forming a cycle -> broken here, treated as top-level

    def signature(self) -> str:
        """Stable digest of the plan's shape (ids per chunk, owned/context split) for determinism checks."""
        h = hashlib.sha256()
        for ch in self.chunks:
            h.update(("|".join(it.id for it in ch.items) + "#" + ",".join(ch.owned_ids) + "\n").encode())
        return h.hexdigest()

    def summary(self) -> dict:
        return {"chunked": self.chunked, "n_chunks": len(self.chunks), "budget_tokens": self.budget_tokens,
                "total_tokens": self.total_tokens, "chunk_tokens": [c.tokens for c in self.chunks],
                "over_budget_chunks": sum(c.over_budget for c in self.chunks),
                "split_roots": len(self.split_root_ids), "oversize": len(self.oversize_ids),
                "chain_over": len(self.chain_over_ids), "orphans": len(self.orphan_ids),
                "cycles": len(self.cycle_ids),
                "repeated_context_items": sum(len(c.context_ids) for c in self.chunks)}


class PostTooLargeError(ValueError):
    """The post (plus fixed overhead) alone does not fit the budget: chunking cannot help."""


def chunk_thread(post: Item, comments: Sequence[Item], *, budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                 count_tokens: Callable[[str], int] | None = None,
                 render: Callable[[Item], str] = default_render,
                 overhead_tokens: int = 0, sep_tokens: int = 1) -> ChunkPlan:
    """Split a thread along its reply tree. `comments` order is the canonical order (siblings in this order).

    Cost of an item = count_tokens(render(item)) + sep_tokens (the blank line between messages). A chunk's tokens =
    overhead_tokens (prompt template, title, ...) + post + its items. Raises PostTooLargeError when the post alone
    leaves no room, ValueError on duplicate ids.
    """
    if count_tokens is None:
        from .tokens import CharEstimator
        count_tokens = CharEstimator()
    ids = [c.id for c in comments]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})[:5]
        raise ValueError(f"duplicate comment ids: {dup}")
    if post.id in set(ids):
        raise ValueError(f"comment id equals post id: {post.id}")

    by_id = {c.id: c for c in comments}
    cost = {c.id: count_tokens(render(c)) + sep_tokens for c in comments}   # each text counted once
    post_cost = count_tokens(render(post)) + sep_tokens
    base = overhead_tokens + post_cost
    avail = budget_tokens - base
    total = base + sum(cost.values())
    if avail <= 0:
        raise PostTooLargeError(f"post+overhead {base} tokens >= budget {budget_tokens}")

    roots, children, orphan_ids, cycle_ids = _forest(post.id, comments, by_id)
    order = _preorder(roots, children)                       # canonical position of every comment
    pos = {i: k for k, i in enumerate(order)}

    if total <= budget_tokens:                               # whole thread fits: one chunk, no chunking
        ch = Chunk(0, [post] + [by_id[i] for i in order], list(order), [], total)
        return ChunkPlan([ch], False, budget_tokens, total, [], [], [], orphan_ids, cycle_ids)

    sub = _subtree_costs(order, children, cost)
    pieces, split_roots, oversize, chain_over = [], [], [], []
    for r in roots:
        _pieces(r, [], children, cost, sub, avail, pieces, split_roots, oversize, chain_over)

    # first-fit packing; a chunk's content cost counts every distinct item once
    bins: list[dict] = []
    for owned, ctx in pieces:
        need = owned + ctx
        for b in bins:
            add = sum(cost[i] for i in need if i not in b["ids"])
            if b["cost"] + add <= avail:
                break
        else:
            b = {"ids": set(), "owned": [], "cost": 0}
            bins.append(b)
            add = sum(cost[i] for i in need)
        b["cost"] += add
        b["ids"].update(need)
        b["owned"].extend(owned)

    oversize_set, chain_set = set(oversize), set(chain_over)
    chunks = []
    for k, b in enumerate(bins):
        owned_set = set(b["owned"])
        members = sorted(b["ids"], key=pos.__getitem__)
        owned = [i for i in members if i in owned_set]
        chunks.append(Chunk(
            index=k, items=[post] + [by_id[i] for i in members], owned_ids=owned,
            context_ids=[i for i in members if i not in owned_set], tokens=base + b["cost"],
            over_budget=b["cost"] > avail,
            oversize_ids=[i for i in owned if i in oversize_set],
            chain_over_ids=[i for i in owned if i in chain_set]))
    return ChunkPlan(chunks, True, budget_tokens, total, split_roots, oversize, chain_over, orphan_ids, cycle_ids)


def _forest(post_id: str, comments: Sequence[Item], by_id: dict):
    """roots (input order), children map (input order), orphan ids, cycle-broken ids. Every comment reachable once."""
    children: dict[str, list[str]] = {}
    roots, orphans = [], []
    for c in comments:
        p = c.parent_id
        if p is None or p == post_id:
            roots.append(c.id)
        elif p not in by_id:
            roots.append(c.id)
            orphans.append(c.id)
        else:
            children.setdefault(p, []).append(c.id)
    reached = set(_preorder(roots, children))
    cycles = []
    rank = {c.id: k for k, c in enumerate(comments)}
    for c in comments:                  # a node never reached from a root sits on a parent cycle or hangs below one
        if c.id in reached:
            continue
        walk, n = [], c.id              # climb parents until one repeats: every unreached node's chain ends in a loop
        while n not in walk:            # (an unreached node's parent is always a known, unreached comment)
            walk.append(n)
            n = by_id[n].parent_id
        loop = walk[walk.index(n):]
        b = min(loop, key=rank.__getitem__)   # break the loop at its member earliest in input order, never at a
        cycles.append(b)                      # hanger-on: hangers keep their chain
        children[by_id[b].parent_id] = [x for x in children[by_id[b].parent_id] if x != b]
        roots.append(b)
        reached.update(_preorder([b], children))
    if cycles:                                                # keep roots in input order for determinism
        roots.sort(key=rank.__getitem__)
    return roots, children, orphans, cycles


def _preorder(roots: list[str], children: dict) -> list[str]:
    out, seen = [], set()
    stack = list(reversed(roots))
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        out.append(n)
        stack.extend(reversed(children.get(n, ())))
    return out


def _subtree_costs(order: list[str], children: dict, cost: dict) -> dict:
    sub = {}
    for n in reversed(order):                                 # children precede parents in reversed pre-order
        sub[n] = cost[n] + sum(sub[c] for c in children.get(n, ()))
    return sub


def _subtree_ids(root: str, children: dict) -> list[str]:
    return _preorder([root], children)


def _pieces(node, ancestors, children, cost, sub, avail, out, split_roots, oversize, chain_over):
    """Emit (owned_ids, context_ids) pieces for node's subtree. Iterative over depth to survive deep chains."""
    stack = [(node, ancestors)]
    while stack:
        n, anc = stack.pop()
        anc_cost = sum(cost[a] for a in anc)
        if anc_cost + sub[n] <= avail:
            out.append((_subtree_ids(n, children), list(anc)))
            continue
        kids = children.get(n, ())
        if not kids:                                          # one comment (with its chain): never cut
            if cost[n] > avail:
                oversize.append(n)
            else:
                chain_over.append(n)
            out.append(([n], list(anc)))
            continue
        split_roots.append(n)
        if cost[n] > avail:
            oversize.append(n)
        elif anc_cost + cost[n] > avail:
            chain_over.append(n)
        out.append(([n], list(anc)))                          # head: the comment itself (with its chain)
        for k in reversed(kids):                              # children in order: push reversed onto the stack
            stack.append((k, anc + [n]))


_WS = re.compile(r"\s+")


def _norm(s: str | None) -> str:
    """Lowercase and collapse whitespace."""
    return _WS.sub(" ", (s or "").lower()).strip()


def unit_key(sig: dict) -> tuple[str, str]:
    """Default de-duplication key: (source_item_id, normalised revenue_claim_text). Pass your own `key` to
    merge_signals for other result shapes."""
    return (str(sig.get("source_item_id") or ""), _norm(sig.get("revenue_claim_text")))


@dataclass
class MergeResult:
    signals: list[dict]
    duplicates: int


def merge_signals(per_chunk: Sequence[Sequence[dict]], key: Callable[[dict], tuple] = unit_key) -> MergeResult:
    """Merge per-chunk signal lists in chunk order; first occurrence of each unit key wins. Recall-fair: a signal
    found in any chunk counts for the thread.

    First-chunk-wins IS owning-chunk-wins for a chunk_thread plan: first-fit packing never places a context copy of
    an item in a chunk before the chunk that owns it (the owner's piece is packed first and is a subset of any piece
    carrying it as context), so for a (item, quote) seen in several chunks the first is the owner's, which saw the
    item with its whole subtree. Asserted by tests (context_after_owner)."""
    seen, out, dup = set(), [], 0
    for sigs in per_chunk:
        for s in sigs:
            k = key(s)
            if k in seen:
                dup += 1
                continue
            seen.add(k)
            out.append(s)
    return MergeResult(out, dup)
