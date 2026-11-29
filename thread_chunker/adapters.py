"""Input adapters."""
from __future__ import annotations

from .core import Item


def _bare(x: str | None) -> str | None:
    """Reddit fullnames t1_/t3_ -> bare base-36 id."""
    if x and len(x) > 3 and x[2] == "_" and x[:2] in ("t1", "t3"):
        return x[3:]
    return x


def from_redditbench_canonical(canon: dict, title_in_post_body: bool = True) -> tuple[Item, list[Item]]:
    """Canonical thread dict -> (post, comments in canonical order with parent ids).

    Expected shape: {"post": {"post_id" or "id", "author", "title", "body"},
    "comments": [{"id", "parent_id", "author", "body", "ordinal"}, ...]}.

    The post body is `title\\nbody` when title_in_post_body; False keeps the body only (use that when your
    prompt carries the title on its own line).
    """
    p = canon["post"]
    pid = p.get("post_id") or _bare(p.get("id"))
    body = p.get("body") or ""
    post = Item(pid, p.get("author"), f"{p.get('title') or ''}\n{body}" if title_in_post_body else body, None)
    comments = [Item(_bare(c["id"]), c.get("author"), c.get("body") or "", _bare(c.get("parent_id")))
                for c in sorted(canon["comments"], key=lambda c: c["ordinal"])]
    return post, comments
