"""Deterministic synthetic threads in the canonical dict shape. No real user content."""
import random

_WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november "
          "oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()
# case id -> (comments, words per comment (min, max), comments whose parent is missing, seed)
CASES = {
    "SYN-ORPHANS": (900, (20, 220), 5, 1),
    "SYN-DEEP": (1500, (10, 120), 0, 2),
    "SYN-WIDE": (700, (60, 400), 0, 3),
    "SYN-SMALL": (25, (5, 60), 0, 4),
}


def _text(rnd, lo, hi):
    return " ".join(rnd.choice(_WORDS) for _ in range(rnd.randint(lo, hi)))


def _preorder(comments):
    """Real threads list comments depth-first (a reply follows its parent's subtree); do the same."""
    ids = {c["id"] for c in comments}
    kids = {}
    for c in comments:
        kids.setdefault(c["parent_id"] if c["parent_id"] in ids else None, []).append(c)
    out, stack = [], list(reversed(kids.get(None, [])))
    while stack:
        c = stack.pop()
        out.append(c)
        stack.extend(reversed(kids.get(c["id"], [])))
    for k, c in enumerate(out):
        c["ordinal"] = k
    return out


def load(case_id):
    n, (lo, hi), orphans, seed = CASES[case_id]
    rnd = random.Random(seed)
    comments = []
    for i in range(n):
        if not comments or rnd.random() < 0.15:
            parent = "t3_post"
        elif case_id == "SYN-DEEP" and rnd.random() < 0.6:
            parent = comments[-1]["id"]
        else:
            parent = rnd.choice(comments)["id"]
        comments.append({"id": f"t1_c{i}", "parent_id": parent, "author": f"user{i % 40}",
                         "body": _text(rnd, lo, hi)})
    for k, i in enumerate(rnd.sample(range(1, n), orphans)):
        comments[i]["parent_id"] = f"t1_missing{k}"
    post = {"id": "t3_post", "post_id": "post", "author": "op", "title": "Synthetic thread", "body": _text(rnd, 50, 80)}
    return {"post": post, "comments": _preorder(comments)}
