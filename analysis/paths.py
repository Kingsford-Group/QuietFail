"""Where the graded data lives.

Every classified result, audit and spec file sits in results/. Scripts resolve
names through data() rather than joining against the repository root, so the
layout can change in one place. A bare filename in the root still resolves, so
an older working copy keeps running.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "results")


def data(name: str) -> str:
    """Absolute path to a data file.

    Five tasks shipped with wrong ground-truth values; regrade_all_arms.py writes
    a corrected *_gtfix.json beside each affected arm. Those are the labels of
    record, so they are preferred here rather than in each caller, which is what
    keeps figures, tables and text from disagreeing.
    """
    if os.path.isabs(name):
        return name
    if name.endswith(".json") and not name.endswith("_gtfix.json"):
        fixed = name.replace(".json", "_gtfix.json")
        for d in (RESULTS, REPO):
            p = os.path.join(d, fixed)
            if os.path.exists(p):
                return p
    p = os.path.join(RESULTS, name)
    if os.path.exists(p):
        return p
    root = os.path.join(REPO, name)
    return root if os.path.exists(root) else p


def original(name: str) -> str:
    """Path of the label file as first graded, never its corrected _gtfix copy.

    The regrade scripts start from these; everything else should use data().
    """
    for d in (RESULTS, REPO):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    # a file still to be written goes wherever the results live
    return os.path.join(RESULTS if os.path.isdir(RESULTS) else REPO, name)


def originals(pattern: str = "results_*.json"):
    """Every uncorrected label file matching pattern, wherever it lives."""
    import glob
    seen, out = set(), []
    for d in (RESULTS, REPO):
        for p in sorted(glob.glob(os.path.join(d, pattern))):
            b = os.path.basename(p)
            if b.endswith("_gtfix.json") or b in seen:
                continue
            seen.add(b); out.append(p)
    return out
