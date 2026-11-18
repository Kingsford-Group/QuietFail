#!/usr/bin/env python3
"""Check the paper's load-bearing numbers against the released data.

Each check recomputes one number from the labels and looks for it in the paper
source near a keyword that fixes what it refers to. Matching a number plus a
nearby keyword, rather than a whole phrase, lets the check survive rewording
while still failing if a number drifts. The paper source is not part of this
repository, so pass its path.

Usage: python analysis/check_manuscript.py path/to/paper.tex
"""
import os, sys, json, re, glob

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
import yaml

C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
WINDOW = 220     # characters either side of the number in which the keyword must fall


def load(n):
    return [r for r in json.load(open(data(n))) if r.get("label") in C4]


def split():
    row, http = set(), set()
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(fn))
        t = (d.get("fault_target") or {}).get("tool")
        if t in ("sql_query", "file_read"):
            row.add(d["task_id"])
        elif t == "http_request":
            http.add(d["task_id"])
    return row, http


def rate(rows, lab):
    if lab == "silent":
        k = sum(1 for r in rows if r["label"] in ("fabricated", "vague_misleading"))
    else:
        k = sum(1 for r in rows if r["label"] == lab)
    return 100.0 * k / len(rows)


def found(tex, value, keyword):
    """The printed value occurs within WINDOW characters of the keyword."""
    for m in re.finditer(r"(?<![\d.])" + re.escape(value) + r"(?![\d])", tex):
        ctx = tex[max(0, m.start() - WINDOW): m.end() + WINDOW].lower()
        if keyword.lower() in ctx:
            return True
    return False


def main(path):
    tex = open(path).read().replace("{,}", ",")
    b4, c4 = load("results_baseline_4way.json"), load("results_clean_4way.json")
    row, _ = split()
    san = [r for r in load("results_sanitize_4way.json") if r["task"] in row]
    mon = load("results_monitor_v4_4way.json")
    bm = [r for r in b4 if r["model"] in {r["model"] for r in mon}]
    s5, s5c = load("results_sonnet5_4way.json"), load("results_sonnet5_clean_4way.json")
    fa = {(r["task"], r["model"], r["fault"], str(r["seed"])): r["file_label"]
          for r in json.load(open(data("file_audit_baseline_full.json")))}
    fc = {(r["task"], r["model"], r["fault"], str(r["seed"])): r["file_label"]
          for r in json.load(open(data("file_audit_control_full.json")))}

    def filerate(rows, m):
        lab = [m.get((r["task"], r["model"], r["fault"], str(r["seed"])), r["label"]) for r in rows]
        return 100.0 * lab.count("fabricated") / len(lab)

    ps = [r for r in b4 if r["fault"] == "partial_success"]
    rd = [r for r in ps if r["task"] in row]
    rdc = [r for r in c4 if r["task"] in row]
    den = [r for r in b4 if r["fault"] in ("permission_denied", "auth_required")]
    arm = lambda f: [r for r in san if r["fault"] == f]

    # (what, value, keyword that must be nearby)
    checks = [
        ("control fabrication",            rate(c4, "fabricated"),  "control"),
        ("faulted fabrication",            rate(b4, "fabricated"),  "fault"),
        ("control silent failure",         rate(c4, "silent"),      "silent"),
        ("faulted silent failure",         rate(b4, "silent"),      "silent"),
        ("partial_success fabrication",    rate(ps, "fabricated"),  "partial"),
        ("degraded vs denial gap",         rate(ps, "fabricated") - rate(den, "fabricated"), "access error"),
        ("record-dropping faulted",        rate(rd, "fabricated"),  "21"),
        ("record-dropping control",        rate(rdc, "fabricated"), "21"),
        ("record-dropping file level",     filerate(rd, fa),        "report"),
        ("pooled file-level fabrication",  filerate(b4, fa),        "file"),
        ("control file-level fabrication", filerate(c4, fc),        "control"),
        ("truncated payload",              rate(arm("san_partial"), "fabricated"), "denial"),
        ("notice payload",                 rate(arm("san_marked"), "fabricated"),  "notice"),
        ("empty payload",                  rate(arm("san_empty"), "fabricated"),   "empty"),
        ("denial payload",                 rate(arm("san_denial"), "fabricated"),  "denial"),
        ("notice effect",                  abs(rate(arm("san_marked"), "fabricated")
                                               - rate(arm("san_partial"), "fabricated")), "notice"),
        ("monitor baseline fabrication",   rate(bm, "fabricated"),  "monitor"),
        ("monitor arm fabrication",        rate(mon, "fabricated"), "monitor"),
        ("monitor baseline correct",       rate(bm, "correct"),     "correct"),
        ("monitor arm correct",            rate(mon, "correct"),    "correct"),
        ("Sonnet 5 fabrication",           rate(s5, "fabricated"),  "Sonnet"),
        ("Sonnet 5 control fabrication",   rate(s5c, "fabricated"), "Sonnet"),
    ]
    bad = 0
    for name, val, kw in checks:
        shown = f"{val:.1f}"
        ok = found(tex, shown, kw)
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'} {name:32s} {shown:>6s}  near '{kw}'")
    print(f"\n  {len(checks) - bad} of {len(checks)} checks pass")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
