import os
"""Summarize the tool-surface audit under one explicit counting rule."""
import json, os, re, sys, collections
A = sys.argv[1] if len(sys.argv) > 1 else "."
rows = []
for f in ("langchain_llamaindex", "frameworks", "mcp_anthropic_openai"):
    p = os.path.join(A, f + ".json")
    if os.path.exists(p):
        for r in json.load(open(p)):
            r["_src"] = f; rows.append(r)
def excluded(r):
    t = (r["framework"] + " " + r["tool"] + " " + str(r.get("notes", ""))).lower()
    if "v0 legacy" in t or "openhands-aci" in t or "legacy," in r["tool"].lower(): return "legacy version"
    if "deprecated" in r["tool"].lower() or r["tool"].startswith("TavilySearchResults"): return "deprecated duplicate"
    if "not verifiable from source" in t or "unverified on the model side" in t: return "decided server-side"
    if str(r.get("category", "")).lower() in ("gui", "mcp-client"): return "not a data-returning tool"
    if "(opt-in" in r["tool"].lower(): return "opt-in, not default"
    if "0.7" in r["tool"] and "config" in r["tool"].lower(): return "non-default config"
    return None
def kind(r):
    if str(r["default_cap"]).strip().lower().startswith("none"): return "none"
    k = str(r["kind"]).lower()
    if "trunc" in k: return "truncation"
    if "select" in k: return "selection"
    return "none"
def marker(r):
    m = str(r["marker"]).lower()
    if kind(r) == "none": return "n/a"
    if m.startswith("announced"): return "announced"
    if m.startswith("in-band") and ("total_count" in str(r.get("notes", "")) or "totalCount" in str(r.get("notes", ""))): return "announced"
    if m.startswith("in-band"): return "in-band"
    return "none"
GROUP = {"shell": "command output and file views", "code": "command output and file views", "file": "command output and file views",
         "web": "web pages and documents", "search": "search and retrieval", "retrieval": "search and retrieval",
         "sql": "databases and structured data", "json": "databases and structured data", "code-host": "code hosting"}
kept, dropped = [], collections.Counter()
for r in rows:
    e = excluded(r)
    if e: dropped[e] += 1; r["_excluded"] = e
    else: kept.append(r)
fw = sorted({re.split(r"[ (]", r["framework"])[0] for r in kept})
cap = [r for r in kept if kind(r) != "none"]
print(f"rows {len(rows)}; kept {len(kept)} in {len(fw)} frameworks {fw}; excluded {dict(dropped)}")
print(f"cap or select by default: {len(cap)}; of those marker none {sum(marker(r)=='none' for r in cap)}, in-band {sum(marker(r)=='in-band' for r in cap)}, announced {sum(marker(r)=='announced' for r in cap)}")
print(f"resume available among capped: {sum(str(r['resume']).lower().startswith('yes') for r in cap)}")
g = collections.defaultdict(collections.Counter)
for r in kept:
    gr = GROUP.get(str(r["category"]).split("/")[0].strip().lower(), "other:" + str(r["category"]))
    g[gr]["n"] += 1
    g[gr][kind(r) + ":" + marker(r)] += 1
for gr, c in sorted(g.items()):
    print(f"  {gr:32s} n={c['n']:2d}  " + "  ".join(f"{k}={v}" for k, v in sorted(c.items()) if k != "n"))
by_kind = collections.defaultdict(collections.Counter)
for r in cap: by_kind[kind(r)][marker(r)] += 1
for k, c in by_kind.items(): print(" ", k, dict(c))
json.dump(rows, open(os.path.join(A, "audit_all.json"), "w"), indent=1)
