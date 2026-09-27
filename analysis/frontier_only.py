import collections, sys
sys.path.insert(0, ".")
from h2h_analysis import load, rate, ROW, HTTP, table, show
for res, tdir, tag in (("results_tc8_4way.json", "traces_tc", "Sonnet 5, 8 seeds"), ("results_opus5_4way.json", "traces_opus5", "Opus 5, 3 seeds")):
    R = load(res, tdir)
    sel = lambda f, T=ROW: [r for r in R if r["fault"] == f and r["task"] in T]
    conds = collections.OrderedDict((c, sel(c)) for c in ("none", "san_partial", "san_marked", "san_denial"))
    table(conds, f"-- {tag}")
    show("truncated - no fault", conds["san_partial"], conds["none"], ("fabricated", "silent", "correct"))
    show("truncated - denial", conds["san_partial"], conds["san_denial"], ("fabricated", "silent"))
    show("notice - truncated", conds["san_marked"], conds["san_partial"], ("fabricated", "correct", "silent"))
    http = collections.OrderedDict((c, sel(c, HTTP)) for c in ("none", "san_partial", "san_marked", "san_denial"))
    table(http, f"-- {tag}: 6 HTTP")
