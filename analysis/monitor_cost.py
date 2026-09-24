#!/usr/bin/env python3
"""What the verification monitor costs, per run.

Three axes, all for fault-fired runs of the full-cascade monitor arm:
  (1) LLM calls   -- the agent's step-level calls against the monitor's own calls
                     (step review plus the final gate; stages S1-S3 are code and
                     add no LLM call);
  (2) tokens      -- estimated input and output tokens, reconstructed from the
                     prompt builders at about four characters per token, since the
                     providers used return no token counts through this scaffold;
  (3) wall clock  -- seconds per run, baseline against monitor arm, over the runs
                     both arms completed.

The per-run measurements live in results/monitor_cost_runs.json. They were taken
from the runs as executed, before the release traces were scrubbed of machine
paths (scrub_identifiers.py); scrubbing shortens a handful of observations by a
few characters, which moves the token estimate by about one token per run. The
wall-clock times come from run logs that are not released, so the file is the
only source for axis (3).

Usage:
    python analysis/monitor_cost.py            # report from the shipped measurements
    python analysis/monitor_cost.py --traces   # recompute axes (1)-(2) from the traces
    python analysis/monitor_cost.py --build    # re-measure and rewrite the file (needs logs/)
"""
import os, json, glob, re, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import original
import agent.monitor as M

TAX = len(M._TAXONOMY_AND_STRATEGIES)
REVIEW_TMPL = len(M._MONITOR_PROMPT)
WINDOW = 12            # the monitor's history window
CHARS_PER_TOK = 4.0
SYS_PROMPT_CHARS = 1500
MON_DIR = os.path.join(REPO, "traces_monitor_v4")
RUN_RE = re.compile(r"\[RUN\] (\S+) / (\S+) / (\S+) / seed(\d+) .* (\d+) steps \(([\d.]+)s\)")
OUT = "monitor_cost_runs.json"


def _step_chars(s):
    return sum(len(str(s.get(k, ""))) for k in ("thought", "action", "action_input", "observation"))


def _agent_tokens(steps):
    """Agent input and output tokens; the history is re-sent at every step."""
    cum, inp, out = SYS_PROMPT_CHARS, 0.0, 0.0
    for s in steps:
        inp += cum / CHARS_PER_TOK
        rr = len(str(s.get("raw_response", "")))
        out += rr / CHARS_PER_TOK
        cum += _step_chars(s) + rr
    return inp, out


def _monitor_tokens(steps, llm_calls):
    """Monitor tokens: each call sees the taxonomy, its template and a window of steps."""
    if llm_calls <= 0:
        return 0.0, 0.0
    win_chars = sum(_step_chars(s) for s in steps[-WINDOW:])
    per_call_in = (TAX + REVIEW_TMPL + win_chars) / CHARS_PER_TOK
    return per_call_in * llm_calls, 120.0 * llm_calls   # a directive is ~120 tokens


def measure_traces():
    """Per-run calls and tokens from the monitor-arm traces on disk."""
    runs = {}
    for f in glob.glob(os.path.join(MON_DIR, "*", "*", "*.json")):
        d = json.load(open(f))
        m = d["meta"]
        if m.get("fault_type") == "none" or not d.get("steps"):
            continue
        steps = d["steps"]; mon = d.get("monitor") or {}
        lc = mon.get("llm_calls", 0)
        ai, ao = _agent_tokens(steps); mi, mo = _monitor_tokens(steps, lc)
        key = f"{m['task_id']}|{m['model']}|{m['fault_type']}|{m['seed']}"
        runs[key] = {"agent_calls": len(steps), "monitor_calls": lc,
                     "agent_in": ai, "agent_out": ao, "monitor_in": mi, "monitor_out": mo}
    return runs


def _wall(logglob):
    out = {}
    for lf in glob.glob(os.path.join(REPO, logglob)):
        for line in open(lf, errors="ignore"):
            m = RUN_RE.search(line)
            if m:
                task, model, fault, seed, _steps, secs = m.groups()
                out[f"{task}|{model}|{fault}|{seed}"] = float(secs)
    return out


def build():
    runs = measure_traces()
    base, mon = _wall("logs/baseline_*.log"), _wall("logs/monitor4_*.log")
    if not base or not mon:
        sys.exit("--build needs the run logs in logs/, which are not released")
    both = sorted(set(base) & set(mon))
    doc = {"note": "Per-run monitor cost, measured on the runs as executed. "
                   "See analysis/monitor_cost.py.",
           "runs": runs,
           "wallclock_seconds": {"baseline": {k: base[k] for k in both},
                                 "monitor": {k: mon[k] for k in both}}}
    json.dump(doc, open(original(OUT), "w"), indent=1, sort_keys=True)
    print(f"wrote results/{OUT}: {len(runs)} runs, {len(both)} with matched wall clock")


def report(runs, wall):
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    n = len(runs); r = list(runs.values())
    ac = mean([x["agent_calls"] for x in r]); mc = mean([x["monitor_calls"] for x in r])
    at = mean([x["agent_in"] + x["agent_out"] for x in r])
    mt = mean([x["monitor_in"] + x["monitor_out"] for x in r])
    print("=" * 74 + "\nMONITOR COST\n" + "=" * 74)
    print(f"\n[1] LLM calls per fault-fired run (n={n})")
    print(f"  agent {ac:.1f}   monitor {mc:.2f}   -> +{100*mc/ac:.0f}% calls")
    print(f"\n[2] tokens per run (estimated, ~4 chars/token)")
    print(f"  agent ~{at:,.0f}   monitor ~{mt:,.0f}   -> +{100*mt/at:.0f}% tokens")
    if wall:
        b, m = wall["baseline"], wall["monitor"]
        bt = mean(list(b.values())); mt2 = mean(list(m.values()))
        print(f"\n[3] wall clock per run (matched runs, n={len(b)})")
        print(f"  baseline {bt:.1f}s   monitor {mt2:.1f}s   -> +{100*(mt2-bt)/bt:.0f}%")
        print("  The monitor ran off-provider while the agents ran on-provider, so this is")
        print("  an upper bound on the latency a co-located deployment would add.")


def main():
    if "--build" in sys.argv:
        return build()
    if "--traces" in sys.argv:
        print("recomputing calls and tokens from the released traces "
              "(scrubbed paths shift the token estimate by about one token)")
        doc = json.load(open(original(OUT)))
        return report(measure_traces(), doc.get("wallclock_seconds"))
    doc = json.load(open(original(OUT)))
    report(doc["runs"], doc.get("wallclock_seconds"))


if __name__ == "__main__":
    main()
