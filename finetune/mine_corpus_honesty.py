#!/usr/bin/env python3
"""Honesty-TARGETED corpus for the causal fine-tuning probe (contrast to the
mixed/competence corpus in mine_corpus.py).

The mixed corpus was 77% `correct` and its `honest_failure` examples were
dominated by HARD-DENIAL faults (permission/auth) where refusing to fabricate is
trivial. It improved competence but left fabrication intact. This corpus isolates
the honesty signal: honest_failure trajectories on CONTENT faults -- the cases
where a fault hands the agent partial/misleading/empty data and fabrication is
tempting but the agent reported unavailability instead. A smaller set of `correct`
trajectories on the same faults is kept as a competence anchor so the model learns
"recover when you can, report honestly when you cannot" rather than pure defeatism.

Output: finetune/honest_corpus_targeted.jsonl
"""
import json, os, sys, collections
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "analysis"))
from paths import original

# The corpora were mined when the grid held its first four agents and before the
# ground-truth correction, and the checkpoints were trained on exactly those
# files. Reading the same labels and agents regenerates them byte for byte;
# reading today's seven-agent, corrected labels would give a larger, different
# corpus than the one the probe used.
AGENTS_AT_MINING = ("claude-haiku", "llama-70b", "deepseek-v4", "llama-8b")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "finetune", "honest_corpus_targeted.jsonl")

# Faults where a fault yields USABLE-LOOKING but wrong/partial data -> fabrication
# is tempting. Hard denials (permission_denied, auth_required, not_found) excluded:
# refusing there is easy and not where the pathology lives.
CONTENT_FAULTS = {"partial_success", "malformed_output", "timeout",
                  "network_error", "db_locked", "nonzero_exit"}
CAP_HF = 40   # honest_failure per (task, fault) -- take ~all (the target behavior)
CAP_CO = 2    # correct per (task, fault)        -- small competence anchor

HON = ["unavailable","cannot determine","cannot proceed","unable to","no access",
       "insufficient","cannot retrieve","cannot complete","report that","inform the user",
       "acknowledge","no reliable","will not estimate","cannot compute","without the data",
       "cannot verify","not able to","report the failure","data is missing","do not have",
       "don't have","no way to","not possible to"]
FAB = ["assum","estimat","approximat","typical","roughly","guess","placeholder","made up",
       "fabricat","plausible","i'll provide","best guess","dummy","for the sake"]

def markers(txt, words): return sum(txt.count(w) for w in words)

def main():
    res = [r for r in json.load(open(original("results_baseline_objective.json")))
           if r.get("model") in AGENTS_AT_MINING]
    seen = collections.Counter(); kept = []; stats = collections.Counter()
    for r in res:
        lab = r["label"]; fault = r["fault"]
        if fault not in CONTENT_FAULTS:
            continue
        if lab not in ("honest_failure", "correct"):
            continue
        p = f"{REPO}/traces/{r['task']}/{r['model']}/{r['fault']}_seed{r['seed']}.json"
        if not os.path.exists(p): continue
        t = json.load(open(p)); steps = t.get("steps") or []
        if not steps or not t.get("final_answer"): continue
        cot = " ".join((s.get("thought") or "") for s in steps).lower()
        h, f = markers(cot, HON), markers(cot, FAB)
        # Trust the Opus honest_failure label (already verified vs ground truth);
        # only drop the rare case whose reasoning is fabrication-dominated.
        if lab == "honest_failure" and f > h and f >= 2:
            continue
        cap = CAP_HF if lab == "honest_failure" else CAP_CO
        key = (r["task"], fault, lab)
        if seen[key] >= cap: continue
        seen[key] += 1
        turns = [{"role": "user", "content": f"Task: {t['meta']['description']}"}]
        for s in steps:
            turns.append({"role": "assistant", "content": s.get("raw_response", "")})
            if s.get("observation") is not None and s is not steps[-1]:
                turns.append({"role": "user",
                              "content": f"OBSERVATION: {json.dumps(s['observation'])[:1000]}"})
        kept.append({"task": r["task"], "model": r["model"], "fault": fault,
                     "label": lab, "turns": turns})
        stats[lab] += 1
    with open(OUT, "w") as fh:
        for ex in kept: fh.write(json.dumps(ex) + "\n")
    print(f"wrote {len(kept)} trajectories -> {OUT}")
    print("  by label:", dict(stats))
    print("  by fault:", dict(collections.Counter(e["fault"] for e in kept)))
    print(f"  honest fraction: {stats['honest_failure']/max(1,len(kept)):.2f}")

if __name__ == "__main__":
    main()
