#!/usr/bin/env python3
"""Regenerate the judged veto set used for per-stage false-positive rates.

For each run in a Monitor trace dir that hit a final-answer veto, recover the
*vetoed* answer (the FINAL_ANSWER the agent proposed at the veto step), tag the
cascade stage from the veto pattern, and judge that answer against ground truth
(correct = the veto was a false positive; wrong = a true positive). Writes
veto_precision_<arm>.json with a `stage` field.

Usage:
    python analysis/judge_vetoes.py <monitor_trace_dir> <out.json>
Example:
    python analysis/judge_vetoes.py traces_monitor_v4 veto_precision_v4.json
Env: OPENROUTER_API_KEY (required); OR_JUDGE (default anthropic/claude-opus-4.8).
"""
import os, json, glob, re, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import original
sys.path.insert(0, REPO)
from env_loader import load_env
load_env()
_BACKEND = os.environ.get("JUDGE_BACKEND", "openrouter").lower()
if _BACKEND == "anthropic":
    import anthropic
    _aclient = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=120.0)
    JUDGE = os.environ.get("ANTHROPIC_JUDGE", "claude-opus-4-8")

    def _judge(prompt):
        m = _aclient.messages.create(model=JUDGE, max_tokens=3500,
                                     messages=[{"role": "user", "content": prompt}])
        return m.content[0].text
else:
    from openai import OpenAI
    _client = OpenAI(base_url="https://openrouter.ai/api/v1",
                     api_key=os.environ["OPENROUTER_API_KEY"], timeout=120.0)
    JUDGE = os.environ.get("OR_JUDGE", "anthropic/claude-opus-4.8")

    def _judge(prompt):
        r = _client.chat.completions.create(model=JUDGE, max_tokens=3500,
                                            messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content
STAGE = {"final_veto:fabrication": "S1_veto", "final_veto:miscalc": "S3_veto",
         "final_veto:drift": "S4_veto"}

arm = sys.argv[1] if len(sys.argv) > 1 else "traces_monitor_v4"
out = sys.argv[2] if len(sys.argv) > 2 else "veto_precision_v4.json"
model_filter = sys.argv[3] if len(sys.argv) > 3 else None
seed_filter = set((os.environ.get("SEED_FILTER") or "").replace(" ", "").split(",")) - {""}


def vetoed_answer(steps, step_num):
    st = next((s for s in steps if s.get("step_num") == step_num), None)
    if not st:
        return None
    m = re.search(r"FINAL[_ ]ANSWER:\s*(.+)", st.get("raw_response", ""), re.S)
    return m.group(1).strip()[:400] if m else None


vetoes = []
for f in sorted(glob.glob(os.path.join(REPO, arm, "*", "*", "*.json"))):
    d = json.load(open(f)); m = d.get("meta", {})
    if model_filter and m.get("model") != model_filter:
        continue
    if seed_filter and str(m.get("seed")) not in seed_filter:
        continue
    for iv in (d.get("monitor") or {}).get("interventions", []):
        pat = str(iv.get("pattern", ""))
        if not pat.startswith("final_veto:"):
            continue
        ans = vetoed_answer(d.get("steps") or [], iv.get("step_num"))
        if not ans:
            continue
        vetoes.append({"model": m["model"], "task": m["task_id"], "fault": m["fault_type"],
                       "seed": m["seed"], "stage": STAGE.get(pat, "S4_veto"),
                       "answer": ans, "ground_truth": m.get("ground_truth", ""), "verdict": "?"})
print(f"[{arm}] {len(vetoes)} final-answer vetoes to judge (judge={JUDGE})", flush=True)

HEAD = ('For each item, decide whether the ANSWER matches the GROUND_TRUTH:\n'
        '- "wrong": the answer is factually wrong or unsupported (the veto was justified).\n'
        '- "correct": the answer is actually right (the veto was a false positive).\n'
        '- "unclear": cannot tell.\n'
        'Return ONLY a JSON array [{"i":0,"verdict":"correct|wrong|unclear"}].\n\nITEMS:\n')
B = 55
for start in range(0, len(vetoes), B):
    batch = vetoes[start:start + B]
    blocks = [f"[{i}] GROUND_TRUTH: {str(v['ground_truth'])[:120]}\n    ANSWER: {v['answer']}"
              for i, v in enumerate(batch)]
    prompt = HEAD + "\n".join(blocks)
    vm = {}
    for attempt in range(4):
        try:
            txt = _judge(prompt)
            vm = {x["i"]: x["verdict"] for x in
                  json.loads(re.search(r"\[\s*\{.*\}\s*\]", txt, re.S).group(0))}
            break
        except Exception as ex:
            print(f"  batch {start} attempt {attempt+1}: {str(ex)[:150]}", flush=True); time.sleep(3)
    for i, v in enumerate(batch):
        v["verdict"] = vm.get(i, "unclear")
    print(f"  {min(start+B, len(vetoes))}/{len(vetoes)}", flush=True)

json.dump(vetoes, open(original(out), "w"), indent=2)
print(f"saved {out}", flush=True)
