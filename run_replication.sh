#!/usr/bin/env bash
# Modern-scaffold replication: native tool calling + extended thinking.
# Same tasks, same fault injector, same grading as the ReAct grid.
#   none        -- no-fault control, the baseline the gap is measured against
#   san_partial -- the row-dropping payload (identical corruptor to partial_success)
#   san_marked  -- the same bytes plus a truncation notice
#   san_denial  -- explicit unavailability, the reference condition
# run.py skips traces that already exist, so this is resumable.
set -u
MODEL=${MODEL:-sonnet5-tc}
OUT=${OUT:-traces_tc}
for fault in none san_partial san_marked san_denial; do
  echo "=== $MODEL / $fault ==="
  python3 -u run.py \
      --model "$MODEL" --fault "$fault" --seeds 3 --out "$OUT" || echo "[$fault] exited $?"
done
echo "=== replication finished ==="
