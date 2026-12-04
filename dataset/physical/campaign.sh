#!/usr/bin/env bash
# Unattended physical-dataset run on the pod (policy servers already up on ports 8000 and 8100). Run from the repo root:
#   DEADLINE=12:30 TARGET=300 nohup bash dataset/physical/campaign.sh > /root/campaign.log 2>&1 &
# 1. L0/L1, reps 0..99 (3,000 rollouts)   2. L2, reps 0..33 (510 rollouts, held out)
# 3. more L0/L1 in blocks of 20 reps until TARGET contact rollouts in L0/L1 or the UTC DEADLINE (HH:MM)   4. upload to Hugging Face
# Finished rollouts are skipped, so the script can be restarted at any point.
set -u
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl HF_TOKEN=${HF_TOKEN:-$(cat /root/.hf_token)}
PY=.venv-sim/bin/python
RUN="$PY dataset/physical/run_rollouts.py --workers ${WORKERS:-12} --ports 8000,8100"
DEADLINE=${DEADLINE:-12:30}; TARGET=${TARGET:-300}
past_deadline() {   # cache/physical/DEADLINE (HH:MM), if present, overrides $DEADLINE, so the deadline can be moved while running; or < 15 GB disk left
  local d=$DEADLINE; [ -f cache/physical/DEADLINE ] && d=$(cat cache/physical/DEADLINE)
  [ "$(date -u +%H%M)" \> "${d/:/}" ] || [ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -lt 15 ]; }
contacts() { cat cache/physical/rollouts/index_*.jsonl 2>/dev/null | $PY -c "
import sys, json; rows = {}
for l in sys.stdin: r = json.loads(l); rows[(r['suite'], r['level'], r['level_id'], r['rep'])] = r
print(sum(r['outcome'] == 'contact' and r['level'] < 2 for r in rows.values()))"; }

echo "$(date -u +%T) stage 1: L0/L1 reps 0:100"; $RUN --levels 0,1 --reps 0:100
echo "$(date -u +%T) stage 2: L2 reps 0:34"; $RUN --levels 2 --reps 0:34
r=100
while [ "$(contacts)" -lt "$TARGET" ] && ! past_deadline; do
  echo "$(date -u +%T) stage 3: L0/L1 reps $r:$((r + 20)), contacts so far $(contacts)"; $RUN --levels 0,1 --reps $r:$((r + 20)); r=$((r + 20))
done
echo "$(date -u +%T) collection done, L0/L1 contacts: $(contacts)"
$PY dataset/physical/summarize.py --out results/physical/rollout_summary.json
$PY dataset/physical/build_labels.py
echo "$(date -u +%T) uploading"   # the openpi venv's huggingface_hub (0.32) has upload_large_folder; the sim venv's newer one does not
${UPLOAD_PY:-/root/openpi-venv/bin/python} dataset/physical/upload_hf.py && echo "$(date -u +%T) UPLOAD DONE"
