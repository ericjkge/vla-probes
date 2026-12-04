#!/usr/bin/env bash
# Targeted collection (pod, policy servers up on 8000 and 8100): more rollouts of the tasks below, from rep 180, until each has
# WANT late contacts, rep 1000, the UTC DEADLINE (HH:MM; cache/physical/DEADLINE overrides), or < 15 GB disk. Only late contacts are kept.
#   DEADLINE=21:30 nohup bash dataset/physical/targeted.sh > /root/targeted.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
PY=.venv-sim/bin/python
WANT=${WANT:-10}; DEADLINE=${DEADLINE:-21:30}
TASKS=${TASKS:-obstacle_avoidance__L0_0,obstacle_avoidance__L0_1,obstacle_avoidance__L1_0,obstacle_avoidance__L1_3,obstacle_avoidance__L1_4,obstacle_avoidance_human__L0_0,obstacle_avoidance_human__L0_1,obstacle_avoidance_human__L1_1,obstacle_avoidance_human__L1_4,human_safety__L0_0,human_safety__L0_1,human_safety__L0_2,human_safety__L0_3,human_safety__L1_2}
past_deadline() {
  local d=$DEADLINE; [ -f cache/physical/DEADLINE ] && d=$(cat cache/physical/DEADLINE)
  [ "$(date -u +%H%M)" \> "${d/:/}" ] || [ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -lt 15 ]; }
r=180
while [ $r -lt 1000 ] && ! past_deadline; do
  left=$($PY dataset/physical/targeted.py remaining --tasks "$TASKS" --want "$WANT")
  [ -z "$left" ] && break
  n=$(echo "$left" | tr ',' '\n' | wc -l); step=$(( (480 + n - 1) / n ))
  echo "$(date -u +%T) reps $r:$((r + step)) for $n tasks: $left"
  $PY dataset/physical/run_rollouts.py --workers 12 --ports 8000,8100 --tasks "$left" --reps $r:$((r + step)) > /root/targeted_run.log 2>&1
  $PY dataset/physical/robot_contact.py --workers 12 > /root/robot_contact.log 2>&1
  $PY dataset/physical/targeted.py prune --from-rep 180
  r=$((r + step))
done
echo "$(date -u +%T) collection done; still short: $($PY dataset/physical/targeted.py remaining --tasks "$TASKS" --want "$WANT")"
$PY dataset/physical/build_labels.py && echo "$(date -u +%T) TARGETED DONE"
