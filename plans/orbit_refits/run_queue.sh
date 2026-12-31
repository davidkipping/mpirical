#!/bin/bash
# Run a list of systems through fit_system.jl, JOBS at a time, THREADS threads each.
# Usage: run_queue.sh <n_rounds> <name1> <name2> ...   (env: JOBS=2 THREADS=4 TAG="")
# After every finished system the summary CSV is rebuilt, so partial progress survives.
cd "$(dirname "$0")"
NR=$1; shift
JOBS=${JOBS:-2}; THREADS=${THREADS:-4}; TAG=${TAG:-}
JL=~/.juliaup/bin/julia
run_one() {
  n=$1
  if [ -s "diagnostics/${n}${TAG}.json" ]; then echo "skip $n (done)"; return; fi
  if ! mkdir "logs/${n}${TAG}.lock" 2>/dev/null; then echo "skip $n (another queue has it)"; return; fi
  $JL --project=jlenv --threads=$THREADS fit_system.jl "$n" "$NR" 2 "$TAG" > "logs/${n}${TAG}.log" 2>&1
  echo "$(date '+%H:%M') finished $n (exit $?)"
  ../../.venv-orbit/bin/python -I build_summary.py > /dev/null 2>&1
}
export -f run_one; export NR THREADS TAG JL
printf "%s\n" "$@" | xargs -P "$JOBS" -I{} bash -c 'run_one {}'
