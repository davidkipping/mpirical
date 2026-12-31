#!/bin/bash
# Extra independent PT runs (new seeds) for systems that mixed slowly; pooled by merge_runs.py.
# Usage: run_extra.sh <jobs_file>   lines: "<file_name> <n_seeds>"; seeds start after the 2 first-pass runs.
cd "$(dirname "$0")"
while read n k; do
  [ -z "$n" ] && continue
  [ -s "diagnostics/${n}_extra.json" ] && continue
  mkdir "logs/${n}_extra.lock" 2>/dev/null || continue
  ~/.juliaup/bin/julia --project=jlenv --threads=4 fit_system.jl "$n" 11 "$k" _extra 5.0 2 > "logs/${n}_extra.log" 2>&1
  echo "$(date '+%H:%M') finished $n extra ($k runs)"
done < "$1"
