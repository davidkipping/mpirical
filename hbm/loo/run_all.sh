#!/bin/bash
# Run the LOO study's fits, 7 at a time. Usage: bash hbm/loo/run_all.sh <jobfile>
# Each line of the job file: <dataset> <model> <split> [extra args]. Jobs whose output exists are skipped.
cd "$(dirname "$0")/../.."
mkdir -p hbm/results/loo/logs
grep -v '^#' "$1" | while read -r ds m sp rest; do
  [ -z "$ds" ] && continue
  if [ ! -f "hbm/results/loo/fits/$ds/${m}__${sp}.json" ]; then echo "$ds $m $sp $rest" | sed "s/ *$//"; fi
done | xargs -P 7 -L 1 bash -c 'PYTHONPATH=. .venv-hbm/bin/python -m hbm.loo.fit_job "$0" "$@" > hbm/results/loo/logs/$0_$1_$2.log 2>&1; echo "$0 $1 $2 exit $?"'
