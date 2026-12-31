#!/bin/bash
# runs one queue line: "<prod|attr> <run>"
cd .
kind=$1; run=$2
script=hbm/run_production.py; [ "$kind" = attr ] && script=hbm/run_attribution.py
XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PYTHONPATH=. .venv-hbm/bin/python -W ignore $script $run > hbm/results/production/logs/$run.log 2>&1
echo "$run exit $?"
