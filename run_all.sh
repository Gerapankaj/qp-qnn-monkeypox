#!/bin/sh
# Runs all four dataset pipelines. Logs -> results/logs, metrics -> results/*.json, plots -> results/*.png
cd "$(dirname "$0")"
PY=./.qnn-env/bin/python
mkdir -p results/logs
for s in 01_case_timeline_qnn 02_countrywise_trend_qnn 03_skin_lesion_qnn 04_tweets_sentiment_qnn; do
  echo "== $s"
  $PY "$s.py" > "results/logs/${s%%_*}.log" 2>&1 && grep -A6 -E "^Summary|CV summary" "results/logs/${s%%_*}.log"
done
