#!/usr/bin/env bash
# Controls of the review (R4) on the local models, one after the other on one GPU: the W pages with their words
# scrambled (D, data/trials_scrambled.jsonl) and presented as the agent's own notes (B, data/trials_own.jsonl).
# Same settings as the Fig. 2 runs (run_copying.sh; gpt-oss-20b at low effort as in the README).
# Replies in data/replies_<model>_scrambled.jsonl and data/replies_<model>_own.jsonl; logs in logs/.
set -u
cd "$(dirname "$0")"
source <(sed -n '/^COMMON=/,/^run_args() {/p' run_replications.sh | sed '$d')
export PATH=${VLLM_ENV:-/home/jovyan/envs/ilo-vllm}/bin:$PATH
MODELS=${*:-gpt-oss-20b gemma-4-31b gemma-4-26b-a4b qwen3.8-27b ministral-3-14b}
for name in $MODELS; do
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 5; done
  log=logs/vllm_R4_$name.log; rm -f "$log"
  vllm serve $(serve_args "$name") --served-model-name "$name" $COMMON > "$log" 2>&1 &
  pid=$!
  until curl -sf localhost:8011/v1/models > /dev/null || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  if ! kill -0 $pid 2>/dev/null; then echo "== $name: the server failed, see $log"; continue; fi
  case "$name" in                       # as the runs of Fig. 2 (see README); Qwen at low effort, Ministral with JSON output
    gpt-oss-20b)     opts="" ;;
    qwen3.8-27b)     opts="--temperature 1.0 --reasoning-effort low" ;;
    ministral-3-14b) opts="--temperature 1.0 --reasoning-effort= --json-mode" ;;
    *)               opts="--temperature 1.0 --reasoning-effort=" ;;
  esac
  conds="scrambled own"
  [ "$name" = qwen3.8-27b ] && conds="R4_original scrambled own"   # the original pages again, with these settings
  for c in $conds; do
    out=data/replies_${name}_$c.jsonl
    python run.py --model "$name" --base-url http://localhost:8011/v1 --trials data/trials_$c.jsonl --kinds W,WB \
        --out "$out" --concurrency 64 $opts > logs/R4_${name}_$c.log 2>&1
    python run.py --model "$name" --base-url http://localhost:8011/v1 --trials data/trials_$c.jsonl --kinds W,WB \
        --out "$out" --concurrency 64 --retry $opts >> logs/R4_${name}_$c.log 2>&1
    echo "== $name $c: $(tail -n 1 logs/R4_${name}_$c.log) ($(date))"
  done
  kill $pid; wait $pid 2>/dev/null
done
echo "== all done ($(date))"
