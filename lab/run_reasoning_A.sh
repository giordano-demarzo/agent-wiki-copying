#!/usr/bin/env bash
# Fig. 4a (design A of replicate.py) with more reasoning, on the local models, one after the other on one GPU:
# gpt-oss-20b and Qwen3.8 27B at medium reasoning effort, Gemma 4 31B and 26B-A4B with thinking on.
# Writes data/answers/replicate_<model>_effort-medium.jsonl or replicate_<model>_thinking.jsonl. Logs in lab/logs/.
set -u
cd "$(dirname "$0")"
source <(sed -n '/^COMMON=/,/^run_args() {/p' run_replications.sh | sed '$d')
export PATH=${VLLM_ENV:-/home/jovyan/envs/ilo-vllm}/bin:$PATH
run() {   # name, tag, options of replicate.py
  name=$1; tag=$2; shift 2
  log=logs/vllm_${name}_$tag.log; rm -f "$log"
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 5; done
  vllm serve $(serve_args "$name") --served-model-name "$name" $COMMON > "$log" 2>&1 &
  pid=$!
  until curl -sf localhost:8011/v1/models > /dev/null || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  if ! kill -0 $pid 2>/dev/null; then echo "== $name $tag: the server failed"; return; fi
  echo "== $name $tag ($(date))"
  python replicate.py --model "$name" --designs A --tag "$tag" "$@" > logs/replicate_${name}_A_$tag.log 2>&1
  python replicate.py --model "$name" --designs A --tag "$tag" --retry "$@" >> logs/replicate_${name}_A_$tag.log 2>&1
  tail -n 13 logs/replicate_${name}_A_$tag.log
  kill $pid; wait $pid 2>/dev/null
}
run gpt-oss-20b effort-medium --reasoning-effort medium
run qwen3.8-27b effort-medium --reasoning-effort medium
run gemma-4-31b thinking --extra-body '{"chat_template_kwargs": {"enable_thinking": true}}'
run gemma-4-26b-a4b thinking --extra-body '{"chat_template_kwargs": {"enable_thinking": true}}'
echo "== all done ($(date))"
