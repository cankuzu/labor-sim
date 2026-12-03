#!/usr/bin/env bash
# Experiment 2 on ONE GPU machine, several seeds at the same time (SEEDS="1 2 3 4").
#   OUT=/content/drive/MyDrive/labor-sim-results/simulations bash scripts/run_exp2_parallel.sh
#
# Models run one after another; for each model the three seeds run as three processes at once,
# so only one model is in GPU memory and Ollama batches their requests together. Ollama is
# restarted with 3 x 8 = 24 parallel slots (KV cache for 24 x 4k tokens + an 8B model fits a 24 GB L4).
# Results are identical to running the seeds one by one (fixed seeds). Finished runs are skipped,
# so the script can be started again after a disconnect. Logs: /content/logs/<model>_s<seed>.log
set -uo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:?set OUT to the results folder}"
SEEDS="${SEEDS:-1 2 3}"
EXPOSURE="${EXPOSURE:-}"      # empty = config default (eloundou); anthropic | microsoft | aioe for the sensitivity runs
# PROMPT_VARIANT=b|c in the environment selects another prompt wording (run folders get a _pb / _pc tag)
MODELS="${MODELS_KEYS:-llama-instruct llama-base mistral-instruct mistral-base qwen-instruct}"
LOGS="${LOGS:-/content/logs}"
mkdir -p "$LOGS" "$OUT"

n=$(echo $SEEDS | wc -w)
pkill -x ollama 2>/dev/null; sleep 2
# Context per request. Without this, recent Ollama versions pick a very large default on 48 GB+ GPUs
# (256k tokens x parallel slots), the KV cache no longer fits in GPU memory, the model runs from host RAM
# and nothing finishes (seen on an A100 80 GB: GPU 0 %, 58 GB host RAM, no quarter done in 90 minutes).
CTX="${CTX:-4096}"             # 2048 is enough (prompts are a few hundred tokens, answers <= 160) and lets 4 seeds fit a 24 GB L4
OLLAMA_CONTEXT_LENGTH=$CTX OLLAMA_FLASH_ATTENTION=1 OLLAMA_NUM_PARALLEL=$((8 * n)) OLLAMA_MAX_LOADED_MODELS=1 setsid nohup ollama serve >/tmp/ollama.log 2>&1 < /dev/null &
for _ in $(seq 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 1; done

for m in $MODELS; do
  echo "$(date +%H:%M:%S) $m: seeds $SEEDS" >> "$LOGS/progress.log"
  pids=""
  for s in $SEEDS; do
    python scripts/run_simulation.py --policy llm --models "$m" --seeds "$s" --out-root "$OUT" ${EXPOSURE:+--exposure "$EXPOSURE"} \
      > "$LOGS/${m}_s${s}.log" 2>&1 &
    pids="$pids $!"
  done
  # wait only for the simulation processes: a bare `wait` also waits for the ollama server
  # started above, never returns, and the next model never starts
  wait $pids
  echo "$(date +%H:%M:%S) $m: done" >> "$LOGS/progress.log"
done
echo "$(date +%H:%M:%S) ALL DONE" >> "$LOGS/progress.log"
