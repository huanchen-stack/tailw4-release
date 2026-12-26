#!/usr/bin/env bash
# The second model of the paper: choose model and problems on the untrained models, check everything, then train.
#
#   second_model.sh check       one GPU, about 3-5 hours; walks the list below, stops at the first model that passes every check
#   second_model.sh arm ARM     train one arm (bf16 | tail_w4 | uniform_w4) of the chosen setup; resumes from its last checkpoint
#   second_model.sh eval NAME   sampled accuracy of start | bf16 | tail_w4 | uniform_w4 on the 1,024 held-out problems
#   second_model.sh compare     accuracies and paired differences once the evals are done, CPU only
#
# The list was fixed on 2026-12-26, after Phi-4-mini-reasoning had failed the checks on Big-Math (solve rate 2-16/64: 13.3% of
# answers cut off, 25.0% of questions with different rewards; 17-32/64: mean reward 0.844, 9.4%) and before anything below ran:
#   1. Phi-4-mini-reasoning, Knights-and-Knaves, 3-7, 4-8, 5-9, 6-10 people, cap 12,288
#   2. Qwen3.5-9B, thinking off, cap 24,576: Big-Math solve rate 2-16/64 (as the main run), then the same four puzzle levels
# Per model the first problems that pass `setup_gates.py probe` count. If a later check of that model fails, the next model is
# tried, not its next problems. No trained result plays a role. A crash (anything but a failed check) stops the script; run it
# again to go on, finished stages are skipped.
#
# Environment: FROZEN (checkout 59548ca, set up), TAILW4_WORK, PHI (local snapshot of microsoft/Phi-4-mini-reasoning @0e3b1e2d),
# BIGMATH (directory with train.parquet and validation.parquet of solve rate 2-16/64), QUANT_PY (python with llm-compressor
# 0.14.0). Optional: PY, OUT, MODELS="phi" (leave out the second model), EXTRA (more --set arguments, for the memory split).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$HERE")"
: "${FROZEN:?}" "${TAILW4_WORK:?}" "${PHI:?}" "${BIGMATH:?}"
PY="${PY:-$FROZEN/.venv/bin/python}"; OUT="${OUT:-$TAILW4_WORK/second_model}"; MODELS="${MODELS:-phi q9b}"
export TAILW4_WORK TAILW4_VERL="$FROZEN/third_party/verl"
VLLM="$FROZEN/third_party/vllm"; LOGIC="$ROOT/data/knights_knaves"
mkdir -p "$OUT/.done"

die() { echo "second_model.sh: $*" >&2; exit 1; }
stage() {  # NAME COMMAND...: run once; any failure stops the script
  local name="$1" start=$SECONDS; shift
  [[ -e "$OUT/.done/$name" ]] && return 0
  echo "== $name"; mkdir -p "$OUT/logs"
  "$@" > "$OUT/logs/$name.log" 2>&1 || die "$name failed, see $OUT/logs/$name.log"
  echo "   $((SECONDS - start)) s"; touch "$OUT/.done/$name"
}
gate() {  # NAME COMMAND...: 0 = passed, 1 = failed; anything else stops the script
  local name="$1" rc=0; shift
  "$PY" "$HERE/setup_gates.py" --save "$OUT/gate_$name.json" "$@" || rc=$?
  case $rc in 0) return 0 ;; 3) return 1 ;; *) die "gate $name could not be checked" ;; esac
}
driver() { (cd "$FROZEN" && ./run.sh "$@"); }

model_setup() {  # phi | q9b
  if [[ $1 == phi ]]; then
    KEY=phi4_mini_reasoning BASE="$PHI" INT4="$OUT/phi4_mini_w4" CAP=12288 THINK="" CONFIG="$ROOT/configs/logic_phi4_mini.yaml"
    PROBLEMS="p3-7 p4-8 p5-9 p6-10"; LORA=(--target-modules qkv_proj,o_proj,gate_up_proj,down_proj)
    MODEL_SET=(--set "model={key: $KEY, path: $BASE, int4_path: $INT4}")
  else
    KEY=qwen3_5_9b BASE=Qwen/Qwen3.5-9B INT4=Intel/Qwen3.5-9B-int4-AutoRound CAP=24576 THINK=--no-thinking CONFIG="$ROOT/configs/second_qwen35_9b.yaml"
    PROBLEMS="bigmath p3-7 p4-8 p5-9 p6-10"; LORA=(); MODEL_SET=()
  fi
  ZERO="$TAILW4_WORK/assets/$KEY/zero_lora_r16"
}
problem_setup() {  # bigmath | puzzle level
  if [[ $1 == bigmath ]]; then DATA="$BIGMATH"; unset REWARD_FN; else DATA="$LOGIC/$1"; export REWARD_FN="$HERE/logic_rewards.py"; fi
  export CONTINUATIONS_PER_CUT=64  # the submission's calibration
  ARGS=("$CONFIG" "${MODEL_SET[@]}" --set "data.train_parquet=$DATA/train.parquet" --set "data.eval_parquet=$DATA/validation.parquet" ${EXTRA:-})
}
make_zero_lora() {  # with every LoRA module of the model: the tool's default list misses two of Phi's four
  "$PY" "$VLLM/tools/rollout_lora/make_zero_lora.py" --model "$BASE" --rank 16 --output "$ZERO" "${LORA[@]}" && touch "$ZERO/.complete"
}

check_model() {  # MODEL: 0 = every check passed, 1 = a check failed
  local m="$1" p chosen=""
  model_setup "$m"
  for p in $PROBLEMS; do
    problem_setup "$p"
    stage "${m}_probe_$p" "$PY" "$HERE/sampled_eval.py" sample --data "$DATA/train.parquet" --rows 0:64 --n 4 --cap "$CAP" $THINK \
      --model "$BASE" --adapter start=none --out "$OUT/probe/${m}_$p"
    if gate "${m}_probe_$p" probe --answers "$OUT/probe/${m}_$p/start.jsonl" --data "$DATA/train.parquet"; then chosen="$p"; break; fi
  done
  [[ -n "$chosen" ]] || { echo "$m: no problems passed"; return 1; }
  echo "$m: problems $chosen"

  if [[ $m == phi ]]; then
    : "${QUANT_PY:?python with llm-compressor}"
    # a half-written checkpoint of an interrupted run is in the way
    [[ -e "$OUT/.done/phi_int4" ]] || rm -rf "$INT4"
    stage phi_int4 "$QUANT_PY" "$HERE/quantize_w4.py" --model "$BASE" --data "$DATA/train.parquet" --answers "$OUT/probe/phi_$chosen/start.jsonl" --out "$INT4"
    stage phi_audit "$PY" "$VLLM/tools/precision_scheduler/models/prepare_phi4mini.py" --bf16 "$BASE" --w4 "$INT4" --skip-adapter --output-dir "$OUT/phi_audit"
  fi
  stage "${m}_zero_lora" make_zero_lora
  local shift=(--adapter "$ZERO" --out "$OUT/shift_$m" --cap "$CAP" $THINK)
  stage "${m}_shift_sample" "$PY" "$HERE/dist_shift.py" sample "${shift[@]}" --data "$DATA/validation.parquet" --limit 64 --model "$BASE"
  stage "${m}_shift_bf16" "$PY" "$HERE/dist_shift.py" score "${shift[@]}" --precision bf16 --model "$BASE"
  stage "${m}_shift_repeat" "$PY" "$HERE/dist_shift.py" score "${shift[@]}" --precision bf16_repeat --max-num-batched-tokens 3072 --model "$BASE"
  stage "${m}_shift_w4" "$PY" "$HERE/dist_shift.py" score "${shift[@]}" --precision w4 --model "$INT4"
  stage "${m}_shift_analyze" "$PY" "$HERE/dist_shift.py" analyze --out "$OUT/shift_$m"
  gate "${m}_shift" shift --summary "$OUT/shift_$m/summary.json" || { echo "$m: INT4 too far from BF16"; return 1; }

  local two=("${ARGS[@]}" --set "name=second_${m}_two_steps" --set train.steps=2 --set train.save_every=2 --set "eval.steps=[0,2]")
  stage "${m}_two_steps_data" driver run "${two[@]}" --only data
  stage "${m}_two_steps_assets" driver run "${two[@]}" --only assets
  stage "${m}_two_steps" driver run "${two[@]}" --only train --arms bf16
  gate "${m}_trainer" trainer --run "$TAILW4_WORK/experiments/second_${m}_two_steps/runs/bf16/seed42" || { echo "$m: trainer and vLLM disagree"; return 1; }

  stage "${m}_data" driver run "${ARGS[@]}" --only data
  stage "${m}_assets" driver run "${ARGS[@]}" --only assets
  stage "${m}_calibrate" driver run "${ARGS[@]}" --only calibrate
  local calib; calib="$TAILW4_WORK/experiments/$(sed -n 's/^name: *//p' "$CONFIG")/calib"
  stage "${m}_policy_check" "$PY" "$HERE/policy_check.py" --heatmap "$calib/heatmap/heatmap.json" --cap "$CAP" \
    --lengths "$calib/tail_w4/bf16/traces/request_lifetimes_replica000_node000.jsonl" \
    --w4-cont-trace "$calib/tail_w4/tail_w4/request_lifetimes_replica000_node000.jsonl" \
    --policy "$calib/policy_static.json" --slope "$calib/downstream_slope.json"
  gate "${m}_policy" policy --output "$OUT/logs/${m}_policy_check.log" || { echo "$m: Tail-W4 would hardly use INT4"; return 1; }
  echo "$m $chosen" > "$OUT/choice"
}

load_choice() {
  [[ -s "$OUT/choice" ]] || die "no choice yet: run 'second_model.sh check' first"
  read -r M P < "$OUT/choice"; model_setup "$M"; problem_setup "$P"
  EXP="$TAILW4_WORK/experiments/$(sed -n 's/^name: *//p' "$CONFIG")"
}

case "${1:-}" in
  check)
    [[ -s "$OUT/choice" ]] && { echo "already chosen: $(cat "$OUT/choice")"; exit 0; }
    for m in $MODELS; do
      if check_model "$m"; then echo "CHOSEN: $(cat "$OUT/choice"). Next: second_model.sh arm bf16 | tail_w4 | uniform_w4"; exit 0; fi
    done
    echo "NOTHING PASSED"; exit 3 ;;
  arm)
    case "${2:-}" in bf16 | tail_w4 | uniform_w4) ;; *) die "arm bf16 | tail_w4 | uniform_w4" ;; esac
    load_choice; driver run "${ARGS[@]}" --only train --arms "$2" ;;
  eval)
    load_choice
    case "${2:-}" in
      start) adapter="$EXP/start/adapter" ;;
      bf16 | tail_w4 | uniform_w4) adapter="$EXP/runs/$2/seed42/checkpoints/global_step_200" ;;
      *) die "eval start | bf16 | tail_w4 | uniform_w4" ;;
    esac
    # one file per checkpoint, so these can run at the same time
    "$PY" "$HERE/sampled_eval.py" sample --data "$DATA/validation.parquet" --n 4 --chunk 60 --cap "$CAP" $THINK --model "$BASE" \
      --adapter "$2=$adapter" --out "$EXP/sampled" ;;
  compare)
    load_choice
    skip=(); [[ $P == bigmath ]] && skip=(--skip-rows 108,197,425)  # near-copies of training questions
    "$PY" "$HERE/sampled_eval.py" compare --out "$EXP/sampled" "${skip[@]}" --pair bf16:start --pair tail_w4:bf16 --pair uniform_w4:bf16 ;;
  *) sed -n '2,23p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
