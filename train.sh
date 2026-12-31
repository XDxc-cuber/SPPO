#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Run in the shared WebShop environment with both ALFWorld and WebShop installed.
    bash train.sh {alfworld|webshop} {sft|sppo|grpo|gigpo} {1.5B|7B} [overrides ...]
    bash train.sh alfworld sppo 1.5B --cfg job --resolve
    bash train.sh webshop gigpo 7B

Set DATA_ROOT, MODEL_ROOT and OUTPUT_ROOT to external directories.
The defaults are data, models and outputs next to this repository.
ACTOR_MODEL_PATH selects the base model. SKILL_GENERATOR_MODEL_PATH selects
the SFT output directory and the initial generator for SPPO.
SFT_DATA points to JSONL with question_id, prompt and response.
ALFWORLD_DATA points to the environment data. TRAIN_PARQUET and VAL_PARQUET
select the ALFWorld input tables. Set EXCLUDE_TRAIN_GAME_FILES to the
baseline split file or an empty value to use all training games.
WEBSHOP_DATA and WEBSHOP_LUCENE_INDEX select the catalog and search index.
Set WEBSHOP_TARGETS to an external target manifest for exact baseline checks.
Both 7B SPPO runs use two eight-GPU Ray nodes with shared paths.
Start the cluster first and launch once on its head. RAY_INIT_ADDRESS
defaults to auto. The actor and generator each use a one-node pool.
All other profiles use one eight-GPU node. Set RUN_DIR for a specific run.
ALFWorld 7B SPPO resumes the latest checkpoint in that directory by default.
Use a new RUN_DIR or RESUME_MODE=disable to start from scratch.

ALFWorld saves game outcomes in RUN_DIR/seen140 and selects checkpoints by
val/seen128/success_rate on a fixed draw with repeats. RUN_DIR/seen128
contains draws.csv, validation.csv and best.csv. To rescore an existing run
    python scripts/sample_sorted_seen128.py "$RUN_DIR/seen140" --output-dir "$RUN_DIR/seen128"
The same command accepts a combined seen_gamefile_won.csv as input.
HELP
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ $# -lt 3 ]]; then usage >&2; exit 2; fi
TASK=$1
ALG=$2
SIZE=$3
shift 3
[[ $TASK == alfworld || $TASK == webshop ]] || { usage >&2; exit 2; }
[[ $ALG =~ ^(sft|sppo|grpo|gigpo)$ ]] || { usage >&2; exit 2; }
[[ $SIZE == 1.5B || $SIZE == 7B ]] || { usage >&2; exit 2; }

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PARENT=$(dirname "$REPO_ROOT")
absolute() {
    if [[ -z $1 || $1 == /* ]]; then printf '%s\n' "$1"; else printf '%s\n' "$PWD/$1"; fi
}
DATA_ROOT=$(absolute "${DATA_ROOT:-$PARENT/data}")
MODEL_ROOT=$(absolute "${MODEL_ROOT:-$PARENT/models}")
OUTPUT_ROOT=$(absolute "${OUTPUT_ROOT:-$PARENT/outputs}")
ACTOR_MODEL_PATH=$(absolute "${ACTOR_MODEL_PATH:-$MODEL_ROOT/Qwen2.5-$SIZE-Instruct}")
SKILL_GENERATOR_MODEL_PATH=$(absolute "${SKILL_GENERATOR_MODEL_PATH:-$MODEL_ROOT/generator-$TASK-$SIZE}")
SFT_DATA=$(absolute "${SFT_DATA:-$DATA_ROOT/$TASK/sft.jsonl}")
SEED=${SEED:-0}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${TASK}_${ALG}_${SIZE}_seed${SEED}}
RUN_DIR=$(absolute "${RUN_DIR:-$OUTPUT_ROOT/$EXPERIMENT_NAME}")
CKPT_DIR=$(absolute "${CKPT_DIR:-$RUN_DIR/ckpt}")
export REPO_ROOT SEED EXPERIMENT_NAME ACTOR_MODEL_PATH SKILL_GENERATOR_MODEL_PATH
export PYTHONPATH="$REPO_ROOT" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false VLLM_USE_MODELSCOPE=False VLLM_USE_V1=0
export RAY_USAGE_STATS_ENABLED=0 VLLM_NO_USAGE_STATS=1 VLLM_ATTENTION_BACKEND=XFORMERS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_MODE=offline HYDRA_FULL_ERROR=1

if [[ $ALG == sft ]]; then
    extra=(--eval-steps 50 --valid-ratio 0.2)
    if [[ $TASK == webshop ]]; then extra=(--eval-steps 12 --valid-ratio 0.104 --max-steps 24); fi
    if [[ ${1:-} == --help ]]; then exec python -m sft.train_generator --help; fi
    exec python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=${N_GPUS_PER_NODE:-8} \
        -m sft.train_generator --data "$SFT_DATA" --model "$ACTOR_MODEL_PATH" \
        --output-dir "$SKILL_GENERATOR_MODEL_PATH" --fsdp "full_shard auto_wrap" \
        --fsdp-layer-cls Qwen2DecoderLayer --save-strategy epoch --save-only-model \
        --save-total-limit 1 --max-length 1024 --num-train-epochs 2 \
        --per-device-train-batch-size 4 --per-device-eval-batch-size 4 \
        --gradient-accumulation-steps 2 --learning-rate 1e-5 --warmup-ratio 0.03 \
        --logging-steps 2 --seed 42 --gradient-checkpointing "${extra[@]}" "$@"
fi

if [[ $TASK == alfworld ]]; then
    ALFWORLD_DATA=$(absolute "${ALFWORLD_DATA:-$DATA_ROOT/alfworld}")
    export ALFWORLD_DATA
    TRAIN_PARQUET=$(absolute "${TRAIN_PARQUET:-$DATA_ROOT/alfworld/train.parquet}")
    VAL_PARQUET=$(absolute "${VAL_PARQUET:-$DATA_ROOT/alfworld/val.parquet}")
    if [[ $ALG == sppo ]]; then
        EXCLUDE_TRAIN_GAME_FILES=$(absolute "${EXCLUDE_TRAIN_GAME_FILES-}")
    else
        EXCLUDE_TRAIN_GAME_FILES=$(absolute "${EXCLUDE_TRAIN_GAME_FILES-$DATA_ROOT/alfworld/exclude_train_games.txt}")
    fi
else
    WEBSHOP_DATA=$(absolute "${WEBSHOP_DATA:-$DATA_ROOT/webshop}")
    WEBSHOP_LUCENE_INDEX=$(absolute "${WEBSHOP_LUCENE_INDEX:-$DATA_ROOT/webshop_indexes}")
    JAVA_HOME=${WEBSHOP_JDK_PREFIX:-${CONDA_PREFIX:-$(python -c 'import sys; print(sys.prefix)')}}
    JVM_PATH=${JVM_PATH:-$JAVA_HOME/lib/jvm/lib/server/libjvm.so}
    export WEBSHOP_DATA WEBSHOP_LUCENE_INDEX JAVA_HOME JVM_PATH
    export PATH="$JAVA_HOME/bin:$PATH"
    if [[ -n ${WEBSHOP_TARGETS:-} ]]; then export WEBSHOP_TARGETS="$(absolute "$WEBSHOP_TARGETS")"; fi
    TRAIN_PARQUET=$RUN_DIR/data/train.parquet
    VAL_PARQUET=$RUN_DIR/data/val.parquet
    if [[ " $* " != *" --cfg "* && " $* " != *" --help "* ]]; then
        python "$REPO_ROOT/scripts/prepare_webshop.py" "$RUN_DIR/data" "$ALG"
    fi
fi

cd "$REPO_ROOT"
if [[ $ALG == sppo ]]; then
    source "$REPO_ROOT/scripts/${TASK}_sppo.sh" "$@"
else
    source "$REPO_ROOT/scripts/${TASK}_baseline.sh" "$@"
fi
