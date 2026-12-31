#!/usr/bin/env bash
set -euo pipefail

NNODES="${NNODES:-1}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
ACTOR_GPUS="${ACTOR_GPUS:-8}"
SKILL_GENERATOR_GPUS="${SKILL_GENERATOR_GPUS:-8}"
ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-False}"
ROLLOUT_FREE_CACHE_ENGINE="${ROLLOUT_FREE_CACHE_ENGINE:-False}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
FSDP_SIZE="${FSDP_SIZE:--1}"
OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD:-True}"
USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-True}"
NOSKILL_ROLLOUTS="${NOSKILL_ROLLOUTS:-8}"
GOOD_SKILL_ROLLOUTS="${GOOD_SKILL_ROLLOUTS:-4}"
LAGGED_SKILL_ROLLOUTS="${LAGGED_SKILL_ROLLOUTS:-4}"
ENV_ROLLOUT_N="${ENV_ROLLOUT_N:-16}"
ACTOR_GOOD_SKILL_ROLLOUTS="${ACTOR_GOOD_SKILL_ROLLOUTS:-0}"
ACTOR_LAGGED_SKILL_ROLLOUTS="${ACTOR_LAGGED_SKILL_ROLLOUTS:-0}"
ACTOR_SKILL_SUBSAMPLE_SEED="${ACTOR_SKILL_SUBSAMPLE_SEED:-0}"
DYNAMIC_SKILL_INJECTION="${DYNAMIC_SKILL_INJECTION:-False}"
GATE_ENABLED="${GATE_ENABLED:-False}"
GATE_KEEP_SKILL_ROLLOUTS="${GATE_KEEP_SKILL_ROLLOUTS:-4}"
SKILL_POSITION="${SKILL_POSITION:-head}"
SKILL_FRAMING="${SKILL_FRAMING:-reference}"
SKILL_FRAMING_LAGGED="${SKILL_FRAMING_LAGGED:-}"
LAGGED_SKILL_PROMPT_KEY="${LAGGED_SKILL_PROMPT_KEY:-alfworld_generate_good_skill_noanswer}"
FREEZE_SKILL_GENERATOR="${FREEZE_SKILL_GENERATOR:-False}"
SKILL_GENERATOR_LAG_STEPS="${SKILL_GENERATOR_LAG_STEPS:-10}"
SKILL_GENERATOR_UPDATE_INTERVAL="${SKILL_GENERATOR_UPDATE_INTERVAL:-16}"
MAX_SKILL_TOKENS="${MAX_SKILL_TOKENS:-128}"
USE_PLAIN_PROMPT_FOR_LOGPROB="${USE_PLAIN_PROMPT_FOR_LOGPROB:-True}"
CONDITIONAL_GUIDE_INTERNALIZATION="${CONDITIONAL_GUIDE_INTERNALIZATION:-True}"
DOUBLE_SCORE_POSITIVE_SKILL_ROWS="${DOUBLE_SCORE_POSITIVE_SKILL_ROWS:-True}"
DOUBLE_SCORE_DBL_WEIGHT="${DOUBLE_SCORE_DBL_WEIGHT:-0.5}"
SKILL_POSITIVE_ADVANTAGE_ONLY="${SKILL_POSITIVE_ADVANTAGE_ONLY:-False}"
SKILL_FOLLOW_KL_ENABLED="${SKILL_FOLLOW_KL_ENABLED:-False}"
SKILL_FOLLOW_KL_COEF="${SKILL_FOLLOW_KL_COEF:-0.02}"
SKILL_FOLLOW_KL_SCOPE="${SKILL_FOLLOW_KL_SCOPE:-skill}"
SKILL_FOLLOW_KL_PENALTY="${SKILL_FOLLOW_KL_PENALTY:-low_var_kl}"
SKILL_FOLLOW_KL_REQUIRE_PARSE_VALID="${SKILL_FOLLOW_KL_REQUIRE_PARSE_VALID:-True}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-150}"
GAMES_PER_ROLLOUT_WAVE="${GAMES_PER_ROLLOUT_WAVE:-16}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-256}"
LOGPROB_MICRO_BSZ="${LOGPROB_MICRO_BSZ:-16}"
CLIP_RATIO="${CLIP_RATIO:-0.2}"
CLIP_RATIO_HIGH_BOOSTED="${CLIP_RATIO_HIGH_BOOSTED:-0.2}"
ENTROPY_COEFF="${ENTROPY_COEFF:-0.001}"
LOSS_AGG_MODE="${LOSS_AGG_MODE:-token-mean}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.01}"
SKILL_GENERATOR_KL_LOSS_COEF="${SKILL_GENERATOR_KL_LOSS_COEF:-0.05}"
INVALID_ACTION_PENALTY="${INVALID_ACTION_PENALTY:--0.1}"
NOOP_ACTION_PENALTY="${NOOP_ACTION_PENALTY:--0.1}"
LENGTH_PENALTY="${LENGTH_PENALTY:-0}"
LENGTH_PENALTY_THRESHOLD="${LENGTH_PENALTY_THRESHOLD:-30}"
DENSE_LENGTH_PENALTY="${DENSE_LENGTH_PENALTY:-0}"
SKILL_FORMAT_PENALTY="${SKILL_FORMAT_PENALTY:--10}"
SKILL_INVALID_PENALTY="${SKILL_INVALID_PENALTY:-5}"
ENV_MAX_STEPS="${ENV_MAX_STEPS:-50}"
PROMPT_FORMAT="${PROMPT_FORMAT:-graphgpo}"
HISTORY_WINDOW="${HISTORY_WINDOW:-2}"
AUGMENT_OBS="${AUGMENT_OBS:-False}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-16384}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
VAL_WITH_SKILLS="${VAL_WITH_SKILLS:-False}"
EVAL_ALL_GAMES="${EVAL_ALL_GAMES:-True}"
VAL_INCLUDE_GAME_FILES="${VAL_INCLUDE_GAME_FILES:-null}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-140}"
VAL_TEMPERATURE="${VAL_TEMPERATURE:-0.4}"
VAL_QUESTIONS_PER_CATEGORY="${VAL_QUESTIONS_PER_CATEGORY:-4}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
TEST_FREQ="${TEST_FREQ:-10}"
SAVE_FREQ="${SAVE_FREQ:--1}"
MAX_CKPT_TO_KEEP="${MAX_CKPT_TO_KEEP:-1}"

MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-131072}"
PPO_MICRO_BSZ="${PPO_MICRO_BSZ:-8}"
if [[ $SIZE == 7B ]]; then
    # One eight-GPU node per resource pool.
    COLOCATE_SKILL_GENERATOR="${COLOCATE_SKILL_GENERATOR:-False}"
    RAY_INIT_ADDRESS="${RAY_INIT_ADDRESS:-auto}"
    RESUME_MODE="${RESUME_MODE:-auto}"
    ROLLOUT_TP="${ROLLOUT_TP:-2}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.40}"
    SKILL_GENERATOR_GPU_MEMORY_UTILIZATION="${SKILL_GENERATOR_GPU_MEMORY_UTILIZATION:-}"
else
    COLOCATE_SKILL_GENERATOR="${COLOCATE_SKILL_GENERATOR:-True}"
    RAY_INIT_ADDRESS="${RAY_INIT_ADDRESS:-local}"
    RESUME_MODE="${RESUME_MODE:-disable}"
    ROLLOUT_TP="${ROLLOUT_TP:-1}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.60}"
    SKILL_GENERATOR_GPU_MEMORY_UTILIZATION="${SKILL_GENERATOR_GPU_MEMORY_UTILIZATION:-0.25}"
fi

TRAIN_GPUS="${TRAIN_GPUS:-${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}}"
EPOCHS="${EPOCHS:-1}"
if [[ "${ROLLOUT_ENFORCE_EAGER}" == "False" && "${ROLLOUT_FREE_CACHE_ENGINE}" != "False" ]]; then
  echo "Set ROLLOUT_FREE_CACHE_ENGINE=False with graph execution." >&2
  exit 1
fi
if [[ "${GATE_ENABLED}" == "True" ]]; then
  ENV_ROLLOUT_N="${ENV_ROLLOUT_N:-${NOSKILL_ROLLOUTS}}"
  if [[ "${GOOD_SKILL_ROLLOUTS}" != "${NOSKILL_ROLLOUTS}" || "${LAGGED_SKILL_ROLLOUTS}" != "0" ]]; then
    echo "GATE_ENABLED needs GOOD_SKILL_ROLLOUTS == NOSKILL_ROLLOUTS and LAGGED_SKILL_ROLLOUTS=0" \
         "(got ${GOOD_SKILL_ROLLOUTS}/${LAGGED_SKILL_ROLLOUTS}/${NOSKILL_ROLLOUTS})" >&2
    exit 2
  fi
else
  ENV_ROLLOUT_N="${ENV_ROLLOUT_N:-$((GOOD_SKILL_ROLLOUTS + LAGGED_SKILL_ROLLOUTS + NOSKILL_ROLLOUTS))}"
fi
RESUME_FROM_PATH="${RESUME_FROM_PATH:-}"

EXTRA_ARGS=()
if [[ -n "${RAY_INIT_ADDRESS}" ]]; then
  EXTRA_ARGS+=("+ray_init.address=${RAY_INIT_ADDRESS}")
fi
if [[ -n "${RESUME_FROM_PATH}" ]]; then
  EXTRA_ARGS+=("trainer.resume_from_path=${RESUME_FROM_PATH}")
fi
if [[ "${FORWARD_NCCL_ENV:-0}" == "1" ]]; then
  EXTRA_ARGS+=("+ray_init.runtime_env.env_vars.NCCL_SOCKET_IFNAME=\"${NCCL_SOCKET_IFNAME}\"")
  EXTRA_ARGS+=("+ray_init.runtime_env.env_vars.NCCL_IB_GID_INDEX=\"${NCCL_IB_GID_INDEX}\"")
  EXTRA_ARGS+=("+ray_init.runtime_env.env_vars.NCCL_IB_DISABLE=\"${NCCL_IB_DISABLE}\"")
  EXTRA_ARGS+=("+ray_init.runtime_env.env_vars.NCCL_IB_HCA=\"${NCCL_IB_HCA}\"")
fi
if [[ -n "${VLLM_SLEEP_ON_EXIT:-}" ]]; then
  EXTRA_ARGS+=("+ray_init.runtime_env.env_vars.VLLM_SLEEP_ON_EXIT=\"${VLLM_SLEEP_ON_EXIT}\"")
fi
for _fv in ALFWORLD_DATA WANDB_MODE WANDB_DIR; do
  if [[ -n "${!_fv:-}" ]]; then
    EXTRA_ARGS+=("+ray_init.runtime_env.env_vars.${_fv}=\"${!_fv}\"")
  fi
done
SEED="${SEED:-0}"

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" python -m verl.trainer.main_ppo_sppo_alfworld \
  --config-path "${REPO_ROOT}/verl/trainer/config" \
  --config-name ppo_trainer \
  algorithm.adv_estimator=grpo \
  trainer.n_gpus_per_node="${N_GPUS_PER_NODE}" \
  trainer.nnodes="${NNODES}" \
  actor_rollout_ref.model.path="${ACTOR_MODEL_PATH}" \
  actor_rollout_ref.model.use_remove_padding="${USE_REMOVE_PADDING}" \
  data.train_files="${TRAIN_PARQUET}" \
  data.val_files="${VAL_PARQUET}" \
  data.prompt_key=prompt \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.val_batch_size="${VAL_BATCH_SIZE}" \
  data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
  data.max_response_length="${MAX_RESPONSE_LENGTH}" \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS}" \
  actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
  actor_rollout_ref.rollout.enforce_eager="${ROLLOUT_ENFORCE_EAGER}" \
  actor_rollout_ref.rollout.free_cache_engine="${ROLLOUT_FREE_CACHE_ENGINE}" \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.actor.clip_ratio="${CLIP_RATIO}" \
  actor_rollout_ref.actor.clip_ratio_low="${CLIP_RATIO}" \
  actor_rollout_ref.actor.clip_ratio_high="${CLIP_RATIO}" \
  actor_rollout_ref.actor.clip_ratio_high_boosted="${CLIP_RATIO_HIGH_BOOSTED}" \
  actor_rollout_ref.actor.entropy_coeff="${ENTROPY_COEFF}" \
  actor_rollout_ref.actor.loss_agg_mode="${LOSS_AGG_MODE}" \
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE:-256}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BSZ}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO_BSZ}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO_BSZ}" \
  'actor_rollout_ref.actor.checkpoint.contents=[model,optimizer,extra,hf_model]' \
  env.env_name=alfworld/AlfredTWEnv \
  env.seed="${SEED}" \
  env.max_steps="${ENV_MAX_STEPS}" \
  env.rollout.n="${ENV_ROLLOUT_N}" \
  ++env.prompt_format="${PROMPT_FORMAT}" \
  ++env.augment_obs="${AUGMENT_OBS}" \
  ++env.history_window="${HISTORY_WINDOW}" \
  ++env.eval_all_games="${EVAL_ALL_GAMES}" \
  ++env.exclude_train_game_files="${EXCLUDE_TRAIN_GAME_FILES}" \
  ++env.val_include_game_files="${VAL_INCLUDE_GAME_FILES}" \
  actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE}" \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  +env.onpolicy_skill.enabled=True \
  +env.onpolicy_skill.train_skill_generator=True \
  +env.onpolicy_skill.actor_gpus="${ACTOR_GPUS}" \
  +env.onpolicy_skill.skill_generator_gpus="${SKILL_GENERATOR_GPUS}" \
  +env.onpolicy_skill.skill_generator_model_path="${SKILL_GENERATOR_MODEL_PATH}" \
  +env.onpolicy_skill.good_skill_rollouts="${GOOD_SKILL_ROLLOUTS}" \
  +env.onpolicy_skill.lagged_skill_rollouts="${LAGGED_SKILL_ROLLOUTS}" \
  +env.onpolicy_skill.noskill_rollouts="${NOSKILL_ROLLOUTS}" \
  +env.onpolicy_skill.actor_good_skill_rollouts="${ACTOR_GOOD_SKILL_ROLLOUTS}" \
  +env.onpolicy_skill.actor_lagged_skill_rollouts="${ACTOR_LAGGED_SKILL_ROLLOUTS}" \
  +env.onpolicy_skill.actor_skill_subsample_seed="${ACTOR_SKILL_SUBSAMPLE_SEED}" \
  +env.onpolicy_skill.dynamic_skill_injection="${DYNAMIC_SKILL_INJECTION}" \
  +env.onpolicy_skill.gate_enabled="${GATE_ENABLED}" \
  +env.onpolicy_skill.gate_keep_skill_rollouts="${GATE_KEEP_SKILL_ROLLOUTS}" \
  +env.onpolicy_skill.games_per_rollout_wave="${GAMES_PER_ROLLOUT_WAVE}" \
  +env.onpolicy_skill.skill_follow_kl.enabled="${SKILL_FOLLOW_KL_ENABLED}" \
  +env.onpolicy_skill.skill_follow_kl.coef="${SKILL_FOLLOW_KL_COEF}" \
  +env.onpolicy_skill.skill_follow_kl.scope="${SKILL_FOLLOW_KL_SCOPE}" \
  +env.onpolicy_skill.skill_follow_kl.kl_penalty="${SKILL_FOLLOW_KL_PENALTY}" \
  +env.onpolicy_skill.skill_follow_kl.require_parse_valid="${SKILL_FOLLOW_KL_REQUIRE_PARSE_VALID}" \
  +env.onpolicy_skill.skill_generator_update_interval="${SKILL_GENERATOR_UPDATE_INTERVAL}" \
  +env.onpolicy_skill.freeze_skill_generator="${FREEZE_SKILL_GENERATOR}" \
  +env.onpolicy_skill.skill_position="${SKILL_POSITION}" \
  +env.onpolicy_skill.skill_framing="${SKILL_FRAMING}" \
  +env.onpolicy_skill.skill_framing_lagged="${SKILL_FRAMING_LAGGED}" \
  +env.onpolicy_skill.max_skill_tokens="${MAX_SKILL_TOKENS}" \
  +env.onpolicy_skill.skill_format_penalty="${SKILL_FORMAT_PENALTY}" \
  +env.onpolicy_skill.skill_invalid_penalty="${SKILL_INVALID_PENALTY}" \
  +env.onpolicy_skill.colocate_skill_generator="${COLOCATE_SKILL_GENERATOR}" \
  +env.onpolicy_skill.skill_generator_kl_loss_coef="${SKILL_GENERATOR_KL_LOSS_COEF}" \
  +env.onpolicy_skill.skill_generator_gpu_memory_utilization="${SKILL_GENERATOR_GPU_MEMORY_UTILIZATION}" \
  +env.onpolicy_skill.skill_positive_advantage_only="${SKILL_POSITIVE_ADVANTAGE_ONLY}" \
  +env.onpolicy_skill.good_skill_prompt_key=alfworld_generate_good_skill_noanswer \
  +env.onpolicy_skill.lagged_skill_prompt_key="${LAGGED_SKILL_PROMPT_KEY}" \
  +env.onpolicy_skill.skill_generator_lag_steps="${SKILL_GENERATOR_LAG_STEPS}" \
  +env.onpolicy_skill.prompts_path="${REPO_ROOT}/configs/prompts.yaml" \
  +env.onpolicy_skill.invalid_action_penalty="${INVALID_ACTION_PENALTY}" \
  +env.onpolicy_skill.noop_action_penalty="${NOOP_ACTION_PENALTY}" \
  +env.onpolicy_skill.length_penalty="${LENGTH_PENALTY}" \
  +env.onpolicy_skill.length_penalty_threshold="${LENGTH_PENALTY_THRESHOLD}" \
  reward_model.reward_kwargs.length_penalty="${DENSE_LENGTH_PENALTY}" \
  +env.onpolicy_skill.val_questions_per_category="${VAL_QUESTIONS_PER_CATEGORY}" \
  +env.onpolicy_skill.val_full_coverage=True \
  +env.onpolicy_skill.val_with_skills="${VAL_WITH_SKILLS}" \
  +env.onpolicy_skill.trace_freq=5 \
  +env.onpolicy_skill.trace_dir="${CKPT_DIR}/skill_traces" \
  +env.sppo.use_plain_prompt_for_logprob="${USE_PLAIN_PROMPT_FOR_LOGPROB:-True}" \
  +env.sppo.conditional_guide_internalization="${CONDITIONAL_GUIDE_INTERNALIZATION}" \
  +env.sppo.double_score_positive_skill_rows="${DOUBLE_SCORE_POSITIVE_SKILL_ROWS}" \
  +env.sppo.double_score_dbl_weight="${DOUBLE_SCORE_DBL_WEIGHT}" \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OPTIMIZER_OFFLOAD}" \
  actor_rollout_ref.actor.fsdp_config.fsdp_size="${FSDP_SIZE}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF}" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  trainer.val_before_train="${VAL_BEFORE_TRAIN}" \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.max_actor_ckpt_to_keep="${MAX_CKPT_TO_KEEP}" \
  trainer.max_critic_ckpt_to_keep="${MAX_CKPT_TO_KEEP}" \
  trainer.project_name=sppo \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.default_local_dir="${CKPT_DIR}" \
  'trainer.logger=[console]' \
  trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
  "${EXTRA_ARGS[@]+${EXTRA_ARGS[@]}}" \
  "trainer.resume_mode=$RESUME_MODE" "hydra.run.dir=$RUN_DIR/hydra" \
  +ray_init.include_dashboard=False "$@"
