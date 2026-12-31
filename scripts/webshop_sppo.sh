#!/usr/bin/env bash
set -euo pipefail

NNODES="${NNODES:-1}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
ACTOR_GPUS="${ACTOR_GPUS:-8}"
SKILL_GENERATOR_GPUS="${SKILL_GENERATOR_GPUS:-8}"
NOSKILL_ROLLOUTS="${NOSKILL_ROLLOUTS:-8}"
GOOD_SKILL_ROLLOUTS="${GOOD_SKILL_ROLLOUTS:-4}"
LAGGED_SKILL_ROLLOUTS="${LAGGED_SKILL_ROLLOUTS:-4}"
SKILL_GENERATOR_LAG_STEPS="${SKILL_GENERATOR_LAG_STEPS:-10}"
LAGGED_SKILL_PROMPT_KEY="${LAGGED_SKILL_PROMPT_KEY:-webshop_generate_good_skill_noanswer}"
CONDITIONAL_GUIDE_INTERNALIZATION="${CONDITIONAL_GUIDE_INTERNALIZATION:-True}"
DOUBLE_SCORE_POSITIVE_SKILL_ROWS="${DOUBLE_SCORE_POSITIVE_SKILL_ROWS:-True}"
DOUBLE_SCORE_DBL_WEIGHT="${DOUBLE_SCORE_DBL_WEIGHT:-0.5}"
SKILL_FRAMING="${SKILL_FRAMING:-reference}"
VAL_WITH_SKILLS="${VAL_WITH_SKILLS:-False}"
CLIP_RATIO="${CLIP_RATIO:-0.2}"
CLIP_RATIO_HIGH_BOOSTED="${CLIP_RATIO_HIGH_BOOSTED:-0.2}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.01}"
LOSS_AGG_MODE="${LOSS_AGG_MODE:-token-mean}"
SKILL_GENERATOR_KL_LOSS_COEF="${SKILL_GENERATOR_KL_LOSS_COEF:-0.05}"
INVALID_ACTION_PENALTY="${INVALID_ACTION_PENALTY:--0.1}"
WEBSHOP_REPEAT_OPTION_PENALTY="${WEBSHOP_REPEAT_OPTION_PENALTY:-2.0}"
LENGTH_PENALTY="${LENGTH_PENALTY:-0}"
SKILL_INVALID_PENALTY="${SKILL_INVALID_PENALTY:-5.0}"
SKILL_FORMAT_PENALTY="${SKILL_FORMAT_PENALTY:--10.0}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
GAMES_PER_ROLLOUT_WAVE="${GAMES_PER_ROLLOUT_WAVE:-16}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-256}"
ENV_MAX_STEPS="${ENV_MAX_STEPS:-15}"
HISTORY_WINDOW="${HISTORY_WINDOW:-2}"
PROMPT_FORMAT="${PROMPT_FORMAT:-graphgpo}"
OBSERVATION_MODE="${OBSERVATION_MODE:-text}"
USE_SMALL="${USE_SMALL:-True}"
HUMAN_GOALS="${HUMAN_GOALS:-False}"
VAL_TEMPERATURE="${VAL_TEMPERATURE:-0.4}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
TEST_FREQ="${TEST_FREQ:-5}"
MAX_CKPT_TO_KEEP="${MAX_CKPT_TO_KEEP:-1}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-150}"

if [[ $SIZE == 7B ]]; then
    COLOCATE_SKILL_GENERATOR="${COLOCATE_SKILL_GENERATOR:-False}"
    RAY_INIT_ADDRESS="${RAY_INIT_ADDRESS:-auto}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.4}"
    SKILL_GENERATOR_GPU_MEMORY_UTILIZATION="${SKILL_GENERATOR_GPU_MEMORY_UTILIZATION:-0.4}"
    WEBSHOP_ENV_RECREATE_INTERVAL="${WEBSHOP_ENV_RECREATE_INTERVAL:-5}"
    SAVE_FREQ="${SAVE_FREQ:-10}"
else
    COLOCATE_SKILL_GENERATOR="${COLOCATE_SKILL_GENERATOR:-True}"
    RAY_INIT_ADDRESS="${RAY_INIT_ADDRESS:-local}"
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.55}"
    SKILL_GENERATOR_GPU_MEMORY_UTILIZATION="${SKILL_GENERATOR_GPU_MEMORY_UTILIZATION:-0.20}"
    WEBSHOP_ENV_RECREATE_INTERVAL="${WEBSHOP_ENV_RECREATE_INTERVAL:-10}"
    SAVE_FREQ="${SAVE_FREQ:-25}"
fi

export WEBSHOP_ENV_RECREATE_INTERVAL WEBSHOP_KEEP_ONLY_BEST=1
PINNED_SAVE_STEPS=${PINNED_SAVE_STEPS:-[]}
TRACE_DIR=${TRACE_DIR:-$RUN_DIR/skill_traces}

TRAIN_GPUS="${TRAIN_GPUS:-${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}}"
EPOCHS="${EPOCHS:-2}"
export WEBSHOP_MAX_EVAL_WORKERS="${WEBSHOP_MAX_EVAL_WORKERS:-${VAL_BATCH_SIZE}}"
PINNED_SAVE_STEPS="${PINNED_SAVE_STEPS:-[75]}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-16384}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
VAL_QUESTIONS_PER_CATEGORY="${VAL_QUESTIONS_PER_CATEGORY:-4}"
SKILL_GENERATOR_UPDATE_INTERVAL="${SKILL_GENERATOR_UPDATE_INTERVAL:-16}"
MAX_SKILL_TOKENS="${MAX_SKILL_TOKENS:-128}"
SKILL_FOLLOW_KL_ENABLED="${SKILL_FOLLOW_KL_ENABLED:-False}"
SKILL_FOLLOW_KL_COEF="${SKILL_FOLLOW_KL_COEF:-0.05}"
SKILL_FOLLOW_KL_SCOPE="${SKILL_FOLLOW_KL_SCOPE:-skill}"
SKILL_FOLLOW_KL_PENALTY="${SKILL_FOLLOW_KL_PENALTY:-low_var_kl}"
SKILL_FOLLOW_KL_REQUIRE_PARSE_VALID="${SKILL_FOLLOW_KL_REQUIRE_PARSE_VALID:-True}"
OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD:-False}"
ACTOR_LR_WARMUP_STYLE="${ACTOR_LR_WARMUP_STYLE:-constant}"
ACTOR_LR_MIN_RATIO="${ACTOR_LR_MIN_RATIO:-0.0}"
REWARD_KWARGS_LENGTH_PENALTY="${REWARD_KWARGS_LENGTH_PENALTY:-0}"
ENABLE_THINKING="${ENABLE_THINKING:-False}"
USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-True}"
PPO_MICRO_BSZ="${PPO_MICRO_BSZ:-2}"
LOGPROB_MICRO_BSZ="${LOGPROB_MICRO_BSZ:-8}"
LENGTH_PENALTY_THRESHOLD="${LENGTH_PENALTY_THRESHOLD:-10}"
SKILL_POSITION="${SKILL_POSITION:-head}"
SKILL_FRAMING_BAD="${SKILL_FRAMING_BAD:-}"

EXTRA_ARGS=()
if [[ -n "${RAY_INIT_ADDRESS}" ]]; then
  EXTRA_ARGS+=("+ray_init.address=${RAY_INIT_ADDRESS}")
fi
if [[ "${ENABLE_THINKING}" != "default" ]]; then
  EXTRA_ARGS+=("+data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING}")
fi
for key in WEBSHOP_DATA WEBSHOP_LUCENE_INDEX JAVA_HOME JVM_PATH WEBSHOP_MAX_EVAL_WORKERS WEBSHOP_ENV_RECREATE_INTERVAL WEBSHOP_KEEP_ONLY_BEST PYTHONPATH; do
    EXTRA_ARGS+=("+ray_init.runtime_env.env_vars.$key=\"${!key}\"")
done

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" python -m verl.trainer.main_ppo_sppo_webshop \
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
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS}" \
  actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS}" \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.actor.clip_ratio="${CLIP_RATIO}" \
  actor_rollout_ref.actor.clip_ratio_low="${CLIP_RATIO}" \
  actor_rollout_ref.actor.clip_ratio_high="${CLIP_RATIO}" \
  actor_rollout_ref.actor.clip_ratio_high_boosted="${CLIP_RATIO_HIGH_BOOSTED}" \
  actor_rollout_ref.actor.loss_agg_mode="${LOSS_AGG_MODE}" \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BSZ}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO_BSZ}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO_BSZ}" \
  actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE}" \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  'actor_rollout_ref.actor.checkpoint.contents=[model,optimizer,extra,hf_model]' \
  env.env_name=Webshop \
  env.max_steps="${ENV_MAX_STEPS}" \
  env.rollout.n=16 \
  ++env.prompt_format="${PROMPT_FORMAT}" \
  ++env.history_window="${HISTORY_WINDOW}" \
  ++env.webshop.use_small="${USE_SMALL}" \
  ++env.webshop.human_goals="${HUMAN_GOALS}" \
  ++env.webshop.observation_mode="${OBSERVATION_MODE}" \
  +env.onpolicy_skill.enabled=True \
  +env.onpolicy_skill.train_skill_generator=True \
  +env.onpolicy_skill.actor_gpus="${ACTOR_GPUS}" \
  +env.onpolicy_skill.skill_generator_gpus="${SKILL_GENERATOR_GPUS}" \
  +env.onpolicy_skill.colocate_skill_generator="${COLOCATE_SKILL_GENERATOR}" \
  +env.onpolicy_skill.skill_generator_gpu_memory_utilization="${SKILL_GENERATOR_GPU_MEMORY_UTILIZATION}" \
  +env.onpolicy_skill.skill_generator_model_path="${SKILL_GENERATOR_MODEL_PATH}" \
  +env.onpolicy_skill.good_skill_rollouts="${GOOD_SKILL_ROLLOUTS}" \
  +env.onpolicy_skill.lagged_skill_rollouts="${LAGGED_SKILL_ROLLOUTS}" \
  +env.onpolicy_skill.noskill_rollouts="${NOSKILL_ROLLOUTS}" \
  +env.onpolicy_skill.games_per_rollout_wave="${GAMES_PER_ROLLOUT_WAVE}" \
  +env.onpolicy_skill.skill_follow_kl.enabled="${SKILL_FOLLOW_KL_ENABLED}" \
  +env.onpolicy_skill.skill_follow_kl.coef="${SKILL_FOLLOW_KL_COEF}" \
  +env.onpolicy_skill.skill_follow_kl.scope="${SKILL_FOLLOW_KL_SCOPE}" \
  +env.onpolicy_skill.skill_follow_kl.kl_penalty="${SKILL_FOLLOW_KL_PENALTY}" \
  +env.onpolicy_skill.skill_follow_kl.require_parse_valid="${SKILL_FOLLOW_KL_REQUIRE_PARSE_VALID}" \
  +env.onpolicy_skill.skill_generator_update_interval="${SKILL_GENERATOR_UPDATE_INTERVAL}" \
  +env.onpolicy_skill.max_skill_tokens="${MAX_SKILL_TOKENS}" \
  +env.onpolicy_skill.skill_format_penalty="${SKILL_FORMAT_PENALTY}" \
  +env.onpolicy_skill.skill_invalid_penalty="${SKILL_INVALID_PENALTY}" \
  +env.onpolicy_skill.good_skill_prompt_key=webshop_generate_good_skill_noanswer \
  +env.onpolicy_skill.skill_position="${SKILL_POSITION}" \
  +env.onpolicy_skill.skill_framing="${SKILL_FRAMING}" \
  +env.onpolicy_skill.skill_framing_bad="${SKILL_FRAMING_BAD}" \
  +env.onpolicy_skill.lagged_skill_prompt_key="${LAGGED_SKILL_PROMPT_KEY}" \
  +env.onpolicy_skill.skill_generator_lag_steps="${SKILL_GENERATOR_LAG_STEPS}" \
  +env.onpolicy_skill.skill_generator_kl_loss_coef="${SKILL_GENERATOR_KL_LOSS_COEF}" \
  +env.onpolicy_skill.prompts_path="${REPO_ROOT}/configs/prompts.yaml" \
  +env.onpolicy_skill.invalid_action_penalty="${INVALID_ACTION_PENALTY}" \
  +env.onpolicy_skill.noop_action_penalty="${WEBSHOP_REPEAT_OPTION_PENALTY}" \
  +env.onpolicy_skill.length_penalty="${LENGTH_PENALTY}" \
  +env.onpolicy_skill.length_penalty_threshold="${LENGTH_PENALTY_THRESHOLD}" \
  +env.onpolicy_skill.val_questions_per_category="${VAL_QUESTIONS_PER_CATEGORY}" \
  +env.onpolicy_skill.val_full_coverage=True \
  +env.onpolicy_skill.val_with_skills="${VAL_WITH_SKILLS}" \
  +env.onpolicy_skill.trace_freq=5 \
  +env.onpolicy_skill.trace_dir="${TRACE_DIR}" \
  +env.sppo.use_plain_prompt_for_logprob=True \
  +env.sppo.conditional_guide_internalization="${CONDITIONAL_GUIDE_INTERNALIZATION}" \
  +env.sppo.double_score_positive_skill_rows="${DOUBLE_SCORE_POSITIVE_SKILL_ROWS}" \
  +env.sppo.double_score_dbl_weight="${DOUBLE_SCORE_DBL_WEIGHT}" \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.warmup_style="${ACTOR_LR_WARMUP_STYLE}" \
  actor_rollout_ref.actor.optim.min_lr_ratio="${ACTOR_LR_MIN_RATIO}" \
  reward_model.reward_kwargs.length_penalty="${REWARD_KWARGS_LENGTH_PENALTY}" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OPTIMIZER_OFFLOAD}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF}" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  trainer.val_before_train="${VAL_BEFORE_TRAIN}" \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.max_actor_ckpt_to_keep="${MAX_CKPT_TO_KEEP}" \
  "trainer.pinned_save_steps=${PINNED_SAVE_STEPS}" \
  trainer.max_critic_ckpt_to_keep="${MAX_CKPT_TO_KEEP}" \
  trainer.project_name=sppo \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.default_local_dir="${CKPT_DIR}" \
  'trainer.logger=[console]' \
  trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
  "${EXTRA_ARGS[@]+${EXTRA_ARGS[@]}}" \
  "++env.seed=$SEED" +env.onpolicy_skill.webshop_repeat_success_only=True \
  "hydra.run.dir=$RUN_DIR/hydra" "trainer.resume_mode=${RESUME_MODE:-disable}" \
  +ray_init.include_dashboard=False "$@"
