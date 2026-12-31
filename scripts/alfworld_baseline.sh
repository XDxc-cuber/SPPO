#!/usr/bin/env bash
set -euo pipefail

ADV_ESTIMATOR=$ALG
ROLLOUT_N=${ROLLOUT_N:-8}
TP=1
if [[ $SIZE == 7B ]]; then TP=2; fi
RAY_INIT_ADDRESS=${RAY_INIT_ADDRESS:-local}
ROLLOUT_N="${ROLLOUT_N:-16}"
ADV_ESTIMATOR="${ADV_ESTIMATOR:-grpo}"
GIGPO_MODE="${GIGPO_MODE:-mean_std_norm}"
GIGPO_STEP_ADV_W="${GIGPO_STEP_ADV_W:-1.0}"
if [[ "${ADV_ESTIMATOR}" == "gigpo" ]]; then
  GAMMA="${GAMMA:-0.95}"; ANCHOR_WITH_COMMANDS="${ANCHOR_WITH_COMMANDS:-False}"
else
  GAMMA="${GAMMA:-1.0}"; ANCHOR_WITH_COMMANDS="${ANCHOR_WITH_COMMANDS:-True}"
fi
TRAINER_LOGGER="${TRAINER_LOGGER:-[console]}"
SEED="${SEED:-0}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
NNODES="${NNODES:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
EVAL_ALL_GAMES="${EVAL_ALL_GAMES:-True}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-140}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-150}"
HISTORY_WINDOW="${HISTORY_WINDOW:-2}"
SAVE_FREQ="${SAVE_FREQ:--1}"
TEST_FREQ="${TEST_FREQ:-5}"
RAY_ARGS=()
[[ -n "${RAY_INIT_ADDRESS:-}" ]] && RAY_ARGS+=("+ray_init.address=${RAY_INIT_ADDRESS}")
for _fv in WANDB_MODE WANDB_DIR; do
  [[ -n "${!_fv:-}" ]] && RAY_ARGS+=("+ray_init.runtime_env.env_vars.${_fv}=\"${!_fv}\"")
done
cd "${REPO_ROOT}"
python -m verl.trainer.main_ppo_sppo_alfworld \
  --config-path "${REPO_ROOT}/verl/trainer/config" \
  --config-name ppo_trainer \
  algorithm.adv_estimator="${ADV_ESTIMATOR}" \
  algorithm.norm_adv_by_std_in_grpo=True \
  algorithm.gamma="${GAMMA}" \
  algorithm.gigpo.step_advantage_w="${GIGPO_STEP_ADV_W}" \
  algorithm.gigpo.mode="${GIGPO_MODE}" \
  algorithm.use_kl_in_reward=False \
  trainer.n_gpus_per_node="${N_GPUS_PER_NODE}" \
  trainer.nnodes="${NNODES}" \
  actor_rollout_ref.model.path="${ACTOR_MODEL_PATH}" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  data.train_files="${TRAIN_PARQUET}" \
  data.val_files="${VAL_PARQUET}" \
  data.prompt_key=prompt \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.val_batch_size="${VAL_BATCH_SIZE}" \
  data.max_prompt_length=16384 \
  data.max_response_length=512 \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.max_num_batched_tokens=131072 \
  actor_rollout_ref.rollout.max_num_seqs=128 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$TP \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=256 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.2 \
  actor_rollout_ref.actor.entropy_coeff=0.001 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.use_invalid_action_penalty=True \
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  'actor_rollout_ref.actor.checkpoint.contents=[model,optimizer,extra,hf_model]' \
  env.env_name=alfworld/AlfredTWEnv \
  env.seed="${SEED}" \
  env.max_steps=50 \
  env.rollout.n="${ROLLOUT_N}" \
  ++env.prompt_format=graphgpo \
  ++env.augment_obs=False \
  ++env.history_window="${HISTORY_WINDOW}" \
  ++env.eval_all_games="${EVAL_ALL_GAMES}" \
  ++env.anchor_with_commands="${ANCHOR_WITH_COMMANDS}" \
  ++env.exclude_train_game_files="${EXCLUDE_TRAIN_GAME_FILES}" \
  +env.standard_grpo=True \
  +env.standard_grpo_length_penalty=0 \
  +env.standard_grpo_length_penalty_threshold=30 \
  +env.sppo.prompts_path="${REPO_ROOT}/configs/prompts.yaml" \
  +env.onpolicy_skill.val_full_coverage=True \
  reward_model.reward_kwargs.length_penalty=0 \
  trainer.project_name=sppo \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.default_local_dir="${CKPT_DIR}" \
  "trainer.logger=${TRAINER_LOGGER}" \
  trainer.val_before_train=True \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.max_actor_ckpt_to_keep=1 \
  trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
  ${RAY_ARGS[@]+"${RAY_ARGS[@]}"} \
  "trainer.resume_mode=${RESUME_MODE:-disable}" "hydra.run.dir=$RUN_DIR/hydra" \
  "trainer.pinned_save_steps=[150]" +ray_init.include_dashboard=False \
  "+env.onpolicy_skill.trace_dir=$RUN_DIR/traces" "$@"
