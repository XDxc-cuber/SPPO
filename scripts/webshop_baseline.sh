#!/usr/bin/env bash
set -euo pipefail

D=$RUN_DIR
MODEL=$ACTOR_MODEL_PATH
export PYTHONPATH="$REPO_ROOT/baselines/webshop:$REPO_ROOT"
cd "$REPO_ROOT/baselines/webshop"
NAME=${ALG}_${SIZE}_seed$SEED
GAMMA=0.95
case "$SIZE" in
  7B) MICRO=4; MEM=0.5; if [[ $ALG == grpo ]]; then GAMMA=1.0; fi ;;
  1.5B) MICRO=8; MEM=0.6 ;;
  *) exit 2 ;;
esac
args=(
  algorithm.adv_estimator=$ALG algorithm.gamma=$GAMMA algorithm.use_kl_in_reward=False
  "data.train_files=$D/data/train.parquet" "data.val_files=$D/data/test.parquet"
  data.train_batch_size=16 data.val_batch_size=256 data.max_prompt_length=4096 data.max_response_length=512
  data.filter_overlong_prompts=True data.truncation=error data.return_raw_chat=True
  "actor_rollout_ref.model.path=$MODEL" actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=64
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO
  actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.01
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
  actor_rollout_ref.actor.use_invalid_action_penalty=True actor_rollout_ref.actor.invalid_action_penalty_coef=0.1
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 actor_rollout_ref.rollout.tensor_model_parallel_size=2
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.gpu_memory_utilization=$MEM
  actor_rollout_ref.rollout.enable_chunked_prefill=False actor_rollout_ref.rollout.enforce_eager=False
  actor_rollout_ref.rollout.free_cache_engine=False
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4 actor_rollout_ref.rollout.val_kwargs.do_sample=True
  actor_rollout_ref.rollout.val_kwargs.n=1
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 actor_rollout_ref.ref.fsdp_config.param_offload=True
  env.env_name=Webshop env.seed=$SEED env.max_steps=15 env.rollout.n=8 env.resources_per_worker.num_cpus=0.1
  env.webshop.use_small=True env.webshop.human_goals=False
  trainer.critic_warmup=0 "trainer.logger=['console']" trainer.project_name=webshop_aligned
  trainer.experiment_name=$NAME trainer.n_gpus_per_node=8 trainer.nnodes=1
  trainer.save_freq=150 trainer.max_actor_ckpt_to_keep=1 "trainer.default_local_dir=$CKPT_DIR"
  trainer.test_freq=5 trainer.total_epochs=150 trainer.total_training_steps=150
  trainer.val_before_train=False trainer.resume_mode=disable "hydra.run.dir=$D/hydra"
  +ray_init.address=local +ray_init.include_dashboard=False
)
if [[ $ALG == gigpo ]]; then
  args+=(algorithm.gigpo.step_advantage_w=1.0 algorithm.gigpo.mode=mean_norm)
fi
exec python -m verl.trainer.main_ppo "${args[@]}" "$@"
