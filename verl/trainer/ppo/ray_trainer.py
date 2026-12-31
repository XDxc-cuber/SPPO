# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import re
import uuid
import random
from pathlib import Path
from scripts.sample_sorted_seen128 import METRIC as SEEN128_METRIC, Seen128Recorder
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, List, Optional, Type

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import DataProtoConfig, pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from verl.workers.rollout.async_server import AsyncLLMServerManager
try:
    from gigpo import core_gigpo
except ImportError:
    core_gigpo = None

from agent_system.multi_turn_rollout import TrajectoryCollector, adjust_batch

WorkerType = Type[Worker]


def _prepare_sppo_validation_batch(data: DataProto) -> DataProto:
    """Drop ragged/nonessential non-tensor fields before full-val concat."""
    keep_keys = {"data_source", "extra_info", "env_kwargs", "reward_model"}
    data.non_tensor_batch = {key: value for key, value in data.non_tensor_batch.items() if key in keep_keys}
    return data


def _sppo_alfworld_category(extra_info: dict) -> str:
    game_file = str(extra_info.get("game_file") or extra_info.get("question_id") or "unknown")
    for part in game_file.split("/"):
        if "-" in part and (part.startswith("pick_") or part.startswith("look_at_") or part.startswith("pick_and_place")):
            return part.split("-", 1)[0]
    return "unknown"


def _sample_sppo_validation_batch(batch: DataProto, max_per_category: int, seed: int = 42):
    extras_raw = batch.non_tensor_batch.get("extra_info", [])
    if len(batch) == 0 or len(extras_raw) == 0 or max_per_category <= 0:
        return batch, {}

    rng = np.random.RandomState(seed)
    category_to_indices = defaultdict(list)
    seen_question_ids = set()
    for i, extra in enumerate(extras_raw):
        if isinstance(extra, str):
            try:
                extra = json.loads(extra)
            except (ValueError, json.JSONDecodeError):
                extra = {}
        if not isinstance(extra, dict):
            extra = {}
        question_id = extra.get("question_id") or extra.get("group_id") or extra.get("game_file") or int(i)
        if question_id in seen_question_ids:
            continue
        seen_question_ids.add(question_id)
        category_to_indices[_sppo_alfworld_category(extra)].append(int(i))

    keep_indices = []
    category_counts = {}
    for category in sorted(category_to_indices):
        indices = list(category_to_indices[category])
        rng.shuffle(indices)
        chosen = indices[:max_per_category]
        keep_indices.extend(chosen)
        category_counts[category] = len(chosen)

    keep_indices.sort()
    selected_batch = batch.select_idxs(np.array(keep_indices, dtype=np.int64)) if keep_indices else batch.select_idxs(np.array([], dtype=np.int64))
    return selected_batch, category_counts


def _extract_single_skill_json(text: str) -> str | None:
    try:
        value = json.loads(str(text))
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or set(value.keys()) != {"skill"}:
        return None
    skill = value["skill"]
    if not isinstance(skill, str) or skill == "" or skill != skill.strip():
        return None
    return skill


def _prefix_metrics(metrics: dict, prefix: str) -> dict:
    return {f"{prefix}/{key.split('/', 1)[1] if '/' in key else key}": value for key, value in metrics.items()}


_VAL_ACTION_TAG = re.compile(r"<action>(.*?)</action>", re.DOTALL)
_VAL_CJK = re.compile(r"[\u4e00-\u9fff]")


def _classify_response_format(text: str) -> List[str]:
    text = str(text)
    has_open = "<think>" in text
    has_close = "</think>" in text
    has_action = _VAL_ACTION_TAG.search(text) is not None

    if has_action and has_open and has_close:
        shape = "ok"
    elif not has_close and not has_action:
        shape = "trunc_in_think"
    elif has_close and not has_action:
        shape = "trunc_after_think"
    else:
        shape = "other"

    labels = [shape]
    if _VAL_CJK.search(text):
        labels.append("cjk")
        labels.append(f"cjk_and_{shape}")
    if "[action]" in text or "[/action]" in text:
        labels.append("bracket_action")
    return labels


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6
    SkillGeneratorActorRollout = 7


class AdvantageEstimator(str, Enum):

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    GRPO_PASSK = "grpo_passk"
    GiGPO = 'gigpo'


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0) for node, node_info in node_available_resources.items()}

        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl", multi_turn=False):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    if multi_turn:
        loss_mask = data.batch["loss_mask"]
        response_mask = loss_mask[:, -response_length:]
    else:
        attention_mask = data.batch["attention_mask"]
        response_mask = attention_mask[:, -response_length:]

    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)
    current_kl = torch.mean(current_kl, dim=0).item()

    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def apply_invalid_action_penalty(data: DataProto, invalid_action_penalty_coef=float):
    reward_tensor = data.batch['token_level_scores']
    if 'step_rewards' in data.batch.keys():
        step_rewards = data.batch['step_rewards']
    for i in range(len(data)):
        data_item = data[i]

        prompt_ids = data_item.batch['prompts']

        prompt_length = prompt_ids.shape[-1]

        valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()

        action_valids = data_item.non_tensor_batch['is_action_valid'].astype(np.float32)
        action_invalids = torch.tensor(1 - action_valids, dtype=torch.float32, device=prompt_ids.device).squeeze(0)
        reward_tensor[i, valid_response_length - 1] -= invalid_action_penalty_coef * action_invalids

        if 'step_rewards' in data.batch.keys():
            step_rewards[i] -= invalid_action_penalty_coef * action_invalids

    valid_action_ratio = np.mean(data.non_tensor_batch['is_action_valid'].astype(np.float32)).item()
    metrics = {'episode/valid_action_ratio': valid_action_ratio}
    return data, metrics


def _webshop_repeat_metrics(rollouts, success_only=False):
    """Count each real action once across all games, before worker padding."""
    all_flags = []
    win_rows = []
    by_label = defaultdict(list)
    for ro in rollouts:
        rows = ro.non_tensor_batch
        flags = rows.get('is_noop_action')
        if flags is None:
            continue
        all_flags.extend(flags)
        if success_only:
            win_rows.extend(np.asarray(rows['episode_rewards'], dtype=np.float32).reshape(-1) == 10.)
        extras = rows.get('extra_info')
        if extras is None:
            continue
        for flag, extra in zip(flags, extras):
            if isinstance(extra, str):
                try:
                    extra = json.loads(extra)
                except ValueError:
                    continue
            if isinstance(extra, dict):
                label = str(extra.get('intervention_quality_label', 'none')).lower()
                if label in ('good', 'lagged', 'none'):
                    by_label[label].append(flag)
    if not all_flags:
        return {}
    stats = {'episode/noop_action_ratio': float(np.mean(all_flags))}
    if success_only:
        repeated = np.asarray(all_flags, dtype=bool).reshape(-1)
        won = np.asarray(win_rows, dtype=bool)
        stats['episode/repeat_on_win_count'] = int(np.sum(repeated & won))
        stats['episode/repeat_on_loss_count'] = int(np.sum(repeated & ~won))
        stats['episode/win_action_count'] = int(np.sum(won))
    for label, values in by_label.items():
        stats[f'episode/noop_action_ratio_{label}'] = float(np.mean(values))
    return stats


def _webshop_repeat_eval_stats(prefix, uids, flags):
    if not len(uids) or len(flags) != len(uids):
        return {}
    _, inv, lengths = np.unique(uids, return_inverse=True, return_counts=True)
    repeats = np.bincount(inv, weights=np.asarray(flags, dtype=np.float64))
    return {
        f'{prefix}/repeat_option_episode_ratio': float(np.mean(repeats > 0)),
        f'{prefix}/repeat_option_per_episode': float(np.mean(repeats)),
        f'{prefix}/three_turn_episode_ratio': float(np.mean(lengths == 3)),
    }


def apply_noop_action_penalty(data: DataProto, noop_action_penalty_coef: float = 0.0, *, success_only: bool = False):
    if not noop_action_penalty_coef:
        return data, {}
    if 'is_noop_action' not in data.non_tensor_batch:
        if success_only:
            raise KeyError("WebShop repeat penalty requires is_noop_action")
        return data, {}

    if success_only:
        outcomes = np.asarray(data.non_tensor_batch['episode_rewards'], dtype=np.float32).reshape(-1)
        if len(outcomes) != len(data) or not np.all((outcomes == 0.) | (outcomes == 10.)):
            raise ValueError("Expected one raw WebShop outcome (0 or 10) per row")
        wins = outcomes == 10.

    reward_tensor = data.batch['token_level_scores']
    has_step_rewards = 'step_rewards' in data.batch.keys()
    if has_step_rewards:
        step_rewards = data.batch['step_rewards']
    for i in range(len(data)):
        data_item = data[i]
        prompt_length = data_item.batch['prompts'].shape[-1]
        valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
        if success_only and not wins[i]:
            continue
        noops = torch.tensor(
            data_item.non_tensor_batch['is_noop_action'].astype(np.float32),
            dtype=torch.float32, device=reward_tensor.device).squeeze(0)
        reward_tensor[i, valid_response_length - 1] -= noop_action_penalty_coef * noops
        if has_step_rewards:
            step_rewards[i] -= noop_action_penalty_coef * noops

    noop_ratio = np.mean(data.non_tensor_batch['is_noop_action'].astype(np.float32)).item()
    return data, {'episode/noop_action_ratio': noop_ratio}


def apply_binary_invalid_action_penalty(data: DataProto, penalty: float = -1.0):
    """If ANY invalid action in a trajectory, apply penalty once at the last step of that trajectory."""
    reward_tensor = data.batch['token_level_scores']
    traj_uids = data.non_tensor_batch.get('traj_uid', None)
    action_valids = data.non_tensor_batch['is_action_valid'].astype(np.float32)

    traj_groups: dict[str, list[int]] = {}
    for i in range(len(data)):
        uid = str(traj_uids[i]) if traj_uids is not None else str(i)
        traj_groups.setdefault(uid, []).append(i)

    n_penalized = 0
    for uid, indices in traj_groups.items():
        has_invalid = any(action_valids[i] < 1.0 for i in indices)
        if has_invalid:
            last_idx = indices[-1]
            data_item = data[last_idx]
            prompt_length = data_item.batch['prompts'].shape[-1]
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            reward_tensor[last_idx, valid_response_length - 1] += penalty
            n_penalized += 1

    valid_action_ratio = np.mean(action_valids).item()
    n_trajectories = len(traj_groups)
    metrics = {
        'episode/valid_action_ratio': valid_action_ratio,
        'episode/binary_invalid_penalized_ratio': n_penalized / max(n_trajectories, 1),
    }
    return data, metrics


def apply_binary_length_penalty(data: DataProto, max_steps: int = 12, penalty: float = -0.5):
    """If trajectory succeeds but exceeds max_steps, apply penalty once at the last step of that trajectory."""
    reward_tensor = data.batch['token_level_scores']
    episode_lengths = data.non_tensor_batch.get('episode_lengths', None)
    episode_rewards = data.non_tensor_batch.get('episode_rewards', None)
    traj_uids = data.non_tensor_batch.get('traj_uid', None)
    n_penalized = 0
    n_trajectories = 0
    if episode_lengths is not None:
        traj_groups: dict[str, list[int]] = {}
        for i in range(len(data)):
            uid = str(traj_uids[i]) if traj_uids is not None else str(i)
            traj_groups.setdefault(uid, []).append(i)
        n_trajectories = len(traj_groups)

        for uid, indices in traj_groups.items():
            first_idx = indices[0]
            if float(episode_rewards[first_idx]) > 0 and float(episode_lengths[first_idx]) > max_steps:
                last_idx = indices[-1]
                data_item = data[last_idx]
                prompt_length = data_item.batch['prompts'].shape[-1]
                valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
                reward_tensor[last_idx, valid_response_length - 1] += penalty
                n_penalized += 1
    metrics = {'episode/length_penalized_ratio': n_penalized / max(n_trajectories, 1)}
    return data, metrics


def compute_response_mask(data: DataProto):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, multi_turn=False, norm_adv_by_std_in_grpo=True, step_advantage_w=1.0, gigpo_mode="mean_std_norm", gigpo_enable_similarity=False, gigpo_similarity_thresh=0.95, **kwargs):
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if kwargs.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                kwargs.get("pf_ppo_reweight_method", "pow"),
                kwargs.get("pf_ppo_weight_pow", 2.0),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            response_length = grpo_calculation_mask.size(1)
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]

        contrastive_context_types = kwargs.get('contrastive_context_types', None)
        if contrastive_context_types is not None:
            omega = kwargs.get('contrastive_omega', 1.0)
            ema_delta = kwargs.get('ema_delta', None)
            adv2_clip = kwargs.get('adv2_clip', 3.0)
            advantages, returns = core_algos.compute_grpo_decomposed_contrastive_advantage(
                token_level_rewards=data.batch["token_level_rewards"],
                response_mask=grpo_calculation_mask,
                index=data.non_tensor_batch["uid"],
                traj_index=data.non_tensor_batch['traj_uid'],
                contrastive_context_types=contrastive_context_types,
                omega=omega,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                ema_delta=ema_delta,
                adv2_clip=adv2_clip,
            )
        else:
            advantages, returns = core_algos.compute_grpo_outcome_advantage(
                token_level_rewards=data.batch["token_level_rewards"],
                response_mask=grpo_calculation_mask,
                index=data.non_tensor_batch["uid"],
                traj_index=data.non_tensor_batch['traj_uid'],
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                compute_mean_std_cross_steps=kwargs.get("compute_mean_std_cross_steps", True),
            )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO_PASSK:
        advantages, returns = core_algos.compute_grpo_passk_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GiGPO:
        advantages, returns = core_gigpo.compute_gigpo_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'],
            step_rewards=data.batch['step_rewards'],
            response_mask=data.batch['response_mask'],
            anchor_obs=data.non_tensor_batch['anchor_obs'],
            index=data.non_tensor_batch['uid'],
            traj_index=data.non_tensor_batch['traj_uid'],
            step_advantage_w=step_advantage_w,
            mode=gigpo_mode,
            enable_similarity=gigpo_enable_similarity,
            similarity_thresh=gigpo_similarity_thresh,
            )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    else:
        raise NotImplementedError
    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
        traj_collector: TrajectoryCollector = None,
        envs=None,
        val_envs=None,
    ):
        """Initialize distributed PPO trainer with Ray backend."""

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.envs = envs
        self.val_envs = val_envs
        self.traj_collector = traj_collector

        ours_cfg = config.env.get('ours', {})
        self._routing_window_size = ours_cfg.get('window_size', 5)
        self._routing_window = deque(maxlen=self._routing_window_size)
        self._routing_threshold = None
        utilize_cfg = config.env.get('utilize', {})
        delta_window_size = utilize_cfg.get('delta_window_size', 5)
        self._delta_window = deque(maxlen=delta_window_size)

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()

        self.ref_in_actor = config.actor_rollout_ref.model.get('lora_rank', 0) > 0

        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
            AdvantageEstimator.GiGPO
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self.train_skill_generator = bool(self.config.env.get('onpolicy_skill', {}).get('train_skill_generator', False))
        self.freeze_skill_generator = bool(
            self.config.env.get('onpolicy_skill', {}).get('freeze_skill_generator', False))
        self._skill_subsample_rng = np.random.default_rng(
            int(self.config.env.get('onpolicy_skill', {}).get('actor_skill_subsample_seed', 0)))
        if self.config.env.get('onpolicy_skill', {}).get('enabled', False) and not self.train_skill_generator:
            raise NotImplementedError(
                "The external teacher-API skill path (train_skill_generator=False) has been "
                "removed; SPPO co-trains the skill generator (train_skill_generator=True).")
        if self.config.env.get('onpolicy_skill', {}).get('enabled', False):
            prompts_path = self.config.env.onpolicy_skill.get('prompts_path', None)
            if prompts_path is not None:
                import yaml
                with Path(prompts_path).open("r", encoding="utf-8") as file:
                    self.onpolicy_skill_prompts = yaml.safe_load(file)
            else:
                self.onpolicy_skill_prompts = {}
        self.skill_generator_pending_batches = []
        self.skill_generator_pending_steps = 0

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        config = self.config
        if config.env.get('onpolicy_skill', {}).get('train_skill_generator', False):
            n_gpus = int(config.env.onpolicy_skill.get('actor_gpus', config.trainer.n_gpus_per_node)) * config.trainer.nnodes
        else:
            n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        effective_rollout_n = config.actor_rollout_ref.rollout.n
        real_train_batch_size = config.data.train_batch_size * effective_rollout_n
        assert real_train_batch_size % n_gpus == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove '{name}.{param}' because only '*_{param_per_gpu}'" + "is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic")

        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        if self.use_critic and not config.critic.use_dynamic_bsz:
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        if config.actor_rollout_ref.actor.strategy == "fsdp" and (config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1 or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get("val_batch_size", None) is not None:
            print("WARNING: val_batch_size is deprecated." + " Validation datasets are sent to inference engines as a whole batch," + " which will schedule the memory themselves.")

        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, "validation gen temperature should be greater than 0 when enabling do_sample"

        if config.actor_rollout_ref.rollout.multi_turn.enable:
            assert config.actor_rollout_ref.rollout.multi_turn.tool_config_path is not None, "tool_config_path must be set when enabling multi_turn with tool, due to no role-playing support"
            assert config.algorithm.adv_estimator in [AdvantageEstimator.GRPO], "only GRPO is tested for multi-turn with tool"

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(self.config.data.train_files, self.config.data, self.tokenizer, self.processor)
        if val_dataset is None:
            val_dataset = create_rl_dataset(self.config.data.val_files, self.config.data, self.tokenizer, self.processor)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.get("val_batch_size", None)
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path,
                          traj_uids=None, uids=None, extra_meta=None):
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)

        if traj_uids is not None and len(traj_uids) == n:
            from collections import OrderedDict
            traj_groups = OrderedDict()
            for i in range(n):
                uid_str = str(traj_uids[i])
                if uid_str not in traj_groups:
                    traj_groups[uid_str] = {
                        "steps": [],
                        "scores": [],
                        "uid": str(uids[i]) if uids is not None else None,
                    }
                traj_groups[uid_str]["steps"].append({"input": inputs[i], "output": outputs[i]})
                traj_groups[uid_str]["scores"].append(scores[i])

            with open(filename, "w") as f:
                for traj_uid_str, traj_data in traj_groups.items():
                    traj_score = sum(traj_data["scores"])
                    entry = {
                        "traj_uid": traj_uid_str,
                        "uid": traj_data["uid"],
                        "score": traj_score,
                        "num_steps": len(traj_data["steps"]),
                        "step_scores": traj_data["scores"],
                        "steps": traj_data["steps"],
                        "global_step": self.global_steps,
                    }
                    if extra_meta:
                        entry.update(extra_meta)
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

            print(f"Dumped {len(traj_groups)} trajectories to {filename}")
        else:
            base_data = {
                "input": inputs,
                "output": outputs,
                "score": scores,
                "step": [self.global_steps] * n,
            }

            for k, v in reward_extra_infos_dict.items():
                if len(v) == n:
                    base_data[k] = v

            with open(filename, "w") as f:
                for i in range(n):
                    entry = {k: v[i] for k, v in base_data.items()}
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

            print(f"Dumped {n} steps (flat) to {filename}")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])

        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        samples = samples[:generations_to_log]

        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self, use_skills: bool = False):
        metric_prefix = 'val_skill' if use_skills else 'val'
        fixed_metrics = {}
        if use_skills:
            assert self._val_full_coverage(), (
                "skill-conditioned validation requires env.onpolicy_skill.val_full_coverage=True "
                "so that batch index i maps to eval game i")
        reward_tensor_lst = []
        data_source_lst = []
        tool_calling_list = []
        traj_uid_list = []
        success_rate_dict = {}

        sample_inputs = []
        sample_outputs = []
        sample_scores = []
        all_step_inputs = []
        all_step_outputs = []
        all_step_traj_uids = []
        val_resp_token_lens = []
        val_resp_budget = 0
        val_action_valid = []
        val_action_noop = []
        val_action_nonadmissible = []
        val_format_counts = Counter()

        if hasattr(self.val_envs, 'reset_eval_cursor'):
            self.val_envs.reset_eval_cursor()

        if self.config.env.get('sppo', {}).get('enabled', False) or self.config.env.get('standard_grpo', False) or self.config.env.get('onpolicy_skill', {}).get('enabled', False):
            val_batches = [_prepare_sppo_validation_batch(DataProto.from_single_dict(test_data)) for test_data in self.val_dataloader]
            test_batches = []
            if val_batches:
                full_test_batch = DataProto.concat(val_batches)
                if (self.config.env.get('onpolicy_skill', {}).get('enabled', False)
                        or self.config.env.get('standard_grpo', False)):
                    if self._val_full_coverage():
                        n_envs = int(self.config.data.val_batch_size)
                        assert len(full_test_batch) >= n_envs, (
                            f"val parquet has {len(full_test_batch)} rows < val_batch_size={n_envs}")
                        full_test_batch = full_test_batch.slice(0, n_envs)
                        print(f"[onpolicy_skill eval] full-coverage validation over {n_envs} games "
                              f"(use_skills={use_skills})", flush=True)
                    else:
                        max_per_cat = int(self.config.env.get('sppo', {}).get('val_questions_per_category', 2))
                        full_test_batch, category_counts = _sample_sppo_validation_batch(full_test_batch, max_per_cat, seed=42)
                        print(f"[onpolicy_skill eval] sampled {len(full_test_batch)} questions: {dict(category_counts)}", flush=True)
                else:
                    val_sample_size = int(self.config.env.get('val_sample_size', 0))
                    if val_sample_size > 0 and len(full_test_batch) > val_sample_size:
                        rng = np.random.RandomState(42)
                        keep_indices = rng.choice(len(full_test_batch), val_sample_size, replace=False)
                        keep_indices.sort()
                        full_test_batch = full_test_batch.select_idxs(keep_indices)
                val_batch_size = int(self.config.data.val_batch_size or len(full_test_batch))
                for start in range(0, len(full_test_batch), val_batch_size):
                    end = start + val_batch_size
                    if end <= len(full_test_batch):
                        test_batches.append(full_test_batch.slice(start, end))
        else:
            test_batches = [DataProto.from_single_dict(test_data) for test_data in self.val_dataloader]

        for test_batch in test_batches:
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            input_ids = test_batch.batch["input_ids"]
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = []
            if "raw_prompt_ids" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt_ids")
            if "data_source" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("data_source")
            if "multi_modal_data" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "env_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("env_kwargs")
            if self.config.env.get('sppo', {}).get('enabled', False) and "extra_info" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("extra_info")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            if use_skills:
                test_gen_batch.meta_info["val_intervention_skills"] = \
                    self._val_good_skills(len(test_gen_batch.batch))


            self.traj_collector._seen140_result = None
            test_output_gen_batch = self.traj_collector.multi_turn_loop(
                                                    gen_batch=test_gen_batch,
                                                    actor_rollout_wg=self.actor_rollout_wg,
                                                    envs=self.val_envs,
                                                    is_train=False,
                                                    )
            if not use_skills and self._seen128 is not None:
                if self.traj_collector._seen140_result is None:
                    raise RuntimeError("Full ALFWorld validation needs 140 game outcomes")
                games, flags = self.traj_collector._seen140_result
                if not all("valid_seen" in Path(path).parts for path in games):
                    raise ValueError("Expected the valid_seen split")
                fixed_metrics = self._seen128.record(self.global_steps, games, flags)
                print(f"[seen128] step={self.global_steps} wins={fixed_metrics['val/seen128/wins']}/128 "
                      f"full_seen_wins={int(sum(flags))}/140", flush=True)
            _debug_responses = test_output_gen_batch.batch["responses"]
            _debug_traj_uids = test_output_gen_batch.non_tensor_batch['traj_uid']
            _seen_debug = set()
            for _di in range(min(len(_debug_responses), len(_debug_traj_uids))):
                _tuid = str(_debug_traj_uids[_di])
                if _tuid in _seen_debug:
                    continue
                _seen_debug.add(_tuid)
                if len(_seen_debug) > 2:
                    break
                _resp_text = self.tokenizer.decode(_debug_responses[_di], skip_special_tokens=True)
                print(f"\n[VAL DEBUG] traj_uid={_tuid[:8]} step output:\n{_resp_text[:500]}\n{'='*60}")
            del test_batch
            test_batch = test_output_gen_batch
            step_input_ids = test_output_gen_batch.batch["input_ids"]
            step_input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in step_input_ids]
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)
            step_traj_uids = test_output_gen_batch.non_tensor_batch['traj_uid']

            all_step_inputs.extend(step_input_texts)
            all_step_outputs.extend(output_texts)
            all_step_traj_uids.extend(step_traj_uids)

            _n_resp = output_ids.shape[-1]
            val_resp_budget = max(val_resp_budget, _n_resp)
            _resp_mask = test_output_gen_batch.batch["attention_mask"][:, -_n_resp:]
            val_resp_token_lens.extend(_resp_mask.sum(-1).cpu().tolist())
            _val_sinks = {'is_action_valid': val_action_valid,
                          'is_noop_action': val_action_noop,
                          'is_nonadmissible_action': val_action_nonadmissible}
            for _k, _sink in _val_sinks.items():
                _vals = test_output_gen_batch.non_tensor_batch.get(_k)
                if _vals is None:
                    continue
                _sink.extend(bool(x) for x in _vals)
            for _txt in output_texts:
                val_format_counts.update(_classify_response_format(_txt))


            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))
            tool_calling_list.append(test_output_gen_batch.non_tensor_batch['tool_callings'])
            traj_uid_list.append(test_output_gen_batch.non_tensor_batch['traj_uid'])
            for k in test_batch.non_tensor_batch.keys():
                if 'success_rate' in k:
                    if k not in success_rate_dict:
                        success_rate_dict[k] = []
                    success_rate_dict[k].append(test_batch.non_tensor_batch[k][0])
                    for i in range(1, len(test_batch.non_tensor_batch[k])):
                        assert test_batch.non_tensor_batch[k][0] == test_batch.non_tensor_batch[k][i], f'not all success_rate are the same, 0: {test_batch.non_tensor_batch[k][0]}, {i}: {test_batch.non_tensor_batch[k][i]}'

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        val_dump_path = self.config.trainer.get("val_dump_path", None)
        if val_dump_path and all_step_traj_uids:
            os.makedirs(val_dump_path, exist_ok=True)
            suffix = "_skill" if use_skills else ""
            filename = os.path.join(val_dump_path, f"{self.global_steps}{suffix}.jsonl")
            from collections import OrderedDict
            traj_groups = OrderedDict()
            for inp, out, uid in zip(all_step_inputs, all_step_outputs, all_step_traj_uids):
                uid_str = str(uid)
                if uid_str not in traj_groups:
                    traj_groups[uid_str] = {"steps": []}
                traj_groups[uid_str]["steps"].append({"input": inp, "output": out})
            traj_uids_flat = np.concatenate(traj_uid_list, axis=0)
            scores_flat = np.array(sample_scores)
            uid_to_score = {}
            for uid, score in zip(traj_uids_flat, scores_flat):
                uid_str = str(uid)
                if uid_str not in uid_to_score:
                    uid_to_score[uid_str] = score
            with open(filename, "w") as f:
                for uid_str, traj_data in traj_groups.items():
                    entry = {
                        "traj_uid": uid_str,
                        "score": uid_to_score.get(uid_str, 0.0),
                        "num_steps": len(traj_data["steps"]),
                        "steps": traj_data["steps"],
                    }
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"Dumped {len(traj_groups)} trajectories to {filename}")

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()
        data_sources = np.concatenate(data_source_lst, axis=0)
        tool_callings = np.concatenate(tool_calling_list, axis=0)
        traj_uids = np.concatenate(traj_uid_list, axis=0)
        success_rate = {k: np.mean(v) for k, v in success_rate_dict.items()}

        data_source_reward = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

        data_source_tool_calling = {}
        unique_traj_uid, unique_idx = np.unique(traj_uids, return_index=True)
        unique_data_sources = data_sources[unique_idx]
        unique_tool_callings = tool_callings[unique_idx]

        for i in range(unique_tool_callings.shape[0]):
            data_source = unique_data_sources[i]
            if data_source not in data_source_tool_calling:
                data_source_tool_calling[data_source] = []
            data_source_tool_calling[data_source].append(unique_tool_callings[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'{metric_prefix}/{data_source}/test_score'] = np.mean(rewards)

        for data_source, tool_calls in data_source_tool_calling.items():
            metric_dict[f'{metric_prefix}/{data_source}/tool_call_count/mean'] = np.mean(tool_calls)

        for k, v in success_rate.items():
            metric_dict[f'{metric_prefix}/{k}'] = v
        metric_dict[f'{metric_prefix}/num_trajs'] = len(unique_traj_uid)
        if use_skills:
            metric_dict[f'{metric_prefix}/skill_parse_valid_ratio'] = \
                getattr(self, '_val_skill_parse_valid_ratio', 0.0)

        _budget = val_resp_budget
        _n_steps = len(val_resp_token_lens)
        metric_dict[f'{metric_prefix}/num_steps'] = _n_steps
        if _n_steps:
            _lens = np.asarray(val_resp_token_lens, dtype=np.float64)
            metric_dict[f'{metric_prefix}/response_length/mean'] = float(_lens.mean())
            metric_dict[f'{metric_prefix}/response_length/max'] = float(_lens.max())
            metric_dict[f'{metric_prefix}/response_length/p95'] = float(np.percentile(_lens, 95))
            metric_dict[f'{metric_prefix}/response_length/clip_ratio'] = \
                float((_lens >= _budget).mean())
            metric_dict[f'{metric_prefix}/episode/length/mean'] = _n_steps / max(len(unique_traj_uid), 1)
            for _label in ('ok', 'trunc_in_think', 'trunc_after_think', 'other',
                           'cjk', 'cjk_and_ok', 'bracket_action'):
                metric_dict[f'{metric_prefix}/format/{_label}_ratio'] = \
                    val_format_counts.get(_label, 0) / _n_steps
        if val_action_valid:
            metric_dict[f'{metric_prefix}/valid_action_ratio'] = float(np.mean(val_action_valid))
        if val_action_noop:
            metric_dict[f'{metric_prefix}/noop_action_ratio'] = float(np.mean(val_action_noop))
            if str(self.config.env.get('env_name', '')).lower() == 'webshop':
                metric_dict.update(_webshop_repeat_eval_stats(metric_prefix, traj_uids, val_action_noop))
        if val_action_nonadmissible:
            metric_dict[f'{metric_prefix}/nonadmissible_action_ratio'] = \
                float(np.mean(val_action_nonadmissible))

        if not use_skills and self.config.env.get('skills_only_memory', {}).get('enable_dynamic_update', False):
            self._update_skills_from_validation(
                sample_inputs=sample_inputs,
                sample_outputs=sample_outputs,
                sample_scores=sample_scores,
                success_rate=success_rate,
            )

        metric_dict.update(fixed_metrics)
        return metric_dict

    def _val_full_coverage(self) -> bool:
        """True when validation should cover every pinned eval game exactly once."""
        return bool(self.config.env.get('onpolicy_skill', {}).get('val_full_coverage', False))

    def _val_skill_enabled(self) -> bool:
        """True when a second, skill-conditioned validation pass should run."""
        if not self.config.env.get('onpolicy_skill', {}).get('val_with_skills', False):
            return False
        if not self._val_full_coverage():
            return False
        if getattr(self, 'skill_generator_wg', None) is None:
            print("[val_skill] skipped: no trainable skill generator worker group", flush=True)
            return False
        return True

    def _val_game_specs(self):
        cached = getattr(self, '_val_game_specs_cache', None)
        if cached is not None:
            return cached

        game_files = getattr(self.val_envs, 'eval_game_files', None)
        if game_files:
            from agent_system.alfworld_interface import ALFWorldSpecificGameEnv

            specs = []
            with ALFWorldSpecificGameEnv(max_steps=1) as probe:
                for game_file in game_files:
                    state = probe.reset(game_file)
                    specs.append((str(state["task"]), str(state["observation"])))
        else:
            specs = self._probe_val_envs()

        print(f"[val_skill] probed {len(specs)} eval games for skill generation", flush=True)
        self._val_game_specs_cache = specs
        return specs

    def _probe_val_envs(self):
        if not hasattr(self.val_envs, 'reset_eval_cursor'):
            raise ValueError(
                "val_intervention_skills requested but the eval envs expose neither an "
                "eval_game_files mapping nor a rewindable eval cursor.")
        n_envs = int(self.config.data.val_batch_size)
        self.val_envs.reset_eval_cursor()
        obs, _ = self.val_envs.envs.reset(n=n_envs)
        tasks = self.val_envs.extract_task(obs)
        self.val_envs.reset_eval_cursor()
        return [(str(task), str(observation)) for task, observation in zip(tasks, obs)]

    def _val_good_skills(self, batch_size: int):
        if getattr(self, '_val_skill_step', None) == self.global_steps:
            skills = self._val_skill_cache
        else:
            specs = self._val_game_specs()
            opc = self.config.env.onpolicy_skill
            good_key = opc.get('good_skill_prompt_key', 'alfworld_generate_good_skill')
            template = self.onpolicy_skill_prompts[good_key]
            prompts = [
                template.format(question=task, initial_observation=initial_observation)
                for task, initial_observation in specs
            ]
            skill_batch = self._tokenize_generation_prompts(
                prompts,
                data_source="onpolicy_skill_generator_val",
                labels=["good"] * len(prompts),
                uid_groups=[str(uuid.uuid4()) for _ in prompts],
            )
            skill_batch.meta_info["sampling_params"] = {
                "max_tokens": int(opc.get('max_skill_tokens', 96)), "n": 1}
            skill_batch.meta_info["do_sample"] = False
            skill_batch.meta_info[DataProtoConfig.auto_padding_key] = True
            output = self.skill_generator_wg.generate_sequences(skill_batch)
            raw_outputs = self.tokenizer.batch_decode(output.batch["responses"], skip_special_tokens=True)
            skills, parse_valids = [], []
            for raw in raw_outputs:
                parsed = _extract_single_skill_json(raw)
                skills.append(parsed or "")
                parse_valids.append(parsed is not None)
            self._val_skill_parse_valid_ratio = float(np.mean(parse_valids)) if parse_valids else 0.0
            print(f"[val_skill] generated {len(skills)} good skills, "
                  f"parse_valid={self._val_skill_parse_valid_ratio:.3f}", flush=True)
            self._val_skill_cache = skills
            self._val_skill_step = self.global_steps
            skills = self._val_skill_cache

        assert len(skills) >= batch_size, f"have {len(skills)} val skills but batch is {batch_size}"
        return list(skills[:batch_size])

    def _update_skills_from_validation(
        self,
        sample_inputs: list,
        sample_outputs: list,
        sample_scores: list,
        success_rate: dict,
    ):
        update_config = self.config.env.skills_only_memory
        threshold = update_config.get('update_threshold', 0.5)

        needs_update = False
        low_success_tasks = []
        for task_key, rate in success_rate.items():
            if rate < threshold:
                needs_update = True
                task_type = task_key.replace('_success_rate', '')
                low_success_tasks.append(task_type)

        if not needs_update:
            print(f"[SkillUpdate] All task success rates above {threshold}, skipping update")
            return

        print(f"[SkillUpdate] Low success tasks: {low_success_tasks}, triggering skill update...")

        failed_trajectories = self._collect_failed_trajectories(
            sample_inputs, sample_outputs, sample_scores
        )

        if not failed_trajectories:
            print("[SkillUpdate] No failed trajectories found")
            return

        if not hasattr(self, 'skill_updater'):
            from agent_system.memory.skill_updater import SkillUpdater
            self.skill_updater = SkillUpdater(
                max_new_skills_per_update=update_config.get('max_new_skills', 3),
            )

        train_memory = self.envs.retrieval_memory if (
            hasattr(self, 'envs') and hasattr(self.envs, 'retrieval_memory')
        ) else None
        if train_memory is None:
            print("[SkillUpdate] No retrieval_memory found in training envs")
            return

        print(f"[SkillUpdate] Analyzing {len(failed_trajectories)} failed trajectories ...")
        new_skills = self.skill_updater.analyze_failures(
            failed_trajectories=failed_trajectories,
            current_skills=train_memory.skills,
        )

        if new_skills:
            added_train = train_memory.add_skills(new_skills, category='general')
            print(f"[SkillUpdate] Added {added_train} new skills to training envs")

            added_val = 0
            if hasattr(self, 'val_envs') and hasattr(self.val_envs, 'retrieval_memory') and self.val_envs.retrieval_memory:
                added_val = self.val_envs.retrieval_memory.add_skills(new_skills, category='general')
                print(f"[SkillUpdate] Added {added_val} new skills to validation envs")

            if added_train > 0:
                save_dir = self.config.trainer.get('default_local_dir', './outputs')
                save_path = os.path.join(save_dir, f'updated_skills_step{self.global_steps}.json')
                train_memory.save_skills(save_path)
                print(f"[SkillUpdate] Saved updated skill bank to {save_path}")
            else:
                print("[SkillUpdate] All generated skills were duplicates, skipping save")
        else:
            print("[SkillUpdate] No new skills generated")

    def _collect_failed_trajectories(
        self,
        inputs: list,
        outputs: list,
        scores: list,
    ) -> list:
        failed = []
        for inp, out, score in zip(inputs, outputs, scores):
            if score <= 0:
                task_type = self._detect_task_type_from_input(inp)
                task_desc = self._extract_task_description(inp)
                trajectory = self._parse_conversation_to_steps(inp, out)
                failed.append({
                    'task': task_desc,
                    'trajectory': trajectory,
                    'task_type': task_type,
                })
        return failed[:10]

    def _extract_task_description(self, inp: str) -> str:
        """Extract the task description from a full conversation prompt."""
        import re
        patterns = [
            r'(?:Your task is to|Task:|task is to|you need to)[:\s]+(.*?)(?:\n|$)',
            r'(?:goal|objective)[:\s]+(.*?)(?:\n|$)',
        ]
        for pat in patterns:
            m = re.search(pat, inp, re.IGNORECASE)
            if m:
                return m.group(1).strip()[:1000]
        for marker in ('<|im_start|>user\n', '\nHuman: ', '\nUser: '):
            idx = inp.find(marker)
            if idx >= 0:
                start = idx + len(marker)
                return inp[start:start + 1000]
        return inp[:1000]

    def _parse_conversation_to_steps(self, inp: str, out: str) -> list:
        import re
        steps = []

        user_turns = re.findall(
            r'<\|im_start\|>user\n(.*?)<\|im_end\|>', inp, re.DOTALL
        )
        asst_turns = re.findall(
            r'<\|im_start\|>assistant\n(.*?)<\|im_end\|>', inp, re.DOTALL
        )
        if user_turns and asst_turns:
            for obs, act in zip(user_turns, asst_turns):
                steps.append({
                    'action': act.strip()[:1500],
                    'observation': obs.strip()[:800],
                })
            steps.append({'action': out[:2000], 'observation': ''})
            return steps

        user_turns = re.findall(
            r'(?:Human|User):\s*(.*?)(?=(?:Human|User|Assistant):|$)',
            inp, re.DOTALL | re.IGNORECASE,
        )
        asst_turns = re.findall(
            r'Assistant:\s*(.*?)(?=(?:Human|User|Assistant):|$)',
            inp, re.DOTALL | re.IGNORECASE,
        )
        if user_turns and asst_turns:
            for obs, act in zip(user_turns, asst_turns):
                steps.append({
                    'action': act.strip()[:1500],
                    'observation': obs.strip()[:800],
                })
            steps.append({'action': out[:2000], 'observation': ''})
            return steps

        steps.append({'action': '', 'observation': inp[:3000]})
        steps.append({'action': out[:2000], 'observation': ''})
        return steps

    def _detect_task_type_from_input(self, inp: str) -> str:
        inp_lower = inp.lower()
        if 'clean' in inp_lower:
            return 'clean'
        elif 'heat' in inp_lower:
            return 'heat'
        elif 'cool' in inp_lower:
            return 'cool'
        elif 'look at' in inp_lower and ('lamp' in inp_lower or 'light' in inp_lower):
            return 'look_at_obj_in_light'
        elif 'examine' in inp_lower:
            return 'examine'
        else:
            return 'pick_and_place'

    def init_workers(self):
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
            if Role.SkillGeneratorActorRollout in self.role_worker_mapping:
                skill_resource_pool = self.resource_pool_manager.get_resource_pool(Role.SkillGeneratorActorRollout)
                skill_generator_config = deepcopy(self.config.actor_rollout_ref)
                skill_generator_model_path = self.config.env.onpolicy_skill.get('skill_generator_model_path', None)
                if skill_generator_model_path is not None:
                    OmegaConf.update(skill_generator_config, "model.path", skill_generator_model_path, force_add=True)
                OmegaConf.update(skill_generator_config, "actor.clip_ratio_high_boosted", None, force_add=True)
                OmegaConf.update(skill_generator_config, "actor.loss_agg_mode", "token-mean", force_add=True)
                gen_kl_coef = self.config.env.onpolicy_skill.get('skill_generator_kl_loss_coef', None)
                if gen_kl_coef is not None and str(gen_kl_coef).lower() not in ("", "none", "null"):
                    OmegaConf.update(skill_generator_config, "actor.kl_loss_coef",
                                     float(gen_kl_coef), force_add=True)
                    OmegaConf.update(skill_generator_config, "actor.use_kl_loss", True, force_add=True)
                    print(f"[skill_generator] kl_loss_coef override: "
                          f"{self.config.actor_rollout_ref.actor.kl_loss_coef} -> {float(gen_kl_coef)}")
                gen_gpu_util = self.config.env.onpolicy_skill.get('skill_generator_gpu_memory_utilization', None)
                if gen_gpu_util is not None and str(gen_gpu_util).lower() not in ("", "none", "null"):
                    OmegaConf.update(skill_generator_config, "rollout.gpu_memory_utilization",
                                     float(gen_gpu_util), force_add=True)
                    print(f"[skill_generator] gpu_memory_utilization override: "
                          f"{self.config.actor_rollout_ref.rollout.gpu_memory_utilization} -> {float(gen_gpu_util)}")
                OmegaConf.update(skill_generator_config, "actor.fsdp_config.optimizer_offload",
                                 True, force_add=True)
                print("[skill_generator] optimizer_offload forced True (actor keeps GPU optimizer)")
                if str(self.config.env.env_name).lower() == "webshop":
                    OmegaConf.update(skill_generator_config, "actor.optim.warmup_style", "constant", force_add=True)
                    OmegaConf.update(skill_generator_config, "actor.optim.min_lr_ratio", 0.0, force_add=True)
                skill_generator_cls = RayClassWithInitArgs(
                    cls=self.role_worker_mapping[Role.SkillGeneratorActorRollout],
                    config=skill_generator_config,
                    role="actor_rollout_ref",
                )
                self.resource_pool_to_cls[skill_resource_pool]["skill_generator"] = skill_generator_cls
        else:
            raise NotImplementedError

        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        if self.use_rm:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        all_wg = {}
        wg_kwargs = {}
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, device_name=self.device_name, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        if "skill_generator" in all_wg:
            self.skill_generator_wg = all_wg["skill_generator"]
            self.skill_generator_wg.init_model()

        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            self.async_rollout_mode = True
            self.async_rollout_manager = AsyncLLMServerManager(
                config=self.config.actor_rollout_ref,
                worker_group=self.actor_rollout_wg,
            )

    def _init_checkpoint_selection(self):
        self._seen128 = None
        self._selection_metric = "val/success_rate"
        env = self.config.env
        if ("alfworld" in str(env.get("env_name", "")).lower()
                and env.get("eval_all_games", False) and self._val_full_coverage()
                and self.config.data.val_batch_size == 140):
            self._selection_metric = SEEN128_METRIC
            run_dir = Path(self.config.trainer.default_local_dir).parent
            self._seen128 = Seen128Recorder(run_dir, self.global_steps)

        self._best_val_score = float("-inf")
        self._best_val_step = None
        root = Path(self.config.trainer.default_local_dir)
        marker = root / "best_checkpoint.txt"
        if self.global_steps and marker.is_file():
            try:
                name, pair = marker.read_text().split()[:2]
                metric, value = pair.split("=", 1)
                step = int(name.removeprefix("global_step_"))
                if (metric == self._selection_metric and step <= self.global_steps
                        and (root / name).is_dir()):
                    self._best_val_score = float(value)
                    self._best_val_step = step
                    self._pinned_best_dir = str(root / name)
            except (ValueError, IndexError) as error:
                print(f"Cannot read checkpoint marker {marker} ({error})")

    def _new_best(self, metrics):
        score = metrics.get(self._selection_metric)
        if score is None and self._seen128 is not None:
            raise RuntimeError(f"Missing {self._selection_metric} at step {self.global_steps}")
        if score is None or not float(score) > self._best_val_score:
            return False
        self._best_val_score = float(score)
        self._best_val_step = self.global_steps
        return True

    def _write_best_checkpoint_marker(self):
        marker = os.path.join(self.config.trainer.default_local_dir, "best_checkpoint.txt")
        os.makedirs(self.config.trainer.default_local_dir, exist_ok=True)
        with open(marker, "w") as f:
            f.write(f"global_step_{self._best_val_step}\n")
            f.write(f"{self._selection_metric}={self._best_val_score!r}\n")
        print(f"[best-ckpt] new best {self._selection_metric}={self._best_val_score:.4f} "
              f"at global_step_{self._best_val_step} -> {marker}")

    def _prune_to_single_checkpoint(self, keep_step: int):
        import glob as _glob
        import shutil as _shutil
        base = self.config.trainer.default_local_dir
        keep_name = f"global_step_{keep_step}"
        for path in _glob.glob(os.path.join(base, "global_step_*")):
            if os.path.basename(path) == keep_name:
                continue
            if not os.path.isdir(path):
                continue
            try:
                _shutil.rmtree(path)
                print(f"[keep-only-best] removed old checkpoint {path}")
            except OSError as e:
                print(f"[keep-only-best] WARN failed to remove {path}: {e}")

    def _save_checkpoint(self, keep_forever: bool = False):
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}"
              f"{' (pinned, exempt from rotation)' if keep_forever else ''}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep, keep_forever=keep_forever)

        if hasattr(self, "skill_generator_wg") and not self.freeze_skill_generator:
            skill_generator_local_path = os.path.join(local_global_step_folder, "skill_generator")
            skill_generator_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "skill_generator")
            self.skill_generator_wg.save_checkpoint(skill_generator_local_path, skill_generator_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep, keep_forever=keep_forever)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        os.makedirs(local_global_step_folder, exist_ok=True)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        lag_buf = getattr(self, "_lookahead_buf", None)
        if lag_buf is not None:
            lag_state = {
                "lookahead": list(lag_buf)[1:],
                "lag_cache": getattr(self, "_skill_lag_cache", {}),
                "lag_ord": getattr(self, "_skill_lag_ord", 0),
            }
            torch.save(lag_state, os.path.join(local_global_step_folder, "skill_lag_state.pt"))

        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)

        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        skill_generator_path = os.path.join(global_step_folder, "skill_generator")
        if hasattr(self, "skill_generator_wg") and os.path.exists(skill_generator_path):
            self.skill_generator_wg.load_checkpoint(skill_generator_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

        lag_state_path = os.path.join(global_step_folder, "skill_lag_state.pt")
        if os.path.exists(lag_state_path):
            lag_state = torch.load(lag_state_path, weights_only=False)
            self._skill_lag_cache = lag_state.get("lag_cache", {})
            self._skill_lag_ord = int(lag_state.get("lag_ord", 0))
            self._resume_lookahead = list(lag_state.get("lookahead", []))
            print(f"Restored lagged-skill state: {len(self._resume_lookahead)} lookahead batches, "
                  f"{len(self._skill_lag_cache)} cached lagged-skill entries")
        else:
            print(f"Warning: No lagged-skill state found at {lag_state_path}; the first "
                  f"lag_steps steps after this resume run without cached lagged skills")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix)
        metrics.update(global_balance_stats)

    @staticmethod
    def _unlock_dataproto(batch: DataProto) -> DataProto:
        td = getattr(batch, "batch", None)
        if td is not None and getattr(td, "is_locked", False) and hasattr(td, "unlock_"):
            td.unlock_()
        return batch

    def _unlocked_batch(self, batch: DataProto) -> DataProto:
        unlocked = self._unlock_dataproto(deepcopy(batch))
        self._unlock_dataproto(batch)
        return unlocked

    def _pad_batch_for_worker(self, batch: DataProto, worker_group) -> DataProto:
        world_size = int(getattr(worker_group, "world_size", 1))
        micro_batch = int(self.config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu)
        size_divisor = max(1, world_size * micro_batch)
        remainder = len(batch) % size_divisor
        if remainder == 0:
            return batch
        to_add = size_divisor - remainder
        dup_indices = np.random.choice(len(batch), to_add, replace=(to_add > len(batch)))
        dup_proto = batch.select_idxs(dup_indices)
        return DataProto.concat([batch, dup_proto])

    def _plain_prompt_batch(self, batch: DataProto) -> DataProto:
        if not self.config.env.get('sppo', {}).get('use_plain_prompt_for_logprob', False):
            return self._unlocked_batch(batch)
        required = ["plain_input_ids", "plain_attention_mask", "plain_position_ids"]
        missing = [key for key in required if key not in batch.batch]
        if missing:
            raise ValueError(f"sppo plain logprob is enabled but missing tensors: {missing}")
        plain_batch = self._unlocked_batch(batch)
        plain_batch.batch["input_ids"] = plain_batch.batch["plain_input_ids"]
        plain_batch.batch["attention_mask"] = plain_batch.batch["plain_attention_mask"]
        plain_batch.batch["position_ids"] = plain_batch.batch["plain_position_ids"]
        return plain_batch

    def _conditional_guide_internalization_enabled(self) -> bool:
        sppo_cfg = self.config.env.get('sppo', {})
        enabled = bool(sppo_cfg.get('conditional_guide_internalization', False))
        if enabled and not bool(sppo_cfg.get('use_plain_prompt_for_logprob', False)):
            raise ValueError(
                "conditional_guide_internalization=True requires "
                "use_plain_prompt_for_logprob=True (it selects per-row between the "
                "plain and skill prompt; with the base switch off there is no skill "
                "prompt path to select away from)")
        if enabled and bool(self.config.env.onpolicy_skill.get('skill_positive_advantage_only', False)):
            raise ValueError(
                "conditional_guide_internalization=True is incompatible with "
                "skill_positive_advantage_only=True: the latter zeroes exactly the "
                "negative advantages on skill rows that this path exists to route to "
                "the skill-conditioned prompt, so the skill side would never fire and "
                "the run would silently reduce to E7")
        return enabled

    def _double_score_positive_skill_rows_enabled(self) -> bool:
        sppo_cfg = self.config.env.get('sppo', {})
        enabled = bool(sppo_cfg.get('double_score_positive_skill_rows', False))
        if enabled and not self._conditional_guide_internalization_enabled():
            raise ValueError(
                "double_score_positive_skill_rows=True requires "
                "conditional_guide_internalization=True (it needs the skill-conditioned "
                "old_log_prob/ref_log_prob computed by that path for the positive-advantage "
                "skill rows it adds a second scoring pass for)")
        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
        if enabled and loss_agg_mode not in ("token-mean", "seq-mean-token-mean"):
            raise ValueError(
                f"double_score_positive_skill_rows=True requires "
                f"loss_agg_mode in ('token-mean', 'seq-mean-token-mean'), got '{loss_agg_mode}': "
                f"the per-row reweighting dp_actor does assumes one of these two normalisations")
        return enabled

    _CONDITIONAL_ROW_SELECT_KEYS = (
        "input_ids", "attention_mask", "position_ids",
        "old_log_probs", "ref_log_prob", "entropys",
    )

    def _select_rows_by_advantage_sign(
        self, skill_batch: DataProto, plain_batch: DataProto, advantages: torch.Tensor,
    ) -> DataProto:
        row_use_skill = advantages[:, 0] < 0
        selected = self._unlocked_batch(skill_batch)
        for key in self._CONDITIONAL_ROW_SELECT_KEYS:
            if key not in skill_batch.batch or key not in plain_batch.batch:
                continue
            skill_val = skill_batch.batch[key]
            plain_val = plain_batch.batch[key]
            mask = row_use_skill.view(-1, *([1] * (skill_val.dim() - 1))).expand_as(skill_val)
            selected.batch[key] = torch.where(mask, skill_val, plain_val)
        return selected

    _SKILL_LABEL_IDS = {"none": 0, "good": 1, "lagged": 2}

    def _attach_skill_label_ids(self, batch: DataProto) -> DataProto:
        extra_infos = batch.non_tensor_batch.get("extra_info", None)
        if extra_infos is None:
            return batch
        ids = []
        for extra in extra_infos:
            if isinstance(extra, str):
                try:
                    extra = json.loads(extra)
                except (ValueError, json.JSONDecodeError):
                    extra = {}
            if not isinstance(extra, dict):
                extra = {}
            label = str(extra.get("intervention_quality_label", "none")).lower()
            if label == "noskill":
                label = "none"
            ids.append(self._SKILL_LABEL_IDS.get(label, -1))
        device = batch.batch["responses"].device
        return batch.union(DataProto.from_dict(tensors={
            "skill_label_id": torch.tensor(ids, dtype=torch.long, device=device),
        }))

    def _build_skill_follow_kl_mask(self, batch: DataProto, scope: str, require_parse_valid: bool) -> torch.Tensor:
        extra_infos = batch.non_tensor_batch.get("extra_info", None)
        if extra_infos is None:
            return torch.zeros(len(batch), dtype=torch.bool, device=batch.batch["responses"].device)

        scope = str(scope or "skill").lower()
        valid_scopes = {"skill", "all_skill", "all_skills", "good_lagged", "good_and_lagged", "lagged", "lagged_only", "good", "good_only"}
        if scope not in valid_scopes:
            raise ValueError(f"Unknown skill_follow_kl scope: {scope}")

        selected = []
        for extra in extra_infos:
            if isinstance(extra, str):
                try:
                    extra = json.loads(extra)
                except (ValueError, json.JSONDecodeError):
                    extra = {}
            if not isinstance(extra, dict):
                extra = {}

            label = str(extra.get("intervention_quality_label", "none")).lower()
            skill = str(extra.get("intervention_skill", "")).strip()
            parse_valid = bool(extra.get("intervention_skill_parse_valid", True))
            has_skill = bool(skill) and label not in {"none", "noskill"}
            if require_parse_valid and not parse_valid:
                has_skill = False

            if scope in {"lagged", "lagged_only"}:
                selected.append(has_skill and label == "lagged")
            elif scope in {"good", "good_only"}:
                selected.append(has_skill and label == "good")
            elif scope in {"good_lagged", "good_and_lagged"}:
                selected.append(has_skill and label in {"good", "lagged"})
            else:
                selected.append(has_skill)

        return torch.tensor(selected, dtype=torch.bool, device=batch.batch["responses"].device)

    def _attach_skill_follow_kl_distillation(self, rollout_output: DataProto, timing_raw, metrics) -> DataProto:
        skill_cfg = self.config.env.get('onpolicy_skill', {}).get('skill_follow_kl', {})
        enabled = skill_cfg.get('enabled', False) if skill_cfg else False
        if isinstance(enabled, str):
            enabled = enabled.lower() in {"1", "true", "yes", "y"}
        if not skill_cfg or not bool(enabled):
            return rollout_output
        if not self.use_reference_policy:
            raise ValueError("skill_follow_kl requires a reference policy; enable actor KL/ref policy first")

        kl_coef = float(skill_cfg.get('coef', 0.05))
        if kl_coef <= 0:
            metrics["onpolicy_skill/skill_follow_kl/enabled"] = 0.0
            return rollout_output

        scope = skill_cfg.get('scope', 'skill')
        require_parse_valid = skill_cfg.get('require_parse_valid', True)
        if isinstance(require_parse_valid, str):
            require_parse_valid = require_parse_valid.lower() in {"1", "true", "yes", "y"}
        else:
            require_parse_valid = bool(require_parse_valid)
        skill_mask = self._build_skill_follow_kl_mask(rollout_output, scope, require_parse_valid)

        selected_flags = skill_mask.detach().cpu().numpy().astype(bool).tolist()
        label_counts = defaultdict(float)
        selected_label_counts = defaultdict(float)
        extra_infos = rollout_output.non_tensor_batch.get("extra_info", [])
        for extra, selected in zip(extra_infos, selected_flags):
            if isinstance(extra, str):
                try:
                    extra = json.loads(extra)
                except (ValueError, json.JSONDecodeError):
                    extra = {}
            if not isinstance(extra, dict):
                extra = {}
            label = str(extra.get("intervention_quality_label", "none")).lower()
            if label == "noskill":
                label = "none"
            label_counts[label] += 1.0
            if selected:
                selected_label_counts[label] += 1.0
        for label in ("good", "lagged", "medium", "none"):
            metrics[f"onpolicy_skill/skill_follow_kl/total_{label}_trajs"] = label_counts[label]
            metrics[f"onpolicy_skill/skill_follow_kl/selected_{label}_trajs"] = selected_label_counts[label]
        scope_lower = str(scope).lower()
        metrics["onpolicy_skill/skill_follow_kl/scope_skill"] = 1.0 if scope_lower in {"skill", "all_skill", "all_skills"} else 0.0
        metrics["onpolicy_skill/skill_follow_kl/scope_lagged_only"] = 1.0 if scope_lower in {"lagged", "lagged_only"} else 0.0
        metrics["onpolicy_skill/skill_follow_kl/scope_good_only"] = 1.0 if scope_lower in {"good", "good_only"} else 0.0
        metrics["onpolicy_skill/skill_follow_kl/enabled"] = 1.0
        metrics["onpolicy_skill/skill_follow_kl/coef"] = kl_coef
        metrics["onpolicy_skill/skill_follow_kl/selected_trajs"] = float(skill_mask.sum().item())

        if not bool(skill_mask.any().item()):
            return rollout_output

        skill_batch = self._unlocked_batch(rollout_output)
        for key in ("old_log_probs", "ref_log_prob", "entropys"):
            if key in skill_batch.batch:
                skill_batch.batch.pop(key)
        skill_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        skill_batch.meta_info["global_token_num"] = torch.sum(
            skill_batch.batch["attention_mask"], dim=-1).tolist()
        skill_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable

        with _timer("skill_follow_ref", timing_raw):
            if not self.ref_in_actor:
                skill_ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(skill_batch)
            else:
                skill_ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(skill_batch)

        skill_distill_proto = DataProto.from_dict(
            tensors={
                "skill_input_ids": skill_batch.batch["input_ids"].to(rollout_output.batch["input_ids"].device),
                "skill_attention_mask": skill_batch.batch["attention_mask"].to(rollout_output.batch["attention_mask"].device),
                "skill_position_ids": skill_batch.batch["position_ids"].to(rollout_output.batch["position_ids"].device),
                "skill_ref_log_prob": skill_ref_log_prob.batch["ref_log_prob"].to(rollout_output.batch["responses"].device),
                "skill_follow_kl_mask": skill_mask.to(rollout_output.batch["responses"].device),
            },
            meta_info={
                "skill_follow_kl": {
                    "enabled": True,
                    "coef": kl_coef,
                    "kl_penalty": skill_cfg.get('kl_penalty', 'low_var_kl'),
                },
            },
        )
        return rollout_output.union(skill_distill_proto)

    def _tokenize_generation_prompts(self, prompts: list[str], *, data_source: str, labels: list[str], uid_groups: list[str]) -> DataProto:
        apply_chat_template_kwargs = self.config.data.get("apply_chat_template_kwargs", {})
        input_ids = []
        attention_masks = []
        raw_prompt_ids = []
        for prompt in prompts:
            chat = [{"role": "user", "content": prompt}]
            prompt_with_chat_template = self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
                **apply_chat_template_kwargs,
            )
            ids, mask = verl_F.tokenize_and_postprocess_data(
                prompt=prompt_with_chat_template,
                tokenizer=self.tokenizer,
                max_length=self.config.data.max_prompt_length,
                pad_token_id=self.tokenizer.pad_token_id,
                left_pad=True,
                truncation=self.config.data.truncation,
            )
            input_ids.append(ids[0])
            attention_masks.append(mask[0])
            raw_prompt_ids.append(self.tokenizer.encode(prompt_with_chat_template, add_special_tokens=False))
        attention_mask = torch.stack(attention_masks, dim=0)
        position_ids = compute_position_id_with_mask(attention_mask)
        raw_prompt_ids_arr = np.empty(len(raw_prompt_ids), dtype=object)
        for i, ids in enumerate(raw_prompt_ids):
            raw_prompt_ids_arr[i] = ids
        return DataProto.from_dict(
            tensors={
                "input_ids": torch.stack(input_ids, dim=0),
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            non_tensors={
                "data_source": np.array([data_source] * len(prompts), dtype=object),
                "uid": np.array(uid_groups, dtype=object),
                "traj_uid": np.array([str(uuid.uuid4()) for _ in prompts], dtype=object),
                "skill_label": np.array(labels, dtype=object),
                "raw_prompt_ids": raw_prompt_ids_arr,
            },
            meta_info={
                "eos_token_id": self.tokenizer.eos_token_id,
                "do_sample": True,
                "validate": False,
            },
        )

    def _build_skill_generation_batch(self, problem: str, initial_observation: str) -> DataProto:
        opc = self.config.env.onpolicy_skill
        good_n = int(opc.get('good_skill_rollouts', 4))
        lagged_n = int(opc.get('lagged_skill_rollouts', 4))
        good_key = opc.get('good_skill_prompt_key', 'alfworld_generate_good_skill')
        lagged_key = opc.get('lagged_skill_prompt_key', 'alfworld_generate_good_skill_noanswer')
        good_template = self.onpolicy_skill_prompts[good_key]
        lagged_template = self.onpolicy_skill_prompts[lagged_key]
        good_prompt = good_template.format(question=problem, initial_observation=initial_observation)
        lagged_prompt = lagged_template.format(question=problem, initial_observation=initial_observation)
        prompts = [good_prompt] * good_n + [lagged_prompt] * lagged_n
        labels = ["good"] * good_n + ["lagged"] * lagged_n
        group_root = str(uuid.uuid4())
        uid_groups = [f"{group_root}:good"] * good_n + [f"{group_root}:lagged"] * lagged_n
        return self._tokenize_generation_prompts(
            prompts,
            data_source="onpolicy_skill_generator",
            labels=labels,
            uid_groups=uid_groups,
        )

    def _generate_onpolicy_skills_with_student_batch(self, problems: list[str], initial_observations: list[str],
                                                       timing_raw, metrics):
        per_game_batches = [self._build_skill_generation_batch(p, io)
                             for p, io in zip(problems, initial_observations)]
        per_game_sizes = [len(b) for b in per_game_batches]
        skill_prompt_batch = DataProto.concat(per_game_batches)
        max_tokens = int(self.config.env.onpolicy_skill.get('max_skill_tokens', 96))
        skill_prompt_batch.meta_info["sampling_params"] = {"max_tokens": max_tokens, "n": 1}
        with _timer("skill_gen", timing_raw):
            skill_output = self.skill_generator_wg.generate_sequences(skill_prompt_batch)
        skill_output.non_tensor_batch.update(skill_prompt_batch.non_tensor_batch)
        skill_output.meta_info.update(skill_prompt_batch.meta_info)
        raw_outputs = self.tokenizer.batch_decode(skill_output.batch["responses"], skip_special_tokens=True)
        labels = skill_output.non_tensor_batch["skill_label"]
        skills = []
        parse_valids = []
        for raw in raw_outputs:
            parsed_skill = _extract_single_skill_json(raw)
            skills.append(parsed_skill or "")
            parse_valids.append(parsed_skill is not None)
        parse_valids = np.array(parse_valids, dtype=bool)
        skill_output.non_tensor_batch["raw_skill_outputs"] = np.array(raw_outputs, dtype=object)
        skill_output.non_tensor_batch["parsed_skills"] = np.array(skills, dtype=object)
        skill_output.non_tensor_batch["skill_parse_valid"] = parse_valids
        metrics["skill_generator/parse_valid_ratio"] = float(parse_valids.mean()) if len(parse_valids) else 0.0
        for label in ("good", "lagged"):
            mask = labels == label
            if mask.any():
                metrics[f"skill_generator/{label}_parse_valid_ratio"] = float(parse_valids[mask].mean())
                lengths = [len(skills[i]) for i in np.where(mask)[0] if parse_valids[i]]
                metrics[f"skill_generator/{label}_skill_len_mean"] = float(np.mean(lengths)) if lengths else 0.0

        results = []
        offset = 0
        for size in per_game_sizes:
            idx = np.arange(offset, offset + size, dtype=np.int64)
            results.append((
                skills[offset:offset + size],
                parse_valids[idx],
                skill_output.select_idxs(idx),
            ))
            offset += size
        return results

    def _generate_onpolicy_skills_with_student(self, problem: str, initial_observation: str, timing_raw, metrics):
        return self._generate_onpolicy_skills_with_student_batch(
            [problem], [initial_observation], timing_raw, metrics)[0]

    def _pregenerate_lagged_lagged_skills(self, future_gen_batch, timing_raw, metrics):
        opc = self.config.env.onpolicy_skill
        lagged_n = int(opc.get('lagged_skill_rollouts', 0))
        if future_gen_batch is None or lagged_n <= 0 or not self.train_skill_generator:
            return None
        num_games = len(future_gen_batch)
        good_key = opc.get('good_skill_prompt_key', 'alfworld_generate_good_skill')
        template = self.onpolicy_skill_prompts[good_key]
        per_game_batches = []
        for gi in range(num_games):
            problem, _ref, io = self._resolve_onpolicy_game_context(future_gen_batch, gi, 'full')
            prompt = template.format(question=problem, initial_observation=io)
            group_root = str(uuid.uuid4())
            per_game_batches.append(self._tokenize_generation_prompts(
                [prompt] * lagged_n,
                data_source="onpolicy_skill_generator",
                labels=["lagged"] * lagged_n,
                uid_groups=[group_root] * lagged_n,
            ))
        sizes = [len(b) for b in per_game_batches]
        batch = DataProto.concat(per_game_batches)
        max_tokens = int(opc.get('max_skill_tokens', 96))
        batch.meta_info["sampling_params"] = {"max_tokens": max_tokens, "n": 1}
        with _timer("skill_gen_lag", timing_raw):
            out = self.skill_generator_wg.generate_sequences(batch)
        raw = self.tokenizer.batch_decode(out.batch["responses"], skip_special_tokens=True)
        parsed = [(_extract_single_skill_json(r) or "") for r in raw]
        result, off = [], 0
        for sz in sizes:
            result.append(parsed[off:off + sz])
            off += sz
        return result

    def _iter_train_with_lookahead(self, lag_steps):
        def flat():
            for epoch in range(self.config.trainer.total_epochs):
                for batch_dict in self.train_dataloader:
                    yield epoch, batch_dict
        if lag_steps <= 0:
            for epoch, bd in flat():
                yield epoch, bd, None
            return
        from collections import deque
        buf = deque()
        gen = flat()
        buf.extend(getattr(self, "_resume_lookahead", None) or [])
        self._resume_lookahead = None
        self._lookahead_buf = buf
        while len(buf) < lag_steps + 1:
            try:
                buf.append(next(gen))
            except StopIteration:
                break
        while buf:
            epoch, bd = buf[0]
            future = buf[lag_steps][1] if len(buf) > lag_steps else None
            yield epoch, bd, future
            buf.popleft()
            try:
                buf.append(next(gen))
            except StopIteration:
                pass

    def _split_gen_batch(self, batch_dict):
        """Build (batch, gen_batch) from a raw dataloader batch_dict, popping generation
        keys. Factored out of fit() so the lagged-lagged lookahead can prepare a future
        gen_batch with identical semantics."""
        batch: DataProto = DataProto.from_single_dict(batch_dict)
        batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
        non_tensor_batch_keys_to_pop = []
        if "raw_prompt_ids" in batch.non_tensor_batch:
            non_tensor_batch_keys_to_pop.append("raw_prompt_ids")
        if "data_source" in batch.non_tensor_batch:
            non_tensor_batch_keys_to_pop.append("data_source")
        if (self.config.env.get('sppo', {}).get('enabled', False)
                or self.config.env.get('standard_grpo', False)
                or self.config.env.get('onpolicy_skill', {}).get('enabled', False)) \
                and "extra_info" in batch.non_tensor_batch:
            non_tensor_batch_keys_to_pop.append("extra_info")
        for k in ("multi_modal_data", "raw_prompt", "tools_kwargs", "env_kwargs"):
            if k in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append(k)
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
        )
        return batch, gen_batch

    def _dump_per_game_rewards(self, per_game_records: list) -> None:
        if not per_game_records:
            return
        import json as _json
        opc = self.config.env.onpolicy_skill
        trace_dir = Path(opc.get('trace_dir', 'skill_traces'))
        trace_dir.mkdir(parents=True, exist_ok=True)
        path = trace_dir / "per_game_rewards.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            for record in per_game_records:
                row = {
                    "step": record.get("step"),
                    "game_idx": record.get("game_idx"),
                    "question": record.get("question"),
                }
                for side in ("actor", "generator"):
                    for label in ("good", "lagged", "none"):
                        value = record.get(side, {}).get(label)
                        if value is not None:
                            row[f"{side}_{label}"] = round(float(value), 6)
                f.write(_json.dumps(row, ensure_ascii=False) + "\n")

    def _save_skill_trace(self, problem: str, reference_answer: str, skills: list[str],
                          skill_labels: list[str], skill_parse_valids):
        """Save generated skills (good + lagged) to a JSON trace file."""
        import json as _json
        opc = self.config.env.onpolicy_skill
        trace_dir = Path(opc.get('trace_dir', 'skill_traces'))
        trace_dir.mkdir(parents=True, exist_ok=True)
        good_skills = [skills[i] for i in range(len(skills)) if skill_labels[i] == "good"]
        lagged_skills = [skills[i] for i in range(len(skills)) if skill_labels[i] == "lagged"]
        trace = {
            "step": self.global_steps,
            "problem": problem,
            "reference_answer": reference_answer,
            "good_skills": good_skills,
            "lagged_skills": lagged_skills,
            "all_skills": skills,
            "skill_labels": skill_labels,
            "parse_valids": [bool(v) for v in skill_parse_valids],
        }
        path = trace_dir / f"skill_trace_step_{self.global_steps}.json"
        with open(path, "w", encoding="utf-8") as f:
            _json.dump(trace, f, ensure_ascii=False, indent=2)
        print(f"[onpolicy_skill] saved skill trace to {path}", flush=True)

    def _build_skill_generator_update_batch(
        self,
        skill_output: DataProto,
        skill_rollout_rewards,
        skill_parse_valids: np.ndarray,
        skill_labels: list[str],
        metrics,
        skill_invalid_ratios=None,
    ) -> DataProto:
        format_penalty = float(self.config.env.onpolicy_skill.get('skill_format_penalty', -1.0))
        invalid_coef = abs(float(self.config.env.onpolicy_skill.get('skill_invalid_penalty', 0.0)))
        lagged_lagged = int(self.config.env.onpolicy_skill.get('skill_generator_lag_steps', 0)) > 0
        labels = np.array(skill_labels, dtype=object)
        parse_valids = np.array(skill_parse_valids, dtype=bool)
        generator_rewards = np.full(len(labels), format_penalty, dtype=np.float32)
        invalid_ratios = np.zeros(len(labels), dtype=np.float32)
        if invalid_coef and skill_invalid_ratios is not None and len(skill_invalid_ratios) >= len(labels):
            invalid_ratios = np.asarray(skill_invalid_ratios[: len(labels)], dtype=np.float32)
        if skill_rollout_rewards is not None:
            rollout_rewards = np.asarray(skill_rollout_rewards[: len(labels)], dtype=np.float32)
            for i, label in enumerate(labels):
                if not parse_valids[i]:
                    continue
                outcome = rollout_rewards[i] if (label == "good" or lagged_lagged) else -rollout_rewards[i]
                generator_rewards[i] = outcome - invalid_coef * invalid_ratios[i]

        metrics["skill_generator/format_penalty_count"] = float((~parse_valids).sum())
        metrics["skill_generator/last_game_invalid_ratio_mean"] = (
            float(invalid_ratios.mean()) if len(invalid_ratios) else 0.0)
        for label in ("good", "lagged"):
            mask = labels == label
            if mask.any():
                metrics[f"skill_generator/last_game_reward_{label}_mean"] = float(generator_rewards[mask].mean())
        metrics["skill_generator/last_game_reward_mean"] = float(generator_rewards.mean()) if len(generator_rewards) else 0.0

        update_batch = deepcopy(skill_output)
        reward_tensor = torch.zeros_like(update_batch.batch["responses"], dtype=torch.float32)
        prompt_length = update_batch.batch["prompts"].shape[-1]
        for i, reward in enumerate(generator_rewards):
            valid_response_length = int(update_batch.batch["attention_mask"][i, prompt_length:].sum().item())
            reward_index = max(valid_response_length - 1, 0)
            reward_tensor[i, reward_index] = float(reward)
        update_batch.batch["token_level_scores"] = reward_tensor
        update_batch.batch["token_level_rewards"] = reward_tensor
        update_batch.batch["response_mask"] = compute_response_mask(update_batch)
        if lagged_lagged and "uid" in update_batch.non_tensor_batch:
            update_batch.non_tensor_batch["uid"] = np.array(
                [str(u).rsplit(":", 1)[0] for u in update_batch.non_tensor_batch["uid"]],
                dtype=object)
        update_batch.non_tensor_batch.pop("raw_prompt_ids", None)
        update_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        update_batch.meta_info["multi_turn"] = False
        return update_batch.to("cpu"), generator_rewards

    def _flush_skill_generator_update(self, update_batch: DataProto, timing_raw, metrics) -> None:
        """Prepare skill generator update batch (logprob + advantage). Returns ready batch."""
        update_batch = update_batch.to("cpu")
        update_batch = self._pad_batch_for_worker(update_batch, self.skill_generator_wg)
        update_batch.meta_info["global_token_num"] = torch.sum(update_batch.batch["attention_mask"], dim=-1).tolist()
        with _timer("skill_old_log_prob", timing_raw):
            old_log_prob = self.skill_generator_wg.compute_log_prob(update_batch)
            old_log_prob.batch.pop("entropys")
            update_batch = update_batch.union(old_log_prob)

        if self.use_reference_policy:
            with _timer("skill_ref", timing_raw):
                ref_log_prob = self.skill_generator_wg.compute_ref_log_prob(update_batch)
                update_batch = update_batch.union(ref_log_prob)

        with _timer("skill_adv", timing_raw):
            norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
            update_batch = compute_advantage(
                update_batch,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                num_repeat=1,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                multi_turn=False,
                compute_mean_std_cross_steps=False,
                use_pf_ppo=self.config.algorithm.use_pf_ppo,
                pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                gigpo_mode=self.config.algorithm.gigpo.mode,
                gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
            )

        if int(self.config.env.onpolicy_skill.get('skill_generator_lag_steps', 0)) > 0:
            labels = update_batch.non_tensor_batch.get("skill_label", None)
            if labels is not None and "advantages" in update_batch.batch:
                lagged_rows = torch.tensor([str(l) == "lagged" for l in labels], dtype=torch.bool)
                if lagged_rows.any():
                    update_batch.batch["advantages"][lagged_rows] = 0.0
                    if "returns" in update_batch.batch:
                        update_batch.batch["returns"][lagged_rows] = 0.0
        self._skill_generator_prepared_batch = update_batch

    def _log_skill_generator_post_update_metrics(self, update_batch: DataProto, timing_raw, metrics) -> None:
        if update_batch is None or "old_log_probs" not in update_batch.batch:
            return

        with _timer("skill_post_update_log_prob", timing_raw):
            post_log_prob = self.skill_generator_wg.compute_log_prob(update_batch)

        old_log_prob = update_batch.batch["old_log_probs"]
        new_log_prob = post_log_prob.batch["old_log_probs"]
        if "response_mask" in update_batch.batch:
            response_mask = update_batch.batch["response_mask"].bool()
        else:
            response_mask = compute_response_mask(update_batch).bool()
        ratio_valid = torch.exp(new_log_prob - old_log_prob)[response_mask]
        log_ratio_valid = (new_log_prob - old_log_prob)[response_mask]
        if ratio_valid.numel() == 0:
            return

        clip_ratio = self.config.actor_rollout_ref.actor.clip_ratio
        clip_ratio_low = self.config.actor_rollout_ref.actor.clip_ratio_low if self.config.actor_rollout_ref.actor.clip_ratio_low is not None else clip_ratio
        clip_ratio_high = self.config.actor_rollout_ref.actor.clip_ratio_high if self.config.actor_rollout_ref.actor.clip_ratio_high is not None else clip_ratio
        lower = 1.0 - float(clip_ratio_low)
        upper = 1.0 + float(clip_ratio_high)

        post_metrics = {
            "ratio_mean": ratio_valid.mean().item(),
            "ratio_std": ratio_valid.std().item(),
            "ratio_max": ratio_valid.max().item(),
            "ratio_min": ratio_valid.min().item(),
            "ratio_gt2_frac": (ratio_valid > 2.0).float().mean().item(),
            "ratio_lt05_frac": (ratio_valid < 0.5).float().mean().item(),
            "pg_clipfrac": ((ratio_valid < lower) | (ratio_valid > upper)).float().mean().item(),
            "pg_clipfrac_lower": (ratio_valid < lower).float().mean().item(),
            "ppo_kl": (-log_ratio_valid).mean().item(),
        }
        for name, value in post_metrics.items():
            metrics[f"skill_generator/{name}"] = value
            metrics[f"skill_generator/post_update_{name}"] = value

    def _queue_skill_generator_update(
        self,
        skill_output: DataProto,
        skill_rollout_rewards,
        skill_parse_valids: np.ndarray,
        skill_labels: list[str],
        timing_raw,
        metrics,
        skill_invalid_ratios=None,
    ) -> np.ndarray:
        update_batch, generator_rewards = self._build_skill_generator_update_batch(
            skill_output,
            skill_rollout_rewards,
            skill_parse_valids,
            skill_labels,
            metrics,
            skill_invalid_ratios=skill_invalid_ratios,
        )
        if self.freeze_skill_generator:
            metrics["skill_generator/update_skipped"] = 1.0
            metrics["skill_generator/frozen"] = 1.0
            return generator_rewards
        self.skill_generator_pending_batches.append(update_batch)
        self.skill_generator_pending_steps += 1
        update_interval = int(self.config.env.onpolicy_skill.get('skill_generator_update_interval', 4))
        metrics["skill_generator/pending_steps"] = float(self.skill_generator_pending_steps)
        if self.skill_generator_pending_steps < update_interval:
            metrics["skill_generator/update_skipped"] = 1.0
            return generator_rewards

        merged_batch = DataProto.concat(self.skill_generator_pending_batches)
        self.skill_generator_pending_batches = []
        self.skill_generator_pending_steps = 0
        metrics["skill_generator/update_skipped"] = 0.0
        metrics["skill_generator/update_batch_size"] = float(len(merged_batch))
        self._flush_skill_generator_update(merged_batch, timing_raw, metrics)
        return generator_rewards

    def _standard_grpo_step(self, gen_batch, timing_raw, metrics):
        """Standard GRPO: plain prompt rollout, no skill, standard IS ratio."""
        with _timer("gen", timing_raw):
            rollout_output = self.traj_collector.multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=self.actor_rollout_wg,
                envs=self.envs,
                is_train=True,
            )

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GiGPO:
            rollout_output.batch['step_rewards'] = core_gigpo.compute_step_discounted_returns(
                batch=rollout_output, gamma=self.config.algorithm.gamma)

        rollout_output = adjust_batch(self.config, rollout_output)
        rollout_output.batch["response_mask"] = compute_response_mask(rollout_output)

        if self.config.trainer.balance_batch:
            self._balance_batch(rollout_output, metrics=metrics)

        rollout_output.meta_info["global_token_num"] = torch.sum(
            rollout_output.batch["attention_mask"], dim=-1).tolist()

        with _timer("reward", timing_raw):
            reward_tensor, reward_extra_infos_dict = compute_reward(rollout_output, self.reward_fn)
        rollout_output.batch["token_level_scores"] = reward_tensor
        if reward_extra_infos_dict:
            rollout_output.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
            rollout_output, invalid_metrics = apply_invalid_action_penalty(
                rollout_output,
                invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef)
            metrics.update(invalid_metrics)

        rollout_output, length_metrics = apply_binary_length_penalty(
            rollout_output,
            max_steps=self.config.env.get('standard_grpo_length_penalty_threshold', 12),
            penalty=self.config.env.get('standard_grpo_length_penalty', -0.5))
        metrics.update(length_metrics)

        if self.config.algorithm.use_kl_in_reward:
            rollout_output, kl_metrics = apply_kl_penalty(
                rollout_output,
                kl_ctrl=self.kl_ctrl_in_reward,
                kl_penalty=self.config.algorithm.kl_penalty,
                multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
            )
            metrics.update(kl_metrics)
        else:
            rollout_output.batch["token_level_rewards"] = rollout_output.batch["token_level_scores"]

        rollout_output = self._unlocked_batch(rollout_output)
        with _timer("old_log_prob", timing_raw):
            old_log_prob = self.actor_rollout_wg.compute_log_prob(rollout_output)
            entropys = old_log_prob.batch["entropys"]
            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
            entropy_loss = agg_loss(
                loss_mat=entropys,
                loss_mask=rollout_output.batch["response_mask"],
                loss_agg_mode=loss_agg_mode,
            )
            metrics["actor/entropy_loss"] = entropy_loss.detach().item()
            old_log_prob.batch.pop("entropys")
            rollout_output = rollout_output.union(old_log_prob)

        if self.use_reference_policy:
            with _timer("ref", timing_raw):
                if not self.ref_in_actor:
                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(rollout_output)
                else:
                    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(rollout_output)
                rollout_output = rollout_output.union(ref_log_prob)

        with _timer("adv", timing_raw):
            norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
            rollout_output = compute_advantage(
                rollout_output,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                num_repeat=self.config.env.rollout.n,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                compute_mean_std_cross_steps=True,
                use_pf_ppo=self.config.algorithm.use_pf_ppo,
                pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                gigpo_mode=self.config.algorithm.gigpo.mode,
                gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
            )

        if self.config.trainer.critic_warmup <= self.global_steps:
            with _timer("update_actor", timing_raw):
                update_batch = self._unlocked_batch(rollout_output)
                update_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
                update_batch.meta_info["global_token_num"] = torch.sum(
                    update_batch.batch["attention_mask"], dim=-1).tolist()
                update_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                actor_output = self.actor_rollout_wg.update_actor(update_batch)
            actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
            metrics.update(actor_output_metrics)

        return rollout_output, reward_extra_infos_dict

    def _sppo_step(self, gen_batch, timing_raw, metrics):
        with _timer("gen", timing_raw):
            rollout_output = self.traj_collector.multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=self.actor_rollout_wg,
                envs=self.envs,
                is_train=True,
            )

        rollout_output = adjust_batch(self.config, rollout_output)
        rollout_output.batch["response_mask"] = compute_response_mask(rollout_output)

        if self.config.trainer.balance_batch:
            self._balance_batch(rollout_output, metrics=metrics)

        rollout_output.meta_info["global_token_num"] = torch.sum(
            rollout_output.batch["attention_mask"], dim=-1).tolist()

        with _timer("reward", timing_raw):
            reward_tensor, reward_extra_infos_dict = compute_reward(rollout_output, self.reward_fn)
        rollout_output.batch["token_level_scores"] = reward_tensor
        if reward_extra_infos_dict:
            rollout_output.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
            rollout_output, invalid_metrics = apply_invalid_action_penalty(
                rollout_output,
                invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef)
            metrics.update(invalid_metrics)

        if self.config.algorithm.use_kl_in_reward:
            rollout_output, kl_metrics = apply_kl_penalty(
                rollout_output,
                kl_ctrl=self.kl_ctrl_in_reward,
                kl_penalty=self.config.algorithm.kl_penalty,
                multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
            )
            metrics.update(kl_metrics)
        else:
            rollout_output.batch["token_level_rewards"] = rollout_output.batch["token_level_scores"]

        rollout_output = self._unlocked_batch(rollout_output)
        logprob_batch = self._plain_prompt_batch(rollout_output)
        with _timer("old_log_prob", timing_raw):
            old_log_prob = self.actor_rollout_wg.compute_log_prob(logprob_batch)
            entropys = old_log_prob.batch["entropys"]
            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
            entropy_loss = agg_loss(
                loss_mat=entropys,
                loss_mask=rollout_output.batch["response_mask"],
                loss_agg_mode=loss_agg_mode,
            )
            metrics["actor/entropy_loss"] = entropy_loss.detach().item()
            old_log_prob.batch.pop("entropys")
            rollout_output = rollout_output.union(old_log_prob)

        if self.use_reference_policy:
            ref_batch = self._plain_prompt_batch(rollout_output)
            with _timer("ref", timing_raw):
                if not self.ref_in_actor:
                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(ref_batch)
                else:
                    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(ref_batch)
                rollout_output = rollout_output.union(ref_log_prob)

        with _timer("adv", timing_raw):
            norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
            rollout_output = compute_advantage(
                rollout_output,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                num_repeat=self.config.actor_rollout_ref.rollout.n,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                compute_mean_std_cross_steps=False,
                use_pf_ppo=self.config.algorithm.use_pf_ppo,
                pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                gigpo_mode=self.config.algorithm.gigpo.mode,
                gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
            )

        if self.config.trainer.critic_warmup <= self.global_steps:
            with _timer("update_actor", timing_raw):
                update_batch = self._plain_prompt_batch(rollout_output)
                update_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
                update_batch.meta_info["global_token_num"] = torch.sum(
                    update_batch.batch["attention_mask"], dim=-1).tolist()
                update_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                actor_output = self.actor_rollout_wg.update_actor(update_batch)
            actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
            metrics.update(actor_output_metrics)

        self._sppo_diagnostic_log(gen_batch, rollout_output, metrics)

        if self.config.env.get('sppo', {}).get('use_plain_prompt_for_logprob', False):
            metrics["sppo/use_plain_prompt_for_logprob"] = 1.0
        return rollout_output, reward_extra_infos_dict

    def _split_rollout_output_by_game(self, rollout_output: DataProto, num_games: int):
        uids = rollout_output.non_tensor_batch['uid']
        order = []
        groups = {}
        for i, uid in enumerate(uids):
            if uid not in groups:
                order.append(uid)
                groups[uid] = []
            groups[uid].append(i)
        if len(order) != num_games:
            raise RuntimeError(
                f"rollout wave produced {len(order)} uid groups but the wave held "
                f"{num_games} games; uid grouping assumes env.rollout.n rows per game")
        return [rollout_output.select_idxs(np.asarray(groups[uid], dtype=np.int64))
                for uid in order]

    def _resolve_onpolicy_game_context(self, gen_batch, game_idx, phase):
        extra_info = gen_batch.non_tensor_batch['extra_info'][game_idx]
        if isinstance(extra_info, str):
            import json as _json
            try:
                extra_info = _json.loads(extra_info)
            except (ValueError, _json.JSONDecodeError):
                extra_info = {}

        if 'question' not in extra_info or not extra_info.get('question'):
            _baked_goal = extra_info.get('goal_index')
            if _baked_goal is not None:
                obs, infos = self.envs.envs.reset(n=1, goal_indices=[int(_baked_goal)])
            else:
                obs, infos = self.envs.envs.reset(n=1)
            task = self.envs.extract_task(obs)[0]
            extra_info['question'] = task
            if obs:
                extra_info['initial_observation'] = str(obs[0])
            if infos and 'goal_attrs' in infos[0]:
                extra_info['goal_attrs'] = infos[0]['goal_attrs']
            if _baked_goal is None:
                last_indices = self.envs.envs.get_last_goal_indices()
                if last_indices:
                    extra_info['goal_index'] = last_indices[0]
            gen_batch.non_tensor_batch['extra_info'][game_idx] = extra_info

        problem = str(extra_info['question'])

        if 'goal_attrs' in extra_info:
            attrs = extra_info['goal_attrs']
            ref_parts = [
                f"Target: {attrs.get('name', '')}",
                f"Attributes: {', '.join(attrs.get('attributes', []))}",
                f"Options: {', '.join(attrs.get('goal_options', []))}",
                f"Price limit: ${attrs.get('price_upper', 'N/A')}",
            ]
            if attrs.get('asin'):
                ref_parts.append(f"\nReference product (ASIN: {attrs['asin']}) — NOTE: this is ONE valid product that satisfies the requirements, other products may also be valid:")
                if attrs.get('asin_title'):
                    ref_parts.append(f"  Title: {attrs['asin_title']}")
                if attrs.get('asin_price'):
                    ref_parts.append(f"  Price: {attrs['asin_price']}")
                if attrs.get('asin_options'):
                    opts_str = '; '.join(f"{k}: {', '.join(v)}" for k, v in attrs['asin_options'].items())
                    ref_parts.append(f"  Available options: {opts_str}")
                if attrs.get('asin_bullet_points'):
                    ref_parts.append(f"  Features: {'; '.join(attrs['asin_bullet_points'][:5])}")
            reference_answer = '\n'.join(ref_parts)
        else:
            reference_answer = str(extra_info['reference_answer'])

        game_file = extra_info.get('game_file')
        if phase == 'none':
            initial_observation = ''
        elif game_file:
            from agent_system.alfworld_interface import ALFWorldSpecificGameEnv
            with ALFWorldSpecificGameEnv(max_steps=1) as _env:
                _state = _env.reset(game_file)
                initial_observation = str(_state["observation"])
        else:
            initial_observation = str(extra_info.get('initial_observation', '') or '')

        return problem, reference_answer, initial_observation

    def _finish_onpolicy_game(self, gen_batch, game_idx, phase, problem, skills,
                               skill_labels_i, skill_parse_valids_i, skill_gen_output):
        opc = self.config.env.onpolicy_skill
        game_slice = gen_batch[game_idx:game_idx + 1]
        if phase == 'none':
            noskill_override = int(opc.get('noskill_rollouts', 8))
        elif phase == 'skill':
            noskill_override = 0
        else:
            noskill_override = None
        rollout_batch = self._build_onpolicy_rollout_batch(
            game_slice,
            skills,
            skill_labels=skill_labels_i,
            skill_parse_valids=skill_parse_valids_i,
            noskill_override=noskill_override,
        )
        return {
            'game_idx': game_idx,
            'problem': problem,
            'skills': skills,
            'skill_labels': skill_labels_i,
            'skill_parse_valids': skill_parse_valids_i,
            'skill_gen_output': skill_gen_output,
            'rollout_batch': rollout_batch,
        }

    def _prepare_onpolicy_games_batch(self, gen_batch, game_idxs, timing_raw, metrics, phase='full'):
        opc = self.config.env.onpolicy_skill
        contexts = [self._resolve_onpolicy_game_context(gen_batch, gi, phase) for gi in game_idxs]

        if phase == 'none':
            return [
                self._finish_onpolicy_game(gen_batch, gi, phase, problem, [], [], np.ones(0, dtype=bool), None)
                for gi, (problem, _ref, _io) in zip(game_idxs, contexts)
            ]

        if not self.train_skill_generator:
            raise NotImplementedError(
                "The external teacher-API skill path (train_skill_generator=False) has been "
                "removed; SPPO co-trains the skill generator (train_skill_generator=True).")

        problems = [c[0] for c in contexts]
        initial_observations = [c[2] for c in contexts]
        per_game_skill_results = self._generate_onpolicy_skills_with_student_batch(
            problems, initial_observations, timing_raw, metrics)

        trace_freq = int(opc.get('trace_freq', 0))
        cached_lagged = getattr(self, '_current_lagged_lagged', None)
        results = []
        for gi, (problem, reference_answer, _io), (skills, skill_parse_valids_i, skill_gen_output) in zip(
                game_idxs, contexts, per_game_skill_results):
            skill_labels_i = list(skill_gen_output.non_tensor_batch["skill_label"])
            if cached_lagged is not None and gi < len(cached_lagged) and cached_lagged[gi] is not None:
                skills = list(skills)
                skill_parse_valids_i = np.array(skill_parse_valids_i, dtype=bool).copy()
                lagged_strs = cached_lagged[gi]
                bi = 0
                for j, lbl in enumerate(skill_labels_i):
                    if str(lbl) == 'lagged':
                        s = lagged_strs[bi] if bi < len(lagged_strs) else ""
                        bi += 1
                        skills[j] = s
                        skill_parse_valids_i[j] = bool(s)
            if (trace_freq > 0 and self.global_steps % trace_freq == 0
                    and getattr(self, '_skill_trace_saved_step', None) != self.global_steps):
                self._skill_trace_saved_step = self.global_steps
                self._save_skill_trace(problem, reference_answer, skills, skill_labels_i, skill_parse_valids_i)
            results.append(self._finish_onpolicy_game(
                gen_batch, gi, phase, problem, skills, skill_labels_i, skill_parse_valids_i, skill_gen_output))
        return results

    def _prepare_onpolicy_game(self, gen_batch, game_idx, timing_raw, metrics, phase='full'):
        return self._prepare_onpolicy_games_batch(gen_batch, [game_idx], timing_raw, metrics, phase=phase)[0]

    def _traj_rewards_of(self, rollout_output):
        opc = self.config.env.onpolicy_skill
        traj_uids = rollout_output.non_tensor_batch['traj_uid']
        ep_rewards = rollout_output.non_tensor_batch.get('episode_rewards', None)
        ep_lengths = rollout_output.non_tensor_batch.get('episode_lengths', None)
        if ep_rewards is None:
            return [], np.zeros(0, dtype=np.float32)
        len_penalty = float(opc.get('length_penalty', -0.5))
        len_threshold = float(opc.get('length_penalty_threshold', 12))
        first_row = {}
        order = []
        for i, uid in enumerate(traj_uids):
            if uid not in first_row:
                first_row[uid] = i
                order.append(uid)
        rewards = []
        for uid in order:
            i = first_row[uid]
            reward = float(ep_rewards[i])
            if reward > 0 and ep_lengths is not None and float(ep_lengths[i]) > len_threshold:
                reward += len_penalty
            rewards.append(reward)
        return order, np.asarray(rewards, dtype=np.float32)

    def _traj_invalid_ratios_of(self, rollout_output):
        traj_uids = rollout_output.non_tensor_batch['traj_uid']
        action_valids = rollout_output.non_tensor_batch.get('is_action_valid', None)
        if action_valids is None:
            return None
        sums = defaultdict(float)
        counts = defaultdict(float)
        order = []
        for i, uid in enumerate(traj_uids):
            if uid not in counts:
                order.append(uid)
            sums[uid] += 1.0 - float(np.asarray(action_valids[i], dtype=np.float32).mean())
            counts[uid] += 1.0
        return np.asarray([sums[u] / counts[u] for u in order], dtype=np.float32)

    def _traj_wins_of(self, rollout_output):
        traj_uids = rollout_output.non_tensor_batch['traj_uid']
        ep_rewards = rollout_output.non_tensor_batch.get('episode_rewards', None)
        if ep_rewards is None:
            return [], np.zeros(0, dtype=bool)
        order, wins, seen = [], [], set()
        for i, uid in enumerate(traj_uids):
            if uid in seen:
                continue
            seen.add(uid)
            order.append(uid)
            wins.append(float(ep_rewards[i]) > 0)
        return order, np.asarray(wins, dtype=bool)

    def _dynamic_skill_keep_counts(self, rollout_output, n_skill, keep_total):
        order, wins = self._traj_wins_of(rollout_output)
        if not order or len(order) < n_skill:
            return None
        noskill_wins = wins[n_skill:]
        if noskill_wins.size == 0:
            return None
        if noskill_wins.all():
            return 0, keep_total, 'noskill_all_pass'
        if not noskill_wins.any():
            return keep_total, 0, 'noskill_all_fail'
        half = keep_total // 2
        return half, keep_total - half, 'mixed'

    def _subsample_skill_rows(self, rollout_output, skill_labels, keep_good, keep_lagged,
                              zero_means_drop=False):
        if skill_labels is None:
            return rollout_output, None
        order, _ = self._traj_rewards_of(rollout_output)
        n_skill = len(skill_labels)
        if not order or len(order) < n_skill:
            return rollout_output, None
        keep_by_label = {'good': int(keep_good), 'lagged': int(keep_lagged)}
        by_label = defaultdict(list)
        for j in range(n_skill):
            by_label[str(skill_labels[j])].append(j)
        kept = []
        for label, idxs in by_label.items():
            k = keep_by_label.get(label)
            if k is None:
                kept.extend(idxs)
                continue
            if k <= 0:
                if not zero_means_drop:
                    kept.extend(idxs)
                continue
            if k >= len(idxs):
                kept.extend(idxs)
                continue
            kept.extend(self._skill_subsample_rng.choice(idxs, size=k, replace=False).tolist())
        kept = sorted(kept)
        if len(kept) == n_skill:
            return rollout_output, list(range(n_skill))
        keep_uids = {order[j] for j in kept} | set(order[n_skill:])
        idx = np.asarray([i for i, u in enumerate(rollout_output.non_tensor_batch['traj_uid'])
                          if u in keep_uids], dtype=np.int64)
        return rollout_output.select_idxs(idx), kept

    def _merge_gated_game(self, none_output, skill_output, keep_n):
        skill_uids, skill_rewards = self._traj_rewards_of(skill_output)
        none_uids, _ = self._traj_rewards_of(none_output)
        k = min(int(keep_n), len(skill_uids), len(none_uids))
        if k <= 0:
            return none_output, []
        kept = sorted(np.argsort(-skill_rewards, kind='stable')[:k].tolist())
        kept_skill_uids = {skill_uids[j] for j in kept}
        dropped_none_uids = set(none_uids[:k])
        s_idx = np.asarray([i for i, u in enumerate(skill_output.non_tensor_batch['traj_uid'])
                            if u in kept_skill_uids], dtype=np.int64)
        n_idx = np.asarray([i for i, u in enumerate(none_output.non_tensor_batch['traj_uid'])
                            if u not in dropped_none_uids], dtype=np.int64)
        parts = [skill_output.select_idxs(s_idx), none_output.select_idxs(n_idx)]
        all_keys = set()
        for p in parts:
            all_keys.update(p.non_tensor_batch.keys())
        for p in parts:
            for key in all_keys:
                if key not in p.non_tensor_batch:
                    p.non_tensor_batch[key] = np.array([None] * len(p), dtype=object)
        merged = DataProto.concat(parts)
        game_uid = none_output.non_tensor_batch['uid'][0]
        merged.non_tensor_batch['uid'] = np.array([game_uid] * len(merged), dtype=object)
        return merged, kept

    def _onpolicy_skill_step(self, gen_batch, timing_raw, metrics, future_gen_batch=None):
        opc = self.config.env.onpolicy_skill
        num_games = len(gen_batch)
        lag_steps = int(opc.get('skill_generator_lag_steps', 0))
        self._current_lagged_lagged = None
        if lag_steps > 0:
            if not hasattr(self, '_skill_lag_cache'):
                self._skill_lag_cache = {}
                self._skill_lag_ord = 0
            ordinal = self._skill_lag_ord
            self._skill_lag_ord += 1
            self._current_lagged_lagged = self._skill_lag_cache.pop(ordinal, None)
            metrics["skill_generator/lag_cache_hit"] = float(self._current_lagged_lagged is not None)
            produced = self._pregenerate_lagged_lagged_skills(future_gen_batch, timing_raw, metrics)
            if produced is not None:
                self._skill_lag_cache[ordinal + lag_steps] = produced
        all_rollout_outputs = []
        all_reward_extra_infos = []
        all_skill_gen_outputs = []
        all_quality_rewards = defaultdict(list)
        all_quality_wins = defaultdict(list)
        per_game_quality_means = []
        per_game_quality_rewards = []
        all_generator_rewards = defaultdict(list)
        gen_zero_var_stats = defaultdict(list)
        per_game_records = []
        all_skill_parse_valids = []
        all_skill_labels = []
        group_outcome_stats = []

        wave_games = max(1, int(opc.get('games_per_rollout_wave', 1)))
        gate_enabled = bool(opc.get('gate_enabled', False))
        gate_keep_n = int(opc.get('gate_keep_skill_rollouts', 4))
        gate_stats = {'fired': 0, 'rescued': 0, 'skill_wins': [], 'games': 0}
        actor_keep_good = int(opc.get('actor_good_skill_rollouts', 0))
        actor_keep_lagged = int(opc.get('actor_lagged_skill_rollouts', 0))
        dynamic_injection = bool(opc.get('dynamic_skill_injection', False))
        subsample_stats = defaultdict(int)
        prepared_all = []
        rollout_all = []
        for wave_start in range(0, num_games, wave_games):
            wave_idxs = list(range(wave_start, min(wave_start + wave_games, num_games)))
            if not gate_enabled:
                prepared = self._prepare_onpolicy_games_batch(gen_batch, wave_idxs, timing_raw, metrics)
                with _timer("gen", timing_raw):
                    wave_batch = DataProto.concat([p['rollout_batch'] for p in prepared])
                    wave_output = self.traj_collector.multi_turn_loop(
                        gen_batch=wave_batch,
                        actor_rollout_wg=self.actor_rollout_wg,
                        envs=self.envs,
                        is_train=True,
                    )
                rollout_per_game = self._split_rollout_output_by_game(wave_output, len(prepared))
                if actor_keep_good or actor_keep_lagged or dynamic_injection:
                    for k, prep in enumerate(prepared):
                        labels_all = prep['skill_labels']
                        if labels_all is None:
                            continue
                        valids_all = prep['skill_parse_valids']
                        _, rewards_all = self._traj_rewards_of(rollout_per_game[k])
                        inv_all = self._traj_invalid_ratios_of(rollout_per_game[k])
                        keep_good_k, keep_lagged_k = actor_keep_good, actor_keep_lagged
                        if dynamic_injection:
                            decided = self._dynamic_skill_keep_counts(
                                rollout_per_game[k], len(labels_all),
                                actor_keep_good + actor_keep_lagged)
                            if decided is None:
                                subsample_stats['skipped'] += 1
                                continue
                            keep_good_k, keep_lagged_k, branch = decided
                            subsample_stats[branch] += 1
                        sub, kept = self._subsample_skill_rows(
                            rollout_per_game[k], labels_all, keep_good_k, keep_lagged_k,
                            zero_means_drop=dynamic_injection)
                        if kept is None:
                            subsample_stats['skipped'] += 1
                            continue
                        rollout_per_game[k] = sub
                        prep = dict(prep)
                        prep['skill_labels'] = [labels_all[j] for j in kept]
                        prep['skill_parse_valids'] = np.asarray([valids_all[j] for j in kept])
                        prep['gen_skill_labels'] = list(labels_all)
                        prep['gen_skill_parse_valids'] = valids_all
                        prep['gen_skill_rewards'] = rewards_all
                        if inv_all is not None:
                            prep['gen_skill_inv_ratios'] = inv_all[:len(labels_all)]
                        prepared[k] = prep
                        subsample_stats['games'] += 1
                        subsample_stats['dropped'] += len(labels_all) - len(kept)
                rollout_all.extend(rollout_per_game)
                prepared_all.extend(prepared)
                continue

            prepared = [self._prepare_onpolicy_game(gen_batch, gi, timing_raw, metrics, phase='none')
                        for gi in wave_idxs]
            with _timer("gen", timing_raw):
                wave_output = self.traj_collector.multi_turn_loop(
                    gen_batch=DataProto.concat([p['rollout_batch'] for p in prepared]),
                    actor_rollout_wg=self.actor_rollout_wg,
                    envs=self.envs,
                    is_train=True,
                )
            none_per_game = self._split_rollout_output_by_game(wave_output, len(prepared))
            gate_stats['games'] += len(prepared)

            gated = []
            for k, ro in enumerate(none_per_game):
                rewards = self._traj_rewards_of(ro)[1]
                if rewards.size and not bool((rewards > 0).any()):
                    gated.append(k)
            gate_stats['fired'] += len(gated)

            merged_per_game = list(none_per_game)
            gated_prep = {}
            if gated:
                prep_skill = self._prepare_onpolicy_games_batch(
                    gen_batch, [wave_idxs[k] for k in gated], timing_raw, metrics, phase='skill')
                with _timer("gen", timing_raw):
                    skill_wave = self.traj_collector.multi_turn_loop(
                        gen_batch=DataProto.concat([p['rollout_batch'] for p in prep_skill]),
                        actor_rollout_wg=self.actor_rollout_wg,
                        envs=self.envs,
                        is_train=True,
                    )
                skill_per_game = self._split_rollout_output_by_game(skill_wave, len(gated))
                for j, k in enumerate(gated):
                    _, skill_rewards_all = self._traj_rewards_of(skill_per_game[j])
                    wins = int((skill_rewards_all > 0).sum())
                    gate_stats['skill_wins'].append(float(wins))
                    gate_stats['rescued'] += int(wins > 0)
                    merged, kept = self._merge_gated_game(
                        none_per_game[k], skill_per_game[j], gate_keep_n)
                    merged_per_game[k] = merged
                    prep = dict(prep_skill[j])
                    labels_all = prep['skill_labels'] or []
                    valids_all = prep['skill_parse_valids']
                    prep['skill_labels'] = [labels_all[j2] for j2 in kept]
                    prep['skill_parse_valids'] = np.asarray([valids_all[j2] for j2 in kept])
                    prep['gen_skill_labels'] = labels_all
                    prep['gen_skill_parse_valids'] = valids_all
                    prep['gen_skill_rewards'] = skill_rewards_all
                    gated_prep[k] = prep
            prepared_all.extend(gated_prep.get(k, prepared[k]) for k in range(len(prepared)))
            rollout_all.extend(merged_per_game)

        for game_idx in range(num_games):
            prep = prepared_all[game_idx]
            problem = prep['problem']
            skill_labels_i = prep['skill_labels']
            skill_parse_valids_i = prep['skill_parse_valids']
            skill_gen_output = prep['skill_gen_output']
            rollout_output = rollout_all[game_idx]
            game_record = {}
            if self.train_skill_generator:
                all_skill_gen_outputs.append(skill_gen_output)
                all_skill_parse_valids.append(skill_parse_valids_i)
                all_skill_labels.append(skill_labels_i)

            rollout_output = self._pad_batch_for_worker(rollout_output, self.actor_rollout_wg)
            rollout_output.batch["response_mask"] = compute_response_mask(rollout_output)

            with _timer("reward", timing_raw):
                reward_tensor, reward_extra_infos_dict = compute_reward(rollout_output, self.reward_fn)
            rollout_output.batch["token_level_scores"] = reward_tensor
            if reward_extra_infos_dict:
                rollout_output.non_tensor_batch.update(
                    {k: np.array(v) for k, v in reward_extra_infos_dict.items()})

            rollout_output, inv_metrics = apply_invalid_action_penalty(
                rollout_output, invalid_action_penalty_coef=abs(float(opc.get('invalid_action_penalty', -1.0))))
            rollout_output, noop_metrics = apply_noop_action_penalty(
                rollout_output,
                noop_action_penalty_coef=abs(float(opc.get('noop_action_penalty', 0.0))),
                success_only=bool(opc.get('webshop_repeat_success_only', False)))
            inv_metrics.update(noop_metrics)
            if 'is_nonadmissible_action' in rollout_output.non_tensor_batch:
                inv_metrics['episode/nonadmissible_action_ratio'] = float(np.mean(
                    rollout_output.non_tensor_batch['is_nonadmissible_action'].astype(np.float32)))
            rollout_output, len_metrics = apply_binary_length_penalty(
                rollout_output,
                max_steps=opc.get('length_penalty_threshold', 12),
                penalty=opc.get('length_penalty', -0.5))
            rollout_output.batch["token_level_rewards"] = rollout_output.batch["token_level_scores"]

            traj_uids = rollout_output.non_tensor_batch['traj_uid']
            ep_rewards_raw = rollout_output.non_tensor_batch.get('episode_rewards', None)
            ep_lengths_raw = rollout_output.non_tensor_batch.get('episode_lengths', None)

            skill_rollout_rewards_i = None
            skill_rollout_inv_ratios_i = None
            if ep_rewards_raw is not None:
                first_seen = {}
                for i in range(len(traj_uids)):
                    uid = traj_uids[i]
                    if uid not in first_seen:
                        first_seen[uid] = {'reward': float(ep_rewards_raw[i]),
                                           'length': float(ep_lengths_raw[i]) if ep_lengths_raw is not None else 0}

                inv_sums = defaultdict(float)
                inv_counts = defaultdict(float)
                action_valids_raw = rollout_output.non_tensor_batch.get('is_action_valid', None)
                if action_valids_raw is not None:
                    for i in range(len(traj_uids)):
                        valid_frac = float(np.asarray(action_valids_raw[i], dtype=np.float32).mean())
                        inv_sums[traj_uids[i]] += 1.0 - valid_frac
                        inv_counts[traj_uids[i]] += 1.0

                len_penalty = float(opc.get('length_penalty', -0.5))
                len_threshold = float(opc.get('length_penalty_threshold', 12))

                ordered_uids = sorted(first_seen.keys(), key=lambda u: next(i for i, t in enumerate(traj_uids) if t == u))
                traj_rewards = []
                for uid in ordered_uids:
                    info = first_seen[uid]
                    reward = info['reward']
                    if info['reward'] > 0 and info['length'] > len_threshold:
                        reward += len_penalty
                    traj_rewards.append(reward)
                traj_rewards = np.array(traj_rewards, dtype=np.float32)
                traj_inv_ratios = np.array(
                    [inv_sums[u] / inv_counts[u] if inv_counts.get(u) else 0.0 for u in ordered_uids],
                    dtype=np.float32)

                wins = np.array([first_seen[u]['reward'] > 0 for u in ordered_uids], dtype=bool)
                n_skill_rows = len(skill_labels_i) if skill_labels_i is not None else 0
                group_stat = {
                    'all_fail': float(not wins.any()),
                    'all_pass': float(wins.all()),
                }
                noskill_wins = wins[n_skill_rows:]
                if noskill_wins.size:
                    group_stat['noskill_all_fail'] = float(not noskill_wins.any())
                    group_stat['noskill_all_pass'] = float(noskill_wins.all())
                group_outcome_stats.append(group_stat)

                if self.train_skill_generator and skill_labels_i is not None:
                    skill_count = len(skill_labels_i)
                    skill_rollout_rewards_i = traj_rewards[:skill_count]
                    skill_rollout_inv_ratios_i = traj_inv_ratios[:skill_count]
                    per_game = defaultdict(list)
                    for label, reward in zip(skill_labels_i, skill_rollout_rewards_i):
                        all_quality_rewards[str(label)].append(float(reward))
                        all_quality_wins[str(label)].append(float(reward > 0))
                        per_game[str(label)].append(float(reward))
                    if len(traj_rewards) > skill_count:
                        for reward in traj_rewards[skill_count:]:
                            all_quality_rewards["none"].append(float(reward))
                            all_quality_wins["none"].append(float(reward > 0))
                            per_game["none"].append(float(reward))
                    game_record["actor"] = {
                        label: float(np.mean(vals)) for label, vals in per_game.items()}
                    per_game_quality_means.append(game_record["actor"])
                    per_game_quality_rewards.append({
                        label: list(vals) for label, vals in per_game.items()})

            if self.train_skill_generator and skill_gen_output is not None:
                gen_labels = prep.get('gen_skill_labels', skill_labels_i)
                gen_rewards = prep.get('gen_skill_rewards', skill_rollout_rewards_i)
                gen_valids = prep.get('gen_skill_parse_valids', skill_parse_valids_i)
                gen_inv_ratios = prep.get('gen_skill_inv_ratios', skill_rollout_inv_ratios_i)
                if (gen_inv_ratios is not None and gen_labels is not None
                        and len(gen_inv_ratios) < len(gen_labels)):
                    gen_inv_ratios = None
                generator_rewards_i = self._queue_skill_generator_update(
                    skill_gen_output,
                    gen_rewards,
                    gen_valids,
                    gen_labels,
                    timing_raw,
                    metrics,
                    skill_invalid_ratios=gen_inv_ratios,
                )
                if generator_rewards_i is not None and gen_labels is not None:
                    per_gen = defaultdict(list)
                    for label, reward in zip(gen_labels, generator_rewards_i):
                        all_generator_rewards[str(label)].append(float(reward))
                        per_gen[str(label)].append(float(reward))
                    game_record["generator"] = {
                        label: float(np.mean(vals)) for label, vals in per_gen.items()}
                    for label, vals in per_gen.items():
                        gen_zero_var_stats[label].append(
                            float(len(vals) > 1 and float(np.std(vals)) == 0.0))

            if game_record:
                game_record["step"] = int(self.global_steps)
                game_record["game_idx"] = int(game_idx)
                game_record["question"] = str(problem)
                per_game_records.append(game_record)

            all_rollout_outputs.append(rollout_output)
            all_reward_extra_infos.append(reward_extra_infos_dict)

        all_ep_rewards = []
        for ro in all_rollout_outputs:
            ep_r = ro.non_tensor_batch.get('episode_rewards', None)
            if ep_r is not None:
                traj_uids_g = ro.non_tensor_batch['traj_uid']
                seen = set()
                for i in range(len(traj_uids_g)):
                    if traj_uids_g[i] not in seen:
                        seen.add(traj_uids_g[i])
                        all_ep_rewards.append(float(ep_r[i]))
        if all_ep_rewards:
            metrics["onpolicy_skill/reward_mean"] = float(np.mean(all_ep_rewards))
            metrics["onpolicy_skill/reward_std"] = float(np.std(all_ep_rewards))
            metrics["onpolicy_skill/num_games"] = float(num_games)
        if group_outcome_stats:
            for key in ("all_fail", "all_pass", "noskill_all_fail", "noskill_all_pass"):
                vals = [g[key] for g in group_outcome_stats if key in g]
                if vals:
                    metrics[f"onpolicy_skill/group/{key}_frac"] = float(np.mean(vals))
        for label, rewards in all_quality_rewards.items():
            rewards_arr = np.asarray(rewards, dtype=np.float32)
            wins_arr = np.asarray(all_quality_wins[label], dtype=np.float32)
            metrics[f"onpolicy_skill/quality/{label}_reward_mean"] = float(rewards_arr.mean())
            metrics[f"onpolicy_skill/quality/{label}_reward_std"] = float(rewards_arr.std())
            metrics[f"onpolicy_skill/quality/{label}_win_rate"] = float(wins_arr.mean())
            metrics[f"onpolicy_skill/quality/{label}_count"] = float(len(rewards))
        none_pass_rates = []
        for g in per_game_quality_rewards:
            none_rewards = g.get("none", [])
            none_pass_rates.append(
                float(np.mean([float(r > 0) for r in none_rewards])) if none_rewards else None)

        mixed_idx = [i for i, pr in enumerate(none_pass_rates) if pr is not None and 0.0 < pr < 1.0]
        metrics["onpolicy_skill/contrast/n_games"] = float(len(mixed_idx))
        for hi, lo in (("good", "none"), ("none", "lagged"), ("good", "lagged")):
            diffs = np.asarray(
                [per_game_quality_means[i][hi] - per_game_quality_means[i][lo]
                 for i in mixed_idx
                 if hi in per_game_quality_means[i] and lo in per_game_quality_means[i]],
                dtype=np.float32)
            if diffs.size == 0:
                continue
            metrics[f"onpolicy_skill/contrast/{hi}_minus_{lo}_mean"] = float(diffs.mean())
            metrics[f"onpolicy_skill/contrast/{hi}_minus_{lo}_std"] = float(diffs.std())
            metrics[f"onpolicy_skill/contrast/{hi}_minus_{lo}_count"] = float(diffs.size)
            metrics[f"onpolicy_skill/contrast/{hi}_beats_{lo}_frac"] = float((diffs > 0).mean())
            metrics[f"onpolicy_skill/contrast/{hi}_ties_{lo}_frac"] = float((diffs == 0).mean())
        tier_of = []
        for pass_rate in none_pass_rates:
            if pass_rate is None:
                tier_of.append(None)
            elif pass_rate == 0.0:
                tier_of.append("hard")
            elif pass_rate <= 0.5:
                tier_of.append("medium")
            else:
                tier_of.append("easy")
        n_tiered = sum(1 for t in tier_of if t is not None)
        if n_tiered:
            metrics["onpolicy_skill/probe/hard_frac"] = float(
                sum(1 for t in tier_of if t == "hard") / n_tiered)
        for tier in ("hard", "medium", "easy"):
            idx = [i for i, t in enumerate(tier_of) if t == tier]
            metrics[f"onpolicy_skill/probe/{tier}_count"] = float(len(idx))
            if not idx:
                continue
            for label in ("good", "lagged"):
                any_win = [
                    float(any(r > 0 for r in per_game_quality_rewards[i][label]))
                    for i in idx if label in per_game_quality_rewards[i]
                ]
                if any_win:
                    frac = float(np.mean(any_win))
                    metrics[f"onpolicy_skill/probe/{tier}_{label}_any_win_frac"] = frac
                    if tier == "hard" and label == "good":
                        metrics["onpolicy_skill/probe/rescue_frac"] = frac
            diffs = np.asarray(
                [per_game_quality_means[i]["good"] - per_game_quality_means[i]["none"]
                 for i in idx
                 if "good" in per_game_quality_means[i] and "none" in per_game_quality_means[i]],
                dtype=np.float32)
            if diffs.size:
                metrics[f"onpolicy_skill/probe/{tier}_good_minus_none_mean"] = float(diffs.mean())
                metrics[f"onpolicy_skill/probe/{tier}_good_beats_none_frac"] = float((diffs > 0).mean())
        if gate_enabled:
            fired = gate_stats['fired']
            games_seen = max(gate_stats['games'], 1)
            metrics["onpolicy_skill/gate/fire_frac"] = float(fired) / games_seen
            metrics["onpolicy_skill/gate/fire_count"] = float(fired)
            if fired:
                rescued_frac = float(gate_stats['rescued']) / fired
                metrics["onpolicy_skill/gate/rescued_frac"] = rescued_frac
                metrics["onpolicy_skill/gate/still_dead_frac"] = 1.0 - rescued_frac
                metrics["onpolicy_skill/gate/skill_wins_mean"] = float(np.mean(gate_stats['skill_wins']))
        if actor_keep_good or actor_keep_lagged:
            games_sub = max(subsample_stats['games'], 1)
            metrics["onpolicy_skill/subsample/dropped_per_game"] = \
                float(subsample_stats['dropped']) / games_sub
            metrics["onpolicy_skill/subsample/games"] = float(subsample_stats['games'])
            metrics["onpolicy_skill/subsample/skipped_games"] = float(subsample_stats['skipped'])
            for _branch in ('noskill_all_pass', 'noskill_all_fail', 'mixed'):
                metrics[f"onpolicy_skill/inject/{_branch}_frac"] = \
                    float(subsample_stats[_branch]) / games_sub
        for label, rewards in all_generator_rewards.items():
            rewards_arr = np.asarray(rewards, dtype=np.float32)
            metrics[f"onpolicy_skill/generator/{label}_reward_mean"] = float(rewards_arr.mean())
            metrics[f"onpolicy_skill/generator/{label}_reward_std"] = float(rewards_arr.std())
            metrics[f"onpolicy_skill/generator/{label}_count"] = float(len(rewards))
        for label, flags in gen_zero_var_stats.items():
            metrics[f"onpolicy_skill/generator/{label}_zero_var_frac"] = \
                float(np.mean(flags)) if flags else 0.0
        self._dump_per_game_rewards(per_game_records)
        metrics.update(inv_metrics)
        metrics.update(len_metrics)

        if str(self.config.env.get('env_name', '')).lower() == 'webshop':
            metrics.update(_webshop_repeat_metrics(
                rollout_all, success_only=bool(opc.get('webshop_repeat_success_only', False))))

        all_valid_flags = np.concatenate([
            ro.non_tensor_batch['is_action_valid'].astype(np.float32)
            for ro in all_rollout_outputs
        ])
        agg_valid_ratio = float(np.mean(all_valid_flags))

        label_valid = defaultdict(list)
        for ro in all_rollout_outputs:
            flags = ro.non_tensor_batch['is_action_valid'].astype(np.float32)
            extras = ro.non_tensor_batch.get('extra_info', None)
            if extras is None:
                continue
            for i in range(min(len(flags), len(extras))):
                extra = extras[i]
                if isinstance(extra, str):
                    try:
                        extra = json.loads(extra)
                    except (ValueError, json.JSONDecodeError):
                        extra = {}
                if not isinstance(extra, dict):
                    extra = {}
                label = str(extra.get('intervention_quality_label', 'none')).lower()
                label_valid[label].append(float(flags[i]))
        for label, flags in label_valid.items():
            metrics[f"episode/valid_action_ratio_{label}"] = float(np.mean(flags))
            metrics[f"episode/valid_action_count_{label}"] = float(len(flags))
        metrics['episode/valid_action_ratio'] = agg_valid_ratio

        all_ntb_keys = set()
        for ro in all_rollout_outputs:
            all_ntb_keys.update(ro.non_tensor_batch.keys())
        for ro in all_rollout_outputs:
            n = len(ro)
            for key in all_ntb_keys:
                if key not in ro.non_tensor_batch:
                    ro.non_tensor_batch[key] = np.array([None] * n, dtype=object)

        rollout_output = DataProto.concat(all_rollout_outputs)
        rollout_output.meta_info["global_token_num"] = torch.sum(
            rollout_output.batch["attention_mask"], dim=-1).tolist()

        reward_extra_infos_dict = None
        for rei in all_reward_extra_infos:
            if rei:
                reward_extra_infos_dict = rei

        conditional_mode = self._conditional_guide_internalization_enabled()
        double_score_mode = False
        rollout_output = self._unlocked_batch(rollout_output)
        logprob_batch = self._plain_prompt_batch(rollout_output)
        skill_side_batch = None
        plain_side_batch = None
        with _timer("old_log_prob", timing_raw):
            old_log_prob = self.actor_rollout_wg.compute_log_prob(logprob_batch)
            entropys = old_log_prob.batch["entropys"]
            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode

            if conditional_mode:
                plain_side_batch = self._unlocked_batch(logprob_batch)
                plain_side_batch.batch["old_log_probs"] = old_log_prob.batch["old_log_probs"]
                plain_side_batch.batch["entropys"] = entropys
                skill_logprob_batch = self._unlocked_batch(rollout_output)
                skill_old_log_prob = self.actor_rollout_wg.compute_log_prob(skill_logprob_batch)
                skill_side_batch = self._unlocked_batch(skill_logprob_batch)
                skill_side_batch.batch["old_log_probs"] = skill_old_log_prob.batch["old_log_probs"]
                skill_side_batch.batch["entropys"] = skill_old_log_prob.batch["entropys"]
                entropy_loss = agg_loss(
                    loss_mat=entropys,
                    loss_mask=rollout_output.batch["response_mask"],
                    loss_agg_mode=loss_agg_mode,
                )
                metrics["actor/entropy_loss_plain_side"] = entropy_loss.detach().item()
                old_log_prob.batch.pop("entropys")
                rollout_output = rollout_output.union(old_log_prob)
            else:
                entropy_loss = agg_loss(
                    loss_mat=entropys,
                    loss_mask=rollout_output.batch["response_mask"],
                    loss_agg_mode=loss_agg_mode,
                )
                metrics["actor/entropy_loss"] = entropy_loss.detach().item()
                old_log_prob.batch.pop("entropys")
                rollout_output = rollout_output.union(old_log_prob)

        if self.use_reference_policy:
            ref_batch = self._plain_prompt_batch(rollout_output)
            with _timer("ref", timing_raw):
                if not self.ref_in_actor:
                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(ref_batch)
                else:
                    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(ref_batch)
                rollout_output = rollout_output.union(ref_log_prob)

                if conditional_mode:
                    plain_side_batch.batch["ref_log_prob"] = ref_log_prob.batch["ref_log_prob"]
                    skill_ref_batch = self._unlocked_batch(skill_side_batch)
                    if not self.ref_in_actor:
                        skill_ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(skill_ref_batch)
                    else:
                        skill_ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(skill_ref_batch)
                    skill_side_batch.batch["ref_log_prob"] = skill_ref_log_prob.batch["ref_log_prob"]

        rollout_output = self._attach_skill_follow_kl_distillation(rollout_output, timing_raw, metrics)
        rollout_output = self._attach_skill_label_ids(rollout_output)

        with _timer("adv", timing_raw):
            norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
            rollout_output = compute_advantage(
                rollout_output,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                num_repeat=self.config.env.rollout.n,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                compute_mean_std_cross_steps=True,
                use_pf_ppo=self.config.algorithm.use_pf_ppo,
                pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                gigpo_mode=self.config.algorithm.gigpo.mode,
                gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
            )
            rollout_output = self._mask_skill_row_negative_advantage(rollout_output, metrics)

            if conditional_mode:
                selected = self._select_rows_by_advantage_sign(
                    skill_side_batch, plain_side_batch, rollout_output.batch["advantages"])
                for key in self._CONDITIONAL_ROW_SELECT_KEYS:
                    if key in selected.batch:
                        rollout_output.batch[key] = selected.batch[key]
                mixed_entropy_loss = agg_loss(
                    loss_mat=rollout_output.batch["entropys"],
                    loss_mask=rollout_output.batch["response_mask"],
                    loss_agg_mode=self.config.actor_rollout_ref.actor.loss_agg_mode,
                )
                metrics["actor/entropy_loss"] = mixed_entropy_loss.detach().item()
                rollout_output.batch.pop("entropys")
                row_use_skill = (rollout_output.batch["advantages"][:, 0] < 0)
                metrics["onpolicy_skill/conditional_internalization/skill_row_frac"] = float(
                    row_use_skill.float().mean().item())
                label_ids = rollout_output.batch.get("skill_label_id", None)
                if label_ids is not None:
                    is_skill_row = ((label_ids == self._SKILL_LABEL_IDS['good']) |
                                    (label_ids == self._SKILL_LABEL_IDS['lagged']))
                    if is_skill_row.any():
                        metrics["onpolicy_skill/conditional_internalization/skill_side_frac_of_skill_rows"] = float(
                            row_use_skill[is_skill_row].float().mean().item())

                double_score_mode = self._double_score_positive_skill_rows_enabled()
                if double_score_mode:
                    dbl_mask = (
                        is_skill_row & (rollout_output.batch["advantages"][:, 0] >= 0)
                        if label_ids is not None
                        else torch.zeros(len(rollout_output), dtype=torch.bool,
                                          device=rollout_output.batch["advantages"].device)
                    )
                    rollout_output.batch["dbl_mask"] = dbl_mask
                    rollout_output.batch["dbl_input_ids"] = skill_side_batch.batch["input_ids"]
                    rollout_output.batch["dbl_attention_mask"] = skill_side_batch.batch["attention_mask"]
                    rollout_output.batch["dbl_position_ids"] = skill_side_batch.batch["position_ids"]
                    rollout_output.batch["dbl_old_log_probs"] = skill_side_batch.batch["old_log_probs"]
                    if "ref_log_prob" in skill_side_batch.batch.keys():
                        rollout_output.batch["dbl_ref_log_prob"] = skill_side_batch.batch["ref_log_prob"]
                    metrics["onpolicy_skill/double_score/positive_skill_row_frac"] = float(
                        dbl_mask.float().mean().item())
                    if label_ids is not None and is_skill_row.any():
                        metrics["onpolicy_skill/double_score/positive_frac_of_skill_rows"] = float(
                            dbl_mask[is_skill_row].float().mean().item())

        if self.config.trainer.critic_warmup <= self.global_steps:
            with _timer("update_actor", timing_raw):
                update_batch = (self._unlocked_batch(rollout_output) if conditional_mode
                                else self._plain_prompt_batch(rollout_output))
                update_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
                update_batch.meta_info["global_token_num"] = torch.sum(
                    update_batch.batch["attention_mask"], dim=-1).tolist()
                update_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                update_batch.meta_info["double_score_positive_skill_rows"] = double_score_mode if conditional_mode else False
                update_batch.meta_info["double_score_dbl_weight"] = float(
                    self.config.env.get('sppo', {}).get('double_score_dbl_weight', 0.5))

                skill_gen_batch = None
                if self.train_skill_generator and hasattr(self, '_skill_generator_prepared_batch') and self._skill_generator_prepared_batch is not None:
                    skill_gen_batch = self._skill_generator_prepared_batch
                    self._skill_generator_prepared_batch = None

                actor_update_size = len(update_batch)
                skill_update_size = len(skill_gen_batch) if skill_gen_batch is not None else 0
                print(
                    f"[onpolicy_skill] step={self.global_steps} update_actor start: "
                    f"actor_batch={actor_update_size}, skill_generator_batch={skill_update_size}",
                    flush=True,
                )
                if skill_gen_batch is not None:
                    actor_output = self.actor_rollout_wg.update_actor(update_batch)
                    print(f"[onpolicy_skill] step={self.global_steps} actor update finished", flush=True)
                    skill_output = self.skill_generator_wg.update_actor(skill_gen_batch)
                    print(f"[onpolicy_skill] step={self.global_steps} skill generator update finished", flush=True)
                    skill_metrics = _prefix_metrics(reduce_metrics(skill_output.meta_info["metrics"]), "skill_generator")
                    for key, value in skill_metrics.items():
                        metric_name = key.split("/", 1)[1] if "/" in key else key
                        metrics[f"skill_generator/pre_update_{metric_name}"] = value
                    metrics.update(skill_metrics)
                    self._log_skill_generator_post_update_metrics(skill_gen_batch, timing_raw, metrics)
                else:
                    actor_output = self.actor_rollout_wg.update_actor(update_batch)
                    print(f"[onpolicy_skill] step={self.global_steps} actor update finished", flush=True)

            actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
            metrics.update(actor_output_metrics)

        return rollout_output, reward_extra_infos_dict

    def _mask_skill_row_negative_advantage(self, batch: DataProto, metrics) -> DataProto:
        if not bool(self.config.env.onpolicy_skill.get('skill_positive_advantage_only', False)):
            return batch
        if 'advantages' not in batch.batch or 'skill_label_id' not in batch.batch:
            return batch
        label_ids = batch.batch['skill_label_id']
        is_skill_row = ((label_ids == self._SKILL_LABEL_IDS['good']) |
                        (label_ids == self._SKILL_LABEL_IDS['lagged']))
        advantages = batch.batch['advantages']
        mask = is_skill_row.unsqueeze(-1) & (advantages < 0)
        batch.batch['advantages'] = torch.where(mask, torch.zeros_like(advantages), advantages)

        n_skill = int(is_skill_row.sum().item())
        n_masked = int(mask.any(dim=-1).sum().item())
        metrics['onpolicy_skill/adv/skill_rows'] = float(n_skill)
        metrics['onpolicy_skill/adv/skill_row_masked_frac'] = float(n_masked / n_skill) if n_skill else 0.0
        return batch

    def _build_onpolicy_rollout_batch(self, gen_batch, skills, rollouts_per_skill=4, skill_labels=None, skill_parse_valids=None, noskill_override=None):
        import copy
        if skill_labels is None:
            n_skills = len(skills)
            total = (n_skills + 1) * rollouts_per_skill
            quality_labels = (["good"] * rollouts_per_skill + ["medium"] * rollouts_per_skill +
                              ["lagged"] * rollouts_per_skill + ["none"] * rollouts_per_skill)
            rollout_skills = [skills[i // rollouts_per_skill] if i // rollouts_per_skill < n_skills else "" for i in range(total)]
            parse_valids = [True] * total
        else:
            n_skills = len(skills)
            if noskill_override is not None:
                noskill_rollouts = int(noskill_override)
            else:
                noskill_rollouts = int(self.config.env.onpolicy_skill.get('noskill_rollouts', n_skills))
            quality_labels = list(skill_labels) + ["none"] * noskill_rollouts
            parse_valids = list(skill_parse_valids) + [True] * noskill_rollouts
            rollout_skills = [skills[i] if bool(skill_parse_valids[i]) else "" for i in range(n_skills)] + [""] * noskill_rollouts
            total = len(quality_labels)

        repeated_batch = {}
        for k, v in gen_batch.batch.items():
            repeated_batch[k] = v[0:1].repeat(total, *([1] * (v.dim() - 1)))

        repeated_non_tensor = {}
        for k, v in gen_batch.non_tensor_batch.items():
            if k == 'extra_info':
                new_infos = []
                base = v[0]
                if isinstance(base, str):
                    import json as _json
                    try:
                        base = _json.loads(base)
                    except (ValueError, _json.JSONDecodeError):
                        base = {}
                for i in range(total):
                    info = copy.deepcopy(base)
                    info['intervention_skill'] = rollout_skills[i]
                    info['intervention_quality_label'] = quality_labels[i]
                    info['intervention_skill_parse_valid'] = bool(parse_valids[i])
                    new_infos.append(info)
                repeated_non_tensor[k] = np.array(new_infos, dtype=object)
            else:
                repeated_non_tensor[k] = np.tile(v[0:1], total) if v.ndim == 1 else np.repeat(v[0:1], total, axis=0)

        from verl import DataProto
        result = DataProto.from_dict(tensors=repeated_batch, non_tensors=repeated_non_tensor)
        result.meta_info = gen_batch.meta_info.copy() if gen_batch.meta_info else {}
        return result

    def _sppo_diagnostic_log(self, gen_batch, rollout_output, metrics):
        """Log diagnostic info per step to a JSONL file for analyzing training collapse."""
        import json
        from collections import defaultdict

        log_dir = os.path.join(self.config.trainer.default_local_dir, "diagnostic_logs")
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, "sppo_diagnostics.jsonl")

        extra_infos = gen_batch.non_tensor_batch.get('extra_info', None)
        quality_labels = None
        if extra_infos is not None:
            quality_labels = []
            for extra in extra_infos:
                if isinstance(extra, str):
                    import json as _json
                    try:
                        extra = _json.loads(extra)
                    except (ValueError, _json.JSONDecodeError):
                        extra = {}
                quality_labels.append(str(extra.get('intervention_quality_label', 'unknown')))

        episode_rewards = rollout_output.non_tensor_batch.get('episode_rewards', None)
        traj_uids = rollout_output.non_tensor_batch.get('traj_uid', None)
        uids_rollout = rollout_output.non_tensor_batch.get('uid', None)

        traj_order = []
        if episode_rewards is not None and traj_uids is not None:
            seen = {}
            for i in range(len(traj_uids)):
                tuid = str(traj_uids[i])
                if tuid not in seen:
                    seen[tuid] = len(traj_order)
                    traj_order.append((tuid, float(episode_rewards[i])))

        quality_reward_map = defaultdict(list)
        if quality_labels is not None:
            for j, (tuid, reward) in enumerate(traj_order):
                ql = quality_labels[j] if j < len(quality_labels) else 'unknown'
                quality_reward_map[ql].append(reward)

        quality_stats = {}
        for ql, rewards in quality_reward_map.items():
            if rewards:
                r_arr = np.array(rewards)
                quality_stats[ql] = {
                    'count': len(rewards),
                    'mean': float(r_arr.mean()),
                    'std': float(r_arr.std()),
                    'win_rate': float((r_arr > 0).mean()),
                }

        group_rewards = defaultdict(list)
        seen_traj_for_group = set()
        if uids_rollout is not None and episode_rewards is not None and traj_uids is not None:
            for i in range(len(uids_rollout)):
                tuid = str(traj_uids[i])
                if tuid not in seen_traj_for_group:
                    seen_traj_for_group.add(tuid)
                    group_rewards[str(uids_rollout[i])].append(float(episode_rewards[i]))

        group_stds = [float(np.std(v)) for v in group_rewards.values() if len(v) > 1]
        group_means = [float(np.mean(v)) for v in group_rewards.values() if len(v) > 1]

        ratio_stats = {}
        if 'old_log_probs' in rollout_output.batch and 'advantages' in rollout_output.batch:
            response_mask = rollout_output.batch['response_mask']
            advantages = rollout_output.batch['advantages']
            adv_valid = advantages[response_mask.bool()]
            if adv_valid.numel() > 0:
                ratio_stats['advantage_mean'] = float(adv_valid.mean().item())
                ratio_stats['advantage_std'] = float(adv_valid.std().item())
                ratio_stats['advantage_max'] = float(adv_valid.max().item())
                ratio_stats['advantage_min'] = float(adv_valid.min().item())

        logprob_gap_stats = {}
        if 'old_log_probs' in rollout_output.batch and 'ref_log_prob' in rollout_output.batch:
            old_lp = rollout_output.batch['old_log_probs']
            ref_lp = rollout_output.batch['ref_log_prob']
            response_mask = rollout_output.batch['response_mask']
            kl_from_ref = (old_lp - ref_lp)
            kl_valid = kl_from_ref[response_mask.bool()]
            if kl_valid.numel() > 0:
                logprob_gap_stats['kl_from_ref_mean'] = float(kl_valid.mean().item())
                logprob_gap_stats['kl_from_ref_std'] = float(kl_valid.std().item())
                logprob_gap_stats['old_logprob_mean'] = float(old_lp[response_mask.bool()].mean().item())

        entry = {
            'global_step': self.global_steps,
            'quality_reward_stats': quality_stats,
            'group_reward_std_mean': float(np.mean(group_stds)) if group_stds else 0.0,
            'group_reward_std_min': float(np.min(group_stds)) if group_stds else 0.0,
            'group_reward_std_max': float(np.max(group_stds)) if group_stds else 0.0,
            'group_reward_mean_mean': float(np.mean(group_means)) if group_means else 0.0,
            'ratio_and_advantage_stats': ratio_stats,
            'logprob_gap_stats': logprob_gap_stats,
        }

        for key in ['actor/pg_clipfrac', 'actor/pg_clipfrac_lower', 'actor/ppo_kl', 'actor/pg_loss',
                    'actor/ratio_mean', 'actor/ratio_std', 'actor/ratio_max', 'actor/ratio_min',
                    'actor/ratio_gt2_frac', 'actor/ratio_lt05_frac']:
            if key in metrics:
                entry[key] = metrics[key]

        with open(log_file, 'a') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def _ours_step(self, gen_batch, timing_raw, metrics):
        internalize_cfg = self.config.env.get('internalize', {})
        jsd_lambda = internalize_cfg.get('jsd_lambda', 1.0)
        jsd_top_k = internalize_cfg.get('jsd_top_k', 64)
        jsd_temperature = internalize_cfg.get('jsd_temperature', 1.0)
        ours_cfg = self.config.env.get('ours', {})
        warmup_steps = ours_cfg.get('warmup_steps', 10)
        rollout_n = self.config.actor_rollout_ref.rollout.n
        env_rollout_n = self.config.env.rollout.n

        with _timer("gen_plain", timing_raw):
            self.envs.set_mode(plain=True)
            plain_output = self.traj_collector.multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=self.actor_rollout_wg,
                envs=self.envs,
                is_train=True,
            )

        reset_info = self.envs.get_last_reset_info()

        rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
        if rollout_data_dir:
            plain_inputs = self.tokenizer.batch_decode(plain_output.batch["prompts"], skip_special_tokens=True)
            plain_outputs_text = self.tokenizer.batch_decode(plain_output.batch["responses"], skip_special_tokens=True)
            plain_scores = [float(x) for x in plain_output.non_tensor_batch['episode_rewards']]
            self._dump_generations(
                inputs=plain_inputs, outputs=plain_outputs_text, scores=plain_scores,
                reward_extra_infos_dict={}, dump_path=rollout_data_dir,
                traj_uids=plain_output.non_tensor_batch.get('traj_uid', None),
                uids=plain_output.non_tensor_batch.get('uid', None),
            )

        episode_rewards = plain_output.non_tensor_batch['episode_rewards']
        group_uids = plain_output.non_tensor_batch['uid']
        traj_uids = plain_output.non_tensor_batch['traj_uid']

        uid_to_task_idx = {}
        for uid in group_uids:
            if uid not in uid_to_task_idx:
                uid_to_task_idx[uid] = len(uid_to_task_idx)

        traj_reward = {}
        traj_to_task = {}
        for g_uid, t_uid, r in zip(group_uids, traj_uids, episode_rewards):
            traj_reward[t_uid] = float(r)
            traj_to_task[t_uid] = uid_to_task_idx[g_uid]

        task_rewards = defaultdict(list)
        for t_uid, r in traj_reward.items():
            task_rewards[traj_to_task[t_uid]].append(r)

        n_total_tasks = len(task_rewards)
        task_pass_rates = {}
        for tidx, rewards in task_rewards.items():
            task_pass_rates[tidx] = sum(1 for r in rewards if r > 0) / len(rewards)

        batch_pass_rate = np.mean(list(task_pass_rates.values())) if task_pass_rates else 0.0

        non_zero_pass_rates = [pr for pr in task_pass_rates.values() if pr > 0]
        non_zero_mean = float(np.mean(non_zero_pass_rates)) if non_zero_pass_rates else 0.0

        is_warmup = self.global_steps <= warmup_steps

        if non_zero_pass_rates:
            self._routing_window.append(non_zero_mean)

        if len(self._routing_window) > 0:
            self._routing_threshold = float(np.mean(list(self._routing_window)))
        else:
            self._routing_threshold = 0.5

        ema = self._routing_threshold
        hard_task_indices = {idx for idx, pr in task_pass_rates.items() if pr == 0}
        medium_task_indices = {idx for idx, pr in task_pass_rates.items() if 0 < pr <= ema}
        easy_task_indices = {idx for idx, pr in task_pass_rates.items() if pr > ema}

        if is_warmup and easy_task_indices:
            medium_task_indices = medium_task_indices | easy_task_indices
            easy_task_indices = set()

        if len(medium_task_indices) == 0 and len(easy_task_indices) == 0:
            print(f"[Ours] All tasks hard (pr=0), falling back to all-medium for GRPO signal")
            medium_task_indices = hard_task_indices
            hard_task_indices = set()

        n_hard = len(hard_task_indices)
        n_medium = len(medium_task_indices)
        n_easy = len(easy_task_indices)

        metrics['routing/hard_ratio'] = n_hard / n_total_tasks if n_total_tasks > 0 else 0.0
        metrics['routing/medium_ratio'] = n_medium / n_total_tasks if n_total_tasks > 0 else 0.0
        metrics['routing/easy_ratio'] = n_easy / n_total_tasks if n_total_tasks > 0 else 0.0
        metrics['routing/threshold'] = self._routing_threshold
        metrics['routing/batch_pass_rate'] = batch_pass_rate
        metrics['routing/non_zero_mean'] = non_zero_mean
        metrics['routing/window_len'] = float(len(self._routing_window))
        metrics['routing/is_warmup'] = float(is_warmup)

        group_size = len(next(iter(task_rewards.values()))) if task_rewards else 8
        sorted_prs = sorted(task_pass_rates.values(), reverse=True)
        pr_str = ", ".join(f"{int(pr * group_size)}/{group_size}" for pr in sorted_prs)

        print(f"[Ours] Step {self.global_steps}: hard={n_hard}, medium={n_medium}, easy={n_easy}, "
              f"threshold={self._routing_threshold:.4f} (window={len(self._routing_window)}/{self._routing_window_size}), "
              f"non_zero_mean={non_zero_mean:.4f}, batch_pr={batch_pass_rate:.4f}, warmup={is_warmup}")
        print(f"[Ours] Step {self.global_steps} pass_rates: [{pr_str}]")

        unique_traj_uids_p1, unique_idx_p1 = np.unique(plain_output.non_tensor_batch['traj_uid'], return_index=True)
        episode_rewards_p1 = plain_output.non_tensor_batch['episode_rewards'][unique_idx_p1]
        episode_lengths_p1 = plain_output.non_tensor_batch['episode_lengths'][unique_idx_p1]
        metrics['episode/reward/mean'] = float(episode_rewards_p1.mean())
        metrics['episode/reward/max'] = float(episode_rewards_p1.max())
        metrics['episode/reward/min'] = float(episode_rewards_p1.min())
        metrics['episode/length/mean'] = float(episode_lengths_p1.mean())
        metrics['episode/length/max'] = float(episode_lengths_p1.max())
        metrics['episode/length/min'] = float(episode_lengths_p1.min())
        for k, v in plain_output.non_tensor_batch.items():
            if "success_rate" in k:
                metrics[f'episode/{k}'] = float(v[0])

        step_task_indices = np.array([uid_to_task_idx[uid] for uid in group_uids])

        seen = set()
        uid_base = []
        for uid in group_uids:
            if uid not in seen:
                seen.add(uid)
                uid_base.append(uid)
        uid_base = np.array(uid_base, dtype=object)

        guided_r1_batch = None
        noskill_output = None
        phase2_needed = (n_hard > 0 or n_easy > 0)

        if phase2_needed:
            task_modes_base = []
            for tidx in range(n_total_tasks):
                if tidx in hard_task_indices:
                    task_modes_base.append('guided')
                elif tidx in easy_task_indices:
                    task_modes_base.append('noskill')
                else:
                    task_modes_base.append('plain')
            task_modes = [m for m in task_modes_base for _ in range(env_rollout_n)]

            with _timer("gen_phase2", timing_raw):
                self.envs.set_mode(plain=False)
                self.envs.set_per_task_mode(task_modes)
                phase2_output = self.traj_collector.multi_turn_loop(
                    gen_batch=gen_batch,
                    actor_rollout_wg=self.actor_rollout_wg,
                    envs=self.envs,
                    is_train=True,
                    reset_info=reset_info,
                    uid_base=uid_base,
                )
                self.envs.clear_per_task_mode()

            p2_group_uids = phase2_output.non_tensor_batch['uid']
            p2_traj_uids = phase2_output.non_tensor_batch['traj_uid']
            p2_rewards = phase2_output.non_tensor_batch['episode_rewards']

            p2_uid_to_task_idx = {}
            for uid in p2_group_uids:
                if uid not in p2_uid_to_task_idx:
                    p2_uid_to_task_idx[uid] = len(p2_uid_to_task_idx)

            p2_traj_reward = {}
            p2_traj_to_task = {}
            for g_uid, t_uid, r in zip(p2_group_uids, p2_traj_uids, p2_rewards):
                p2_traj_reward[t_uid] = float(r)
                p2_traj_to_task[t_uid] = p2_uid_to_task_idx[g_uid]

            if n_hard > 0:
                guided_r1_mask = np.array([
                    (p2_traj_to_task.get(t_uid, -1) in hard_task_indices) and (float(r) > 0)
                    for t_uid, r in zip(p2_traj_uids, p2_rewards)
                ])
                guided_r1_idxs = np.where(guided_r1_mask)[0]

                n_guided_total = sum(1 for t_uid in p2_traj_reward
                                     if p2_traj_to_task[t_uid] in hard_task_indices)
                n_guided_pass = sum(1 for t_uid, r in p2_traj_reward.items()
                                    if p2_traj_to_task[t_uid] in hard_task_indices and r > 0)
                n_guided_r1_steps = int(guided_r1_mask.sum())

                print(f"[Ours] Phase 2 (hard): guided_traj={n_guided_total}, "
                      f"R=1={n_guided_pass} (rate={n_guided_pass / n_guided_total if n_guided_total > 0 else 0.0:.3f}), "
                      f"jsd_token_count={n_guided_r1_steps}")

                if n_guided_pass > 0:
                    guided_r1_batch = phase2_output.select_idxs(guided_r1_idxs)
            if n_easy > 0:
                p2_step_task_indices = np.array([p2_uid_to_task_idx[uid] for uid in p2_group_uids])
                easy_mask_p2 = np.array([idx in easy_task_indices for idx in p2_step_task_indices])
                easy_idxs_p2 = np.where(easy_mask_p2)[0]
                noskill_output = phase2_output.select_idxs(easy_idxs_p2)
                noskill_output.non_tensor_batch['context_type'] = np.array(
                    ['no_skill'] * len(easy_idxs_p2), dtype=object)
                print(f"[Ours] Phase 2 (easy): noskill_output={len(noskill_output.batch['input_ids'])} samples")

            rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
            if rollout_data_dir:
                p2_step_task_indices_all = np.array([p2_uid_to_task_idx[uid] for uid in p2_group_uids])
                if n_hard > 0:
                    guided_mask_all = np.array([idx in hard_task_indices for idx in p2_step_task_indices_all])
                    guided_idxs_all = np.where(guided_mask_all)[0]
                    if len(guided_idxs_all) > 0:
                        guided_subset = phase2_output.select_idxs(guided_idxs_all)
                        guided_dump_path = os.path.join(rollout_data_dir, "guided")
                        guided_inputs = self.tokenizer.batch_decode(guided_subset.batch["prompts"], skip_special_tokens=True)
                        guided_outputs_text = self.tokenizer.batch_decode(guided_subset.batch["responses"], skip_special_tokens=True)
                        guided_scores = [float(x) for x in guided_subset.non_tensor_batch['episode_rewards']]
                        self._dump_generations(
                            inputs=guided_inputs,
                            outputs=guided_outputs_text,
                            scores=guided_scores,
                            reward_extra_infos_dict={},
                            dump_path=guided_dump_path,
                            traj_uids=guided_subset.non_tensor_batch['traj_uid'],
                            uids=guided_subset.non_tensor_batch['uid'],
                            extra_meta={"tier": "hard"},
                        )
                if n_easy > 0 and noskill_output is not None:
                    noskill_dump_path = os.path.join(rollout_data_dir, "noskill")
                    noskill_inputs = self.tokenizer.batch_decode(noskill_output.batch["prompts"], skip_special_tokens=True)
                    noskill_outputs_text = self.tokenizer.batch_decode(noskill_output.batch["responses"], skip_special_tokens=True)
                    noskill_scores = [float(x) for x in noskill_output.non_tensor_batch['episode_rewards']]
                    self._dump_generations(
                        inputs=noskill_inputs,
                        outputs=noskill_outputs_text,
                        scores=noskill_scores,
                        reward_extra_infos_dict={},
                        dump_path=noskill_dump_path,
                        traj_uids=noskill_output.non_tensor_batch['traj_uid'],
                        uids=noskill_output.non_tensor_batch['uid'],
                        extra_meta={"tier": "easy"},
                    )

        self.envs.restore_mode()

        reward_extra_infos_dict = {}
        batch = None

        if n_easy > 0 and noskill_output is not None:
            easy_mask = np.array([idx in easy_task_indices for idx in step_task_indices])
            easy_idxs = np.where(easy_mask)[0]
            easy_skill_batch = plain_output.select_idxs(easy_idxs)

            extra_keys = set(noskill_output.batch.keys()) - set(easy_skill_batch.batch.keys())
            for k in extra_keys:
                del noskill_output.batch[k]

            merged_easy = DataProto.concat([easy_skill_batch, noskill_output])
            merged_easy = adjust_batch(self.config, merged_easy)
            merged_easy.batch["response_mask"] = compute_response_mask(merged_easy)

            with _timer("reward_easy", timing_raw):
                reward_tensor_easy, reward_extra_easy = compute_reward(merged_easy, self.reward_fn)
            merged_easy.batch["token_level_scores"] = reward_tensor_easy
            if reward_extra_easy:
                merged_easy.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_easy.items()})

            if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                merged_easy, _ = apply_invalid_action_penalty(
                    merged_easy,
                    invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                )

            if self.config.algorithm.use_kl_in_reward:
                merged_easy, _ = apply_kl_penalty(merged_easy, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
            else:
                merged_easy.batch["token_level_rewards"] = merged_easy.batch["token_level_scores"]

            contrastive_context_types = merged_easy.non_tensor_batch.get('context_type', None)
            norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
            utilize_cfg = self.config.env.get('utilize', {})
            contrastive_omega = utilize_cfg.get('omega', 1.0)
            adv2_clip = utilize_cfg.get('adv2_clip', 3.0)
            effective_rollout_n = rollout_n * 2
            if is_warmup:
                effective_omega = 0.0
                delta_baseline_value = None
            else:
                effective_omega = contrastive_omega
                delta_baseline_value = float(np.mean(list(self._delta_window))) if len(self._delta_window) > 0 else None
            merged_easy = compute_advantage(
                merged_easy,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                num_repeat=effective_rollout_n,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                use_pf_ppo=self.config.algorithm.use_pf_ppo,
                pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                gigpo_mode=self.config.algorithm.gigpo.mode,
                gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                contrastive_context_types=contrastive_context_types,
                contrastive_omega=effective_omega,
                ema_delta=delta_baseline_value,
                adv2_clip=adv2_clip,
            )

            phase1_mask = np.array([ct == 'top_k' for ct in merged_easy.non_tensor_batch['context_type']])
            phase1_idxs_easy = np.where(phase1_mask)[0]
            easy_batch = merged_easy.select_idxs(phase1_idxs_easy)
            easy_batch.meta_info = merged_easy.meta_info.copy()
            easy_batch.meta_info["global_token_num"] = torch.sum(easy_batch.batch["attention_mask"], dim=-1).tolist()

            world_size = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
            bs_easy = len(easy_batch)
            remainder = bs_easy % world_size
            if remainder != 0:
                to_add = world_size - remainder
                dup_indices = np.random.choice(bs_easy, to_add, replace=(to_add > bs_easy))
                dup_proto = easy_batch.select_idxs(dup_indices)
                dup_proto.batch["advantages"] = torch.zeros_like(dup_proto.batch["advantages"])
                dup_proto.batch["response_mask"] = torch.zeros_like(dup_proto.batch["response_mask"])
                if "loss_mask" in dup_proto.batch:
                    dup_proto.batch["loss_mask"] = torch.zeros_like(dup_proto.batch["loss_mask"])
                easy_batch = DataProto.concat([easy_batch, dup_proto])
                easy_batch.meta_info["global_token_num"] = torch.sum(easy_batch.batch["attention_mask"], dim=-1).tolist()

            if contrastive_context_types is not None:
                episode_rewards_arr = merged_easy.non_tensor_batch.get('episode_rewards', None)
                bs_merged = len(merged_easy.batch['token_level_scores'])
                traj_uids_merged = merged_easy.non_tensor_batch.get('traj_uid', None)
                seen_trajs = {}
                for i in range(bs_merged):
                    uid = traj_uids_merged[i] if traj_uids_merged is not None else i
                    if uid not in seen_trajs:
                        is_succ = float(episode_rewards_arr[i]) > 0 if episode_rewards_arr is not None else False
                        seen_trajs[uid] = (contrastive_context_types[i], is_succ)
                group_uids_merged = merged_easy.non_tensor_batch.get('uid', None)
                if group_uids_merged is not None:
                    task_skill_rewards = defaultdict(list)
                    task_noskill_rewards = defaultdict(list)
                    for i, uid in enumerate(traj_uids_merged):
                        if uid in seen_trajs:
                            ct, is_succ = seen_trajs[uid]
                            g_uid = group_uids_merged[i]
                            if ct == 'top_k':
                                task_skill_rewards[g_uid].append(float(is_succ))
                            elif ct == 'no_skill':
                                task_noskill_rewards[g_uid].append(float(is_succ))

                    task_deltas = []
                    for g_uid in task_skill_rewards:
                        skill_pr = np.mean(task_skill_rewards[g_uid])
                        noskill_pr = np.mean(task_noskill_rewards[g_uid]) if g_uid in task_noskill_rewards else 0.0
                        task_deltas.append(skill_pr - noskill_pr)

                    if task_deltas:
                        mean_delta = float(np.mean(task_deltas))
                        self._delta_window.append(mean_delta)

            with _timer("old_log_prob_easy", timing_raw):
                old_log_prob = self.actor_rollout_wg.compute_log_prob(easy_batch)
                entropys = old_log_prob.batch["entropys"]
                entropys_real = entropys[:bs_easy]
                response_masks_real = easy_batch.batch["response_mask"][:bs_easy]
                loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                entropy_loss = agg_loss(loss_mat=entropys_real, loss_mask=response_masks_real, loss_agg_mode=loss_agg_mode)
                metrics["actor/entropy_loss_easy"] = entropy_loss.detach().item()
                old_log_prob.batch.pop("entropys")
                easy_batch = easy_batch.union(old_log_prob)

            if self.use_reference_policy:
                with _timer("ref_easy", timing_raw):
                    if not self.ref_in_actor:
                        ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(easy_batch)
                    else:
                        ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(easy_batch)
                    easy_batch = easy_batch.union(ref_log_prob)

            if self.config.trainer.critic_warmup <= self.global_steps:
                with _timer("update_actor_easy", timing_raw):
                    easy_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                    easy_batch.meta_info["hdpo_mode"] = "grpo"
                    easy_output = self.actor_rollout_wg.update_actor(easy_batch)
                easy_output_metrics = reduce_metrics(easy_output.meta_info["metrics"])
                if "actor/grad_norm" in easy_output_metrics:
                    easy_output_metrics["actor/grad_norm_easy"] = easy_output_metrics.pop("actor/grad_norm")
                if "actor/pg_loss" in easy_output_metrics:
                    easy_output_metrics["actor/grpo_loss_easy"] = easy_output_metrics.pop("actor/pg_loss")
                if "actor/kl_loss" in easy_output_metrics:
                    easy_output_metrics["actor/kl_loss_easy"] = easy_output_metrics.pop("actor/kl_loss")
                metrics.update(easy_output_metrics)

            print(f"[Ours] Update 1 (easy/utilize): {bs_easy} samples")
            batch = easy_batch


        if n_medium > 0:
            medium_mask = np.array([idx in medium_task_indices for idx in step_task_indices])
            medium_idxs = np.where(medium_mask)[0]
            medium_batch = plain_output.select_idxs(medium_idxs)
            bs_medium_real = len(medium_batch)

            medium_batch = adjust_batch(self.config, medium_batch)
            is_padding = np.zeros(len(medium_batch), dtype=bool)
            is_padding[bs_medium_real:] = True
            medium_batch.non_tensor_batch['_is_padding'] = is_padding
            medium_batch.batch["response_mask"] = compute_response_mask(medium_batch)

            n_padding = int(is_padding.sum())
            if n_padding > 0:
                padding_indices = torch.tensor(np.where(is_padding)[0], dtype=torch.long)
                medium_batch.batch["response_mask"][padding_indices] = 0.0
                if "loss_mask" in medium_batch.batch:
                    medium_batch.batch["loss_mask"][padding_indices] = 0.0

            if self.config.trainer.balance_batch:
                self._balance_batch(medium_batch, metrics=metrics)

            medium_batch.meta_info["global_token_num"] = torch.sum(
                medium_batch.batch["attention_mask"], dim=-1).tolist()

            with _timer("reward_medium", timing_raw):
                reward_tensor_med, reward_extra_med = compute_reward(medium_batch, self.reward_fn)
            medium_batch.batch["token_level_scores"] = reward_tensor_med
            if reward_extra_med:
                medium_batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_med.items()})
            if not reward_extra_infos_dict:
                reward_extra_infos_dict = reward_extra_med

            if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                medium_batch, invalid_metrics = apply_invalid_action_penalty(
                    medium_batch,
                    invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef)
                padding_mask = medium_batch.non_tensor_batch['_is_padding']
                if 'valid_actions' in medium_batch.non_tensor_batch:
                    real_valid = medium_batch.non_tensor_batch['valid_actions'][~padding_mask]
                    invalid_metrics['episode/valid_action_ratio'] = float(np.mean(real_valid))
                metrics.update(invalid_metrics)

            if self.config.algorithm.use_kl_in_reward:
                medium_batch, kl_metrics = apply_kl_penalty(
                    medium_batch, kl_ctrl=self.kl_ctrl_in_reward,
                    kl_penalty=self.config.algorithm.kl_penalty)
                metrics.update(kl_metrics)
            else:
                medium_batch.batch["token_level_rewards"] = medium_batch.batch["token_level_scores"]

            with _timer("old_log_prob_medium", timing_raw):
                old_log_prob = self.actor_rollout_wg.compute_log_prob(medium_batch)
                entropys = old_log_prob.batch["entropys"]
                real_mask_bool = ~medium_batch.non_tensor_batch['_is_padding']
                real_indices = torch.tensor(np.where(real_mask_bool)[0], dtype=torch.long)
                entropys_real = entropys[real_indices]
                response_masks_real = medium_batch.batch["response_mask"][real_indices]
                loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                entropy_loss = agg_loss(loss_mat=entropys_real, loss_mask=response_masks_real, loss_agg_mode=loss_agg_mode)
                metrics["actor/entropy_loss_medium"] = entropy_loss.detach().item()
                old_log_prob.batch.pop("entropys")
                medium_batch = medium_batch.union(old_log_prob)

            if self.use_reference_policy:
                with _timer("ref_medium", timing_raw):
                    if not self.ref_in_actor:
                        ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(medium_batch)
                    else:
                        ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(medium_batch)
                    medium_batch = medium_batch.union(ref_log_prob)

            with _timer("adv_medium", timing_raw):
                norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                medium_batch = compute_advantage(
                    medium_batch,
                    adv_estimator=self.config.algorithm.adv_estimator,
                    gamma=self.config.algorithm.gamma,
                    lam=self.config.algorithm.lam,
                    num_repeat=rollout_n,
                    norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                    multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                    use_pf_ppo=self.config.algorithm.use_pf_ppo,
                    pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                    pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                    step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                    gigpo_mode=self.config.algorithm.gigpo.mode,
                    gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                    gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                )

            padding_mask = medium_batch.non_tensor_batch.get('_is_padding', np.zeros(len(medium_batch), dtype=bool))
            n_padding = int(padding_mask.sum())
            if n_padding > 0:
                padding_indices = torch.tensor(np.where(padding_mask)[0], dtype=torch.long)
                medium_batch.batch["advantages"][padding_indices] = 0.0

            if self.config.trainer.critic_warmup <= self.global_steps:
                with _timer("update_actor_medium", timing_raw):
                    medium_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
                    medium_batch.meta_info["global_token_num"] = torch.sum(
                        medium_batch.batch["attention_mask"], dim=-1).tolist()
                    medium_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                    medium_batch.meta_info["hdpo_mode"] = "grpo"
                    medium_output = self.actor_rollout_wg.update_actor(medium_batch)
                medium_output_metrics = reduce_metrics(medium_output.meta_info["metrics"])
                if "actor/grad_norm" in medium_output_metrics:
                    medium_output_metrics["actor/grad_norm_medium"] = medium_output_metrics.pop("actor/grad_norm")
                if "actor/pg_loss" in medium_output_metrics:
                    medium_output_metrics["actor/grpo_loss_medium"] = medium_output_metrics.pop("actor/pg_loss")
                if "actor/kl_loss" in medium_output_metrics:
                    medium_output_metrics["actor/kl_loss_medium"] = medium_output_metrics.pop("actor/kl_loss")
                metrics.update(medium_output_metrics)

            print(f"[Ours] Update 2 (medium/grpo): {bs_medium_real} real + {n_padding} padding samples")
            batch = medium_batch

        if n_hard > 0:
            hard_mask = np.array([idx in hard_task_indices for idx in step_task_indices])
            hard_idxs = np.where(hard_mask)[0]
            hard_batch = plain_output.select_idxs(hard_idxs)
            bs_hard_real = len(hard_batch)

            hard_batch = adjust_batch(self.config, hard_batch)
            is_padding_hard = np.zeros(len(hard_batch), dtype=bool)
            is_padding_hard[bs_hard_real:] = True
            hard_batch.non_tensor_batch['_is_padding'] = is_padding_hard
            hard_batch.batch["response_mask"] = compute_response_mask(hard_batch)

            n_padding_hard = int(is_padding_hard.sum())
            if n_padding_hard > 0:
                padding_indices_hard = torch.tensor(np.where(is_padding_hard)[0], dtype=torch.long)
                hard_batch.batch["response_mask"][padding_indices_hard] = 0.0
                if "loss_mask" in hard_batch.batch:
                    hard_batch.batch["loss_mask"][padding_indices_hard] = 0.0

            hard_batch.meta_info["global_token_num"] = torch.sum(
                hard_batch.batch["attention_mask"], dim=-1).tolist()

            with _timer("reward_hard", timing_raw):
                reward_tensor_hard, reward_extra_hard = compute_reward(hard_batch, self.reward_fn)
            hard_batch.batch["token_level_scores"] = reward_tensor_hard
            if reward_extra_hard:
                hard_batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_hard.items()})

            if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                hard_batch, _ = apply_invalid_action_penalty(
                    hard_batch,
                    invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef)

            if self.config.algorithm.use_kl_in_reward:
                hard_batch, _ = apply_kl_penalty(
                    hard_batch, kl_ctrl=self.kl_ctrl_in_reward,
                    kl_penalty=self.config.algorithm.kl_penalty)
            else:
                hard_batch.batch["token_level_rewards"] = hard_batch.batch["token_level_scores"]

            with _timer("old_log_prob_hard", timing_raw):
                old_log_prob_hard = self.actor_rollout_wg.compute_log_prob(hard_batch)
                old_log_prob_hard.batch.pop("entropys")
                hard_batch = hard_batch.union(old_log_prob_hard)

            if self.use_reference_policy:
                with _timer("ref_hard", timing_raw):
                    if not self.ref_in_actor:
                        ref_log_prob_hard = self.ref_policy_wg.compute_ref_log_prob(hard_batch)
                    else:
                        ref_log_prob_hard = self.actor_rollout_wg.compute_ref_log_prob(hard_batch)
                    hard_batch = hard_batch.union(ref_log_prob_hard)

            with _timer("adv_hard", timing_raw):
                norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                hard_batch = compute_advantage(
                    hard_batch,
                    adv_estimator=self.config.algorithm.adv_estimator,
                    gamma=self.config.algorithm.gamma,
                    lam=self.config.algorithm.lam,
                    num_repeat=rollout_n,
                    norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                    multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                    use_pf_ppo=self.config.algorithm.use_pf_ppo,
                    pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                    pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                    step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                    gigpo_mode=self.config.algorithm.gigpo.mode,
                    gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                    gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                )

            if n_padding_hard > 0:
                hard_batch.batch["advantages"][padding_indices_hard] = 0.0

            if self.config.trainer.critic_warmup <= self.global_steps:
                with _timer("update_actor_hard", timing_raw):
                    hard_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
                    hard_batch.meta_info["global_token_num"] = torch.sum(
                        hard_batch.batch["attention_mask"], dim=-1).tolist()
                    hard_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                    hard_batch.meta_info["hdpo_mode"] = "grpo"
                    hard_output = self.actor_rollout_wg.update_actor(hard_batch)
                hard_output_metrics = reduce_metrics(hard_output.meta_info["metrics"])
                if "actor/grad_norm" in hard_output_metrics:
                    hard_output_metrics["actor/grad_norm_hard"] = hard_output_metrics.pop("actor/grad_norm")
                if "actor/pg_loss" in hard_output_metrics:
                    hard_output_metrics["actor/grpo_loss_hard"] = hard_output_metrics.pop("actor/pg_loss")
                if "actor/kl_loss" in hard_output_metrics:
                    hard_output_metrics["actor/kl_loss_hard"] = hard_output_metrics.pop("actor/kl_loss")
                metrics.update(hard_output_metrics)

            print(f"[Ours] Update 3 (hard/grpo): {bs_hard_real} real + {n_padding_hard} padding samples")
            if batch is None:
                batch = hard_batch

        if guided_r1_batch is not None and len(guided_r1_batch.batch['input_ids']) > 0:
            jsd_batch = guided_r1_batch
            world_size = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
            jsd_divisor = self.config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu * world_size
            bs_jsd_real = len(jsd_batch)
            remainder = bs_jsd_real % jsd_divisor
            if remainder != 0:
                to_add = jsd_divisor - remainder
                dup_indices = np.random.choice(bs_jsd_real, to_add, replace=(to_add > bs_jsd_real))
                dup_proto = jsd_batch.select_idxs(dup_indices)
                jsd_batch = DataProto.concat([jsd_batch, dup_proto])
            jsd_batch.batch["response_mask"] = compute_response_mask(jsd_batch)
            if len(jsd_batch) > bs_jsd_real:
                jsd_batch.batch["response_mask"][bs_jsd_real:] = 0.0
                if "loss_mask" in jsd_batch.batch:
                    jsd_batch.batch["loss_mask"][bs_jsd_real:] = 0.0

            if self.config.trainer.critic_warmup <= self.global_steps:
                with _timer("update_actor_jsd", timing_raw):
                    jsd_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
                    jsd_batch.meta_info["global_token_num"] = torch.sum(
                        jsd_batch.batch["attention_mask"], dim=-1).tolist()
                    jsd_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                    jsd_batch.meta_info["hdpo_mode"] = "jsd"
                    jsd_batch.meta_info["hdpo_config"] = {
                        'jsd_lambda': jsd_lambda,
                        'jsd_top_k': jsd_top_k,
                        'jsd_temperature': jsd_temperature,
                    }
                    jsd_output = self.actor_rollout_wg.update_actor(jsd_batch)
                jsd_output_metrics = reduce_metrics(jsd_output.meta_info["metrics"])
                if "actor/grad_norm" in jsd_output_metrics:
                    jsd_output_metrics["actor/grad_norm_jsd"] = jsd_output_metrics.pop("actor/grad_norm")
                metrics.update(jsd_output_metrics)

            print(f"[Ours] Update 4 (hard/jsd): {bs_jsd_real} real samples")

        if batch is None:
            print("[Ours] WARNING: No medium/easy samples. Using plain_output as fallback batch.")
            batch = plain_output
            batch = adjust_batch(self.config, batch)
            batch.batch["response_mask"] = compute_response_mask(batch)
            batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
            with _timer("reward_fallback", timing_raw):
                reward_tensor_fb, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)
            batch.batch["token_level_scores"] = reward_tensor_fb
            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
            batch.batch["advantages"] = torch.zeros_like(batch.batch["response_mask"])

        return batch, reward_extra_infos_dict


    def fit(self):
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        self._load_checkpoint()
        self._init_checkpoint_selection()
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            if self._val_skill_enabled():
                val_metrics.update(self._validate(use_skills=True))
                pprint(f"Initial skill validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                val_dump_path = self.config.trainer.get("val_dump_path", None)
                if val_dump_path:
                    os.makedirs(val_dump_path, exist_ok=True)
                    metrics_file = os.path.join(val_dump_path, "metrics.json")
                    with open(metrics_file, "w") as f:
                        json.dump(val_metrics, f, indent=2, ensure_ascii=False)
                    print(f"Saved validation metrics to {metrics_file}")
                return

            if self._seen128 is not None and self._new_best(val_metrics):
                if self.global_steps == 0:
                    self._save_checkpoint(keep_forever=True)
                self._write_best_checkpoint_marker()
                self._pinned_best_dir = os.path.join(
                    self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
                )

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        self.global_steps += 1
        last_val_metrics = None
        onpolicy_skill_enabled = self.config.env.get('onpolicy_skill', {}).get('enabled', False)
        lag_steps = int(self.config.env.get('onpolicy_skill', {}).get('skill_generator_lag_steps', 0)) \
            if onpolicy_skill_enabled else 0
        for epoch, batch_dict, future_batch_dict in self._iter_train_with_lookahead(lag_steps):
                metrics = {}
                timing_raw = {}
                batch, gen_batch = self._split_gen_batch(batch_dict)
                future_gen_batch = None
                if lag_steps > 0 and future_batch_dict is not None:
                    _, future_gen_batch = self._split_gen_batch(future_batch_dict)

                is_last_step = self.global_steps >= self.total_training_steps
                is_best_step = False

                import os as _os
                _rec = int(_os.environ.get('WEBSHOP_ENV_RECREATE_INTERVAL', '0') or 0)
                if _rec > 0 and self.global_steps % _rec == 0:
                    for _mgr in (getattr(self, 'envs', None), getattr(self, 'val_envs', None)):
                        _batch = getattr(_mgr, 'envs', None)
                        if _batch is not None and hasattr(_batch, 'recreate_workers'):
                            try:
                                _batch.recreate_workers()
                            except Exception as _e:
                                print(f"[WebshopEnv] recreate_workers failed: {_e}", flush=True)

                with _timer("step", timing_raw):
                    if onpolicy_skill_enabled:
                        batch, reward_extra_infos_dict = self._onpolicy_skill_step(
                            gen_batch, timing_raw, metrics, future_gen_batch=future_gen_batch)
                    elif self.config.env.get('sppo', {}).get('enabled', False):
                        batch, reward_extra_infos_dict = self._sppo_step(
                            gen_batch, timing_raw, metrics)
                    elif self.config.env.get('standard_grpo', False):
                        batch, reward_extra_infos_dict = self._standard_grpo_step(
                            gen_batch, timing_raw, metrics)
                    else:
                        batch, reward_extra_infos_dict = self._ours_step(
                            gen_batch, timing_raw, metrics)


                if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                    with _timer("testing", timing_raw):
                        val_metrics: dict = self._validate()
                    if self._val_skill_enabled():
                        with _timer("testing_skill", timing_raw):
                            val_metrics.update(self._validate(use_skills=True))
                    if is_last_step:
                        last_val_metrics = val_metrics
                    metrics.update(val_metrics)
                    is_best_step = self._new_best(val_metrics)

                pinned_steps = self.config.trainer.get('pinned_save_steps') or ()
                is_pinned_step = self.global_steps in pinned_steps
                periodic_save = self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0)
                if str(self.config.env.env_name).lower() == "webshop" and _os.environ.get("WEBSHOP_KEEP_ONLY_BEST") == "1":
                    if is_best_step:
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint(keep_forever=True)
                        self._write_best_checkpoint_marker()
                        self._prune_to_single_checkpoint(self._best_val_step)
                elif is_best_step or periodic_save or is_pinned_step:
                    with _timer("save_checkpoint", timing_raw):
                        self._save_checkpoint(keep_forever=is_best_step or is_pinned_step)
                    if is_best_step:
                        self._write_best_checkpoint_marker()
                        import shutil
                        new_best_dir = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
                        old_best_dir = getattr(self, "_pinned_best_dir", None)
                        protected_dirs = {os.path.join(self.config.trainer.default_local_dir, f"global_step_{step}") for step in pinned_steps}
                        if old_best_dir and old_best_dir != new_best_dir and old_best_dir not in protected_dirs:
                            shutil.rmtree(old_best_dir, ignore_errors=True)
                            print(f"[best-ckpt] removed superseded best checkpoint {old_best_dir}")
                        self._pinned_best_dir = new_best_dir

                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                episode_keys_override = {k: v for k, v in metrics.items() if k.startswith("episode/")}
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                if episode_keys_override:
                    metrics.update(episode_keys_override)
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                logger.log(data=metrics, step=self.global_steps)

                _pct = 100.0 * self.global_steps / max(self.total_training_steps, 1)
                print(f"[progress] step {self.global_steps}/{self.total_training_steps} ({_pct:.1f}%)",
                      flush=True)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
