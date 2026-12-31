# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 The HuggingFace Team. All rights reserved.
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

import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

import verl.utils.torch_functional as verl_F


class AdaptiveKLController:

    def __init__(self, init_kl_coef, target_kl, horizon):
        self.value = init_kl_coef
        self.target = target_kl
        self.horizon = horizon

    def update(self, current_kl, n_steps):
        target = self.target
        proportional_error = np.clip(current_kl / target - 1, -0.2, 0.2)
        mult = 1 + proportional_error * n_steps / self.horizon
        self.value *= mult


class FixedKLController:

    def __init__(self, kl_coef):
        self.value = kl_coef

    def update(self, current_kl, n_steps):
        pass


def get_kl_controller(kl_ctrl):
    if kl_ctrl.type == "fixed":
        return FixedKLController(kl_coef=kl_ctrl.kl_coef)
    elif kl_ctrl.type == "adaptive":
        assert kl_ctrl.horizon > 0, f"horizon must be larger than 0. Got {kl_ctrl.horizon}"
        return AdaptiveKLController(init_kl_coef=kl_ctrl.kl_coef, target_kl=kl_ctrl.target_kl, horizon=kl_ctrl.horizon)
    else:
        raise NotImplementedError


def compute_gae_advantage_return(
    token_level_rewards: torch.Tensor,
    values: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: torch.Tensor,
    lam: torch.Tensor,
):
    with torch.no_grad():
        lastgaelam = 0
        advantages_reversed = []
        gen_len = token_level_rewards.shape[-1]

        for t in reversed(range(gen_len)):
            nextvalues = values[:, t + 1] if t < gen_len - 1 else 0.0
            delta = token_level_rewards[:, t] + gamma * nextvalues - values[:, t]
            lastgaelam = delta + gamma * lam * lastgaelam
            advantages_reversed.append(lastgaelam)
        advantages = torch.stack(advantages_reversed[::-1], dim=1)

        returns = advantages + values
        advantages = verl_F.masked_whiten(advantages, response_mask)
    return advantages, returns


def compute_grpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    compute_mean_std_cross_steps: bool = True,
):
    scores = token_level_rewards.sum(dim=-1)

    id2mean = {}
    id2std = {}
    with torch.no_grad():
        bsz = scores.shape[0]
        if compute_mean_std_cross_steps:
            id2score = defaultdict(list)
            for i in range(bsz):
                id2score[index[i]].append(scores[i])
            for idx, vals in id2score.items():
                if len(vals) == 1:
                    id2mean[idx] = torch.tensor(0.0)
                    id2std[idx] = torch.tensor(1.0)
                else:
                    stacked = torch.stack(vals)
                    id2mean[idx] = torch.mean(stacked)
                    id2std[idx] = torch.std(stacked)
        else:
            traj_rows = defaultdict(list)
            for i in range(bsz):
                traj_rows[(index[i], traj_index[i])].append(i)
            group_trajs = defaultdict(list)
            for (grp, _traj_uid), row_idxs in traj_rows.items():
                group_trajs[grp].append(row_idxs)
            for grp, traj_list in group_trajs.items():
                n_traj = len(traj_list)
                if n_traj == 1:
                    id2mean[grp] = torch.tensor(0.0)
                    id2std[grp] = torch.tensor(1.0)
                    continue
                weights, vals = [], []
                for row_idxs in traj_list:
                    wt = 1.0 / len(row_idxs)
                    for i in row_idxs:
                        weights.append(wt)
                        vals.append(scores[i])
                weights = torch.tensor(weights, dtype=scores.dtype, device=scores.device)
                vals = torch.stack(vals)
                total_w = weights.sum()
                mean = (weights * vals).sum() / total_w
                var = (weights * (vals - mean) ** 2).sum() / total_w * (n_traj / (n_traj - 1))
                id2mean[grp] = mean

                outcomes = torch.stack([
                    torch.stack([scores[i] for i in row_idxs]).max()
                    for row_idxs in traj_list])
                if bool(torch.all(outcomes == outcomes[0])):
                    id2std[grp] = torch.tensor(1.0, dtype=scores.dtype, device=scores.device)
                else:
                    id2std[grp] = torch.sqrt(var)
        for i in range(bsz):
            if norm_adv_by_std_in_grpo:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]
        scores = scores.unsqueeze(-1) * response_mask

    return scores, scores



def compute_grpo_decomposed_contrastive_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    contrastive_context_types: np.ndarray,
    omega: float = 1.0,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    compute_mean_std_cross_steps: bool = True,
    ema_delta: float = None,
    adv2_clip: float = 3.0,
):
    scores = token_level_rewards.sum(dim=-1)

    id2skill_scores = defaultdict(list)
    id2skill_indices = defaultdict(list)
    id2noskill_scores = defaultdict(list)
    seen_pairs = set()

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            if contrastive_context_types[i] == 'top_k':
                id2skill_scores[index[i]].append(scores[i])
                id2skill_indices[index[i]].append(i)
            else:
                id2noskill_scores[index[i]].append(scores[i])
            if not compute_mean_std_cross_steps:
                seen_pairs.add((index[i], traj_index[i]))

        id2skill_mean = {}
        id2skill_std = {}
        id2noskill_mean = {}
        id2delta = {}

        all_task_ids = list(id2skill_scores.keys())

        for idx in all_task_ids:
            skill_scores = torch.stack(id2skill_scores[idx])
            id2skill_mean[idx] = torch.mean(skill_scores)
            id2skill_std[idx] = torch.std(skill_scores) if len(skill_scores) > 1 else torch.tensor(0.0)

            noskill_scores = id2noskill_scores.get(idx, [])
            if len(noskill_scores) > 0:
                id2noskill_mean[idx] = torch.mean(torch.stack(noskill_scores))
            else:
                id2noskill_mean[idx] = torch.tensor(0.0)

            id2delta[idx] = id2skill_mean[idx] - id2noskill_mean[idx]

        deltas = torch.stack([id2delta[idx] for idx in all_task_ids]) if len(all_task_ids) > 0 else torch.zeros(1)
        delta_std = torch.std(deltas) if len(deltas) > 1 else torch.tensor(0.0)

        if ema_delta is not None:
            delta_baseline = torch.tensor(ema_delta, dtype=deltas.dtype)
        else:
            delta_baseline = torch.mean(deltas) if len(deltas) > 1 else torch.tensor(0.0)

        id2adv2 = {}
        for idx in all_task_ids:
            if delta_std > epsilon:
                raw_adv2 = (id2delta[idx] - delta_baseline) / (delta_std + epsilon)
                id2adv2[idx] = torch.clamp(raw_adv2, -adv2_clip, adv2_clip)
            else:
                id2adv2[idx] = torch.tensor(0.0)

        advantages = torch.zeros_like(scores)
        for i in range(bsz):
            if contrastive_context_types[i] != 'top_k':
                advantages[i] = 0.0
            else:
                idx = index[i]
                if norm_adv_by_std_in_grpo and id2skill_std[idx] > epsilon:
                    adv1 = (scores[i] - id2skill_mean[idx]) / (id2skill_std[idx] + epsilon)
                else:
                    adv1 = scores[i] - id2skill_mean[idx]
                adv2 = id2adv2[idx]
                advantages[i] = adv1 + omega * adv2

        advantages = advantages.unsqueeze(-1) * response_mask

    return advantages, advantages


def compute_grpo_passk_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    compute_mean_std_cross_steps: bool = True,
):
    scores = token_level_rewards.sum(dim=-1)
    advantages = torch.zeros_like(scores)

    id2scores = defaultdict(list)
    id2indices = defaultdict(list)
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            idx = index[i]
            id2scores[idx].append(scores[i])
            id2indices[idx].append(i)
            if not compute_mean_std_cross_steps:
                seen_pairs.add((index[i], traj_index[i]))
        for idx in id2scores:
            rewards = torch.stack(id2scores[idx])
            if rewards.numel() < 2:
                raise ValueError(f"Pass@k requires at least 2 samples per group. Got {rewards.numel()} for group {idx}.")
            topk, topk_idx = torch.topk(rewards, 2)
            r_max, r_second_max = topk[0], topk[1]
            i_max = id2indices[idx][topk_idx[0].item()]
            advantage = r_max - r_second_max
            if norm_adv_by_std_in_grpo:
                std = torch.std(rewards)
                advantage = advantage / (std + epsilon)
            advantages[i_max] = advantage

    advantages = advantages.unsqueeze(-1) * response_mask
    return advantages, advantages


def compute_reinforce_plus_plus_baseline_outcome_advantage(token_level_rewards: torch.Tensor, response_mask: torch.Tensor, index: torch.Tensor, traj_index: np.ndarray, epsilon: float = 1e-6, compute_mean_std_cross_steps: bool = True):
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            id2score[index[i]].append(scores[i])
            if not compute_mean_std_cross_steps:
                seen_pairs.add((index[i], traj_index[i]))
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            scores[i] = scores[i] - id2mean[index[i]]

        scores = scores.unsqueeze(-1).tile([1, response_length]) * response_mask
        scores = verl_F.masked_whiten(scores, response_mask) * response_mask

    return scores, scores


def compute_rloo_outcome_advantage(token_level_rewards: torch.Tensor, response_mask: torch.Tensor, index: np.ndarray, traj_index: np.ndarray, epsilon: float = 1e-6, compute_mean_std_cross_steps: bool = True):
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            id2score[index[i]].append(scores[i])
            if not compute_mean_std_cross_steps:
                seen_pairs.add((index[i], traj_index[i]))
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            response_num = len(id2score[index[i]])
            if response_num > 1:
                scores[i] = scores[i] * response_num / (response_num - 1) - id2mean[index[i]] * response_num / (response_num - 1)
        scores = scores.unsqueeze(-1) * response_mask

    return scores, scores


def compute_reinforce_plus_plus_outcome_advantage(token_level_rewards: torch.Tensor, response_mask: torch.Tensor, gamma: torch.Tensor):

    with torch.no_grad():
        returns = torch.zeros_like(token_level_rewards)
        running_return = 0

        for t in reversed(range(token_level_rewards.shape[1])):
            running_return = token_level_rewards[:, t] + gamma * running_return
            returns[:, t] = running_return
            running_return = running_return * response_mask[:, t]

        advantages = verl_F.masked_whiten(returns, response_mask)
        advantages = advantages * response_mask

    return advantages, returns


def compute_remax_outcome_advantage(token_level_rewards: torch.Tensor, reward_baselines: torch.Tensor, response_mask: torch.Tensor):

    with torch.no_grad():
        returns = (token_level_rewards * response_mask).flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])
        advantages = returns - reward_baselines.unsqueeze(-1) * response_mask

    return advantages, returns


def compute_rewards(token_level_scores, old_log_prob, ref_log_prob, kl_ratio):
    kl = old_log_prob - ref_log_prob
    return token_level_scores - kl * kl_ratio


def agg_loss(loss_mat: torch.Tensor, loss_mask: torch.Tensor, loss_agg_mode: str):
    if loss_agg_mode == "token-mean":
        loss = verl_F.masked_mean(loss_mat, loss_mask)
    elif loss_agg_mode == "seq-mean-token-sum":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)
        loss = torch.mean(seq_losses)
    elif loss_agg_mode == "seq-mean-token-mean":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1) / torch.sum(loss_mask, dim=-1)
        loss = torch.mean(seq_losses)
    elif loss_agg_mode == "seq-mean-token-sum-norm":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)
        loss = torch.sum(seq_losses) / loss_mask.shape[-1]
    else:
        raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode}")

    return loss


def compute_policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    cliprange=None,
    cliprange_low=None,
    cliprange_high=None,
    cliprange_high_boosted=None,
    clip_ratio_c=3.0,
    loss_agg_mode: str = "token-mean",
):
    assert clip_ratio_c > 1.0, "The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0," + f" but get the value: {clip_ratio_c}."

    negative_approx_kl = log_prob - old_log_prob
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)

    pg_losses1 = -advantages * ratio
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange

    if cliprange_high_boosted is not None and cliprange_high_boosted > cliprange_high:
        upper_bound = torch.where(advantages > 0,
                                  torch.tensor(1 + cliprange_high_boosted, device=ratio.device, dtype=ratio.dtype),
                                  torch.tensor(1 + cliprange_high, device=ratio.device, dtype=ratio.dtype))
        lower_bound = torch.tensor(1 - cliprange_low, device=ratio.device, dtype=ratio.dtype)
        pg_losses2 = -advantages * torch.clamp(ratio, lower_bound, upper_bound)
    else:
        pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)

    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = verl_F.masked_mean(torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(), response_mask)

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower


def compute_pg_losses_per_token(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    cliprange=None,
    cliprange_low=None,
    cliprange_high=None,
    cliprange_high_boosted=None,
    clip_ratio_c=3.0,
):
    assert clip_ratio_c > 1.0, "The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0," + f" but get the value: {clip_ratio_c}."

    negative_approx_kl = log_prob - old_log_prob
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)

    pg_losses1 = -advantages * ratio
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange

    if cliprange_high_boosted is not None and cliprange_high_boosted > cliprange_high:
        upper_bound = torch.where(advantages > 0,
                                  torch.tensor(1 + cliprange_high_boosted, device=ratio.device, dtype=ratio.dtype),
                                  torch.tensor(1 + cliprange_high, device=ratio.device, dtype=ratio.dtype))
        lower_bound = torch.tensor(1 - cliprange_low, device=ratio.device, dtype=ratio.dtype)
        pg_losses2 = -advantages * torch.clamp(ratio, lower_bound, upper_bound)
    else:
        pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)

    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = verl_F.masked_mean(torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(), response_mask)

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    return pg_losses, pg_clipfrac, ppo_kl, pg_clipfrac_lower


def compute_policy_loss_gspo(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    cliprange=None,
    cliprange_low=None,
    cliprange_high=None,
    cliprange_high_boosted=None,
    clip_ratio_c=3.0,
    loss_agg_mode: str = "seq-mean-token-mean",
):

    assert clip_ratio_c > 1.0, "The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0," + f" but get the value: {clip_ratio_c}."
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange

    negative_approx_kl = log_prob - old_log_prob

    seq_lengths = torch.sum(response_mask, dim=-1).clamp(min=1)
    negative_approx_kl_seq = torch.sum(negative_approx_kl * response_mask, dim=-1) / seq_lengths

    log_seq_importance_ratio = log_prob - log_prob.detach() + negative_approx_kl_seq.detach().unsqueeze(-1)
    log_seq_importance_ratio = torch.clamp(log_seq_importance_ratio, max=10.0)

    seq_importance_ratio = torch.exp(log_seq_importance_ratio)

    pg_losses1 = -advantages * seq_importance_ratio
    if cliprange_high_boosted is not None and cliprange_high_boosted > cliprange_high:
        upper_bound = torch.where(advantages > 0,
                                  torch.tensor(1 + cliprange_high_boosted, device=seq_importance_ratio.device, dtype=seq_importance_ratio.dtype),
                                  torch.tensor(1 + cliprange_high, device=seq_importance_ratio.device, dtype=seq_importance_ratio.dtype))
        pg_losses2 = -advantages * torch.clamp(seq_importance_ratio, 1 - cliprange_low, upper_bound)
    else:
        pg_losses2 = -advantages * torch.clamp(seq_importance_ratio, 1 - cliprange_low, 1 + cliprange_high)
    pg_losses = torch.maximum(pg_losses1, pg_losses2)

    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode="seq-mean-token-mean")

    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)
    pg_clipfrac_lower = torch.tensor(0.0, device=pg_loss.device)

    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)

    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower


def _compute_per_seq_quantile(ratio: torch.Tensor, mask: torch.Tensor, quantile: float) -> torch.Tensor:
    batch_size = ratio.shape[0]
    quantiles = []
    for i in range(batch_size):
        valid = ratio[i][mask[i].bool()]
        if len(valid) == 0:
            quantiles.append(torch.tensor(1.0, device=ratio.device, dtype=ratio.dtype))
        else:
            quantiles.append(torch.quantile(valid.float(), quantile).to(ratio.dtype))
    return torch.stack(quantiles)



def compute_jsd_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    response_mask: torch.Tensor,
    top_k: int = 64,
    temperature: float = 1.0,
    loss_agg_mode: str = "token-mean",
):
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    topk_teacher_probs, topk_indices = teacher_probs.topk(top_k, dim=-1)
    P = topk_teacher_probs / topk_teacher_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    student_logits_topk = student_logits.gather(-1, topk_indices)
    Q = F.softmax(student_logits_topk / temperature, dim=-1)

    teacher_rest = (1.0 - topk_teacher_probs.sum(dim=-1)).clamp(min=0.0)

    M = 0.5 * (P + Q)
    eps = 1e-8
    M = M.clamp(min=eps)
    P_safe = P.clamp(min=eps)
    Q_safe = Q.clamp(min=eps)

    kl_pm = (P_safe * (P_safe / M).log()).sum(dim=-1)
    kl_qm = (Q_safe * (Q_safe / M).log()).sum(dim=-1)
    jsd_topk = 0.5 * kl_pm + 0.5 * kl_qm

    tail_correction = 0.5 * teacher_rest * math.log(2)
    jsd_per_token = jsd_topk + tail_correction

    jsd_loss = agg_loss(loss_mat=jsd_per_token, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

    valid_jsd = jsd_per_token[response_mask.bool()]
    jsd_metrics = {
        "jsd/mean_per_token": valid_jsd.mean().item() if valid_jsd.numel() > 0 else 0.0,
        "jsd/max_per_token": valid_jsd.max().item() if valid_jsd.numel() > 0 else 0.0,
        "jsd/tail_mass_mean": teacher_rest[response_mask.bool()].mean().item() if valid_jsd.numel() > 0 else 0.0,
        "jsd/token_count": int(response_mask.sum().item()),
    }

    return jsd_loss, jsd_metrics


def compute_entropy_loss(logits, response_mask, loss_agg_mode: str = "token-mean"):
    token_entropy = verl_F.entropy_from_logits(logits)
    entropy_loss = agg_loss(loss_mat=token_entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
    return entropy_loss


def compute_value_loss(vpreds: torch.Tensor, returns: torch.Tensor, values: torch.Tensor, response_mask: torch.Tensor, cliprange_value: float, loss_agg_mode: str = "token-mean"):
    vpredclipped = verl_F.clip_by_value(vpreds, values - cliprange_value, values + cliprange_value)
    vf_losses1 = (vpreds - returns) ** 2
    vf_losses2 = (vpredclipped - returns) ** 2
    clipped_vf_losses = torch.max(vf_losses1, vf_losses2)
    vf_loss = agg_loss(loss_mat=clipped_vf_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
    vf_clipfrac = verl_F.masked_mean(torch.gt(vf_losses2, vf_losses1).float(), response_mask)
    return vf_loss, vf_clipfrac


def kl_penalty(logprob: torch.FloatTensor, ref_logprob: torch.FloatTensor, kl_penalty) -> torch.FloatTensor:
    if kl_penalty in ("kl", "k1"):
        return logprob - ref_logprob

    if kl_penalty == "abs":
        return (logprob - ref_logprob).abs()

    if kl_penalty in ("mse", "k2"):
        return 0.5 * (logprob - ref_logprob).square()

    if kl_penalty in ("low_var_kl", "k3"):
        kl = ref_logprob - logprob
        kl = torch.clamp(kl, min=-10, max=10)
        ratio = torch.exp(kl)
        kld = (ratio - kl - 1).contiguous()
        return kld

    if kl_penalty == "full":
        raise NotImplementedError

    raise NotImplementedError


def compute_pf_ppo_reweight_data(
    data,
    reweight_method: str = "pow",
    weight_pow: float = 2.0,
):

    @torch.no_grad()
    def compute_weights(scores: torch.Tensor, reweight_method: str, weight_pow: float) -> torch.Tensor:
        if reweight_method == "pow":
            weights = torch.pow(torch.abs(scores), weight_pow)
        elif reweight_method == "max_min":
            max_score = torch.max(scores)
            min_score = torch.min(scores)
            weights = torch.where((scores == max_score) | (scores == min_score), 1.0, 0.0)
        elif reweight_method == "max_random":
            max_score = torch.max(scores)
            weights = torch.where(scores == max_score, 0.4, 0.1)
        else:
            raise ValueError(f"Unsupported reweight_method: {reweight_method}")
        return weights

    scores = data.batch["token_level_scores"].sum(dim=-1)
    weights = compute_weights(scores, reweight_method, weight_pow)
    weights = torch.clamp(weights + 1e-8, min=1e-8)

    batch_size = scores.shape[0]
    sample_indices = torch.multinomial(weights, batch_size, replacement=True)

    resampled_batch = {key: tensor[sample_indices] for key, tensor in data.batch.items()}

    sample_indices_np = sample_indices.numpy()
    resampled_non_tensor_batch = {}
    for key, array in data.non_tensor_batch.items():
        if isinstance(array, np.ndarray):
            resampled_non_tensor_batch[key] = array[sample_indices_np]
        else:
            resampled_non_tensor_batch[key] = [array[i] for i in sample_indices_np]

    resampled_meta_info = {}
    for key, value in data.meta_info.items():
        if isinstance(value, list) and len(value) == batch_size:
            resampled_meta_info[key] = [value[i] for i in sample_indices_np]
        else:
            resampled_meta_info[key] = value

    from copy import deepcopy

    resampled_data = deepcopy(data)
    resampled_data.batch = type(data.batch)(resampled_batch)
    resampled_data.batch.batch_size = data.batch.batch_size
    resampled_data.non_tensor_batch = resampled_non_tensor_batch
    resampled_data.meta_info = resampled_meta_info

    return resampled_data
