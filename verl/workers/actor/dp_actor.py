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
Single Process Actor
"""

import itertools
import json
import time
import logging
import os
from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_jsd_loss, compute_pg_losses_per_token, compute_policy_loss, compute_policy_loss_gspo, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs, ulysses_pad
from verl.workers.actor import BasePPOActor

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _per_row_token_mean(loss_mat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    tok = mask.sum(dim=-1).clamp_min(1.0)
    return (loss_mat * mask).sum(dim=-1) / tok


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)
            else verl_F.entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False) -> Tuple[torch.Tensor, torch.Tensor]:
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:
                position_ids = position_ids.transpose(0, 1)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)

                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)

                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)

                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)
                    entropy_rmpad = output.entropy.squeeze(0)
                else:
                    logits_rmpad = output.logits.squeeze(0)
                    logits_rmpad.div_(temperature)

                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    if calculate_entropy:
                        entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)

                if self.use_ulysses_sp:
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]

            else:
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)

            return entropy, log_probs

    def _forward_micro_batch_logits(self, micro_batch, temperature) -> torch.Tensor:
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            if position_ids.dim() == 3:
                position_ids = position_ids.transpose(0, 1)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)

                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad, position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size)
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad, position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size)

                output = self.actor_module(
                    input_ids=input_ids_rmpad, attention_mask=None,
                    position_ids=position_ids_rmpad, **multi_modal_inputs,
                    use_cache=False)

                logits_rmpad = output.logits.squeeze(0)

                if self.use_ulysses_sp:
                    logits_rmpad = gather_outpus_and_unpad(
                        logits_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size)

                full_logits = pad_input(
                    hidden_states=logits_rmpad, indices=indices,
                    batch=batch_size, seqlen=seqlen)
                logits = full_logits[:, -response_length - 1: -1, :]

            else:
                output = self.actor_module(
                    input_ids=input_ids, attention_mask=attention_mask,
                    position_ids=position_ids, **multi_modal_inputs,
                    use_cache=False)
                logits = output.logits
                logits = logits[:, -response_length - 1: -1, :]

            return logits

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        self.actor_module.train()

        hdpo_mode = data.meta_info.get("hdpo_mode", None)
        if hdpo_mode == "jsd":
            hdpo_cfg = data.meta_info["hdpo_config"]
            return self._update_policy_hdpo_jsd(data, hdpo_cfg)
        elif hdpo_mode == "grpo":
            pass

        temperature = data.meta_info["temperature"]
        multi_turn = data.meta_info.get("multi_turn", False)
        skill_follow_kl_cfg = data.meta_info.get("skill_follow_kl", {})
        skill_follow_kl_enabled = bool(skill_follow_kl_cfg.get("enabled", False))
        double_score_enabled = bool(data.meta_info.get("double_score_positive_skill_rows", False))
        dbl_weight = float(data.meta_info.get("double_score_dbl_weight", 0.5))

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if skill_follow_kl_enabled:
            select_keys.extend([
                "skill_input_ids",
                "skill_attention_mask",
                "skill_position_ids",
                "skill_ref_log_prob",
                "skill_follow_kl_mask",
            ])
        if double_score_enabled:
            select_keys.extend([
                "dbl_input_ids",
                "dbl_attention_mask",
                "dbl_position_ids",
                "dbl_old_log_probs",
                "dbl_mask",
            ])
            if self.config.use_kl_loss:
                select_keys.append("dbl_ref_log_prob")
        if "skill_label_id" in data.batch.keys():
            select_keys.append("skill_label_id")

        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        num_mini_batches = len(dataloader)
        total_optimizer_steps = self.config.ppo_epochs * num_mini_batches
        completed_optimizer_steps = 0
        log_update_progress = (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0
        if log_update_progress:
            print(
                f"[actor_update] start: batch_size={data.batch.batch_size[0]}, "
                f"ppo_epochs={self.config.ppo_epochs}, mini_batches={num_mini_batches}, "
                f"mini_batch_size={self.config.ppo_mini_batch_size}, "
                f"micro_batch_size_per_gpu={self.config.ppo_micro_batch_size_per_gpu}, "
                f"optimizer_steps={total_optimizer_steps}",
                flush=True,
            )
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                mini_batch = data
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())
                    responses = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]
                    label_ids = data.get("skill_label_id", None)

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_high_boosted = self.config.get("clip_ratio_high_boosted", None)
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True

                    entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy)

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")

                    if loss_mode == "vanilla":
                        policy_loss_fn = compute_policy_loss
                    elif loss_mode == "gspo":
                        policy_loss_fn = compute_policy_loss_gspo
                    else:
                        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

                    dbl_row_mask = data["dbl_mask"].bool() if double_score_enabled else None
                    local_has_dbl_rows = dbl_row_mask is not None and bool(dbl_row_mask.any().item())
                    if double_score_enabled and torch.distributed.is_initialized():
                        flag = torch.tensor(
                            1 if local_has_dbl_rows else 0,
                            device=get_torch_device().current_device(),
                        )
                        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
                        split_for_double_score = bool(flag.item())
                    else:
                        split_for_double_score = local_has_dbl_rows
                    if dbl_row_mask is None:
                        dbl_row_mask = torch.zeros(response_mask.size(0), dtype=torch.bool, device=response_mask.device)

                    per_seq_ds = split_for_double_score and (loss_agg_mode == "seq-mean-token-mean")
                    ds_num_rows = float(response_mask.size(0))
                    ds_row_w = torch.where(
                        dbl_row_mask,
                        torch.tensor(dbl_weight, device=response_mask.device, dtype=torch.float32),
                        torch.tensor(1.0, device=response_mask.device, dtype=torch.float32),
                    ) if per_seq_ds else None

                    if per_seq_ds:
                        pg_losses_mat, pg_clipfrac, ppo_kl, pg_clipfrac_lower = compute_pg_losses_per_token(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            cliprange_high_boosted=clip_ratio_high_boosted,
                            clip_ratio_c=clip_ratio_c,
                        )
                        pg_row = _per_row_token_mean(pg_losses_mat, response_mask)
                        pg_loss = (ds_row_w * pg_row).sum() / ds_num_rows
                    elif split_for_double_score:
                        response_mask_dbl = response_mask.float() * dbl_row_mask.view(-1, 1).float()
                        response_mask_non_dbl = response_mask.float() * (~dbl_row_mask).view(-1, 1).float()
                        total_token_count = response_mask.float().sum().clamp_min(1.0)
                        dbl_token_frac = response_mask_dbl.sum() / total_token_count
                        non_dbl_token_frac = response_mask_non_dbl.sum() / total_token_count

                        pg_loss_non_dbl, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask_non_dbl,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            cliprange_high_boosted=clip_ratio_high_boosted,
                            clip_ratio_c=clip_ratio_c,
                            loss_agg_mode=loss_agg_mode,
                        )
                        pg_loss_dbl_plain, dbl_plain_pg_clipfrac, dbl_plain_ppo_kl, _ = policy_loss_fn(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask_dbl,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            cliprange_high_boosted=clip_ratio_high_boosted,
                            clip_ratio_c=clip_ratio_c,
                            loss_agg_mode=loss_agg_mode,
                        )
                        pg_loss = non_dbl_token_frac * pg_loss_non_dbl + dbl_weight * dbl_token_frac * pg_loss_dbl_plain
                        append_to_dict(metrics, {
                            "actor/double_score_plain_side_pg_clipfrac": dbl_plain_pg_clipfrac.detach().item(),
                            "actor/double_score_plain_side_ppo_kl": dbl_plain_ppo_kl.detach().item(),
                        })
                    else:
                        pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            cliprange_high_boosted=clip_ratio_high_boosted,
                            clip_ratio_c=clip_ratio_c,
                            loss_agg_mode=loss_agg_mode,
                        )

                    if entropy_coeff != 0:
                        if per_seq_ds:
                            entropy_row = _per_row_token_mean(entropy, response_mask)
                            entropy_loss = (ds_row_w * entropy_row).sum() / ds_num_rows
                        elif split_for_double_score:
                            entropy_loss_non_dbl = agg_loss(loss_mat=entropy, loss_mask=response_mask_non_dbl, loss_agg_mode=loss_agg_mode)
                            entropy_loss_dbl_plain = agg_loss(loss_mat=entropy, loss_mask=response_mask_dbl, loss_agg_mode=loss_agg_mode)
                            entropy_loss = non_dbl_token_frac * entropy_loss_non_dbl + dbl_weight * dbl_token_frac * entropy_loss_dbl_plain
                        else:
                            entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        if per_seq_ds:
                            kl_row = _per_row_token_mean(kld, response_mask)
                            kl_loss = (ds_row_w * kl_row).sum() / ds_num_rows
                        elif split_for_double_score:
                            kl_loss_non_dbl = agg_loss(loss_mat=kld, loss_mask=response_mask_non_dbl, loss_agg_mode=loss_agg_mode)
                            kl_loss_dbl_plain = agg_loss(loss_mat=kld, loss_mask=response_mask_dbl, loss_agg_mode=loss_agg_mode)
                            kl_loss = non_dbl_token_frac * kl_loss_non_dbl + dbl_weight * dbl_token_frac * kl_loss_dbl_plain
                        else:
                            kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                        loss_scale = len(data) / self.config.ppo_mini_batch_size
                    else:
                        loss = policy_loss / self.gradient_accumulation
                        loss_scale = 1.0 / self.gradient_accumulation
                    loss.backward()

                    if double_score_enabled and split_for_double_score:
                        dbl_mask_col = dbl_row_mask.view(-1, 1)
                        dbl_response_mask = response_mask.bool() & dbl_mask_col

                        dbl_data = dict(data)
                        dbl_data["input_ids"] = data["dbl_input_ids"]
                        dbl_data["attention_mask"] = data["dbl_attention_mask"]
                        dbl_data["position_ids"] = data["dbl_position_ids"]
                        dbl_entropy, dbl_log_prob = self._forward_micro_batch(
                            micro_batch=dbl_data,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                        )
                        dbl_old_log_prob = data["dbl_old_log_probs"]
                        dbl_response_mask_f = dbl_response_mask.float()

                        if per_seq_ds:
                            dbl_pg_mat, dbl_pg_clipfrac, dbl_ppo_kl, _ = compute_pg_losses_per_token(
                                old_log_prob=dbl_old_log_prob,
                                log_prob=dbl_log_prob,
                                advantages=advantages,
                                response_mask=dbl_response_mask_f,
                                cliprange=clip_ratio,
                                cliprange_low=clip_ratio_low,
                                cliprange_high=clip_ratio_high,
                                cliprange_high_boosted=clip_ratio_high_boosted,
                                clip_ratio_c=clip_ratio_c,
                            )
                            dbl_pg_loss = (dbl_row_mask.float() * _per_row_token_mean(dbl_pg_mat, dbl_response_mask_f)).sum() / ds_num_rows
                        else:
                            dbl_pg_loss, dbl_pg_clipfrac, dbl_ppo_kl, _ = policy_loss_fn(
                                old_log_prob=dbl_old_log_prob,
                                log_prob=dbl_log_prob,
                                advantages=advantages,
                                response_mask=dbl_response_mask_f,
                                cliprange=clip_ratio,
                                cliprange_low=clip_ratio_low,
                                cliprange_high=clip_ratio_high,
                                cliprange_high_boosted=clip_ratio_high_boosted,
                                clip_ratio_c=clip_ratio_c,
                                loss_agg_mode=loss_agg_mode,
                            )

                        dbl_policy_loss = dbl_pg_loss
                        if entropy_coeff != 0:
                            if per_seq_ds:
                                dbl_entropy_loss = (dbl_row_mask.float() * _per_row_token_mean(dbl_entropy, dbl_response_mask_f)).sum() / ds_num_rows
                            else:
                                dbl_entropy_loss = agg_loss(
                                    loss_mat=dbl_entropy,
                                    loss_mask=dbl_response_mask_f,
                                    loss_agg_mode=loss_agg_mode,
                                )
                            dbl_policy_loss = dbl_policy_loss - dbl_entropy_loss * entropy_coeff
                        if self.config.use_kl_loss:
                            dbl_ref_log_prob = data["dbl_ref_log_prob"]
                            dbl_kld = kl_penalty(
                                logprob=dbl_log_prob,
                                ref_logprob=dbl_ref_log_prob,
                                kl_penalty=self.config.kl_loss_type,
                            )
                            if per_seq_ds:
                                dbl_kl_loss = (dbl_row_mask.float() * _per_row_token_mean(dbl_kld, dbl_response_mask_f)).sum() / ds_num_rows
                            else:
                                dbl_kl_loss = agg_loss(
                                    loss_mat=dbl_kld,
                                    loss_mask=dbl_response_mask_f,
                                    loss_agg_mode=loss_agg_mode,
                                )
                            dbl_policy_loss = dbl_policy_loss + dbl_kl_loss * self.config.kl_loss_coef

                        if per_seq_ds:
                            dbl_loss = dbl_policy_loss * dbl_weight * loss_scale
                        else:
                            dbl_loss = dbl_policy_loss * dbl_weight * dbl_token_frac * loss_scale
                        dbl_loss.backward()

                        append_to_dict(metrics, {
                            "actor/double_score_pg_loss": dbl_pg_loss.detach().item(),
                            "actor/double_score_pg_clipfrac": dbl_pg_clipfrac.detach().item(),
                            "actor/double_score_ppo_kl": dbl_ppo_kl.detach().item(),
                            "actor/double_score_selected_rows": dbl_row_mask.sum().detach().item(),
                        })

                    if skill_follow_kl_enabled:
                        skill_mask = data["skill_follow_kl_mask"].bool().view(-1, 1)
                        skill_response_mask = response_mask.bool() & skill_mask
                        selected_token_count = skill_response_mask.sum()
                        response_token_count = response_mask.bool().sum().clamp_min(1)

                        skill_data = dict(data)
                        skill_data["input_ids"] = data["skill_input_ids"]
                        skill_data["attention_mask"] = data["skill_attention_mask"]
                        skill_data["position_ids"] = data["skill_position_ids"]
                        _, skill_log_prob = self._forward_micro_batch(
                            micro_batch=skill_data,
                            temperature=temperature,
                            calculate_entropy=False,
                        )

                        if selected_token_count.item() > 0:
                            skill_kld = kl_penalty(
                                logprob=skill_log_prob,
                                ref_logprob=data["skill_ref_log_prob"],
                                kl_penalty=skill_follow_kl_cfg.get("kl_penalty", "low_var_kl"),
                            )
                            skill_kl_loss = agg_loss(
                                loss_mat=skill_kld,
                                loss_mask=skill_response_mask,
                                loss_agg_mode=loss_agg_mode,
                            )
                        else:
                            skill_kl_loss = skill_log_prob.sum() * 0.0

                        skill_kl_coef = float(skill_follow_kl_cfg.get("coef", 0.05))
                        skill_loss = skill_kl_loss * skill_kl_coef * loss_scale
                        skill_loss.backward()
                        append_to_dict(metrics, {
                            "actor/skill_follow_kl_loss": skill_kl_loss.detach().item(),
                            "actor/skill_follow_kl_coef": skill_kl_coef,
                            "actor/skill_follow_kl_selected_trajs": skill_mask.sum().detach().item(),
                            "actor/skill_follow_kl_selected_token_frac": (selected_token_count.float() / response_token_count.float()).detach().item(),
                        })

                    data = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                    }

                    data["actor/pg_clipfrac"] = pg_clipfrac.detach().item()
                    data["actor/pg_clipfrac_lower"] = pg_clipfrac_lower.detach().item()

                    with torch.no_grad():
                        ratio = torch.exp(log_prob - old_log_prob)
                        ratio_valid = ratio[response_mask.bool()]
                        if ratio_valid.numel() > 0:
                            data["actor/ratio_mean"] = ratio_valid.mean().item()
                            data["actor/ratio_std"] = ratio_valid.std().item()
                            data["actor/ratio_max"] = ratio_valid.max().item()
                            data["actor/ratio_min"] = ratio_valid.min().item()
                            data["actor/ratio_gt2_frac"] = (ratio_valid > 2.0).float().mean().item()
                            data["actor/ratio_lt05_frac"] = (ratio_valid < 0.5).float().mean().item()

                    if label_ids is not None:
                        with torch.no_grad():
                            total_tokens = response_mask.sum().clamp_min(1)
                            for name, label_id in (("none", 0), ("good", 1), ("lagged", 2)):
                                row_sel = (label_ids == label_id).to(response_mask.dtype).view(-1, 1)
                                branch_mask = response_mask * row_sel
                                branch_tokens = branch_mask.sum()
                                data[f"actor/branch_token_frac_{name}"] = (branch_tokens / total_tokens).item()
                                if branch_tokens.item() == 0:
                                    continue
                                _, b_clipfrac, b_ppo_kl, b_clipfrac_lower = policy_loss_fn(
                                    old_log_prob=old_log_prob,
                                    log_prob=log_prob,
                                    advantages=advantages,
                                    response_mask=branch_mask,
                                    cliprange=clip_ratio,
                                    cliprange_low=clip_ratio_low,
                                    cliprange_high=clip_ratio_high,
                                    cliprange_high_boosted=clip_ratio_high_boosted,
                                    clip_ratio_c=clip_ratio_c,
                                    loss_agg_mode=loss_agg_mode,
                                )
                                data[f"actor/pg_clipfrac_{name}"] = b_clipfrac.detach().item()
                                data[f"actor/pg_clipfrac_lower_{name}"] = b_clipfrac_lower.detach().item()
                                data[f"actor/ppo_kl_{name}"] = b_ppo_kl.detach().item()

                    append_to_dict(metrics, data)

                grad_norm = self._optimizer_step()
                completed_optimizer_steps += 1
                if log_update_progress:
                    print(
                        f"[actor_update] optimizer_step {completed_optimizer_steps}/{total_optimizer_steps} "
                        f"epoch={epoch + 1}/{self.config.ppo_epochs} "
                        f"mini_batch={batch_idx + 1}/{num_mini_batches} "
                        f"grad_norm={grad_norm.detach().item():.4f}",
                        flush=True,
                    )
                data = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, data)
        self.actor_optimizer.zero_grad()
        if log_update_progress:
            print("[actor_update] finished", flush=True)
        return metrics

    def _update_policy_hdpo_jsd(self, data: DataProto, hdpo_cfg: dict):
        multi_turn = data.meta_info.get("multi_turn", False)
        jsd_lambda = hdpo_cfg.get("jsd_lambda", 1.0)
        jsd_top_k = hdpo_cfg.get("jsd_top_k", 64)
        jsd_temperature = hdpo_cfg.get("jsd_temperature", 1.0)

        jsd_keys = ["responses", "input_ids", "attention_mask", "position_ids",
                     "plain_input_ids", "plain_attention_mask", "plain_position_ids"]
        if multi_turn:
            jsd_keys.append("loss_mask")

        metrics = {}
        self.actor_module.train()

        jsd_batch = data.select(batch_keys=jsd_keys).batch
        jsd_batch_size = jsd_batch.batch_size[0]
        jsd_mini_batch_size = min(self.config.ppo_mini_batch_size, jsd_batch_size)
        mini_batches = jsd_batch.split(jsd_mini_batch_size)

        for mini_batch in mini_batches:
            micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)
            self.gradient_accumulation = jsd_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
            self.actor_optimizer.zero_grad()

            for mb in micro_batches:
                mb = mb.to(get_torch_device().current_device())
                responses = mb["responses"]
                response_length = responses.size(1)
                attention_mask = mb["attention_mask"]
                if multi_turn:
                    response_mask = mb["loss_mask"][:, -response_length:]
                else:
                    response_mask = attention_mask[:, -response_length:]

                with torch.no_grad():
                    teacher_logits = self._forward_micro_batch_logits(
                        micro_batch=mb, temperature=jsd_temperature)

                plain_mb = {**mb}
                plain_mb["input_ids"] = mb["plain_input_ids"]
                plain_mb["attention_mask"] = mb["plain_attention_mask"]
                plain_mb["position_ids"] = mb["plain_position_ids"]
                student_logits = self._forward_micro_batch_logits(
                    micro_batch=plain_mb, temperature=jsd_temperature)

                jsd_loss, jsd_metrics = compute_jsd_loss(
                    teacher_logits=teacher_logits.detach(),
                    student_logits=student_logits,
                    response_mask=response_mask,
                    top_k=jsd_top_k,
                    temperature=jsd_temperature,
                    loss_agg_mode=self.config.loss_agg_mode)

                loss = (jsd_lambda * jsd_loss) / self.gradient_accumulation
                loss.backward()

                append_to_dict(metrics, {
                    "actor/jsd_loss": jsd_loss.detach().item(),
                    "actor/jsd_lambda": jsd_lambda,
                    "actor/jsd_mean_per_token": jsd_metrics["jsd/mean_per_token"],
                    "actor/jsd_max_per_token": jsd_metrics["jsd/max_per_token"],
                    "actor/jsd_tail_mass": jsd_metrics["jsd/tail_mass_mean"],
                    "actor/jsd_token_count": jsd_metrics["jsd/token_count"],
                })

            grad_norm = self._optimizer_step()
            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        self.actor_optimizer.zero_grad()
        return metrics
