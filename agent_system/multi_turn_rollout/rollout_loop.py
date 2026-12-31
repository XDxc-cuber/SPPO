# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

import json
from pathlib import Path

import torch
import numpy as np
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from transformers import PreTrainedTokenizer
import uuid
from agent_system.multi_turn_rollout.utils import process_image, to_list_of_dict, torch_to_numpy, filter_group_data
from agent_system.environments import EnvironmentManagerBase
from typing import List, Dict
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto


def _coerce_extra_info(extra):
    """Parquet rows may carry extra_info as a JSON string rather than a dict."""
    if isinstance(extra, dict):
        return extra
    if isinstance(extra, str):
        try:
            parsed = json.loads(extra)
        except (ValueError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


class TrajectoryCollector:
    def __init__(self, config, tokenizer: PreTrainedTokenizer, processor=None):
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor

    def preprocess_single_sample(
        self,
        item: int,
        gen_batch: DataProto,
        obs: Dict,
    ):

        data_sources = gen_batch.non_tensor_batch.get('data_source', None)
        data_source = data_sources[item] if data_sources is not None else None
        apply_chat_template_kwargs = self.config.data.get("apply_chat_template_kwargs", {})
        
        obs_texts = obs.get('text', None)
        obs_images = obs.get('image', None)
        obs_anchors = obs.get('anchor', None)
        obs_text = obs_texts[item] if obs_texts is not None else None
        obs_image = obs_images[item] if obs_images is not None else None
        obs_anchor = obs_anchors[item] if obs_anchors is not None else None
        is_multi_modal = obs_image is not None

        _obs_anchor = torch_to_numpy(obs_anchor, is_object=True) if isinstance(obs_anchor, torch.Tensor) else obs_anchor


        obs_content = ''
        if obs_text is not None:
            obs_content += obs_text
        else:
            print(f"Warning: No text observation found!")

        
        chat = np.array([{
            "content": obs_content,
            "role": "user",
        }])
        
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False,
            **apply_chat_template_kwargs
        )
        
        row_dict = {}
        
        if is_multi_modal:
            raw_prompt = prompt_with_chat_template.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
            row_dict['multi_modal_data'] = {'image': [process_image(obs_image)]}
            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}
            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while '<image>' in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        '<image>',
                        '<|vision_start|>' + '<|placeholder|>' * (image_grid_thw[index].prod() // merge_length) +
                        '<|vision_end|>',
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace('<|placeholder|>',
                                                                                self.processor.image_token)

        else:
            raw_prompt = prompt_with_chat_template
        
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                            tokenizer=self.tokenizer,
                                                                            max_length=self.config.data.max_prompt_length,
                                                                            pad_token_id=self.tokenizer.pad_token_id,
                                                                            left_pad=True,
                                                                            truncation=self.config.data.truncation,)
        
        

        if is_multi_modal:

            if "Qwen3VLProcessor" in self.processor.__class__.__name__:
                from verl.models.transformers.qwen3_vl import get_rope_index
            else:
                from verl.models.transformers.qwen2_vl import get_rope_index

            vision_position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask[0],
            )
            valid_mask = attention_mask[0].bool()
            text_position_ids = torch.ones((1, len(input_ids[0])), dtype=torch.long)
            text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item())
            position_ids = [torch.cat((text_position_ids, vision_position_ids), dim=0)]
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.config.data.max_prompt_length:
            if self.config.data.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.config.data.max_prompt_length :]
            elif self.config.data.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.config.data.max_prompt_length]
            elif self.config.data.truncation == "middle":
                left_half = self.config.data.max_prompt_length // 2
                right_half = self.config.data.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.config.data.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.config.data.max_prompt_length}.")

        row_dict.update({
            'input_ids': input_ids[0],
            'attention_mask': attention_mask[0],
            'position_ids': position_ids[0],
            'raw_prompt_ids': raw_prompt_ids,
            'anchor_obs': _obs_anchor,
            'index': item,
            'data_source': data_source
        })

        if self.config.data.get('return_raw_chat', False):
            row_dict['raw_prompt'] = chat.tolist()

        obs_plain_texts = obs.get('text_plain', None)
        if obs_plain_texts is not None:
            obs_plain_text = obs_plain_texts[item]
            plain_chat = np.array([{
                "content": obs_plain_text,
                "role": "user",
            }])
            plain_prompt_with_chat_template = self.tokenizer.apply_chat_template(
                plain_chat,
                add_generation_prompt=True,
                tokenize=False,
                **apply_chat_template_kwargs
            )
            plain_input_ids, plain_attention_mask = verl_F.tokenize_and_postprocess_data(
                prompt=plain_prompt_with_chat_template,
                tokenizer=self.tokenizer,
                max_length=self.config.data.max_prompt_length,
                pad_token_id=self.tokenizer.pad_token_id,
                left_pad=True,
                truncation=self.config.data.truncation,
            )
            plain_position_ids = compute_position_id_with_mask(plain_attention_mask)
            row_dict['plain_input_ids'] = plain_input_ids[0]
            row_dict['plain_attention_mask'] = plain_attention_mask[0]
            row_dict['plain_position_ids'] = plain_position_ids[0]

        return row_dict

    def preprocess_batch(
        self,
        gen_batch: DataProto, 
        obs: Dict, 
    ) -> DataProto:
        batch_size = len(gen_batch.batch['input_ids'])
        processed_samples = []
        
        for item in range(batch_size):
            processed = self.preprocess_single_sample(
                item=item,
                gen_batch=gen_batch,
                obs=obs,
            )
            processed_samples.append(processed)
        
        batch = collate_fn(processed_samples)
        
        new_batch = DataProto.from_single_dict(
            data=batch,
            meta_info=gen_batch.meta_info
        )
        extra_infos = gen_batch.non_tensor_batch.get("extra_info", None)
        if extra_infos is not None:
            new_batch.non_tensor_batch["extra_info"] = np.array(extra_infos, dtype=object)

        return new_batch


    def _dump_sppo_rollouts(
            self,
            total_batch_list: List[List[Dict]],
            total_infos: List[List[Dict]],
            episode_rewards: np.ndarray,
            episode_lengths: np.ndarray,
            reset_info: dict | None,
            max_items: int = 2,
            ) -> None:
        if not self.config.env.get('sppo', {}).get('debug_prompt_once', False):
            return
        dump_path = Path(self.config.env.sppo.get(
            'rollout_debug_path',
            str(Path(self.config.trainer.default_local_dir) / 'rollout_debug.jsonl'),
        ))
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        records = []
        for traj_idx in range(min(max_items, len(total_batch_list))):
            steps = []
            for step_idx, data in enumerate(total_batch_list[traj_idx]):
                info = total_infos[traj_idx][step_idx] if traj_idx < len(total_infos) and step_idx < len(total_infos[traj_idx]) else {}
                response_ids = data.get('responses')
                action_text = None
                if response_ids is not None:
                    try:
                        action_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
                    except Exception:
                        action_text = str(response_ids)
                steps.append({
                    'step': step_idx + 1,
                    'prompt': data.get('prompt_text') or data.get('raw_prompt'),
                    'plain_prompt': data.get('plain_prompt_text'),
                    'action_text': action_text,
                    'projected_action_valid': data.get('is_action_valid'),
                    'reward': data.get('rewards'),
                    'active': data.get('active_masks'),
                    'info': info,
                })
            extra = None
            if reset_info is not None:
                extra = {
                    key: (value[traj_idx].item() if hasattr(value[traj_idx], 'item') else value[traj_idx])
                    for key, value in reset_info.items()
                    if value is not None and traj_idx < len(value)
                }
            records.append({
                'traj_idx': traj_idx,
                'extra': extra,
                'episode_reward': float(episode_rewards[traj_idx]),
                'episode_length': int(episode_lengths[traj_idx]),
                'steps': steps,
            })
        with dump_path.open('w', encoding='utf-8') as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
        print(f"[sppo rollout debug] wrote {len(records)} trajectories to {dump_path}", flush=True)
        for record in records[:2]:
            print("\n" + "=" * 80, flush=True)
            print(f"[sppo rollout debug] trajectory {record['traj_idx']}", flush=True)
            print(f"extra={json.dumps(record['extra'], ensure_ascii=False, default=str)}", flush=True)
            print(f"episode_reward={record['episode_reward']} episode_length={record['episode_length']}", flush=True)
            if record['steps']:
                print("--- rollout steps (first 3 only) ---", flush=True)
                for step in record['steps'][:3]:
                    action = str(step.get('action_text') or '').replace('\n', '\\n')
                    if len(action) > 500:
                        action = action[:500] + "...<truncated>"
                    print(
                        f"step={step['step']} valid={step.get('projected_action_valid')} "
                        f"reward={step.get('reward')} active={step.get('active')} action={action}",
                        flush=True,
                    )
            print("=" * 80 + "\n", flush=True)

    def gather_rollout_data(
            self,
            total_batch_list: List[List[Dict]],
            episode_rewards: np.ndarray,
            episode_lengths: np.ndarray,
            success: Dict[str, np.ndarray],
            traj_uid: np.ndarray,
            tool_callings: np.ndarray,
            ) -> DataProto:
        batch_size = len(total_batch_list)

        context_types = []
        for bs in range(batch_size):
            ct = None
            for data in total_batch_list[bs]:
                if data.get('context_type') is not None:
                    ct = data['context_type']
                    break
            context_types.append(ct)

        success_rate = {}
        for key, value in success.items():
            if context_types[0] is not None and len(value) == batch_size:
                top_k_mask = np.array([ct == 'top_k' for ct in context_types])
                filtered = value[top_k_mask]
                success_rate[key] = np.mean(filtered) if len(filtered) > 0 else 0.0
            else:
                success_rate[key] = np.mean(value) if len(value) > 0 else 0.0
        
        effective_batch = []
        for bs in range(batch_size):
            for data in total_batch_list[bs]:
                assert traj_uid[bs] == data['traj_uid'], "data is not from the same trajectory"
                if data['active_masks']:
                    data['episode_rewards'] = episode_rewards[bs]
                    data['episode_lengths'] = episode_lengths[bs]
                    data['tool_callings'] = tool_callings[bs]
                    for key, value in success_rate.items():
                        data[key] = value

                    effective_batch.append(data)
            
        gen_batch_output = DataProto.from_single_dict(
            data=collate_fn(effective_batch)
        )
        return gen_batch_output

    def vanilla_multi_turn_loop(
            self,
            gen_batch: DataProto,
            actor_rollout_wg,
            envs: EnvironmentManagerBase,
            uid_override: np.ndarray = None,
            reset_info: dict = None,
            ) -> DataProto:

        batch_size = len(gen_batch.batch)

        env_kwargs = gen_batch.non_tensor_batch.pop('env_kwargs', None)
        if reset_info is None and gen_batch.meta_info.get('val_intervention_skills') is not None:
            reset_info = {
                'intervention_skills': np.array(gen_batch.meta_info['val_intervention_skills'], dtype=object),
                'plain_prompt_only': False,
            }
        elif reset_info is None and self.config.env.get('sppo', {}).get('enabled', False):
            extra_infos = gen_batch.non_tensor_batch.get('extra_info', None)
            if extra_infos is None:
                raise ValueError("sppo mode requires extra_info in the rollout batch")
            is_validate = bool(gen_batch.meta_info.get('validate', False))
            reset_info = {
                'game_files': np.array([extra.get('game_file') for extra in extra_infos], dtype=object),
                'intervention_skills': np.array(["" if is_validate else extra.get('intervention_skill') for extra in extra_infos], dtype=object),
                'questions': np.array([extra.get('question') for extra in extra_infos], dtype=object),
                'question_ids': np.array([extra.get('question_id') for extra in extra_infos], dtype=object),
                'group_ids': np.array([extra.get('group_id') for extra in extra_infos], dtype=object),
                'quality_labels': np.array([extra.get('intervention_quality_label') for extra in extra_infos], dtype=object),
                'plain_prompt_only': is_validate,
            }
        elif reset_info is None and self.config.env.get('standard_grpo', False):
            extra_infos = gen_batch.non_tensor_batch.get('extra_info', None)
            if extra_infos is not None:
                extra_infos = [_coerce_extra_info(extra) for extra in extra_infos]
                if extra_infos[0].get('goal_index') is not None:
                    reset_info = {
                        'goal_indices': np.array([extra.get('goal_index') for extra in extra_infos], dtype=object),
                        'questions': np.array([extra.get('question', '') for extra in extra_infos], dtype=object),
                    }
                elif extra_infos[0].get('game_file') is not None:
                    reset_info = {
                        'game_files': np.array([extra.get('game_file') for extra in extra_infos], dtype=object),
                        'questions': np.array([extra.get('question') for extra in extra_infos], dtype=object),
                    }
                else:
                    group_n = int(self.config.env.rollout.n) if self.config.env.rollout.get('n', 0) > 0 else 1
                    n_rows = len(extra_infos)
                    goal_pool = list(getattr(getattr(envs, 'envs', None), 'goal_idxs', []) or [])
                    if group_n > 1 and n_rows % group_n == 0 and len(goal_pool) >= (n_rows // group_n):
                        n_groups = n_rows // group_n
                        sampled = np.random.choice(goal_pool, size=n_groups, replace=False)
                        pinned = np.repeat(sampled, group_n)
                        reset_info = {'goal_indices': np.array(pinned.tolist(), dtype=object)}
        elif reset_info is None and self.config.env.get('onpolicy_skill', {}).get('enabled', False):
            extra_infos = gen_batch.non_tensor_batch.get('extra_info', None)
            if extra_infos is not None:
                is_validate = bool(gen_batch.meta_info.get('validate', False))
                extra_infos = [
                    _coerce_extra_info(extra) for extra in extra_infos
                ]
                if extra_infos[0].get('goal_index') is not None:
                    reset_info = {
                        'goal_indices': np.array([extra.get('goal_index') for extra in extra_infos], dtype=object),
                        'intervention_skills': np.array(["" if is_validate else extra.get('intervention_skill', '') for extra in extra_infos], dtype=object),
                        'questions': np.array([extra.get('question', '') for extra in extra_infos], dtype=object),
                        'plain_prompt_only': is_validate,
                    }
                else:
                    reset_info = {
                        'game_files': np.array([extra.get('game_file') for extra in extra_infos], dtype=object),
                        'intervention_skills': np.array(["" if is_validate else extra.get('intervention_skill', '') for extra in extra_infos], dtype=object),
                        'questions': np.array([extra.get('question', '') for extra in extra_infos], dtype=object),
                        'quality_labels': np.array(
                            ["none" if is_validate else extra.get('intervention_quality_label', 'none')
                             for extra in extra_infos], dtype=object),
                        'plain_prompt_only': is_validate,
                    }
        if reset_info is not None:
            obs, infos = envs.reset(kwargs=env_kwargs, n=batch_size, reset_info=reset_info)
        else:
            obs, infos = envs.reset(kwargs=env_kwargs, n=batch_size)

        lenght_obs = len(obs['text']) if obs['text'] is not None else len(obs['image'])
        assert len(gen_batch.batch) == lenght_obs, f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"

        if uid_override is not None:
            uid_batch = uid_override
        elif self.config.env.rollout.n > 0:
            group_size = self.config.env.rollout.n
            uid_batch = []
            for i in range(batch_size):
                if i % group_size == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else:
            uid = str(uuid.uuid4())
            uid_batch = np.array([uid for _ in range(len(gen_batch.batch))], dtype=object)
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array([str(uuid.uuid4()) for _ in range(batch_size)], dtype=object)
        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.float32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        tool_callings = np.zeros(batch_size, dtype=np.float32)

        context_type_batch = None
        if obs.get('context_type') is not None:
            context_type_batch = np.array(obs['context_type'], dtype=object)

        _io_log_path = None
        _io_log_file = None
        _io_log_branches = None
        _onpolicy_trace_dir = self.config.env.get('onpolicy_skill', {}).get('trace_dir', None)
        if _onpolicy_trace_dir:
            _io_log_dir = Path(_onpolicy_trace_dir)
            _io_log_dir.mkdir(parents=True, exist_ok=True)
            import time as _time
            _io_log_path = _io_log_dir / f"io_log_{int(_time.time())}_{uuid.uuid4().hex[:6]}.jsonl"
            _io_log_file = open(_io_log_path, "w", encoding="utf-8")
            _io_log_branches = self._io_log_branch_labels(gen_batch, batch_size)
            print(f"[rollout_io_log] logging to {_io_log_path}", flush=True)

        _rollout_mode = hasattr(actor_rollout_wg, "enter_rollout_mode")
        if _rollout_mode:
            actor_rollout_wg.enter_rollout_mode()
        try:
            self._collect_turns(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                obs=obs,
                batch_size=batch_size,
                uid_batch=uid_batch,
                traj_uid=traj_uid,
                is_done=is_done,
                total_batch_list=total_batch_list,
                total_infos=total_infos,
                episode_lengths=episode_lengths,
                episode_rewards=episode_rewards,
                tool_callings=tool_callings,
                context_type_batch=context_type_batch,
                io_log_file=_io_log_file,
                io_log_branches=_io_log_branches,
            )
        finally:
            if _rollout_mode:
                actor_rollout_wg.exit_rollout_mode()

        if _io_log_file is not None:
            _io_log_file.close()
            print(f"[rollout_io_log] closed {_io_log_path}", flush=True)

        self._dump_sppo_rollouts(
            total_batch_list=total_batch_list,
            total_infos=total_infos,
            episode_rewards=episode_rewards,
            episode_lengths=episode_lengths,
            reset_info=reset_info,
        )

        success: Dict[str, np.ndarray] = envs.success_evaluator(
                    total_infos=total_infos,
                    total_batch_list=total_batch_list,
                    episode_rewards=episode_rewards,
                    episode_lengths=episode_lengths,
                    )

        return total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings

    @staticmethod
    def _io_log_branch_labels(gen_batch, batch_size):
        extra_infos = gen_batch.non_tensor_batch.get('extra_info', None)
        if extra_infos is None:
            return None
        labels = []
        for extra in extra_infos:
            if isinstance(extra, str):
                try:
                    extra = json.loads(extra)
                except (ValueError, json.JSONDecodeError):
                    extra = {}
            if not isinstance(extra, dict):
                extra = {}
            labels.append(str(extra.get('intervention_quality_label', 'unknown')))
        if len(labels) < batch_size:
            labels = labels + ['unknown'] * (batch_size - len(labels))
        return labels

    def _collect_turns(
            self,
            gen_batch,
            actor_rollout_wg,
            envs,
            obs,
            batch_size,
            uid_batch,
            traj_uid,
            is_done,
            total_batch_list,
            total_infos,
            episode_lengths,
            episode_rewards,
            tool_callings,
            context_type_batch,
            io_log_file,
            io_log_branches=None,
            ):
        _io_log_file = io_log_file
        _io_log_branches = io_log_branches
        for _step in range(self.config.env.max_steps):
            active_masks = np.logical_not(is_done)

            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            batch_input = batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            batch_input.meta_info = gen_batch.meta_info

            batch_input_padded, pad_size = pad_dataproto_to_divisor(batch_input, actor_rollout_wg.world_size)
            batch_output_padded = actor_rollout_wg.generate_sequences(batch_input_padded)
            batch_output = unpad_dataproto(batch_output_padded, pad_size=pad_size)

            if obs.get('text', None) is not None:
                batch.non_tensor_batch['prompt_text'] = np.array(obs['text'], dtype=object)
            if obs.get('text_plain', None) is not None:
                batch.non_tensor_batch['plain_prompt_text'] = np.array(obs['text_plain'], dtype=object)
            batch.non_tensor_batch['uid'] = uid_batch
            batch.non_tensor_batch['traj_uid'] = traj_uid
            if context_type_batch is not None:
                batch.non_tensor_batch['context_type'] = context_type_batch

            batch = batch.union(batch_output)

            if 'plain_input_ids' in batch.batch.keys():
                responses = batch.batch['responses']
                plain_ids = batch.batch['plain_input_ids']
                plain_mask = batch.batch['plain_attention_mask']
                plain_pos = batch.batch['plain_position_ids']

                eos_token_id = gen_batch.meta_info.get("eos_token_id", self.tokenizer.eos_token_id)
                from verl.utils.torch_functional import get_response_mask
                resp_attn_mask = get_response_mask(response_id=responses, eos_token=eos_token_id, dtype=plain_mask.dtype)

                resp_length = responses.size(1)
                delta_pos = torch.arange(1, resp_length + 1, device=plain_pos.device)
                delta_pos = delta_pos.unsqueeze(0).expand(plain_ids.size(0), -1)
                resp_pos = plain_pos[:, -1:] + delta_pos

                batch.batch['plain_input_ids'] = torch.cat([plain_ids, responses], dim=-1)
                batch.batch['plain_attention_mask'] = torch.cat([plain_mask, resp_attn_mask], dim=-1)
                batch.batch['plain_position_ids'] = torch.cat([plain_pos, resp_pos], dim=-1)

            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)
            raw_text_actions = list(text_actions)

            if _io_log_file is not None:
                for _log_i in range(batch_size):
                    record = {
                        "step": _step + 1,
                        "sample": _log_i,
                        "active": bool(active_masks[_log_i]),
                        "response": text_actions[_log_i],
                    }
                    if _io_log_branches is not None:
                        record["branch"] = _io_log_branches[_log_i]
                    record["uid"] = str(uid_batch[_log_i])
                    _io_log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                _io_log_file.flush()

            if self.config.env.get('onpolicy_skill', {}).get('enabled', False) and _step == 0:
                for debug_i in range(min(2, len(text_actions))):
                    print(f"[onpolicy_skill] step=1 sample={debug_i} raw_output={text_actions[debug_i][:300]!r}", flush=True)

            next_obs, rewards, dones, infos = envs.step(text_actions)

            if self.config.env.get('sppo', {}).get('debug_prompt_once', False) and _step == 0:
                print("\n[sppo raw student output debug] step=1", flush=True)
                debug_prompts = obs.get('text', []) if isinstance(obs, dict) else []
                for debug_i in range(min(2, len(text_actions))):
                    valid = infos[debug_i].get('is_action_valid') if debug_i < len(infos) else None
                    reward = rewards[debug_i] if debug_i < len(rewards) else None
                    prompt_preview = debug_prompts[debug_i] if debug_i < len(debug_prompts) else ""
                    print(
                        f"sample={debug_i} valid={valid} reward={reward} "
                        f"parsed_action={text_actions[debug_i]!r} raw_output={raw_text_actions[debug_i]!r} "
                        f"prompt={str(prompt_preview)[:1200]!r}",
                        flush=True,
                    )

            
            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                dones = dones.squeeze(1)

            if 'is_action_valid' in infos[0]:
                batch.non_tensor_batch['is_action_valid'] = np.array([info['is_action_valid'] for info in infos], dtype=bool)
            else:
                batch.non_tensor_batch['is_action_valid'] = np.ones(batch_size, dtype=bool)

            if 'is_noop_action' in infos[0]:
                batch.non_tensor_batch['is_noop_action'] = np.array([info['is_noop_action'] for info in infos], dtype=bool)
            else:
                batch.non_tensor_batch['is_noop_action'] = np.zeros(batch_size, dtype=bool)

            if 'is_nonadmissible_action' in infos[0]:
                batch.non_tensor_batch['is_nonadmissible_action'] = np.array(
                    [info['is_nonadmissible_action'] for info in infos], dtype=bool)
            else:
                batch.non_tensor_batch['is_nonadmissible_action'] = np.zeros(batch_size, dtype=bool)

            if 'tool_calling' in infos[0]:
                tool_callings[active_masks] += np.array([info['tool_calling'] for info in infos], dtype=np.float32)[active_masks]
            episode_rewards[active_masks] += torch_to_numpy(rewards)[active_masks]
            episode_lengths[active_masks] += 1

            assert len(rewards) == batch_size, f"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments"
            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)
            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True)
            
            batch_list: list[dict] = to_list_of_dict(batch)

            for i in range(batch_size):
                total_batch_list[i].append(batch_list[i])
                total_infos[i].append(infos[i])

            is_done = np.logical_or(is_done, dones)
                
            obs = next_obs

            n_done = int(is_done.sum())
            print(f"[multi_turn_loop] step {_step+1}/{self.config.env.max_steps}, done: {n_done}/{batch_size}, avg_reward: {episode_rewards.mean():.4f}")

            if is_done.all():
                break

    def dynamic_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            ) -> DataProto:
        total_batch_list = []
        total_episode_rewards = []
        total_episode_lengths = []
        total_success = []
        total_traj_uid = []
        total_tool_callings = []
        try_count: int = 0
        max_try_count = self.config.algorithm.filter_groups.max_num_gen_batches

        while len(total_batch_list) < self.config.data.train_batch_size * self.config.env.rollout.n and try_count < max_try_count:

            if len(total_batch_list) > 0:
                print(f"valid num={len(total_batch_list)} < target num={self.config.data.train_batch_size * self.config.env.rollout.n}. Keep generating... ({try_count}/{max_try_count})")
            try_count += 1

            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = filter_group_data(batch_list=batch_list, 
                                                                                                episode_rewards=episode_rewards, 
                                                                                                episode_lengths=episode_lengths, 
                                                                                                success=success, 
                                                                                                traj_uid=traj_uid, 
                                                                                                tool_callings=tool_callings, 
                                                                                                config=self.config,
                                                                                                last_try=(try_count == max_try_count),
                                                                                                )
            
            total_batch_list += batch_list
            total_episode_rewards.append(episode_rewards)
            total_episode_lengths.append(episode_lengths)
            total_success.append(success)
            total_traj_uid.append(traj_uid)
            total_tool_callings.append(tool_callings)

        total_episode_rewards = np.concatenate(total_episode_rewards, axis=0)
        total_episode_lengths = np.concatenate(total_episode_lengths, axis=0)
        total_success = {key: np.concatenate([success[key] for success in total_success], axis=0) for key in total_success[0].keys()}
        total_traj_uid = np.concatenate(total_traj_uid, axis=0)
        total_tool_callings = np.concatenate(total_tool_callings, axis=0)

        return total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, total_tool_callings

    def multi_turn_loop(
            self,
            gen_batch: DataProto,
            actor_rollout_wg,
            envs: EnvironmentManagerBase,
            is_train: bool = True,
            reset_info: dict = None,
            uid_base: np.ndarray = None,
            ) -> DataProto:
        wave_mode = self.config.env.rollout.get('wave_mode', False) if is_train else False

        if is_train:
            effective_group_size = self.config.env.rollout.n

            if not wave_mode and not self.config.env.get('sppo', {}).get('enabled', False) and not self.config.env.get('onpolicy_skill', {}).get('enabled', False):
                gen_batch = gen_batch.repeat(repeat_times=effective_group_size, interleave=True)

        if wave_mode and is_train:
            wave_batch_size = self.config.env.rollout.get('wave_batch_size', 1)
            assert effective_group_size % wave_batch_size == 0, (
                f"effective_group_size ({effective_group_size}) must be divisible by "
                f"wave_batch_size ({wave_batch_size})")
            num_waves = effective_group_size // wave_batch_size

            env_num = len(gen_batch.batch)
            uid_base = np.array([str(uuid.uuid4()) for _ in range(env_num)], dtype=object)

            all_batch_list = []
            all_episode_rewards = []
            all_episode_lengths = []
            all_success = []
            all_traj_uid = []
            all_tool_callings = []
            reset_info = None

            for wave in range(num_waves):
                print(f"[wave_mode] Starting wave {wave+1}/{num_waves} "
                      f"(wave_batch_size={wave_batch_size})")

                wave_gen_batch = gen_batch.repeat(repeat_times=wave_batch_size, interleave=True)

                uid_override = np.repeat(uid_base, wave_batch_size)

                w_batch_list, w_rewards, w_lengths, w_success, w_traj_uid, w_tool_callings = \
                    self.vanilla_multi_turn_loop(
                        gen_batch=wave_gen_batch,
                        actor_rollout_wg=actor_rollout_wg,
                        envs=envs,
                        uid_override=uid_override,
                        reset_info=reset_info,
                    )

                if wave == 0:
                    reset_info = envs.get_last_reset_info()

                all_batch_list.extend(w_batch_list)
                all_episode_rewards.append(w_rewards)
                all_episode_lengths.append(w_lengths)
                all_success.append(w_success)
                all_traj_uid.append(w_traj_uid)
                all_tool_callings.append(w_tool_callings)

            total_batch_list = all_batch_list
            total_episode_rewards = np.concatenate(all_episode_rewards, axis=0)
            total_episode_lengths = np.concatenate(all_episode_lengths, axis=0)
            total_success = {key: np.concatenate([s[key] for s in all_success], axis=0) for key in all_success[0].keys()}
            total_traj_uid = np.concatenate(all_traj_uid, axis=0)
            totoal_tool_callings = np.concatenate(all_tool_callings, axis=0)

        elif self.config.algorithm.filter_groups.enable and is_train:
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings = \
                self.dynamic_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
        else:
            uid_override = None
            if uid_base is not None:
                uid_override = np.repeat(uid_base, effective_group_size)
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings = \
                self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                uid_override=uid_override,
                reset_info=reset_info,
            )
        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)
        assert len(total_batch_list) == len(totoal_tool_callings)


        if not is_train and len(total_batch_list) == 140 and getattr(envs, "gamefile", None) is not None:
            self._seen140_result = list(envs.gamefile), list(total_success["success_rate"])

        gen_batch_output: DataProto = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
            tool_callings=totoal_tool_callings,
        )

        return gen_batch_output
