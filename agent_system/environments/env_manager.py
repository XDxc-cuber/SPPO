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

from typing import List, Tuple, Dict, Union, Any, Optional
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import torch
import numpy as np
from functools import partial
import os
import yaml
from agent_system.environments.prompts import *
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.memory import SimpleMemory, SearchMemory
from omegaconf import OmegaConf

def parse_gamefile(infos):
    gamefile = []
    for info in infos:
        if 'extra.gamefile' in info:
            gamefile.append(info['extra.gamefile'])
        else:
            gamefile.append(None)
    return gamefile

def set_gamefile(infos, gamefile):
    for i in range(len(infos)):
        if 'extra.gamefile' in infos[i]:
            infos[i]['extra.gamefile'] = gamefile[i]
        else:
            infos[i]['extra.gamefile'] = None
    return infos

class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    SKILL_FRAMING_TEXTS = {
        'strict': "You are given a high-level strategy to guide your actions. "
                  "Follow this strategy as your plan, but choose concrete actions "
                  "from the admissible actions list.",
        'soft': "You are given a high-level strategy as a suggested plan. Follow it "
                "where it is consistent with the task and what you observe, and depart "
                "from it where it is not. Choose concrete actions from the admissible "
                "actions list.",
        'reference': "You are given a high-level strategy for reference. Take it into "
                     "account, but decide for yourself based on the task and what you "
                     "observe; you are not required to follow it. Choose concrete "
                     "actions from the admissible actions list.",
    }

    def __init__(self, envs, projection_f, config):
        self.config = config
        self.memory = SimpleMemory()
        self.guide_internalize = True
        self.exclude_hints = config.env.get('exclude_hints', False)
        self._orig_guide_internalize = True
        self._orig_exclude_hints = self.exclude_hints

        base_group_n = config.env.rollout.n if config.env.rollout.get('n', 0) > 0 else 1
        self.group_n = base_group_n
        self._contrastive_probe_mode = False
        self.sppo_enabled = bool(config.env.get('sppo', {}).get('enabled', False))
        self._standard_grpo = bool(config.env.get('standard_grpo', False))
        self._onpolicy_skill = bool(config.env.get('onpolicy_skill', {}).get('enabled', False))
        self.prompt_format = str(config.env.get('prompt_format', 'json'))
        self._graphgpo_style = self.prompt_format in ('graphgpo', 'graphgpo_nothink')
        self._augment_obs = bool(config.env.get('augment_obs', False))
        self._skill_position = str(
            config.env.get('onpolicy_skill', {}).get('skill_position', 'head')).lower()
        assert self._skill_position in ('head', 'tail'), \
            f"env.onpolicy_skill.skill_position must be 'head' or 'tail', got {self._skill_position!r}"
        assert not (self._skill_position == 'tail'
                    and self.prompt_format not in ('graphgpo', 'graphgpo_nothink')), \
            f"skill_position='tail' is only implemented for the graphgpo prompt formats, " \
            f"got {self.prompt_format!r}"
        self._skill_framing = str(
            config.env.get('onpolicy_skill', {}).get('skill_framing', 'strict')).lower()
        assert self._skill_framing in self.SKILL_FRAMING_TEXTS, \
            f"env.onpolicy_skill.skill_framing must be one of " \
            f"{tuple(self.SKILL_FRAMING_TEXTS)}, got {self._skill_framing!r}"
        framing_lagged = str(
            config.env.get('onpolicy_skill', {}).get('skill_framing_lagged', '') or '').lower()
        assert framing_lagged in ('',) + tuple(self.SKILL_FRAMING_TEXTS), \
            f"env.onpolicy_skill.skill_framing_lagged must be '' or one of " \
            f"{tuple(self.SKILL_FRAMING_TEXTS)}, got {framing_lagged!r}"
        self._skill_framing_lagged = framing_lagged or self._skill_framing
        self.sppo_prompts = self._load_sppo_prompts() if (self.sppo_enabled or self._standard_grpo or self._onpolicy_skill) else None
        self.sppo_metadata = {}
        self.initial_text_obs = []
        self._sppo_debug_printed = False

        if config.env.get('use_skills_only_memory', False):
            from agent_system.memory import SkillsOnlyMemory
            som_cfg = config.env.skills_only_memory
            self.retrieval_memory = SkillsOnlyMemory(
                skills_json_path=som_cfg.skills_json_path,
                retrieval_mode=som_cfg.get('retrieval_mode', 'template'),
                embedding_model_path=som_cfg.get('embedding_model_path', None),
                task_specific_top_k=som_cfg.get('task_specific_top_k', None),
                include_general=som_cfg.get('include_general', True),
            )
            self.retrieved_memories = None
            print(f"[AlfWorldEnvironmentManager] Skills-only memory enabled "
                  f"(mode={som_cfg.get('retrieval_mode', 'template')}, include_general={som_cfg.get('include_general', True)})")
        elif config.env.get('use_retrieval_memory', False):
            from agent_system.memory import RetrievalMemory
            self.retrieval_memory = RetrievalMemory(
                memory_json_path=config.env.retrieval_memory.json_path,
                embedding_model_name=config.env.retrieval_memory.get('embedding_model', 'Qwen/Qwen3-Embedding-0.6B'),
                device=config.env.retrieval_memory.get('device', 'cuda'),
                skills_json_path=config.env.retrieval_memory.get('skills_json_path', None)
            )
            self.retrieved_memories = None
            print(f"[AlfWorldEnvironmentManager] Retrieval memory enabled")
        else:
            self.retrieval_memory = None

        super().__init__(envs, projection_f, config)

    def set_mode(self, plain: bool):
        if plain:
            self.exclude_hints = True
            self.guide_internalize = False
        else:
            self.exclude_hints = False
            self.guide_internalize = True

    def restore_mode(self):
        self.guide_internalize = self._orig_guide_internalize
        self.exclude_hints = self._orig_exclude_hints

    def set_contrastive_probe(self, probe: bool):
        self._contrastive_probe_mode = probe

    def set_per_task_mode(self, task_modes: list):
        self._per_task_modes = task_modes

    def clear_per_task_mode(self):
        """Clear per-task mode after Phase 2."""
        self._per_task_modes = None

    @property
    def eval_game_files(self):
        """Deterministic env-index -> game file mapping (eval envs only)."""
        return getattr(self.envs, 'eval_game_files', None)

    def _augment_text_obs(self, text_obs: List[str], infos) -> List[str]:
        if not self._graphgpo_style or not self._augment_obs:
            return list(text_obs)

        augmented = []
        for i, obs in enumerate(text_obs):
            info = infos[i] if i < len(infos) else {}
            items_info = info.get('items_info', {}) or {}
            location = info.get('obs_location', 'middle of a room')
            holding = info.get('obs_holding', 'nothing')
            item_location = info.get('item_location', {}) or {}

            holding_state = ''
            for obj, states in items_info.items():
                if obj in holding:
                    holding_state += ''.join(f"{s} " for s, ok in states.items() if ok)
            if holding_state:
                holding_state = f"({holding_state.strip()})"
            elif holding != 'nothing':
                holding_state = "(unprocessed)"

            moved = ''
            for obj, loc in item_location.items():
                state = ''.join(f"{s} " for s, ok in items_info.get(obj, {}).items() if ok)
                state = f"({state.strip()})" if state else "(unprocessed)"
                if loc['old_location'] != loc['new_location'] or (state != "(unprocessed)" and holding != obj):
                    moved += f"{obj}{state} from {loc['old_location']} move to {loc['new_location']};"
            if moved:
                moved = f"History moving list by you: {moved}"

            augmented.append(
                f"{obs} Location: {location}. Items in hand (status): {holding}{holding_state}. {moved}".rstrip())
        return augmented

    _NOOP_ACTION_NAMES = ('look', 'inventory')
    _NOOP_ACTION_PREFIXES = ('examine ',)

    @classmethod
    def _is_noop_action(cls, action) -> bool:
        action = str(action).strip()
        return (action in cls._NOOP_ACTION_NAMES
                or action.startswith(cls._NOOP_ACTION_PREFIXES))

    def _anchor_obs(self, text_obs: List[str]) -> List[str]:
        """Anchor state key used by the GiGPO/GraphGPO step-level grouping."""
        if not self._graphgpo_style or not self.config.env.get('anchor_with_commands', True):
            return text_obs
        return [
            f"{obs} {','.join(sorted(commands))}"
            for obs, commands in zip(text_obs, self.envs.get_admissible_commands)
        ]

    def reset(self, kwargs, n: int = None, reset_info: dict = None):
        game_files = reset_info.get('game_files') if reset_info else None
        text_obs, image_obs, infos = self.envs.reset(game_files=game_files)
        self.gamefile = parse_gamefile(infos)
        self._last_reset_info = {'game_files': self.gamefile}
        self.sppo_metadata = reset_info or {}
        raw_text_obs = list(text_obs)
        text_obs = self._augment_text_obs(text_obs, infos)
        self.initial_text_obs = list(text_obs)
        self.memory.reset(batch_size = len(text_obs))
        self.tasks = []
        self.pre_text_obs = text_obs
        if (self.sppo_enabled or self._standard_grpo) and self.sppo_metadata.get('questions') is not None:
            self.tasks = [str(question) for question in self.sppo_metadata['questions']]
        else:
            self.extract_task(raw_text_obs)

        batch_size = len(text_obs)
        self.context_types = ['top_k'] * batch_size

        per_task_modes = getattr(self, '_per_task_modes', None)
        if per_task_modes is not None:
            for idx, mode in enumerate(per_task_modes):
                if idx < batch_size:
                    if mode == 'noskill':
                        self.context_types[idx] = 'no_skill'
            n_noskill = sum(1 for ct in self.context_types if ct == 'no_skill')
            print(f"[EnvManager DEBUG] reset: batch_size={batch_size}, per_task_modes_len={len(per_task_modes)}, "
                  f"n_noskill_in_modes={sum(1 for m in per_task_modes if m == 'noskill')}, "
                  f"n_noskill_in_context_types={n_noskill}")

        if self.retrieval_memory is not None:
            self.retrieved_memories = []

            if self.config.env.get('use_skills_only_memory', False):
                mem_config = self.config.env.skills_only_memory
            else:
                mem_config = self.config.env.retrieval_memory

            if getattr(self, '_contrastive_probe_mode', False):
                self.context_types = ['no_skill'] * batch_size

            for idx, task in enumerate(self.tasks):
                if self.context_types[idx] == 'no_skill':
                    self.retrieved_memories.append(None)
                else:
                    memories = self.retrieval_memory.retrieve(
                        task_description=task,
                        top_k=mem_config.get('top_k', 10),
                        similarity_threshold=mem_config.get('similarity_threshold', 0.7),
                        max_tokens=mem_config.get('max_tokens', 2000),
                        include_examples=mem_config.get('include_examples', False)
                    )
                    self.retrieved_memories.append(memories)
            n_none_mem = sum(1 for m in self.retrieved_memories if m is None)
            print(f"[EnvManager DEBUG] reset: retrieved_memories count={len(self.retrieved_memories)}, n_None={n_none_mem}")

        text_obs_result = self.build_text_obs(text_obs, self.envs.get_admissible_commands, init=True)
        if self.guide_internalize and isinstance(text_obs_result, tuple):
            guided_texts, plain_texts = text_obs_result
        else:
            guided_texts = text_obs_result
            plain_texts = None

        return {'text': guided_texts, 'text_plain': plain_texts, 'image': image_obs, 'anchor': self._anchor_obs(text_obs), 'context_type': self.context_types}, infos

    def get_last_reset_info(self) -> dict:
        """Return info needed to replay the same reset (for wave-mode)."""
        return getattr(self, '_last_reset_info', {})

    def _load_sppo_prompts(self) -> dict:
        prompts_path = self.config.env.get('sppo', {}).get('prompts_path', None)
        if prompts_path is None:
            prompts_path = str(Path(__file__).resolve().parents[2] / "configs" / "prompts.yaml")
        with Path(prompts_path).open("r", encoding="utf-8") as file:
            prompts = yaml.safe_load(file)
        if self.prompt_format == 'graphgpo':
            suffix = '_tail' if self._skill_position == 'tail' else ''
            return {
                "guided": prompts[f"alfworld_graphgpo_action_skill{suffix}"],
                "guided_no_his": prompts[f"alfworld_graphgpo_action_skill_no_his{suffix}"],
                "plain": prompts["alfworld_graphgpo_action"],
                "plain_no_his": prompts["alfworld_graphgpo_action_no_his"],
            }
        if self.prompt_format == 'graphgpo_nothink':
            suffix = '_tail' if self._skill_position == 'tail' else ''
            return {
                "guided": prompts[f"alfworld_graphgpo_nothink_action_skill{suffix}"],
                "guided_no_his": prompts[f"alfworld_graphgpo_nothink_action_skill_no_his{suffix}"],
                "plain": prompts["alfworld_graphgpo_nothink_action"],
                "plain_no_his": prompts["alfworld_graphgpo_nothink_action_no_his"],
            }
        return {
            "guided": prompts["sft"],
            "guided_no_his": prompts["sft"],
            "plain": prompts["student_action"],
            "plain_no_his": prompts["student_action"],
        }

    def _sppo_trajectory(self, i: int) -> str:
        text, _ = self._sppo_trajectory_with_len(i)
        return text

    def _history_window(self) -> int:
        window = int(self.config.env.get('history_window', 0))
        if window > 0:
            return window
        if self._graphgpo_style:
            return int(self.config.env.get('history_length', 2))
        return 0

    def _sppo_trajectory_with_len(self, i: int):
        if len(self.memory[i]) == 0:
            return "(empty)", 0
        window = self._history_window()
        items = self.memory[i]
        if window > 0 and len(items) > window:
            items = items[-window:]
            start_index = len(self.memory[i]) - window + 1
        else:
            start_index = 1
        lines = []
        echo_tags = self.prompt_format == 'graphgpo_nothink'
        for step_index, item in enumerate(items, start_index):
            action = item.get('action', '')
            observation = item.get('text_obs', '')
            if self._graphgpo_style:
                shown = f"<action>{action}</action>" if echo_tags and action else action
                lines.append(
                    f"[Observation {step_index}: '{observation}', Action {step_index}: '{shown}']")
            else:
                lines.append(f"Step {step_index} observation: {observation}")
                lines.append(f"Step {step_index} action: {action}")
        return "\n".join(lines), len(items)

    def _build_standard_grpo_text_obs(self, text_obs: List[str], admissible_actions: List[List[str]], init: bool = False):
        """Use the plain (no-skill) action template for standard GRPO."""
        result = []
        max_steps = int(self.config.env.get('max_steps', 30))
        graphgpo = self._graphgpo_style
        for i in range(len(text_obs)):
            if graphgpo:
                admissible = "\n ".join(f"'{action}'" for action in admissible_actions[i] if action != 'help')
            else:
                admissible = "\n".join(str(action) for action in admissible_actions[i] if action != 'help')
            trajectory, history_length = self._sppo_trajectory_with_len(i)
            fields = {
                "question": self.tasks[i],
                "initial_observation": self.initial_text_obs[i] if i < len(self.initial_text_obs) else text_obs[i],
                "step": len(self.memory[i]) + 1,
                "step_count": len(self.memory[i]),
                "history_length": history_length,
                "trajectory": trajectory,
                "observation": text_obs[i],
                "admissible_commands": admissible,
                "max_steps": max_steps,
                "skill_framing": self.SKILL_FRAMING_TEXTS[self._skill_framing],
            }
            no_history = graphgpo and (init or history_length == 0)
            template = self.sppo_prompts["plain_no_his"] if no_history else self.sppo_prompts["plain"]
            result.append(template.format(**fields))
        return result

    def _build_sppo_text_obs(self, text_obs: List[str], admissible_actions: List[List[str]], init: bool = False):
        guided_text_obs = []
        plain_text_obs = []
        skills = self.sppo_metadata.get('intervention_skills')
        if skills is None:
            skills = [""] * len(text_obs)
        quality_labels = self.sppo_metadata.get('quality_labels')
        use_plain_prompt = bool(self.sppo_metadata.get('plain_prompt_only', False))
        max_steps = int(self.config.env.get('max_steps', 30))
        graphgpo = self._graphgpo_style
        for i in range(len(text_obs)):
            if graphgpo:
                admissible = "\n ".join(f"'{action}'" for action in admissible_actions[i] if action != 'help')
            else:
                admissible = "\n".join(str(action) for action in admissible_actions[i] if action != 'help')
            trajectory, history_length = self._sppo_trajectory_with_len(i)
            row_framing = self._skill_framing
            if quality_labels is not None and i < len(quality_labels) \
                    and str(quality_labels[i]) == 'lagged':
                row_framing = self._skill_framing_lagged
            fields = {
                "skill": str(skills[i] if i < len(skills) else ""),
                "question": self.tasks[i],
                "initial_observation": self.initial_text_obs[i] if i < len(self.initial_text_obs) else text_obs[i],
                "step": len(self.memory[i]) + 1,
                "step_count": len(self.memory[i]),
                "history_length": history_length,
                "trajectory": trajectory,
                "observation": text_obs[i],
                "admissible_commands": admissible,
                "max_steps": max_steps,
                "skill_framing": self.SKILL_FRAMING_TEXTS[row_framing],
            }
            no_history = graphgpo and (init or history_length == 0)
            plain_key = "plain_no_his" if no_history else "plain"
            guided_key = "guided_no_his" if no_history else "guided"
            plain = self.sppo_prompts[plain_key].format(**fields)
            skill_str = str(skills[i] if i < len(skills) else "")
            guided = plain if (use_plain_prompt or not skill_str) else self.sppo_prompts[guided_key].format(**fields)
            guided_text_obs.append(guided)
            plain_text_obs.append(plain)

        return guided_text_obs, plain_text_obs

    def step(self, text_actions: List[str]):
        admissible_before = [{str(a) for a in pool} for pool in self.envs.get_admissible_commands]
        actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
        text_obs = self._augment_text_obs(text_obs, infos)
        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = text_obs

        text_obs_result = self.build_text_obs(text_obs, self.envs.get_admissible_commands)
        if self.guide_internalize and isinstance(text_obs_result, tuple):
            guided_texts, plain_texts = text_obs_result
        else:
            guided_texts = text_obs_result
            plain_texts = None

        if infos[0].get("extra.gamefile") is None:
            infos = set_gamefile(infos, self.gamefile)

        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])
            info['is_noop_action'] = to_numpy(
                1 if (valids[i] and self._is_noop_action(actions[i])) else 0)
            info['is_nonadmissible_action'] = to_numpy(
                1 if (valids[i] and str(actions[i]) not in admissible_before[i]) else 0)

        next_observations = {'text': guided_texts, 'text_plain': plain_texts, 'image': image_obs, 'anchor': self._anchor_obs(text_obs)}
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos
    
    def extract_task(self, text_obs: List[str]):
        for obs in text_obs:
            task_start = obs.find('Your task is to: ')
            
            if task_start != -1:
                self.tasks.append(obs[task_start + len('Your task is to: '):].strip())
            else:
                raise ValueError("Task description not found in text observation.")
        

    def build_text_obs(self, text_obs: List[str], admissible_actions: List[List[str]], init: bool = False):
        """
        This function builds the text observation for the agent.
        """
        if self.sppo_enabled or self._onpolicy_skill:
            return self._build_sppo_text_obs(text_obs, admissible_actions, init=init)

        if self._standard_grpo:
            return self._build_standard_grpo_text_obs(text_obs, admissible_actions, init=init)

        postprocess_text_obs = []
        plain_text_obs: List[str] = [] if self.guide_internalize else None

        per_task_modes = getattr(self, '_per_task_modes', None)

        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")

        for i in range(len(text_obs)):
            reformatted_admissible_actions = "\n ".join(f"'{s}'" for s in admissible_actions[i] if s != 'help')

            if per_task_modes is not None and i < len(per_task_modes):
                exclude_hints_i = (per_task_modes[i] != 'guided')
            else:
                exclude_hints_i = self.exclude_hints

            use_retrieval_i = (self.retrieval_memory is not None and
                              self.retrieved_memories is not None and
                              self.retrieved_memories[i] is not None)

            if init and use_retrieval_i:
                memory_context = self.retrieval_memory.format_for_prompt(
                    self.retrieved_memories[i], exclude_hints=exclude_hints_i
                )
                obs = ALFWORLD_TEMPLATE_WITH_MEMORY_NO_HIS.format(
                    task_description=self.tasks[i],
                    retrieved_memories=memory_context,
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )
            elif init or self.config.env.history_length <= 0:
                obs = ALFWORLD_TEMPLATE_NO_HIS.format(
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )
            elif use_retrieval_i:
                memory_context = self.retrieval_memory.format_for_prompt(
                    self.retrieved_memories[i], exclude_hints=exclude_hints_i
                )
                obs = ALFWORLD_TEMPLATE_WITH_MEMORY.format(
                    task_description=self.tasks[i],
                    retrieved_memories=memory_context,
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )
            else:
                obs = ALFWORLD_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )

            postprocess_text_obs.append(obs)

            if self.guide_internalize and use_retrieval_i:
                plain_memory_context = self.retrieval_memory.format_for_prompt(
                    self.retrieved_memories[i], exclude_hints=True
                )
                if init:
                    plain_obs = ALFWORLD_TEMPLATE_WITH_MEMORY_NO_HIS.format(
                        task_description=self.tasks[i],
                        retrieved_memories=plain_memory_context,
                        current_observation=text_obs[i],
                        admissible_actions=reformatted_admissible_actions
                    )
                else:
                    plain_obs = ALFWORLD_TEMPLATE_WITH_MEMORY.format(
                        task_description=self.tasks[i],
                        retrieved_memories=plain_memory_context,
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                        admissible_actions=reformatted_admissible_actions
                    )
                plain_text_obs.append(plain_obs)
            elif self.guide_internalize:
                plain_text_obs.append(obs)

        if self.guide_internalize:
            return postprocess_text_obs, plain_text_obs
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                gamefile = info.get("extra.gamefile")
                if gamefile:
                    self._process_gamefile(gamefile, won_value, success)
                return

    def _process_gamefile(self, gamefile, won_value, success):
        tasks = [
            "pick_and_place",
            "pick_two_obj_and_place",
            "look_at_obj_in_light",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "pick_clean_then_place_in_recep",
        ]

        for task in tasks:
            if task in gamefile:
                success[f"{task}_success_rate"].append(won_value)
                break

    def save_episode_trajectories(self, batch_data_list, infos_list):
        if self.retrieval_memory is None:
            return

        save_dir = self.config.env.retrieval_memory.get('save_dir', None)
        if save_dir is None:
            return

        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'new_memories.json')

        for env_idx in range(len(self.tasks)):
            pass


class WebshopEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.config = config
        self.memory = SimpleMemory()
        self.guide_internalize = config.env.get('guide_internalize', False)
        self.exclude_hints = config.env.get('exclude_hints', False)
        self._orig_guide_internalize = self.guide_internalize
        self._orig_exclude_hints = self.exclude_hints

        base_group_n = config.env.rollout.n if config.env.rollout.get('n', 0) > 0 else 1
        self.group_n = base_group_n
        self._contrastive_probe_mode = False

        self._onpolicy_skill = bool(config.env.get('onpolicy_skill', {}).get('enabled', False))
        self._standard_grpo = bool(config.env.get('standard_grpo', False))
        self.prompt_format = str(config.env.get('prompt_format', 'json'))
        self._graphgpo_style = self.prompt_format in ('graphgpo', 'graphgpo_nothink')
        self._skill_framing = str(
            config.env.get('onpolicy_skill', {}).get('skill_framing', 'strict')).lower()
        assert self._skill_framing in AlfWorldEnvironmentManager.SKILL_FRAMING_TEXTS, \
            f"env.onpolicy_skill.skill_framing must be one of " \
            f"{tuple(AlfWorldEnvironmentManager.SKILL_FRAMING_TEXTS)}, got {self._skill_framing!r}"
        _framing_lagged = str(
            config.env.get('onpolicy_skill', {}).get('skill_framing_lagged', '') or '').lower()
        assert _framing_lagged in ('',) + tuple(AlfWorldEnvironmentManager.SKILL_FRAMING_TEXTS)
        self._skill_framing_lagged = _framing_lagged or self._skill_framing
        if self._onpolicy_skill or self._standard_grpo:
            self.sppo_prompts = self._load_sppo_prompts()
            self.sppo_metadata = {}
            self.initial_text_obs = []
        else:
            self.sppo_prompts = None

        if config.env.get('use_skills_only_memory', False):
            from agent_system.memory import SkillsOnlyMemory
            som_cfg = config.env.skills_only_memory
            self.retrieval_memory = SkillsOnlyMemory(
                skills_json_path=som_cfg.skills_json_path,
                retrieval_mode=som_cfg.get('retrieval_mode', 'template'),
                embedding_model_path=som_cfg.get('embedding_model_path', None),
                task_specific_top_k=som_cfg.get('task_specific_top_k', None),
            )
            self.retrieved_memories = None
            print(f"[WebshopEnvironmentManager] Skills-only memory enabled "
                  f"(mode={som_cfg.get('retrieval_mode', 'template')})")
        else:
            self.retrieval_memory = None

        super().__init__(envs, projection_f, config)

    def set_mode(self, plain: bool):
        if plain:
            self.exclude_hints = True
            self.guide_internalize = False
        else:
            self.exclude_hints = False
            self.guide_internalize = True

    def restore_mode(self):
        self.guide_internalize = self._orig_guide_internalize
        self.exclude_hints = self._orig_exclude_hints

    def set_contrastive_probe(self, probe: bool):
        self._contrastive_probe_mode = probe

    def set_per_task_mode(self, task_modes: list):
        self._per_task_modes = task_modes

    def clear_per_task_mode(self):
        """Clear per-task mode after Phase 2."""
        self._per_task_modes = None

    def reset_eval_cursor(self) -> None:
        """Reset the inner envs' eval cursor for a new validation round."""
        if hasattr(self.envs, 'reset_eval_cursor'):
            self.envs.reset_eval_cursor()

    def reset(self, kwargs, n: Optional[int] = None, reset_info: dict = None) -> Dict[str, Any]:
        goal_indices = reset_info.get('goal_indices') if reset_info else None
        obs, infos = self.envs.reset(n=n, goal_indices=goal_indices)
        self._last_reset_info = {'goal_indices': self.envs.get_last_goal_indices()}
        self.tasks = self.extract_task(obs)
        obs = self.format_obs(obs)

        if self._onpolicy_skill or self._standard_grpo:
            self.sppo_metadata = reset_info or {}
            self.initial_text_obs = list(obs)
            questions = self.sppo_metadata.get('questions')
            _has_text = lambda q: q is not None and str(q).strip() != ''
            if questions is not None and any(_has_text(q) for q in questions):
                self.tasks = [str(q) if _has_text(q) else self.tasks[i]
                              for i, q in enumerate(questions)]

        batch_size = len(obs)
        self.context_types = ['top_k'] * batch_size

        per_task_modes = getattr(self, '_per_task_modes', None)
        if per_task_modes is not None:
            for idx, mode in enumerate(per_task_modes):
                if idx < batch_size:
                    if mode == 'noskill':
                        self.context_types[idx] = 'no_skill'

        if self.retrieval_memory is not None:
            mem_cfg = self.config.env.skills_only_memory
            self.retrieved_memories = []

            if getattr(self, '_contrastive_probe_mode', False):
                self.context_types = ['no_skill'] * batch_size

            for idx, task in enumerate(self.tasks):
                if self.context_types[idx] == 'no_skill':
                    self.retrieved_memories.append(None)
                else:
                    memories = self.retrieval_memory.retrieve(
                        task_description=task,
                        top_k=mem_cfg.get('top_k', 6),
                    )
                    self.retrieved_memories.append(memories)

        self.memory.reset(batch_size=len(infos))
        text_obs_result = self.build_text_obs(obs, infos, init=True)
        if (self.guide_internalize or self._onpolicy_skill) and isinstance(text_obs_result, tuple):
            guided_texts, plain_texts = text_obs_result
        else:
            guided_texts = text_obs_result
            plain_texts = None

        observations = {'text': guided_texts,
                        'text_plain': plain_texts,
                        'image': None,
                        'anchor': obs.copy(),
                        'context_type': self.context_types,
                        }
        self.pre_text_obs = obs
        return observations, infos

    def get_last_reset_info(self) -> dict:
        """Return info needed to replay the same reset (for wave-mode)."""
        return getattr(self, '_last_reset_info', {})

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)

        next_obs = self.format_obs(next_obs)

        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = next_obs

        text_obs_result = self.build_text_obs(next_obs, infos)
        if (self.guide_internalize or self._onpolicy_skill) and isinstance(text_obs_result, tuple):
            guided_texts, plain_texts = text_obs_result
        else:
            guided_texts = text_obs_result
            plain_texts = None

        next_observations = {
            'text': guided_texts,
            'text_plain': plain_texts,
            'image': None,
            'anchor': next_obs.copy(),
        }
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        if not self._graphgpo_style:
            for i in range(len(valids)):
                if not valids[i]:
                    dones[i] = True

        return next_observations, rewards, dones, infos

    def extract_task(self, text_obs: List[str]):
        tasks = []
        for obs in text_obs:
            if '[SEP]' in obs:
                parts = obs.split(" [SEP] ")
                assert parts[1] == 'Instruction:'
            else:
                parts = obs.split("\n")
                assert parts[1] == 'Instruction: '
            tasks.append(parts[2])
        return tasks
    
    def format_obs(self, text_obs):
        postprocess_text_obs = []
        for i in range(len(text_obs)):
            parts = text_obs[i].split(" [SEP] ")
            try:
                index = parts.index(self.tasks[i])
                reformatted_obs = " [SEP] ".join(f"'{p}'" for p in parts[index+1:])
            except:
                reformatted_obs = text_obs[i]

            postprocess_text_obs.append(reformatted_obs)

        return postprocess_text_obs
    
    def format_avail_actions(self, avail):
        actions = []

        for key in avail.keys():
            if key not in ["has_search_bar", "clickables"]:
                raise ValueError(f"Unknown key in available actions: {key}")

        if avail["has_search_bar"]:
            actions.append("search[<your query>]")

        for txt in avail["clickables"]:
            actions.append(f"click[{txt}]")

        return actions

    def _load_sppo_prompts(self) -> dict:
        prompts_path = self.config.env.get('sppo', {}).get('prompts_path', None)
        if prompts_path is None:
            prompts_path = self.config.env.get('onpolicy_skill', {}).get('prompts_path', None)
        if prompts_path is None:
            prompts_path = str(Path(__file__).resolve().parents[2] / "configs" / "prompts.yaml")
        with Path(prompts_path).open("r", encoding="utf-8") as file:
            prompts = yaml.safe_load(file)
        if self.prompt_format == 'graphgpo':
            return {
                "guided": prompts["webshop_graphgpo_action_skill"],
                "guided_no_his": prompts["webshop_graphgpo_action_skill_no_his"],
                "plain": prompts["webshop_graphgpo_action"],
                "plain_no_his": prompts["webshop_graphgpo_action_no_his"],
            }
        if self.prompt_format == 'graphgpo_nothink':
            return {
                "guided": prompts["webshop_graphgpo_nothink_action_skill"],
                "guided_no_his": prompts["webshop_graphgpo_nothink_action_skill_no_his"],
                "plain": prompts["webshop_graphgpo_nothink_action"],
                "plain_no_his": prompts["webshop_graphgpo_nothink_action_no_his"],
            }
        return {
            "guided": prompts["webshop_sft"],
            "guided_no_his": prompts["webshop_sft"],
            "plain": prompts["webshop_student_action"],
            "plain_no_his": prompts["webshop_student_action"],
        }

    def _history_window(self) -> int:
        window = int(self.config.env.get('history_window', 0))
        if window > 0:
            return window
        if self._graphgpo_style:
            return int(self.config.env.get('history_length', 2))
        return 0

    def _sppo_trajectory(self, i: int) -> str:
        text, _ = self._sppo_trajectory_with_len(i)
        return text

    def _sppo_trajectory_with_len(self, i: int):
        if len(self.memory[i]) == 0:
            return "(empty)", 0
        window = self._history_window()
        items = self.memory[i]
        if window > 0 and len(items) > window:
            items = items[-window:]
            start_index = len(self.memory[i]) - window + 1
        else:
            start_index = 1
        lines = []
        echo_tags = self.prompt_format == 'graphgpo_nothink'
        for step_index, item in enumerate(items, start_index):
            action = item.get('action', '')
            observation = item.get('text_obs', '')
            if self._graphgpo_style:
                shown = f"<action>{action}</action>" if echo_tags and action else action
                lines.append(
                    f"[Observation {step_index}: '{observation}', Action {step_index}: '{shown}']")
            else:
                lines.append(f"Step {step_index} observation: {observation}")
                lines.append(f"Step {step_index} action: {action}")
        return "\n".join(lines), len(items)

    def _format_admissible(self, actions: List[str]) -> str:
        if self._graphgpo_style:
            return "\n".join(f"'{action}'," for action in actions)
        return "\n".join(str(action) for action in actions)

    def _render(self, key: str, fields: dict, no_history: bool) -> str:
        """Render a template, falling back to the no-history variant when the prompt
        would be too long. GraphGPO drops the history at 13000 characters."""
        if no_history:
            return self.sppo_prompts[f"{key}_no_his"].format(**fields)
        text = self.sppo_prompts[key].format(**fields)
        if self._graphgpo_style and len(text) > 13000:
            print(f"Warning len(obs)={len(text)} is too long", flush=True)
            return self.sppo_prompts[f"{key}_no_his"].format(**fields)
        return text

    def _build_standard_grpo_text_obs(self, text_obs: List[str], infos, init: bool = False):
        """Use the plain (no-skill) action template for standard GRPO."""
        result = []
        max_steps = int(self.config.env.get('max_steps', 15))
        for i in range(len(text_obs)):
            trajectory, history_length = self._sppo_trajectory_with_len(i)
            fields = {
                "question": self.tasks[i],
                "initial_observation": self.initial_text_obs[i] if i < len(self.initial_text_obs) else text_obs[i],
                "step": len(self.memory[i]) + 1,
                "step_count": len(self.memory[i]),
                "history_length": history_length,
                "trajectory": trajectory,
                "observation": text_obs[i],
                "admissible_commands": self._format_admissible(
                    self.format_avail_actions(infos[i]['available_actions'])),
                "max_steps": max_steps,
            }
            no_history = self._graphgpo_style and (init or history_length == 0)
            result.append(self._render("plain", fields, no_history))
        return result

    def _build_sppo_text_obs(self, text_obs: List[str], infos, init: bool = False):
        """Build guided + plain text obs for on-policy skill mode."""
        guided_text_obs = []
        plain_text_obs = []
        skills = self.sppo_metadata.get('intervention_skills')
        if skills is None:
            skills = [""] * len(text_obs)
        use_plain_prompt = bool(self.sppo_metadata.get('plain_prompt_only', False))
        quality_labels = self.sppo_metadata.get('quality_labels')
        max_steps = int(self.config.env.get('max_steps', 15))
        for i in range(len(text_obs)):
            trajectory, history_length = self._sppo_trajectory_with_len(i)
            row_framing = self._skill_framing
            if quality_labels is not None and i < len(quality_labels) \
                    and str(quality_labels[i]) == 'lagged':
                row_framing = self._skill_framing_lagged
            fields = {
                "skill": str(skills[i] if i < len(skills) else ""),
                "question": self.tasks[i],
                "initial_observation": self.initial_text_obs[i] if i < len(self.initial_text_obs) else text_obs[i],
                "step": len(self.memory[i]) + 1,
                "step_count": len(self.memory[i]),
                "history_length": history_length,
                "trajectory": trajectory,
                "observation": text_obs[i],
                "admissible_commands": self._format_admissible(
                    self.format_avail_actions(infos[i]['available_actions'])),
                "max_steps": max_steps,
                "skill_framing": AlfWorldEnvironmentManager.SKILL_FRAMING_TEXTS[row_framing],
            }
            no_history = self._graphgpo_style and (init or history_length == 0)
            plain = self._render("plain", fields, no_history)
            skill_str = str(skills[i] if i < len(skills) else "")
            guided = plain if (use_plain_prompt or not skill_str) else self._render("guided", fields, no_history)
            guided_text_obs.append(guided)
            plain_text_obs.append(plain)
        return guided_text_obs, plain_text_obs
            
    def build_text_obs(self, text_obs: List[str], infos: List[List[str]], init: bool = False):
        if self._onpolicy_skill:
            return self._build_sppo_text_obs(text_obs, infos, init=init)

        if self._standard_grpo:
            return self._build_standard_grpo_text_obs(text_obs, infos, init=init)

        postprocess_text_obs = []
        plain_text_obs: List[str] = [] if self.guide_internalize else None

        per_task_modes = getattr(self, '_per_task_modes', None)

        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")

        for i in range(len(text_obs)):

            available_actions = self.format_avail_actions(infos[i]['available_actions'])
            reformatted_available_actions = "\n".join(f"'{s}'," for s in available_actions)

            if per_task_modes is not None and i < len(per_task_modes):
                exclude_hints_i = (per_task_modes[i] != 'guided')
            else:
                exclude_hints_i = self.exclude_hints

            use_retrieval_i = (
                self.retrieval_memory is not None
                and self.retrieved_memories is not None
                and self.retrieved_memories[i] is not None
            )

            if init and use_retrieval_i:
                memory_context = self.retrieval_memory.format_for_prompt(
                    self.retrieved_memories[i], exclude_hints=exclude_hints_i
                )
                obs = WEBSHOP_TEMPLATE_WITH_MEMORY_NO_HIS.format(
                    task_description=self.tasks[i],
                    retrieved_memories=memory_context,
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions
                )
            elif init or self.config.env.history_length <= 0:
                obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[i],
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions
                )
            elif use_retrieval_i:
                memory_context = self.retrieval_memory.format_for_prompt(
                    self.retrieved_memories[i], exclude_hints=exclude_hints_i
                )
                obs = WEBSHOP_TEMPLATE_WITH_MEMORY.format(
                    task_description=self.tasks[i],
                    retrieved_memories=memory_context,
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions
                )
            else:
                obs = WEBSHOP_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions
                )

            postprocess_text_obs.append(obs)

            if self.guide_internalize and use_retrieval_i:
                plain_memory_context = self.retrieval_memory.format_for_prompt(
                    self.retrieved_memories[i], exclude_hints=True
                )
                if init:
                    plain_obs = WEBSHOP_TEMPLATE_WITH_MEMORY_NO_HIS.format(
                        task_description=self.tasks[i],
                        retrieved_memories=plain_memory_context,
                        current_observation=text_obs[i],
                        available_actions=reformatted_available_actions
                    )
                else:
                    plain_obs = WEBSHOP_TEMPLATE_WITH_MEMORY.format(
                        task_description=self.tasks[i],
                        retrieved_memories=plain_memory_context,
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                        available_actions=reformatted_available_actions
                    )
                plain_text_obs.append(plain_obs)
            elif self.guide_internalize:
                plain_text_obs.append(obs)

        if self.guide_internalize:
            return postprocess_text_obs, plain_text_obs
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                score_value = float(info['task_score'])
                success['success_rate'].append(won_value)
                success['webshop_task_score (not success_rate)'].append(score_value)

                if batch_idx < len(self.tasks):
                    from agent_system.environments.env_package.webshop.envs import classify_webshop_goal
                    cat = classify_webshop_goal(self.tasks[batch_idx])
                    success[f"{cat}_success_rate"].append(won_value)
                return


def make_envs(config):
    """
    Create enviroments 
    """ 
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    wave_mode = config.env.rollout.get('wave_mode', False)
    if wave_mode:
        group_n = config.env.rollout.get('wave_batch_size', 1)
    else:
        group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)

    if "alfworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
        if config.env.env_name == 'alfworld/AlfredThorEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        elif config.env.env_name == 'alfworld/AlfredTWEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        else:
            raise ValueError(f"Unsupported environment: {config.env.env_name}")

        env_kwargs = {
            'eval_dataset': config.env.alfworld.eval_dataset,
        }
        _envs = build_alfworld_envs(alf_config_path, config.env.seed, config.data.train_batch_size, group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_alfworld_envs(alf_config_path, config.env.seed + 1000, config.data.val_batch_size, 1, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        
        projection_f = partial(alfworld_projection)
        envs = AlfWorldEnvironmentManager(_envs, projection_f, config)
        val_envs = AlfWorldEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs

    elif "webshop" in config.env.env_name.lower():
        from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection
        webshop_data_dir = os.environ.get(
            'WEBSHOP_DATA',
            os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data'),
        )
        if config.env.webshop.use_small:
            file_path = os.path.join(webshop_data_dir, 'items_shuffle_1000.json')
            attr_path = os.path.join(webshop_data_dir, 'items_ins_v2_1000.json')
        else:
            file_path = os.path.join(webshop_data_dir, 'items_shuffle.json')
            attr_path = os.path.join(webshop_data_dir, 'items_ins_v2.json')
        env_kwargs = {
                    'observation_mode': 'text',
                    'num_products': None,
                    'human_goals': config.env.webshop.human_goals,
                    'file_path': file_path,
                    'attr_path': attr_path
                    }
        _envs = build_webshop_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_webshop_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)

        projection_f = partial(webshop_projection)
        envs = WebshopEnvironmentManager(_envs, projection_f, config)
        val_envs = WebshopEnvironmentManager(_val_envs, projection_f, config)
        import time
        time.sleep((config.data.train_batch_size * group_n + config.data.val_batch_size) * 0.1)
        return envs, val_envs

    else:
        print("Environment not supported")
        exit(1)

def make_envs_sppo_alfworld(config):
    assert "alfworld" in config.env.env_name.lower(), "make_envs_sppo_alfworld only supports ALFWorld"
    from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection

    alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
    eval_dataset = 'eval_in_distribution'
    if config.env.get('standard_grpo', False):
        group_n = config.env.rollout.n if config.env.rollout.get('n', 0) > 0 else 1
    else:
        group_n = 1
    if config.env.get('onpolicy_skill', {}).get('enabled', False):
        opc = config.env.onpolicy_skill
        good_n = int(opc.get('good_skill_rollouts', 4))
        lagged_n = int(opc.get('lagged_skill_rollouts', 4))
        noskill_n = int(opc.get('noskill_rollouts', good_n + lagged_n))
        wave_games = max(1, int(opc.get('games_per_rollout_wave', 1)))
        if bool(opc.get('gate_enabled', False)):
            env_num = max(noskill_n, good_n + lagged_n) * wave_games
        else:
            env_num = (good_n + lagged_n + noskill_n) * wave_games
    else:
        env_num = config.data.train_batch_size
    resources_per_worker = config.env.get('resources_per_worker', None)
    env_kwargs = {'eval_dataset': eval_dataset}
    train_env_kwargs = dict(env_kwargs)
    exclude_train_game_files = config.env.get('exclude_train_game_files', None)
    if exclude_train_game_files:
        train_env_kwargs['exclude_game_files'] = str(exclude_train_game_files)
    _envs = build_alfworld_envs(
        alf_config_path,
        config.env.seed,
        env_num,
        group_n,
        is_train=True,
        env_kwargs=train_env_kwargs,
        resources_per_worker=resources_per_worker,
    )
    val_env_kwargs = dict(env_kwargs)
    val_include_game_files = config.env.get('val_include_game_files', None)
    if val_include_game_files:
        val_env_kwargs['eval_dataset'] = 'train'
        val_env_kwargs['include_game_files'] = str(val_include_game_files)
    eval_all_games = bool(config.env.get('eval_all_games', False))
    val_env_kwargs['eval_all_games'] = eval_all_games
    _val_envs = build_alfworld_envs(
        alf_config_path,
        config.env.seed + 1000,
        config.data.val_batch_size,
        1,
        is_train=False,
        env_kwargs=val_env_kwargs,
        resources_per_worker=resources_per_worker,
    )
    _fmt = str(config.env.get('prompt_format', 'json'))
    _contract = {'graphgpo': 'graphgpo', 'graphgpo_nothink': 'action_only'}.get(_fmt, 'json')
    projection_f = partial(alfworld_projection, contract=_contract)
    envs = AlfWorldEnvironmentManager(_envs, projection_f, config)
    val_config = deepcopy(config)
    OmegaConf.update(val_config, "env.sppo.debug_prompt_once", False, force_add=True)
    val_envs = AlfWorldEnvironmentManager(_val_envs, projection_f, val_config)
    return envs, val_envs


def make_envs_onpolicy_skill_webshop(config):
    from copy import deepcopy
    from functools import partial

    assert "webshop" in config.env.env_name.lower()

    from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection

    env_seed = config.env.seed
    group_n = 1
    opc = config.env.onpolicy_skill
    good_n = int(opc.get('good_skill_rollouts', 0) or 0)
    lagged_n = int(opc.get('lagged_skill_rollouts', 0) or 0)
    noskill_n = int(opc.get('noskill_rollouts', 0) or 0)
    if config.env.get('standard_grpo', False):
        rollout_n = int(config.env.rollout.n) if config.env.rollout.get('n', 0) > 0 else 1
        env_num = int(config.data.train_batch_size) * rollout_n
    elif good_n + lagged_n + noskill_n > 0:
        env_num = good_n + lagged_n + noskill_n
        env_num *= max(1, int(opc.get('games_per_rollout_wave', 1)))
    else:
        rollouts_per_skill = int(opc.get('rollouts_per_skill', 4))
        n_skill_groups = 4
        env_num = n_skill_groups * rollouts_per_skill
        env_num *= max(1, int(opc.get('games_per_rollout_wave', 1)))
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)

    webshop_data_dir = os.environ.get(
        'WEBSHOP_DATA',
        os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data'),
    )
    if config.env.webshop.use_small:
        file_path = os.path.join(webshop_data_dir, 'items_shuffle_1000.json')
        attr_path = os.path.join(webshop_data_dir, 'items_ins_v2_1000.json')
    elif config.env.webshop.human_goals:
        file_path = os.path.join(webshop_data_dir, 'items_shuffle_human.json')
        attr_path = os.path.join(webshop_data_dir, 'items_ins_v2_human.json')
    else:
        file_path = os.path.join(webshop_data_dir, 'items_shuffle.json')
        attr_path = os.path.join(webshop_data_dir, 'items_ins_v2.json')
    env_kwargs = {
        'observation_mode': config.env.webshop.get('observation_mode', 'text'),
        'num_products': None,
        'human_goals': config.env.webshop.human_goals,
        'file_path': file_path,
        'attr_path': attr_path,
    }

    splits_file = OmegaConf.select(config, 'env.webshop_ood.splits_file', default=None)
    if splits_file:
        import json as _json
        with open(splits_file) as _f:
            splits = _json.load(_f)
        train_goal_idxs = splits['train']['goal_idxs']
        val_goal_idxs = splits['val_id']['goal_idxs']
        train_goal_idxs, val_goal_idxs = list(train_goal_idxs), list(val_goal_idxs)
    else:
        train_goal_idxs = None
        val_goal_idxs = None

    _envs = build_webshop_envs(
        seed=env_seed,
        env_num=env_num,
        group_n=group_n,
        is_train=True,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker,
        precomputed_goal_idxs=train_goal_idxs,
    )

    val_batch_size = config.data.val_batch_size
    _val_envs = build_webshop_envs(
        seed=env_seed,
        env_num=val_batch_size,
        group_n=1,
        is_train=False,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker,
        precomputed_goal_idxs=val_goal_idxs,
    )

    _fmt = str(config.env.get('prompt_format', 'json'))
    _contract = {'graphgpo': 'graphgpo', 'graphgpo_nothink': 'action_only'}.get(_fmt, 'json')
    projection_f = partial(webshop_projection, contract=_contract)
    envs = WebshopEnvironmentManager(_envs, projection_f, config)

    config_val = deepcopy(config)
    OmegaConf.update(config_val, "env.sppo.debug_prompt_once", False, force_add=True)
    val_envs = WebshopEnvironmentManager(_val_envs, projection_f, config_val)

    val_size = _val_envs.get_goal_count()
    print(f"[make_envs_onpolicy_skill_webshop] train_batch_size={config.data.train_batch_size}, "
          f"val_size={val_size}, val_batch_size={val_batch_size}")
    return envs, val_envs, val_size
