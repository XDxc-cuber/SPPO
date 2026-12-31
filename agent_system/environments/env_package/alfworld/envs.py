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

import os
import re
import yaml
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torchvision.transforms as T
import ray

from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment

ALF_ACTION_LIST=["pass", "goto", "pick", "put", "open", "close", "toggle", "heat", "clean", "cool", "slice", "inventory", "examine", "look"]

def load_config_file(path):
    assert os.path.exists(path), "Invalid config file"
    with open(path) as reader:
        config = yaml.safe_load(reader)
    return config

def get_obs_image(env):
    transform = T.Compose([T.ToTensor()])
    current_frames = env.get_frames()
    image_tensors = [transform(i).cuda() for i in current_frames]
    for i in range(len(image_tensors)):
        image_tensors[i] = image_tensors[i].permute(1, 2, 0)
        image_tensors[i]*= 255
        image_tensors[i] = image_tensors[i].int()
        image_tensors[i] = image_tensors[i][:,:,[2,1,0]]
    image_tensors = torch.stack(image_tensors, dim=0)
    return image_tensors

def _game_key(game_file):
    """'<task_dir>/<trial_dir>', i.e. a game identity that does not depend on ALFWORLD_DATA."""
    parts = os.path.normpath(game_file).split(os.sep)
    return '/'.join(parts[-3:-1])


def drop_excluded_games(base_env, exclude_path):
    with open(exclude_path) as reader:
        excluded = {
            line.strip().strip('/')
            for line in reader
            if line.strip() and not line.startswith('#')
        }
    if not excluded:
        raise ValueError(f"exclude_game_files listed no games: {exclude_path}")

    kept = [g for g in base_env.game_files if _game_key(g) not in excluded]
    dropped = len(base_env.game_files) - len(kept)
    if dropped == 0:
        raise ValueError(
            f"exclude_game_files matched 0 of {len(base_env.game_files)} train games "
            f"({exclude_path}); expected '<task_dir>/<trial_dir>' keys")
    print(f"[alfworld] excluded {dropped} SFT games from the train pool "
          f"({len(base_env.game_files)} -> {len(kept)}), list={exclude_path}")
    base_env.game_files = kept
    base_env.num_games = len(kept)


def keep_included_games(base_env, include_path):
    with open(include_path) as reader:
        included = {
            line.strip().strip('/')
            for line in reader
            if line.strip() and not line.startswith('#')
        }
    if not included:
        raise ValueError(f"include_game_files listed no games: {include_path}")

    kept = [g for g in base_env.game_files if _game_key(g) in included]
    if not kept:
        raise ValueError(
            f"include_game_files matched 0 of {len(base_env.game_files)} games "
            f"({include_path}); expected '<task_dir>/<trial_dir>' keys")
    matched = len(kept)
    missing = len(included) - matched
    print(f"[alfworld] restricted pool to {matched} included games "
          f"({len(base_env.game_files)} -> {matched}), list={include_path}"
          + (f"; {missing} listed keys not in pool" if missing else ""))
    base_env.game_files = kept
    base_env.num_games = len(kept)


def compute_reward(info, multi_modal=False):
    if multi_modal:
        reward = 10.0 * float(info['won']) + float(info['goal_condition_success_rate'])
    else:
        reward = 10.0 * float(info['won'])
    return reward

class AlfworldWorker:
    """
    Ray remote actor that replaces the worker function.
    Each actor holds one environment instance.
    """

    def __init__(self, config, seed, base_env, assigned_game_file=None):
        if assigned_game_file is not None:
            self.env = base_env.init_env_single(batch_size=1, game_file=assigned_game_file)
        else:
            self.env = base_env.init_env(batch_size=1)
        self.env.seed(seed)
        self._reset_tracker()

    def _reset_tracker(self):
        """Reset the symbolic state tracker (location / holding / item states)."""
        self.history_items = {}
        self.location = "middle of a room"
        self.holding = "nothing"
        self.item_location = {}
        self.done = False

    def _tracker_infos(self):
        return {
            'obs_location': [self.location],
            'obs_holding': [self.holding],
            'items_info': [self.history_items],
            'item_location': [self.item_location],
        }

    def _update_item_location(self, old_holding):
        """Record where an object was picked up from and where it ended up."""
        obj = old_holding if old_holding != 'nothing' else self.holding
        if obj == 'nothing':
            return
        if obj not in self.item_location:
            self.item_location[obj] = {'old_location': self.location, 'new_location': self.location}
        elif old_holding == obj:
            self.item_location[obj]['new_location'] = self.location
        elif self.holding == obj:
            self.item_location[obj]['new_location'] = self.item_location[obj]['old_location']

    def _update_item_state(self, action, obs):
        """Track heat / cool / clean / slice applied to an object."""
        match = re.match(r"^(heat|cool|clean|slice)\s+([\w\s\d]+?)(?:\s+with\s+[\w\s\d]+)?$", action)
        if not match:
            return

        verb, obj = match.groups()
        obj = obj.strip()
        if verb not in obs:
            return

        state = self.history_items.setdefault(
            obj, {"heated": False, "cooled": False, "cleaned": False, "slice": False})
        if verb == "heat":
            state["heated"] = True
        elif verb == "cool":
            state["cooled"] = True
        elif verb == "clean":
            state["cleaned"] = True
        elif verb == "slice":
            state["slice"] = True

    def _update_position(self, action, obs):
        """Track the agent's location from 'go to <location>' actions."""
        match = re.match(r"^go to\s+(.+)$", action)
        if not match:
            return
        target_location = match.group(1).strip()
        if target_location in obs:
            self.location = target_location

    def _update_held_items(self, action, obs):
        """Track the object currently held from take / drop / put / move actions."""
        old_holding = self.holding

        match_take = re.match(r"^take\s+(.+?)(?:\s+from\s+.+)?$", action)
        if match_take and self.holding == 'nothing':
            obj = match_take.group(1).strip()
            if obj in obs:
                self.holding = obj

        match_drop = re.match(r"^drop\s+(.+)$", action)
        if match_drop and match_drop.group(1).strip() in obs:
            self.holding = "nothing"

        match_put = re.match(r"^(put|place)\s+(.+?)\s+(?:in/on|in|on)\s+.+$", action)
        if match_put and match_put.group(2).strip() in obs:
            self.holding = "nothing"

        match_move = re.match(r"^move\s+(.+?)(?:\s+to\s+.+)?$", action)
        if match_move:
            obj = match_move.group(1).strip()
            if self.holding == obj and obj in obs:
                self.holding = "nothing"

        if old_holding != self.holding:
            self._update_item_location(old_holding)

    def _track(self, action, obs):
        action = str(action).lower().strip()
        if ("Nothing happens" in obs) or self.done:
            return
        self._update_item_state(action, obs)
        self._update_position(action, obs)
        self._update_held_items(action, obs)

    def step(self, action):
        """Execute a step in the environment"""
        actions = [action]

        obs, scores, dones, infos = self.env.step(actions)
        self._track(action, obs[0])
        self.done = dones[0]
        infos['observation_text'] = obs
        infos.update(self._tracker_infos())
        return obs, scores, dones, infos

    def reset(self):
        """Reset the environment"""
        obs, infos = self.env.reset()
        self._reset_tracker()
        infos['observation_text'] = obs
        infos.update(self._tracker_infos())
        return obs, infos

    def reset_to_game(self, game_file):
        """Reset to a specific game file (for wave-mode replay)."""
        tw_env = self.env
        if tw_env.batch_env is not None:
            tw_env.batch_env.close()
        tw_env.batch_env.load([game_file])
        tw_env.last_commands = [None] * tw_env.batch_size
        tw_env.obs, infos = tw_env.batch_env.reset()
        self._reset_tracker()
        infos['observation_text'] = tw_env.obs
        infos.update(self._tracker_infos())
        return tw_env.obs, infos

    def getobs(self):
        """Get current observation image"""
        image = get_obs_image(self.env)
        image = image.cpu()  
        return image

class AlfworldEnvs(gym.Env):
    def __init__(self, alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
        super().__init__()
        
        if not ray.is_initialized():
            ray.init()
            
        eval_dataset = env_kwargs.get('eval_dataset', 'eval_in_distribution')
        config = load_config_file(alf_config_path)
        task_types_override = env_kwargs.get('task_types', None)
        if task_types_override is not None:
            config['env']['task_types'] = task_types_override
        env_type = config['env']['type']
        base_env = get_environment(env_type)(config, train_eval='train' if is_train else eval_dataset)
        exclude_game_files = env_kwargs.get('exclude_game_files', None)
        if is_train and exclude_game_files:
            drop_excluded_games(base_env, exclude_game_files)
        include_game_files = env_kwargs.get('include_game_files', None)
        if include_game_files:
            keep_included_games(base_env, include_game_files)
        self.multi_modal = (env_type == 'AlfredThorEnv')
        self.num_processes = env_num * group_n
        self.group_n = group_n

        env_worker = ray.remote(**resources_per_worker)(AlfworldWorker)
        self.workers = []

        if not is_train:
            game_files = base_env.game_files
            self.eval_game_files = []
            if env_kwargs.get('eval_all_games', False):
                ordered = sorted(game_files)
                if env_num != len(ordered):
                    raise ValueError(
                        f"eval_all_games needs env_num == number of games in the split "
                        f"({eval_dataset}: {len(ordered)}), got env_num={env_num}")
                for i in range(self.num_processes):
                    self.eval_game_files.append(ordered[i // group_n])
            else:
                for i in range(self.num_processes):
                    game_idx = i // group_n
                    rng = np.random.RandomState(seed + game_idx)
                    shuffled = list(game_files)
                    rng.shuffle(shuffled)
                    self.eval_game_files.append(shuffled[0])
            for i in range(self.num_processes):
                worker = env_worker.remote(config, seed + i, base_env,
                                           assigned_game_file=self.eval_game_files[i])
                self.workers.append(worker)
        else:
            self.eval_game_files = None
            for i in range(self.num_processes):
                worker = env_worker.remote(config, seed + (i // self.group_n), base_env)
                self.workers.append(worker)

        self.prev_admissible_commands = [None for _ in range(self.num_processes)]

    def step(self, actions):
        assert len(actions) <= self.num_processes, \
            f"got {len(actions)} actions but only {self.num_processes} processes"

        futures = []
        for i, worker in enumerate(self.workers[:len(actions)]):
            future = worker.step.remote(actions[i])
            futures.append(future)

        text_obs_list = []
        image_obs_list = []
        rewards_list = []
        dones_list = []
        info_list = []

        results = ray.get(futures)
        for i, (obs, scores, dones, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0]

            text_obs_list.append(obs[0])
            dones_list.append(dones[0])
            info_list.append(info)

            self.prev_admissible_commands[i] = info['admissible_commands']
            rewards_list.append(compute_reward(info, self.multi_modal))

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, rewards_list, dones_list, info_list

    def reset(self, game_files=None):
        text_obs_list = []
        image_obs_list = []
        info_list = []

        futures = []
        if game_files is not None:
            for worker, gf in zip(self.workers, game_files):
                futures.append(worker.reset_to_game.remote(gf))
        else:
            for worker in self.workers:
                futures.append(worker.reset.remote())

        results = ray.get(futures)
        for i, (obs, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0]
            text_obs_list.append(obs[0])
            self.prev_admissible_commands[i] = info['admissible_commands']
            info_list.append(info)

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, info_list

    def getobs(self):
        """
        Ask each worker to return its current frame image.
        Usually needed only for multi-modal environments; otherwise can return None.
        """
        futures = []
        for worker in self.workers:
            future = worker.getobs.remote()
            futures.append(future)

        images = ray.get(futures)
        return images

    @property
    def get_admissible_commands(self):
        """
        Simply return the prev_admissible_commands stored by the main process.
        You could also design it to fetch after each step or another method.
        """
        return self.prev_admissible_commands

    def close(self):
        """
        Close all workers
        """
        for worker in self.workers:
            ray.kill(worker)

def build_alfworld_envs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
    return AlfworldEnvs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train, env_kwargs)


def count_alfworld_games(alf_config_path, is_train=True, env_kwargs={}):
    eval_dataset = env_kwargs.get('eval_dataset', 'eval_in_distribution')
    config = load_config_file(alf_config_path)
    task_types_override = env_kwargs.get('task_types', None)
    if task_types_override is not None:
        config['env']['task_types'] = task_types_override
    env_type = config['env']['type']
    base_env = get_environment(env_type)(config, train_eval='train' if is_train else eval_dataset)
    num_games = base_env.num_games
    print(f"[count_alfworld_games] is_train={is_train}, task_types={config['env']['task_types']}, "
          f"num_games={num_games}")
    return num_games