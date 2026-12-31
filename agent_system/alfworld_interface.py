
import json
import os
import random
import re
import sys
import yaml
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv  # noqa: E402

DEFAULT_CONFIG_PATH = os.path.join(_HERE, "environments", "env_package", "alfworld", "configs", "config_tw.yaml")

TASK_TYPE_NAMES = {
    1: "pick_and_place_simple",
    2: "look_at_obj_in_light",
    3: "pick_clean_then_place_in_recep",
    4: "pick_heat_then_place_in_recep",
    5: "pick_cool_then_place_in_recep",
    6: "pick_two_obj_and_place",
}



def _load_config(config_path: str, max_steps: int) -> Dict:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    config["env"]["type"] = "AlfredTWEnv"

    config["dagger"]["training"]["max_nb_steps_per_episode"] = max_steps
    config["rl"]["training"]["max_nb_steps_per_episode"] = max_steps

    return config


def _parse_task(obs: str) -> str:
    return obs.partition("Your task is to: ")[-1].strip()


def _extract_task_desc(grammar: str) -> str:
    match = re.search(r"Your task is to:\s*([^\"\\n]+)", grammar, re.IGNORECASE)
    if match:
        return match.group(1).strip().rstrip('"').rstrip(".").strip()
    return ""


def load_game_sample(game_file: str) -> Dict:
    with open(game_file, encoding="utf-8") as fp:
        data = json.load(fp)
    walkthrough = data.get("walkthrough", [])
    if not walkthrough:
        raise ValueError(f"No walkthrough found in game file: {game_file}")
    task = _extract_task_desc(data.get("grammar", ""))
    if not task:
        task = os.path.basename(os.path.dirname(game_file))
    return {
        "question_id": game_file,
        "question": task,
        "reference_answer": "\n".join(str(step) for step in walkthrough),
        "game_file": game_file,
        "walkthrough": walkthrough,
    }


def load_game_samples(
    game_files: List[str],
    max_games: Optional[int] = None,
    seed: Optional[int] = None,
    shuffle: bool = False,
) -> List[Dict]:
    selected = list(game_files)
    if shuffle:
        random.Random(seed).shuffle(selected)
    if max_games is not None:
        selected = selected[:max_games]
    return [load_game_sample(game_file) for game_file in selected]


def _check_alfworld_data():
    data_root = os.environ.get("ALFWORLD_DATA", os.path.expanduser("~/.cache/alfworld"))
    if not os.path.isdir(data_root):
        raise FileNotFoundError(f"Set ALFWORLD_DATA to the game directory. Missing directory {data_root}")


class ALFWorldSingleEnv:

    def __init__(
        self,
        config_path: str = DEFAULT_CONFIG_PATH,
        split: str = "eval_in_distribution",
        max_steps: int = 50,
        task_types: Optional[List[int]] = None,
        shuffle: bool = False,
        seed: Optional[int] = None,
    ):
        _check_alfworld_data()

        self.config = _load_config(config_path, max_steps)
        self.max_steps = max_steps
        self.split = split
        self.shuffle = shuffle
        self._rng = random.Random(seed)

        if task_types is not None:
            self.config["env"]["task_types"] = task_types

        self._alfred_env = AlfredTWEnv(self.config, train_eval=split)
        self.game_files: List[str] = self._alfred_env.game_files
        self.num_games: int = self._alfred_env.num_games

        self._env = None
        self._step_count: int = 0
        self._done: bool = True

    def _ensure_env(self):
        if self._env is None:
            self._env = self._alfred_env.init_env(batch_size=1)

    def ensure_init(self):
        self._ensure_env()


    def list_games(self) -> List[str]:
        return self.game_files

    def reset(self) -> Dict:
        self._ensure_env()
        obs_list, infos = self._env.reset()
        self._step_count = 0
        self._done = False

        obs = obs_list[0]
        return {
            "observation": obs,
            "task": _parse_task(obs),
            "admissible_commands": infos["admissible_commands"][0],
            "game_file": infos["extra.gamefile"][0],
            "step": 0,
        }

    def step(self, action: str) -> Dict:
        if self._done:
            raise RuntimeError("Call reset() to start a new episode.")

        obs_list, _scores, dones, infos = self._env.step([action])
        self._step_count += 1

        done = bool(dones[0])
        self._done = done

        return {
            "observation": obs_list[0],
            "admissible_commands": infos["admissible_commands"][0],
            "won": bool(infos["won"][0]),
            "done": done,
            "step": self._step_count,
        }

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()



class ALFWorldSpecificGameEnv:

    def __init__(
        self,
        config_path: str = DEFAULT_CONFIG_PATH,
        max_steps: int = 50,
    ):
        _check_alfworld_data()
        self.config_path = config_path
        self.max_steps = max_steps
        self._env = None
        self._reset_count = 0
        self._step_count: int = 0
        self._done: bool = True
        self._current_game_file: Optional[str] = None

    def reset(self, game_file: str) -> Dict:
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler,
            AlfredInfos,
        )

        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

        self._current_game_file = game_file

        request_infos = textworld.EnvInfos(
            won=True,
            admissible_commands=True,
            extras=["gamefile"],
        )
        self._reset_count += 1
        env_id = textworld.gym.register_games(
            [game_file],
            request_infos,
            batch_size=1,
            asynchronous=False,
            max_episode_steps=self.max_steps,
            wrappers=[AlfredDemangler(), AlfredInfos],
            name=f"alfworld_specific_{id(self)}_{self._reset_count}",
        )
        self._env = textworld.gym.make(env_id)

        obs_list, infos = self._env.reset()
        self._step_count = 0
        self._done = False

        obs = obs_list[0]
        return {
            "observation": obs,
            "task": _parse_task(obs),
            "admissible_commands": infos["admissible_commands"][0],
            "game_file": game_file,
            "step": 0,
        }

    def step(self, action: str) -> Dict:
        if self._done:
            raise RuntimeError("Call reset(game_file) to start a new game.")
        if self._env is None:
            raise RuntimeError("Call reset(game_file) before step().")

        obs_list, _scores, dones, infos = self._env.step([action])
        self._step_count += 1

        done = bool(dones[0])
        self._done = done

        return {
            "observation": obs_list[0],
            "admissible_commands": infos["admissible_commands"][0],
            "won": bool(infos["won"][0]),
            "done": done,
            "step": self._step_count,
        }

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()



class ALFWorldBatchEnv:

    def __init__(
        self,
        config_path: str = DEFAULT_CONFIG_PATH,
        split: str = "eval_in_distribution",
        batch_size: int = 8,
        max_steps: int = 50,
        task_types: Optional[List[int]] = None,
    ):
        _check_alfworld_data()

        self.config = _load_config(config_path, max_steps)
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.split = split

        if task_types is not None:
            self.config["env"]["task_types"] = task_types

        alfred_env = AlfredTWEnv(self.config, train_eval=split)
        self.game_files: List[str] = alfred_env.game_files
        self.num_games: int = alfred_env.num_games

        self._env = alfred_env.init_env(batch_size=batch_size)
        self._step_counts: List[int] = [0] * batch_size


    def list_games(self) -> List[str]:
        return self.game_files

    def reset(self) -> List[Dict]:
        obs_list, infos = self._env.reset()
        self._step_counts = [0] * self.batch_size

        results = []
        for i in range(self.batch_size):
            obs = obs_list[i]
            results.append({
                "observation": obs,
                "task": _parse_task(obs),
                "admissible_commands": infos["admissible_commands"][i],
                "game_file": infos["extra.gamefile"][i],
                "step": 0,
            })
        return results

    def step(self, actions: List[str]) -> List[Dict]:
        assert len(actions) == self.batch_size, (
            f"Expected {self.batch_size} actions, got {len(actions)}"
        )

        obs_list, _scores, dones, infos = self._env.step(actions)

        results = []
        for i in range(self.batch_size):
            self._step_counts[i] += 1
            results.append({
                "observation": obs_list[i],
                "admissible_commands": infos["admissible_commands"][i],
                "won": bool(infos["won"][i]),
                "done": bool(dones[i]),
                "step": self._step_counts[i],
            })
        return results

    def close(self):
        self._env.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
