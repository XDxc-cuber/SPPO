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
import ray
import gym
import numpy as np
from typing import List, Optional, Dict



def classify_webshop_goal(instruction_text: str) -> str:
    """Classify a WebShop goal into one of 7 categories using keyword matching.

    Mirrors the logic in ``SkillsOnlyMemory._detect_task_type`` for WebShop.
    """
    goal = instruction_text.lower()
    if any(kw in goal for kw in [
        'shirt', 'dress', 'jacket', 'pant', 'coat', 'sweater',
        'blouse', 'clothing', 'clothes', 't-shirt',
    ]):
        return 'apparel'
    elif any(kw in goal for kw in [
        'shoe', 'boot', 'sneaker', 'sandal', 'heel', 'slipper', 'footwear',
    ]):
        return 'footwear'
    elif any(kw in goal for kw in [
        'laptop', 'phone', 'computer', 'tablet', 'charger',
        'cable', 'headphone', 'speaker', 'camera', 'electronic',
    ]):
        return 'electronics'
    elif any(kw in goal for kw in [
        'necklace', 'ring', 'bracelet', 'earring', 'watch',
        'jewelry', 'bag', 'purse', 'wallet',
    ]):
        return 'accessories'
    elif any(kw in goal for kw in [
        'furniture', 'lamp', 'curtain', 'pillow', 'bedding',
        'decor', 'candle', 'vase', 'rug',
    ]):
        return 'home_decor'
    elif any(kw in goal for kw in [
        'cream', 'lotion', 'shampoo', 'conditioner', 'moisturizer',
        'serum', 'makeup', 'beauty', 'vitamin', 'supplement',
    ]):
        return 'beauty_health'
    else:
        return 'other'



def farthest_point_sampling(
    texts: List[str],
    n_samples: int,
    embedding_model_path: str,
    seed: int = 42,
) -> List[int]:
    from sentence_transformers import SentenceTransformer

    if n_samples >= len(texts):
        return list(range(len(texts)))

    model = SentenceTransformer(embedding_model_path)
    embeddings = model.encode(texts, normalize_embeddings=True,
                              show_progress_bar=False, batch_size=256)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    rng = np.random.RandomState(seed)
    N = len(texts)
    selected: List[int] = [int(rng.randint(N))]
    min_dist = np.full(N, np.inf, dtype=np.float32)

    for _ in range(n_samples - 1):
        last = selected[-1]
        dist_to_last = 1.0 - embeddings @ embeddings[last]
        np.minimum(min_dist, dist_to_last, out=min_dist)
        min_dist[selected] = -1.0
        selected.append(int(np.argmax(min_dist)))

    del model
    return selected



class WebshopWorker:
    """Ray remote actor that replaces the worker function.
    Each actor hosts a *WebAgentTextEnv* instance.
    """
    
    def __init__(self, seed, env_kwargs):
        import sys
        import os
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), 'webshop'))
        sys.path.append(project_root)
        from web_agent_site.envs import WebAgentTextEnv  # noqa: WPS433 (runtime import)
        
        env_kwargs['seed'] = seed
        self.env = gym.make('WebAgentTextEnv-v0', disable_env_checker=True, **env_kwargs)
    
    def step(self, action):
        """Execute a step in the environment"""
        obs, reward, done, info = self.env.step(action)
        info = dict(info or {})
        info['available_actions'] = self.env.get_available_actions()
        info['task_score'] = reward

        info['won'] = bool(done and reward == 1.0)
        reward = 10.0 if (done and reward == 1.0) else 0.0

        return obs, reward, done, info
    
    def reset(self, idx):
        """Reset the environment with given session index"""
        obs, info = self.env.reset(session=idx)
        info = dict(info or {})
        info['available_actions'] = self.env.get_available_actions()
        info['won'] = False
        goal = self.env.server.user_sessions[self.env.session]['goal']
        asin = goal.get('asin', '')
        product_info = self.env.server.product_item_dict.get(asin, {})
        info['goal_attrs'] = {
            'instruction_text': goal['instruction_text'],
            'attributes': goal.get('attributes', []),
            'goal_options': goal.get('goal_options', []),
            'price_upper': goal.get('price_upper', -1),
            'name': goal.get('name', ''),
            'asin': asin,
            'asin_title': product_info.get('Title', ''),
            'asin_price': product_info.get('Price', ''),
            'asin_options': product_info.get('options', {}),
            'asin_description': product_info.get('Description', ''),
            'asin_bullet_points': product_info.get('BulletPoints', []),
        }
        return obs, info
    
    def render(self, mode_for_render):
        """Render the environment"""
        rendered = self.env.render(mode=mode_for_render)
        return rendered
    
    def get_available_actions(self):
        """Get available actions"""
        return self.env.get_available_actions()
    
    def get_goals(self):
        """Get environment goals"""
        return self.env.server.goals
    
    def close(self):
        """Close the environment"""
        self.env.close()



class WebshopMultiProcessEnv(gym.Env):
    def __init__(
        self,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: dict,
        is_train: bool = True,
        env_kwargs: dict = None,
        filter_categories: Optional[List[str]] = None,
        split: Optional[str] = None,
        downsample_other: Optional[Dict] = None,
        precomputed_goal_idxs: Optional[List[int]] = None,
    ) -> None:
        super().__init__()

        if not ray.is_initialized():
            ray.init()

        self.group_n = group_n
        self.is_train = is_train
        if not is_train: assert group_n == 1

        self._rng = np.random.RandomState(seed)

        self._env_kwargs = env_kwargs if env_kwargs is not None else {'observation_mode': 'text', 'num_products': None}

        env_worker_cls = ray.remote(**resources_per_worker)(WebshopWorker).options(
            scheduling_strategy="SPREAD")
        probe_worker = env_worker_cls.remote(seed, self._env_kwargs)
        self._seed = seed
        self._env_worker_cls = env_worker_cls

        if precomputed_goal_idxs is not None:
            self.goal_idxs = list(precomputed_goal_idxs)
            print(f"[WebshopEnv] Loaded precomputed goal indices: "
                  f"{len(self.goal_idxs)} goals, is_train={is_train}")
        else:
            goals = ray.get(probe_worker.get_goals.remote())

            if split is not None:
                if split == 'train':
                    base_idxs = list(range(1500, len(goals)))
                elif split == 'test+eval':
                    base_idxs = list(range(0, 1500))
                elif split == 'all':
                    base_idxs = list(range(len(goals)))
                else:
                    raise ValueError(f"Unknown split: {split!r}")
            else:
                if not self.is_train:
                    base_idxs = list(range(500))
                else:
                    base_idxs = list(range(500, len(goals)))

            if filter_categories is not None:
                filter_set = set(filter_categories)
                filtered = []
                other_idxs = []
                category_counts = {}
                for idx in base_idxs:
                    instruction = goals[idx].get('instruction_text', '')
                    cat = classify_webshop_goal(instruction)
                    category_counts[cat] = category_counts.get(cat, 0) + 1
                    if cat in filter_set:
                        if cat == 'other':
                            other_idxs.append(idx)
                        else:
                            filtered.append(idx)

                if downsample_other is not None and len(other_idxs) > downsample_other['n']:
                    n_target = downsample_other['n']
                    cache_file = downsample_other.get('cache_file', None)
                    loaded_from_cache = False

                    if cache_file and os.path.isfile(cache_file):
                        import json as _json
                        with open(cache_file) as _f:
                            cache = _json.load(_f)
                        cached_set = set(cache['selected_goal_idxs'])
                        other_idxs = [i for i in other_idxs if i in cached_set]
                        loaded_from_cache = True
                        print(f"[WebshopEnv] Loaded FPS cache: {cache_file} "
                              f"({len(cached_set)} cached, {len(other_idxs)} matched)")
                    else:
                        emb_path = downsample_other['embedding_model_path']
                        other_texts = [goals[i]['instruction_text'] for i in other_idxs]
                        print(f"[WebshopEnv] FPS downsampling 'other': {len(other_idxs)} -> {n_target} "
                              f"(embedding_model={emb_path})")
                        selected_local = farthest_point_sampling(
                            other_texts, n_target, emb_path, seed=seed)
                        other_idxs = [other_idxs[j] for j in selected_local]

                filtered.extend(other_idxs)
                self.goal_idxs = filtered
                print(f"[WebshopEnv] split={split}, filter_categories={filter_categories}, "
                      f"is_train={is_train}, "
                      f"category distribution (before filter): {category_counts}, "
                      f"goals after filter: {len(filtered)}/{len(base_idxs)}"
                      f"{f', other downsampled to {len(other_idxs)}' if downsample_other else ''}")
            else:
                self.goal_idxs = base_idxs

        MAX_EVAL_WORKERS = int(os.environ.get('WEBSHOP_MAX_EVAL_WORKERS', 64))
        if not is_train:
            effective_max = min(len(self.goal_idxs), MAX_EVAL_WORKERS)
            if env_num > effective_max:
                print(f"[WebshopEnv] Eval mode: clamping env_num {env_num} -> {effective_max} "
                      f"(max_workers={MAX_EVAL_WORKERS}, available_goals={len(self.goal_idxs)})")
                env_num = effective_max

        self.env_num = env_num
        self.num_processes = env_num * group_n

        self._eval_cursor = 0

        self._workers = [probe_worker]
        for i in range(1, self.num_processes):
            worker = env_worker_cls.remote(seed, self._env_kwargs)
            self._workers.append(worker)

        print(f"[WebshopEnv] goal_idxs: {len(self.goal_idxs)} goals, "
              f"env_num: {self.env_num}, num_processes: {self.num_processes}")

    def get_goal_count(self) -> int:
        """Return the number of goals available after filtering."""
        return len(self.goal_idxs)

    def reset_eval_cursor(self) -> None:
        """Reset the eval cursor to 0 for a new validation round."""
        self._eval_cursor = 0


    def step(self, actions: list[str]):
        n_actions = len(actions)
        if n_actions > self.num_processes:
            raise ValueError(
                f'Too many actions: got {n_actions}, max {self.num_processes}',
            )

        futures = []
        for worker, action in zip(self._workers[:n_actions], actions):
            future = worker.step.remote(action)
            futures.append(future)

        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for obs, reward, done, info in results:
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)

        return obs_list, reward_list, done_list, info_list

    def reset(self, n: Optional[int] = None, goal_indices: Optional[List[int]] = None):
        if self.is_train:
            if goal_indices is not None:
                idx = np.array(goal_indices)
            else:
                idx = self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)
            self._last_goal_indices = idx.tolist()
            use_n = self.env_num
        else:
            use_n = n if n is not None else self.env_num
            assert use_n <= self.env_num, (
                f"Requested n={use_n} exceeds env_num={self.env_num}")
            idx = self._rng.choice(self.goal_idxs, size=use_n, replace=False)

        idx = np.repeat(idx, self.group_n).tolist()
        num_to_reset = use_n * self.group_n

        futures = []
        for worker, i in zip(self._workers[:num_to_reset], idx):
            future = worker.reset.remote(i)
            futures.append(future)

        results = ray.get(futures)
        obs_list, info_list = [], []
        for obs, info in results:
            obs_list.append(obs)
            info_list.append(info)

        return obs_list, info_list

    def get_last_goal_indices(self) -> Optional[List[int]]:
        """Return goal indices used by the last train-mode reset (for wave replay)."""
        return getattr(self, '_last_goal_indices', None)


    def render(self, mode: str = 'text', env_idx: int = None):
        if env_idx is not None:
            future = self._workers[env_idx].render.remote(mode)
            return ray.get(future)

        futures = []
        for worker in self._workers:
            future = worker.render.remote(mode)
            futures.append(future)
        
        return ray.get(futures)


    def recreate_workers(self):
        if getattr(self, '_closed', False):
            return
        close_futures = []
        for w in self._workers:
            try:
                close_futures.append(w.close.remote())
            except Exception:
                pass
        try:
            ray.get(close_futures)
        except Exception:
            pass
        for w in self._workers:
            try:
                ray.kill(w)
            except Exception:
                pass
        self._workers = [self._env_worker_cls.remote(self._seed, self._env_kwargs)
                         for _ in range(self.num_processes)]
        print(f"[WebshopEnv] recreate_workers: respawned {self.num_processes} actors "
              f"(leak reclaim)", flush=True)

    def close(self):
        if getattr(self, '_closed', False):
            return

        close_futures = []
        for worker in self._workers:
            future = worker.close.remote()
            close_futures.append(future)
        
        ray.get(close_futures)
        
        for worker in self._workers:
            ray.kill(worker)
            
        self._closed = True

    def __del__(self):  # noqa: D401
        self.close()



def build_webshop_envs(
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: dict,
    is_train: bool = True,
    env_kwargs: dict = None,
    filter_categories: Optional[List[str]] = None,
    split: Optional[str] = None,
    downsample_other: Optional[Dict] = None,
    precomputed_goal_idxs: Optional[List[int]] = None,
):
    """Mirror *build_sokoban_envs* so higher‑level code can swap seamlessly."""
    return WebshopMultiProcessEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs,
        filter_categories=filter_categories,
        split=split,
        downsample_other=downsample_other,
        precomputed_goal_idxs=precomputed_goal_idxs,
    )