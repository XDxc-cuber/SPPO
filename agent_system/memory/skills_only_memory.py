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
import os
from typing import Dict, Any, List, Optional
from .base import BaseMemory


class SkillsOnlyMemory(BaseMemory):


    def __init__(
        self,
        skills_json_path: str,
        retrieval_mode: str = "template",
        embedding_model_path: Optional[str] = None,
        task_specific_top_k: Optional[int] = None,
        include_general: bool = True,
    ):
        if retrieval_mode not in ("template", "embedding"):
            raise ValueError(
                f"retrieval_mode must be 'template' or 'embedding', got '{retrieval_mode}'"
            )

        if not os.path.exists(skills_json_path):
            raise FileNotFoundError(f"Skills file not found: {skills_json_path}")

        with open(skills_json_path, 'r') as f:
            self.skills = json.load(f)

        self.retrieval_mode = retrieval_mode
        self.embedding_model_path = embedding_model_path or "Qwen/Qwen3-Embedding-0.6B"
        self.task_specific_top_k = task_specific_top_k
        self.include_general = include_general

        self._embedding_model = None
        self._skill_embeddings_cache: Optional[Dict] = None

        n_general = len(self.skills.get('general_skills', []))
        n_task = sum(len(v) for v in self.skills.get('task_specific_skills', {}).values())
        n_mistakes = len(self.skills.get('common_mistakes', []))
        print(
            f"[SkillsOnlyMemory] Loaded skills: {n_general} general, "
            f"{n_task} task-specific, {n_mistakes} mistakes  "
            f"| retrieval_mode={retrieval_mode}"
        )

        if retrieval_mode == "embedding":
            self._compute_skill_embeddings()


    def _detect_task_type(self, task_description: str) -> str:
        task_specific = self.skills.get('task_specific_skills', {})
        goal = task_description.lower()

        if 'pick_and_place' in task_specific or 'clean' in task_specific:
            if 'look at' in goal and 'under' in goal:
                return 'look_at_obj_in_light'
            elif 'clean' in goal:
                return 'clean'
            elif 'heat' in goal:
                return 'heat'
            elif 'cool' in goal:
                return 'cool'
            elif 'examine' in goal or 'find' in goal:
                return 'examine'
            else:
                return 'pick_and_place'


        else:
            return next(iter(task_specific), 'unknown')


    def _get_embedding_model(self):
        """Lazy-load the SentenceTransformer model (thread-safe for single process)."""
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for embedding retrieval. "
                    "Install with: pip install sentence-transformers"
                )
            print(f"[SkillsOnlyMemory] Loading embedding model: {self.embedding_model_path}")
            self._embedding_model = SentenceTransformer(self.embedding_model_path)
            print("[SkillsOnlyMemory] Embedding model ready.")
        return self._embedding_model

    @staticmethod
    def _skill_to_text(skill: Dict[str, Any]) -> str:
        """Concatenate the skill fields most useful for semantic matching."""
        parts = []
        for field in ('title', 'principle', 'when_to_apply'):
            val = skill.get(field, '').strip()
            if val:
                parts.append(val)
        return ". ".join(parts)

    def _compute_skill_embeddings(self) -> Dict:
        if self._skill_embeddings_cache is not None:
            return self._skill_embeddings_cache

        import numpy as np

        general_items = [
            ('general', None, s)
            for s in self.skills.get('general_skills', [])
        ]
        task_items = [
            ('task_specific', task_type, s)
            for task_type, skills in self.skills.get('task_specific_skills', {}).items()
            for s in skills
        ]
        all_items = general_items + task_items
        texts = [self._skill_to_text(item[2]) for item in all_items]

        model = self._get_embedding_model()
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        self._skill_embeddings_cache = {
            'items': all_items,
            'embeddings': embeddings,
            'n_general': len(general_items),
        }
        print(
            f"[SkillsOnlyMemory] Cached embeddings for {len(all_items)} skills "
            f"({len(general_items)} general + {len(task_items)} task-specific)"
        )
        return self._skill_embeddings_cache

    def _embedding_retrieve(
        self,
        task_description: str,
        top_k_general: int,
        top_k_task_specific: int,
    ):
        import numpy as np

        cache = self._compute_skill_embeddings()
        model = self._get_embedding_model()

        query_emb = model.encode(
            [task_description],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]

        sims = cache['embeddings'] @ query_emb

        n_general = cache['n_general']
        general_sims = sims[:n_general]
        task_sims = sims[n_general:]

        if top_k_general > 0:
            general_idx = np.argsort(general_sims)[::-1][:top_k_general]
            general_skills = [cache['items'][int(i)][2] for i in general_idx]
        else:
            general_skills = []

        task_idx = np.argsort(task_sims)[::-1][:top_k_task_specific]
        task_skills = [cache['items'][n_general + int(i)][2] for i in task_idx]

        return general_skills, task_skills


    def retrieve(
        self,
        task_description: str,
        top_k: int = 6,
        **kwargs,
    ) -> Dict[str, Any]:
        common_mistakes = self.skills.get('common_mistakes', [])

        if self.retrieval_mode == "embedding":
            ts_top_k = self.task_specific_top_k if self.task_specific_top_k is not None else top_k
            general_skills = self.skills.get('general_skills', []) if self.include_general else []
            returned_mistakes = common_mistakes if self.include_general else []
            _, task_skills = self._embedding_retrieve(
                task_description=task_description,
                top_k_general=0,
                top_k_task_specific=ts_top_k,
            )
            task_type = self._detect_task_type(task_description)
            return {
                'general_skills': general_skills,
                'task_specific_skills': task_skills,
                'mistakes_to_avoid': returned_mistakes,
                'task_type': task_type,
                'task_specific_examples': [],
                'retrieval_mode': 'embedding',
            }

        task_type = self._detect_task_type(task_description)

        all_general = self.skills.get('general_skills', [])
        dynamic_skills = [s for s in all_general if s.get('skill_id', '').startswith('dyn_')]
        static_skills = [s for s in all_general if not s.get('skill_id', '').startswith('dyn_')]
        n_static = max(0, top_k - len(dynamic_skills))
        general_skills = dynamic_skills + static_skills[:n_static]

        all_task_skills = self.skills.get('task_specific_skills', {}).get(task_type, [])

        if self.task_specific_top_k is not None:
            task_skills = all_task_skills[:self.task_specific_top_k]
        else:
            task_skills = all_task_skills

        return {
            'general_skills': general_skills,
            'task_specific_skills': task_skills,
            'mistakes_to_avoid': common_mistakes,
            'task_type': task_type,
            'task_specific_examples': [],
            'retrieval_mode': 'template',
        }

    def format_for_prompt(self, retrieved_memories: Dict[str, Any], exclude_hints: bool = False) -> str:
        sections = []
        task_type = retrieved_memories.get('task_type', 'unknown')
        mode = retrieved_memories.get('retrieval_mode', 'template')

        task_skills = retrieved_memories.get('task_specific_skills', [])
        if task_skills:
            if mode == "embedding":
                section_title = "### Task-Relevant Skills"
            else:
                task_name = task_type.replace('_', ' ').title()
                section_title = f"### {task_name} Skills"
            lines = [section_title]
            for skill in task_skills:
                title = skill.get('title', '')
                principle = skill.get('principle', '')
                when = skill.get('when_to_apply', '')
                lines.append(f"- **{title}**: {principle}")
                if when:
                    lines.append(f"  _Apply when: {when}_")
            sections.append("\n".join(lines))

        if not exclude_hints:
            general_skills = retrieved_memories.get('general_skills', [])
            if general_skills:
                lines = ["### General Principles"]
                for skill in general_skills:
                    title = skill.get('title', '')
                    principle = skill.get('principle', '')
                    lines.append(f"- **{title}**: {principle}")
                sections.append("\n".join(lines))

            mistakes = retrieved_memories.get('mistakes_to_avoid', [])
            if mistakes:
                lines = ["### Mistakes to Avoid"]
                for mistake in mistakes:
                    desc = mistake.get('description', '')
                    fix = mistake.get('how_to_avoid', '')
                    if desc:
                        lines.append(f"- **Don't**: {desc}")
                        if fix:
                            lines.append(f"  **Instead**: {fix}")
                sections.append("\n".join(lines))

        return "\n\n".join(sections) if sections else "No relevant skills found for this task."


    def reset(self, batch_size: int):
        pass

    def store(self, record: Dict[str, List[Any]]):
        pass

    def fetch(self, step: int):
        pass

    def __len__(self):
        return (
            len(self.skills.get('general_skills', [])) +
            sum(len(v) for v in self.skills.get('task_specific_skills', {}).values()) +
            len(self.skills.get('common_mistakes', []))
        )

    def __getitem__(self, idx: int):
        return self.skills


    def add_skills(self, new_skills: List[Dict], category: str = 'general') -> int:
        added = 0
        existing_ids = self._get_all_skill_ids()

        for skill in new_skills:
            skill_id = skill.get('skill_id')
            if skill_id in existing_ids:
                print(f"[SkillsOnlyMemory] Skipping duplicate skill: {skill_id}")
                continue

            if category == 'general':
                self.skills.setdefault('general_skills', []).append(skill)
            else:
                self.skills.setdefault('task_specific_skills', {}).setdefault(category, []).append(skill)
            added += 1
            print(f"[SkillsOnlyMemory] Added skill: {skill_id} - {skill.get('title', 'N/A')}")

        if added > 0:
            self._skill_embeddings_cache = None

        return added

    def remove_skill(self, skill_id: str) -> bool:
        """Remove a skill by ID and invalidate the embedding cache."""
        removed = False

        original_len = len(self.skills.get('general_skills', []))
        self.skills['general_skills'] = [
            s for s in self.skills.get('general_skills', [])
            if s.get('skill_id') != skill_id
        ]
        if len(self.skills.get('general_skills', [])) < original_len:
            removed = True

        for task_type in self.skills.get('task_specific_skills', {}):
            original_len = len(self.skills['task_specific_skills'][task_type])
            self.skills['task_specific_skills'][task_type] = [
                s for s in self.skills['task_specific_skills'][task_type]
                if s.get('skill_id') != skill_id
            ]
            if len(self.skills['task_specific_skills'][task_type]) < original_len:
                removed = True

        if removed:
            self._skill_embeddings_cache = None
            print(f"[SkillsOnlyMemory] Removed skill: {skill_id}")
        return removed

    def save_skills(self, path: str):
        """Persist the current skill bank to a JSON file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.skills, f, indent=2)
        print(f"[SkillsOnlyMemory] Saved {len(self)} skills to {path}")

    def _get_all_skill_ids(self) -> set:
        ids = set()
        for s in self.skills.get('general_skills', []):
            if s.get('skill_id'):
                ids.add(s['skill_id'])
        for task_skills in self.skills.get('task_specific_skills', {}).values():
            for s in task_skills:
                if s.get('skill_id'):
                    ids.add(s['skill_id'])
        return ids

    def get_skill_count(self) -> Dict[str, int]:
        return {
            'general': len(self.skills.get('general_skills', [])),
            'task_specific': sum(len(v) for v in self.skills.get('task_specific_skills', {}).values()),
            'common_mistakes': len(self.skills.get('common_mistakes', [])),
            'total': len(self),
        }
