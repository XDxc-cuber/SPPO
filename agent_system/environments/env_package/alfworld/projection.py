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

from typing import List
import json
import re

CONTRACTS = ("json", "graphgpo", "action_only")

_ACTION_ANYWHERE = re.compile(r"<action>(.*?)</action>", re.DOTALL | re.IGNORECASE)
_ACTION_EXACT = re.compile(r"<action>(.*?)</action>", re.DOTALL | re.IGNORECASE)
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _has_cjk(text: str) -> bool:
    return _CJK.search(text) is not None


def _extract_json_action(text: str) -> str | None:
    try:
        value = json.loads(str(text))
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or set(value.keys()) != {"action"}:
        return None
    action = value["action"]
    if not isinstance(action, str) or action == "" or action != action.strip():
        return None
    return action


def _extract_graphgpo_action(text: str) -> str | None:
    match = _ACTION_ANYWHERE.search(str(text))
    if match is None:
        return None
    return match.group(1).strip().lower() or None


def _has_think(text: str) -> bool:
    return "<think>" in text and "</think>" in text


def _extract_action_only(text: str) -> str | None:
    match = _ACTION_EXACT.fullmatch(str(text).strip())
    if match is None:
        return None
    return match.group(1).strip() or None


def alfworld_projection(actions: List[str], action_pools: List[List[str]], contract: str = "json"):
    assert contract in CONTRACTS, f"unknown contract {contract!r}, expected one of {CONTRACTS}"
    extract = {
        "json": _extract_json_action,
        "graphgpo": _extract_graphgpo_action,
        "action_only": _extract_action_only,
    }[contract]

    valids = [0] * len(actions)

    for i in range(len(actions)):
        raw = str(actions[i])
        parsed_action = extract(raw)
        actions[i] = parsed_action or ""
        if contract == "graphgpo":
            if parsed_action is not None:
                valids[i] = 1
            if _has_cjk(raw) or not _has_think(raw):
                valids[i] = 0
        else:
            pool = {str(a) for a in action_pools[i]}
            if parsed_action is not None and parsed_action in pool:
                valids[i] = 1

    return actions, valids
