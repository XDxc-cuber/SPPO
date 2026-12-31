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
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _extract_json_action(text: str) -> str | None:
    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL).strip()
    match = re.search(r"\{[^{}]*\}", cleaned)
    if match is None:
        return None
    try:
        obj = json.loads(match.group())
    except (json.JSONDecodeError, ValueError):
        return None
    action = obj.get("action", "") if isinstance(obj, dict) else ""
    return str(action) if action else None


def _extract_graphgpo_action(text: str) -> str | None:
    """<action> tags anywhere, plus a complete <think> block. GraphGPO-identical."""
    text = str(text)
    match = _ACTION_ANYWHERE.search(text)
    if match is None:
        return None
    if "<think>" not in text or "</think>" not in text:
        return None
    return match.group(1).strip() or None


def _extract_action_only(text: str) -> str | None:
    match = _ACTION_ANYWHERE.fullmatch(str(text).strip())
    if match is None:
        return None
    return match.group(1).strip() or None


def webshop_projection(actions: List[str], contract: str = "json"):
    assert contract in CONTRACTS, f"unknown contract {contract!r}, expected one of {CONTRACTS}"
    extract = {
        "json": _extract_json_action,
        "graphgpo": _extract_graphgpo_action,
        "action_only": _extract_action_only,
    }[contract]

    valids = [0] * len(actions)

    for i in range(len(actions)):
        original = str(actions[i])
        parsed_action = extract(original)
        actions[i] = (parsed_action or "").lower()
        if parsed_action is None:
            continue
        if contract != "json" and _CJK.search(original):
            continue
        valids[i] = 1

    return actions, valids
