import json
import math
import os
from pathlib import Path

import numpy as np


def target(idx, goal, prices):
    return dict(goal_idx=int(idx), asin=goal['asin'], goal_options=goal['goal_options'],
                product_price=prices[goal['asin']], price_upper=goal['price_upper'],
                question=goal['instruction_text'])


def require(ok, message):
    if not ok:
        raise RuntimeError('WebShop alignment: ' + message)


def check_reset(manager, infos):
    rows = [x.pop('_actual_target') for x in infos]
    train = manager.envs.is_train
    key = 'train' if train else 'eval'
    number = getattr(manager, '_draw_number', 0) + 1
    envs = manager.envs
    if not hasattr(manager, '_reference_rng'):
        manager._reference_rng = np.random.RandomState(envs.seed)
    groups = manager._reference_rng.choice(envs.goal_idxs, size=envs.env_num, replace=False)
    ids = np.repeat(groups, envs.group_n).tolist()
    require(len(set(groups)) == len(groups) == (16 if train else 256), key + ' groups')
    require([r['goal_idx'] for r in rows] == ids, f'{key} draw {number} order')
    require(all((i >= 500) == train for i in ids), key + ' partition')
    if os.environ.get('WEBSHOP_TARGETS'):
        if not hasattr(manager, '_targets'):
            manager._targets = json.loads(Path(os.environ['WEBSHOP_TARGETS']).read_text())
        ref = manager._targets
        require(groups.tolist() == ref[key][number - 1], key + ' target sequence')
        if train:
            require(not set(groups).intersection(ref['aliases']), 'train/test duplicate target')
        for j, (idx, row) in enumerate(zip(ids, rows)):
            require(row == ref['targets'][idx], f'{key} draw {number}, row {j}, goal {idx}')
    manager._draw_number = number
    if not train:
        manager._eval_rows = rows


def save_eval(manager, step, metrics, checkpoint):
    step = int(step)
    require(step == 5 * manager._draw_number and 5 <= step <= 150, f'eval step {step}')
    rows = manager._eval_rows
    require(len(rows) == 256 and all('won' in x for x in rows), 'incomplete validation')
    for field, metric in [('won', 'val/success_rate'), ('task_score', 'val/webshop_task_score (not success_rate)')]:
        mean = sum(x[field] for x in rows) / 256
        require(math.isclose(mean, float(metrics[metric]), abs_tol=1e-6), f'{metric} != {mean}')
    out = Path(checkpoint).resolve().parent / 'eval'
    out.mkdir(exist_ok=True, parents=True)
    path = out / f'step_{step:03d}.jsonl'
    tmp = path.with_suffix('.partial')
    require(not path.exists(), f'already recorded {path}')
    with tmp.open('x', encoding='utf8') as f:
        for i, row in enumerate(rows):
            f.write(json.dumps(dict(step=step, sample=i, **row), ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    print(f"[WebShop] step={step} won={sum(r['won'] for r in rows)}/256 results={path}", flush=True)
