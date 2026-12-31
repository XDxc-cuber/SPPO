"""Reproduce the fixed ALFWorld Seen draws and score validation histories."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np


METRIC = "val/seen128/success_rate"
CATEGORIES = {
    "pick_and_place": "pick",
    "look_at_obj_in_light": "look",
    "pick_clean_then_place_in_recep": "clean",
    "pick_heat_then_place_in_recep": "heat",
    "pick_cool_then_place_in_recep": "cool",
    "pick_two_obj_and_place": "pick2",
}


def task_type(path):
    name = Path(path).parents[1].name.split("-", 1)[0]
    return "pick_and_place" if name.startswith("pick_and_place") else name


def fixed_draws(metadata):
    pool = sorted(metadata)
    if len(pool) != 140:
        raise ValueError(f"Expected 140 distinct Seen games, found {len(pool)}")
    draws = []
    for worker in range(128):
        shuffled = pool.copy()
        np.random.RandomState(1000 + worker).shuffle(shuffled)
        draws.append(shuffled[0])

    multiplicity = Counter(draws)
    positions = {path: i for i, path in enumerate(pool)}
    result = []
    for worker, gamefile in enumerate(draws):
        game_id, category = metadata[gamefile]
        result.append(dict(
            worker=worker, worker_seed=1000 + worker,
            game_id=game_id or f"S{positions[gamefile]:03d}",
            task_type=category or task_type(gamefile), gamefile=gamefile,
            draw_multiplicity=multiplicity[gamefile],
        ))
    return result


def outcomes(pairs):
    games = {}
    for path, value in pairs:
        if path in games or float(value) not in (0, 1):
            raise ValueError(f"Expected one binary outcome per game, got {path} {value}")
        games[path] = int(float(value))
    if len(games) != 140:
        raise ValueError(f"Expected 140 outcomes, found {len(games)}")
    return games


def score(step, games, draws):
    # A game contributes its recorded outcome once per draw, including repeats.
    wins = sum(games[row["gamefile"]] for row in draws)
    result = dict(train_step=int(step), wins=wins, n=len(draws),
                  success_rate=wins / len(draws), success_pct=100 * wins / len(draws),
                  full_seen_wins=sum(games.values()), full_seen_n=len(games))
    grouped = defaultdict(list)
    for row in draws:
        grouped[CATEGORIES[row["task_type"]]].append(games[row["gamefile"]])
    for name in CATEGORIES.values():
        values = grouped[name]
        result[f"{name}_wins"] = sum(values)
        result[f"{name}_n"] = len(values)
        result[f"{name}_pct"] = 100 * sum(values) / len(values) if values else None
    return result


def write_table(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def save(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        write_table(stream, rows)
    tmp.replace(path)


def report(directory, draws, history):
    best = {}
    for row in history:
        key = tuple(row.get(k) for k in ("model", "algo", "seed"))
        rank = (int(row["wins"]), -int(row["train_step"]))
        if key not in best or rank > best[key][0]:
            best[key] = rank, row
    save(directory / "draws.csv", draws)
    save(directory / "validation.csv", history)
    save(directory / "best.csv", [row for _, row in best.values()])


class Seen128Recorder:
    """Track a single run across full Seen evaluations and checkpoint resumes."""

    def __init__(self, run_dir, resume_step=0):
        self.run_dir = Path(run_dir)
        self.directory = self.run_dir / "seen128"
        self.history = {}
        self.pool = None
        path = self.directory / "validation.csv"
        if resume_step and path.exists():
            with path.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    step = int(row["train_step"])
                    if step <= resume_step:
                        self.history[step] = row

    def record(self, step, paths, flags):
        games = outcomes(zip(map(str, paths), flags, strict=True))
        pool = sorted(games)
        if self.pool is None:
            self.pool = pool
            self.draws = fixed_draws(dict.fromkeys(pool, (None, None)))
        elif pool != self.pool:
            raise ValueError("The Seen game pool changed between evaluations")
        row = score(step, games, self.draws)
        save(self.run_dir / "seen140" / f"step_{step:03d}.csv",
             [dict(gamefile=p, won=games[p]) for p in pool])
        self.history[step] = row
        report(self.directory, self.draws, [self.history[s] for s in sorted(self.history)])
        metrics = {METRIC: row["success_rate"], "val/seen128/wins": row["wins"]}
        for name in CATEGORIES.values():
            if row[f"{name}_n"]:
                metrics[f"val/seen128/{name}"] = row[f"{name}_wins"] / row[f"{name}_n"]
        return metrics


def read_rows(path):
    files = sorted(path.glob("step_*.csv")) if path.is_dir() else [path]
    for file in files:
        with file.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row.get("split", "seen") == "seen":
                    if "train_step" not in row and file.stem.startswith("step_"):
                        row["train_step"] = file.stem.split("_")[-1]
                    yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seen_results", type=Path, help="seen_gamefile_won.csv or a seen140 directory")
    parser.add_argument("--output-dir", type=Path,
                        help="Save draws, validation scores and the earliest peak for each run")
    args = parser.parse_args()
    metadata = {}
    groups = defaultdict(list)
    for row in read_rows(args.seen_results):
        path = row["gamefile"]
        metadata[path] = row.get("game_id"), row.get("task_type")
        if args.output_dir:
            key = tuple(row.get(k, "") for k in ("model", "algo", "seed"))
            groups[key, int(row["train_step"])].append((path, row["won"]))
    draws = fixed_draws(metadata)
    if not args.output_dir:
        write_table(sys.stdout, draws)
        return
    history = []
    for (key, step), pairs in sorted(groups.items()):
        fields = dict(zip(("model", "algo", "seed"), key)) if any(key) else {}
        history.append({**fields, **score(step, outcomes(pairs), draws)})
    report(args.output_dir, draws, history)


if __name__ == "__main__":
    main()
