# SPPO · Skill-Probed Policy Optimization

**Shaping the Group via Skill-Probed Policy Optimization for Language Agents**

Group-relative reinforcement learning relies on differences in reward between attempts at the same task. On hard tasks, an agent may try the same unsuccessful plan every time. **SPPO** broadens the range of plans in each group by giving the actor short natural-language skills on some rollouts. The actor learns from those attempts and solves tasks without skills at evaluation time.

[Setup](#setup) · [Initial weights](#initial-weights) · [ALFWorld](#alfworld) · [WebShop](#webshop) · [Generator data](#generator-data) · [Training](#training) · [Evaluation](#evaluation)

## Method

1. **Generate skills.** A separate language model sees the same task and initial observation as the actor. It proposes a one-sentence plan before the first action. The plan stays fixed throughout the episode.
2. **Sample a mixed group.** For each task, the actor runs 8 episodes without a skill, 4 with skills from the current generator and 4 with skills cached from a lagged generator. The default lag is 10 updates. During warm-up, the current generator supplies both sets.
3. **Train for unguided execution.** SPPO normalizes rewards across responses to the same task. For a guided response with nonnegative advantage, it scores the same action and history twice, once with the skill and once without it. Each score receives half the weight. For negative advantages, only the guided score contributes. Unguided responses use their original context.
4. **Update the generator.** The generator compares the eight guided episodes using task outcomes and the fraction of invalid actions. Malformed skills receive a separate penalty. Only skills sampled from the current generator contribute gradients.

The actor starts with a reward of 10 for success and 0 for failure. Invalid actions cost 0.1 each. ALFWorld also deducts 0.1 for each `look`, `inventory` or `examine` action. In WebShop, each click on an already selected option costs 2.0 **only in successful episodes**. Evaluation reports the original environment outcomes.

The [training loop](verl/trainer/ppo/ray_trainer.py), [actor update](verl/workers/actor/dp_actor.py) and [prompt templates](configs/prompts.yaml) implement these steps. The same launcher also runs GRPO and GiGPO with eight unguided rollouts per task.

## Setup

Both tasks use the same Linux environment. The reference hardware was eight NVIDIA A800 80 GB GPUs per node.

| Job | 1.5B | 7B |
| --- | --- | --- |
| Generator supervised fine-tuning (SFT), GRPO or GiGPO | 1 node | 1 node |
| SPPO | 1 node, shared by actor and generator | 2 nodes, one per model |

Clone the repository and run the remaining commands from its root. The setup below uses the CUDA 12.1 PyTorch wheels and requires a compatible NVIDIA driver and CUDA toolkit with `nvcc` to build FlashAttention. The repository includes its own `verl` and WebShop implementations.

```bash
git clone https://github.com/XDxc-cuber/SPPO.git
cd SPPO
conda create -y -n sppo -c conda-forge python=3.10 openjdk=21 pip
conda activate sppo

python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install 'numpy==1.26.4' vllm==0.7.3 xformers==0.0.28.post3 \
  'ray[default]==2.40.0' transformers==4.51.1 huggingface-hub==0.36.2 \
  accelerate peft datasets 'pandas<3' pyarrow hydra-core==1.3.3 \
  tensordict==0.10.0 torchdata==0.11.0 codetiming dill einops qwen-vl-utils \
  wandb rich termcolor sentencepiece pyyaml ninja packaging psutil 'Cython>=0.29.21'
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install 'numpy==1.26.4' alfworld==0.4.2 'textworld[pddl]==1.7.0' gym==0.24.0 \
  gymnasium==0.29.1 pyserini==1.2.0 pyjnius==1.7.0 faiss-cpu \
  Flask==2.1.2 Werkzeug==2.2.2 beautifulsoup4 rank-bm25 cleantext==1.1.4 \
  thefuzz==0.19.0 'spacy>=3.8,<3.9' nltk
python -m spacy download en_core_web_sm
```

### Paths

Keep data, weights and outputs outside the checkout. These paths match the defaults in [train.sh](train.sh). Run the exports in each new shell. For two-node jobs, use the same absolute paths on both nodes.

```bash
export DATA_ROOT="$(dirname "$PWD")/data"
export MODEL_ROOT="$(dirname "$PWD")/models"
export OUTPUT_ROOT="$(dirname "$PWD")/outputs"
export ALFWORLD_DATA="$DATA_ROOT/alfworld"
export WEBSHOP_DATA="$DATA_ROOT/webshop"
export WEBSHOP_LUCENE_INDEX="$DATA_ROOT/webshop_indexes"
export JAVA_HOME="$CONDA_PREFIX"
export JVM_PATH="$(find "$JAVA_HOME" -name libjvm.so -print -quit)"
mkdir -p "$ALFWORLD_DATA" "$WEBSHOP_DATA" "$MODEL_ROOT" "$OUTPUT_ROOT"
```

### Initial weights

Choose the model size for your run. The actor and generator start from separate copies of the same Qwen2.5-Instruct checkpoint. Only the generator goes through skill SFT before reinforcement learning.

| Size | Initial weights on Hugging Face | Generator after SFT |
| --- | --- | --- |
| 1.5B | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | `$MODEL_ROOT/generator-<task>-1.5B` |
| 7B | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | `$MODEL_ROOT/generator-<task>-7B` |

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir "$MODEL_ROOT/Qwen2.5-1.5B-Instruct"
hf download Qwen/Qwen2.5-7B-Instruct --local-dir "$MODEL_ROOT/Qwen2.5-7B-Instruct"
```

To reuse local checkpoints, set `ACTOR_MODEL_PATH` to the initial model directory and `SKILL_GENERATOR_MODEL_PATH` to the generator directory for the selected task and size. The SFT command writes to the latter directory. Skip SFT if it already contains a trained generator.

## Data preparation

Prepare only the environment you plan to run. The upstream downloads contain the benchmark assets. The repository contains code only. Exact replication also requires the original ALFWorld split manifest and either the teacher annotations or the corresponding generator checkpoints.

### ALFWorld

[Official dataset and installation guide](https://github.com/alfworld/alfworld#quickstart) · [TextWorld game archive used by the pinned downloader](https://github.com/alfworld/alfworld/releases/download/0.4.0/json_2.1.2_tw-pddl.zip)

Use the downloader to install the games and logic files together.

```bash
alfworld-download --data-dir "$ALFWORLD_DATA"
```

Of the 3,553 training games, the reference split reserves 708 for skill annotation and 285 as a holdout, leaving 2,560 for RL. Validation uses all 140 games in `json_2.1.1/valid_seen`.

The baselines read `exclude_train_games.txt`, one `<task_directory>/<trial_directory>` key per line. SPPO reads the filtered `train.parquet`. The following example prepares both from the same split. Supply the original exclusion list to reproduce its membership. If the file is absent, the example creates a new seeded split of the same sizes and saves the 708 annotation keys separately.

```bash
python - <<'PY'
import os
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from agent_system.alfworld_interface import load_game_sample

root = Path(os.environ["ALFWORLD_DATA"]).resolve()
games = root / "json_2.1.1"
train = sorted((games / "train").glob("*/*/game.tw-pddl"))
seen = sorted((games / "valid_seen").glob("*/*/game.tw-pddl"))
assert (len(train), len(seen)) == (3553, 140)

def key(path):
    return path.parent.relative_to(games / "train").as_posix()

manifest = root / "exclude_train_games.txt"
if not manifest.exists():
    keys = list(map(key, train))
    random.Random(0).shuffle(keys)
    (root / "annotation_games.txt").write_text("\n".join(keys[:708]) + "\n")
    manifest.write_text("\n".join(keys[:993]) + "\n")
excluded = {line.strip().strip("/") for line in manifest.read_text().splitlines()}
train = [path for path in train if key(path) not in excluded]
assert len(train) == 2560

def row(path):
    sample = load_game_sample(str(path))
    info = {k: sample[k] for k in ("question_id", "question", "game_file")}
    info["reference_answer"] = ""
    return {"data_source": "alfworld", "ability": "agent", "extra_info": info,
            "prompt": [{"role": "user", "content": info["question"]}]}

for name, paths in [("train", train), ("val", seen)]:
    pq.write_table(pa.Table.from_pylist([row(p) for p in paths]), root / f"{name}.parquet")
PY
```

The tables store absolute game paths. Regenerate them if the dataset moves. To use existing tables or a different manifest, set `TRAIN_PARQUET`, `VAL_PARQUET` and `EXCLUDE_TRAIN_GAME_FILES`.

### WebShop

Use the 1,000-product catalog from the [official WebShop download script](https://github.com/princeton-nlp/WebShop/blob/master/setup.sh). Save all three files under `$WEBSHOP_DATA` with the names below.

| Download | Contents |
| --- | --- |
| [items_shuffle_1000.json](https://drive.google.com/uc?id=1EgHdxQ_YxqIQlvvq5iKlCrkEKR6-j0Ib) | Product catalog |
| [items_ins_v2_1000.json](https://drive.google.com/uc?id=1IduG0xl544V_A_jv3tHXC0kyFi7PnyBu) | Product attributes for synthetic goals |
| [items_human_ins.json](https://drive.google.com/uc?id=14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O) | Required by the loader even when goals are synthetic |

Build the Lucene index once in an empty index directory. Store the raw documents so the environment can recover products from search hits.

```bash
mkdir -p "$DATA_ROOT/webshop_docs"
PYTHONPATH="$PWD:$PWD/agent_system/environments/env_package/webshop/webshop" python - <<'PY'
import json
import os
from pathlib import Path
from web_agent_site.engine.engine import load_products

root = Path(os.environ["WEBSHOP_DATA"])
items, *_ = load_products(filepath=str(root / "items_shuffle_1000.json"),
                          attrpath=str(root / "items_ins_v2_1000.json"),
                          human_goals=False)
assert len(items) == 1000
docs = Path(os.environ["DATA_ROOT"]) / "webshop_docs" / "products.jsonl"
with docs.open("w") as out:
    for p in items:
        opts = ", and ".join(f"{k}: {', '.join(v)}" for k, v in p.get("options", {}).items())
        text = " ".join([p["Title"], p["Description"], p["BulletPoints"][0], opts]).lower()
        print(json.dumps({"id": p["asin"], "contents": text, "product": p}), file=out)
PY
python -m pyserini.index.lucene --collection JsonCollection \
  --input "$DATA_ROOT/webshop_docs" --index "$WEBSHOP_LUCENE_INDEX" \
  --generator DefaultLuceneDocumentGenerator --threads 1 \
  --storePositions --storeDocvectors --storeRaw
```

The default seed is 0. The environment shuffles 6,910 synthetic goals and reserves the first 500 for evaluation. The remaining 6,410 form the training pool. The launcher [creates the Parquet files](scripts/prepare_webshop.py) automatically. These files supply batch slots. The environment selects the actual goals at reset.

### Generator data

SPPO needs either a task-specific generator checkpoint or a file of teacher-written skills for SFT. GRPO and GiGPO skip this step.

The reference setup uses GPT-5.5 as an offline teacher. Ask it to produce one actionable sentence of at most 35 words for each task.

- **ALFWorld.** Give the teacher the task and reference walkthrough using `alfworld_generate_good_skill` in [prompts.yaml](configs/prompts.yaml). Ask for a search order, any required processing and the destination.
- **WebShop.** Use goals from the training pool. Give the teacher the shopping request, a full-credit trajectory and the target product details. Ask for search terms, attributes or options to verify and a purchase criterion.

The generator sees only the task and initial observation during both SFT and RL. Keep the reference trajectory and target product metadata out of its prompt.

Write one JSON object per line to `$DATA_ROOT/alfworld/sft.jsonl` or `$DATA_ROOT/webshop/sft.jsonl`. The following helper formats an annotation using the same prompt as the generator. Both `prompt` and `response` are strings. Use the same `question_id` for every annotation of a given task.

```python
import json
from pathlib import Path
import yaml

prompts = yaml.safe_load(Path("configs/prompts.yaml").read_text())

def sft_line(task, question_id, question, observation, skill):
    template = prompts[f"{task}_generate_good_skill_noanswer"]
    prompt = template.format(question=question, initial_observation=observation)
    return json.dumps({
        "question_id": str(question_id),
        "prompt": prompt,
        "response": json.dumps({"skill": skill}),
    })
```

The [SFT trainer](sft/train_generator.py) groups examples by question ID before splitting with seed 42. It masks the prompt tokens in the loss. ALFWorld reserves 20% of IDs for validation. On WebShop, the reference set of 803 IDs gives 720 for training and 83 for validation. Use `SFT_DATA` to select a different JSONL path.

## Training

Choose one task and model size. Run SFT once for that pair, then run SPPO. The launcher reads the SFT output automatically. Each RL run defaults to seed 0 and 150 updates. SPPO samples 16 tasks per update and keeps the two most recent observation–action pairs. Episode limits are 50 actions for ALFWorld and 15 for WebShop.

These commands print the resolved RL configuration and SFT options without starting training.

```bash
bash train.sh alfworld sppo 1.5B --cfg job --resolve
bash train.sh webshop sft 7B --help
```

### 1.5B SPPO on one node

**ALFWorld**

```bash
bash train.sh alfworld sft 1.5B
bash train.sh alfworld sppo 1.5B
```

**WebShop**

```bash
bash train.sh webshop sft 1.5B
bash train.sh webshop sppo 1.5B
```

### 7B SPPO on two nodes

First run the SFT command for your task on a single eight-GPU node.

```bash
bash train.sh alfworld sft 7B
```

```bash
bash train.sh webshop sft 7B
```

Activate the same environment and set the [paths](#paths) on both nodes. The checkout, data, checkpoints and output directory must be accessible at identical paths. Start Ray on the head node on a private cluster network.

```bash
ray start --head --port=6379 --num-gpus=8
```

On the second node, set `HEAD_IP` to the head node's private IP address and join the cluster.

```bash
ray start --address="$HEAD_IP:6379" --num-gpus=8
```

On the head node, confirm that `ray status` reports 16 GPUs. Launch the selected job **once on the head**. The actor and generator each occupy one node.

**ALFWorld**

```bash
bash train.sh alfworld sppo 7B
```

**WebShop**

```bash
bash train.sh webshop sppo 7B
```

### GRPO and GiGPO baselines

Each command runs independently on one eight-GPU node and uses the original instruction-tuned model.

```bash
bash train.sh alfworld grpo 1.5B
bash train.sh alfworld gigpo 1.5B
bash train.sh alfworld grpo 7B
bash train.sh alfworld gigpo 7B

bash train.sh webshop grpo 1.5B
bash train.sh webshop gigpo 1.5B
bash train.sh webshop grpo 7B
bash train.sh webshop gigpo 7B
```

## Evaluation

All methods evaluate the actor without skills. The default RL output directory is `$OUTPUT_ROOT/<task>_<method>_<size>_seed<seed>`, with checkpoints under `ckpt/`. Set `RUN_DIR` to separate reruns. ALFWorld 7B SPPO resumes the latest checkpoint in that directory by default. Use a new directory or `RESUME_MODE=disable` for a fresh run.

| Environment | Evaluation schedule | Metrics |
| --- | --- | --- |
| ALFWorld | Every 10 updates for SPPO and every 5 for the baselines | Success rate on a fixed 128-draw sample from 140 Seen games |
| WebShop | Every 5 updates for all methods | Full-credit success rate and mean task score on 256 goals drawn without replacement from the 500-goal evaluation pool |

**ALFWorld.** Each evaluation records one outcome per Seen game in `seen140/`. To match the baseline sampling protocol, the [scoring script](scripts/sample_sorted_seen128.py) sorts the 140 game paths and draws one game per seed from 1000 through 1127. A repeated draw reuses that game's outcome and counts again in the denominator of 128. The run stores the draws, validation history and best step in `seen128/`. Checkpoint selection uses `val/seen128/success_rate`.

**WebShop.** A shared seed and sampling rule align the evaluation goals across methods at each validation step. The selected set can change between steps. Success requires full credit, while the mean score includes partial credit.
