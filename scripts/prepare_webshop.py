"""Create dataloader slots. The environment samples the goals at reset."""
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def prepare(directory, algorithm):
    directory.mkdir(parents=True, exist_ok=True)
    sppo = algorithm == "sppo"
    for split, size in [("train", 5120 if sppo else 16), ("val" if sppo else "test", 500 if sppo else 256)]:
        rows = []
        for index in range(size):
            info = {"split": split, "index": index}
            rows.append({
                "data_source": "text",
                "prompt": [{"role": "user", "content": ""}],
                "ability": "agent",
                "extra_info": json.dumps(info) if sppo else info,
            })
        pq.write_table(pa.Table.from_pylist(rows), directory / f"{split}.parquet")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2])
