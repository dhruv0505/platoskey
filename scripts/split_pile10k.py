# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow"]
# ///
"""Split pile-10k by document into 80% train, 10% validation, 10% test.

Run with: uv run --script scripts/split_pile10k.py

Writes:
- splits/pile10k.json: the document ids (row numbers in pile-10k) in each split. Commit this.
- data/pile10k/{train,val,test}.jsonl: one {"id", "source", "text"} per line. Not committed.
"""

import json
import random
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

# Pinned to one version of the dataset, so the ids always mean the same documents.
REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
URL = f"https://huggingface.co/datasets/NeelNanda/pile-10k/resolve/{REVISION}/data/train-00000-of-00001-4746b8785c874cc7.parquet"
SEED = 0

root = Path(__file__).parent.parent
data_dir = root / "data" / "pile10k"
data_dir.mkdir(parents=True, exist_ok=True)
(root / "splits").mkdir(exist_ok=True)

raw_file = data_dir / "raw.parquet"
if not raw_file.exists():
    urllib.request.urlretrieve(URL, raw_file)
documents = pq.read_table(raw_file).to_pylist()

ids = list(range(len(documents)))
random.Random(SEED).shuffle(ids)
train_end = len(ids) * 8 // 10
val_end = len(ids) * 9 // 10
splits = {
    "train": sorted(ids[:train_end]),
    "val": sorted(ids[train_end:val_end]),
    "test": sorted(ids[val_end:]),
}

(root / "splits" / "pile10k.json").write_text(json.dumps(splits) + "\n")
for name, split_ids in splits.items():
    with open(data_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for i in split_ids:
            doc = documents[i]
            f.write(json.dumps({"id": i, "source": doc["meta"]["pile_set_name"], "text": doc["text"]}) + "\n")
    print(name, len(split_ids))
