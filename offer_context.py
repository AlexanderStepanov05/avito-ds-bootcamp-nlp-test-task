"""Load the verified grouped calibration split."""

import hashlib
import json

from baseline import clean_indices, groups, load_chats


def frozen(data_dir, split_file):
    path = data_dir / "train.csv"
    split = json.loads(split_file.read_text())
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != split["train_sha256"]:
            raise ValueError("Frozen split belongs to another train.csv")
    source = load_chats(path, labeled=True)
    holdout = set(split["holdout"])
    training = clean_indices(source, [i for i in range(len(source)) if i not in holdout])
    group_ids = groups(source)
    if {group_ids[i] for i in training} & {group_ids[i] for i in holdout}:
        raise ValueError("A dialogue group crosses the split")
    return source, [source[i] for i in training], [source[i] for i in split["holdout"]]
