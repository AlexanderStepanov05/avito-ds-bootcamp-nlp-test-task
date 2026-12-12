"""Package the exact-span trainer for the private Kaggle training dataset."""

import argparse
import json
from pathlib import Path

OWNER = "inker1nmaa"
DATASET = "avito-rubert-train-20261209"
ROOT = Path(__file__).resolve().parent


TITLE = "Avito Exact Buyer Price QA"
SLUG = "avito-exact-buyer-price-qa"
LARGE_OPTS = ["--initial", "ai-forever/ruRoberta-large", "--revision",
              "cc30a74bcda300cab3dacede42fd995094203403", "--freeze-layers", "4",
              "--learning-rate", "1.8e-5", "--easy-negative-keep", "0.6"]
DATA_SETUP = """
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

mount = Path("/kaggle/input")
work = Path("/kaggle/working")
stage = Path("/kaggle/temp/avito-qa")
stage.mkdir(parents=True, exist_ok=True)
data = next((p.parent for p in mount.rglob("train.csv")), None)
if data is None:
    bundle = next(mount.rglob("avito-rubert-train.zip"), None)
    if bundle is None:
        raise FileNotFoundError("Attach the private training dataset to this notebook")
    data = stage / "dataset"
    data.mkdir(exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        with archive.open("train.csv") as source, (data / "train.csv").open("wb") as target:
            shutil.copyfileobj(source, target)
"""

PARENT_SETUP = """
bundles = list(mount.rglob("qa-checkpoint.zip"))
if len(bundles) != 1:
    raise ValueError(f"Expected one parent QA archive, found {len(bundles)}")
parent = stage / "parent-qa"
with zipfile.ZipFile(bundles[0]) as archive:
    selected = json.loads(archive.read("best.json"))["checkpoint"]
    if selected not in {f"epoch-{n:02d}" for n in range(1, 11)}:
        raise ValueError("Invalid parent checkpoint epoch")
    for member in archive.namelist():
        if member.startswith(selected + "/") and not member.endswith("/"):
            archive.extract(member, parent)
EXTRA_OPTIONS += ["--initial", str(parent / selected)]
"""
RUN = """
for name, code in SOURCES.items():
    (stage / name).write_text(code, encoding="utf-8")
split = stage / "fold.json"
split.write_text(FOLD, encoding="utf-8")
checkpoint = stage / "qa"
subprocess.run(
    [sys.executable, "-Bu", str(stage / "qa_offer_spans.py"), "--data", str(data),
     "--split", str(split), "--checkpoint", str(checkpoint), "--output", str(stage),
     "--device", "cuda", "--epochs", "2", "--batch-size", "16", *EXTRA_OPTIONS],
    check=True, env=dict(os.environ, TOKENIZERS_PARALLELISM="false"),
)
shutil.copyfile(stage / "qa-training.json", work / "qa-training.json")
with zipfile.ZipFile(work / "qa-checkpoint.zip", "w", compression=zipfile.ZIP_STORED) as archive:
    archivable = [checkpoint / "best.json", *checkpoint.glob("epoch-*/*")]
    for file in sorted(archivable):
        archive.write(file, file.relative_to(checkpoint))
"""


def build(destination, backbone, owner=OWNER, dataset=None):
    destination.mkdir(parents=True, exist_ok=True)
    contrast = backbone == "contrast"
    names = ["rubert.py", "qa_offer_spans.py", "baseline.py", "candidates.py", "features.py", "eda.py", "deep_eda.py"]
    if contrast:
        names.append("qa_offer_augmentation.py")
    sources = {name: (ROOT / name).read_text(encoding="utf-8") for name in names}
    fold = (ROOT / "splits/rubert-fold0.json").read_text(encoding="utf-8")
    large = backbone == "roberta-large"
    specialist = backbone.startswith("services-realty")
    large_specialist = backbone == "services-realty-large"
    if specialist:
        options = ["--freeze-layers", "14" if large_specialist else "7", "--learning-rate", "8e-6",
                   "--verticals", "Services", "Realty", "--easy-negative-keep", "0.25"]
    elif contrast:
        options = ["--freeze-layers", "7", "--learning-rate", "8e-6", "--easy-negative-keep", "0.25",
                   "--contrast-examples", "2800"]
    else:
        options = LARGE_OPTS if large else []
    setup = PARENT_SETUP if specialist or contrast else ""
    source = f"SOURCES = {sources!r}\nFOLD = {fold!r}\nEXTRA_OPTIONS = {options!r}\n{DATA_SETUP}\n{setup}\n{RUN}"
    compile(source, "train.ipynb", "exec")
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [{"id": "train-qa", "cell_type": "code", "execution_count": None,
                   "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}],
    }
    title, slug = (f"{TITLE} ruRoBERTa Large", f"{SLUG}-ruroberta-large") if large else (TITLE, SLUG)
    if specialist:
        title, slug = f"{TITLE} Services Realty", f"{SLUG}-services-realty"
        if large_specialist:
            title, slug = f"{title} Large", f"{slug}-large"
    if contrast:
        title, slug = f"{TITLE} Contrast", f"{SLUG}-contrast"
    meta = {
        "id": f"{owner}/{slug}", "title": title, "code_file": "train.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "dataset_sources": [dataset or f"{owner}/{DATASET}"],
    }
    if specialist or contrast:
        parent = f"{SLUG}-ruroberta-large" if large_specialist else SLUG
        meta["kernel_sources"] = [f"{owner}/{parent}"]
    (destination / "train.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    (destination / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--backbone", choices=("rubert", "roberta-large", "services-realty", "services-realty-large", "contrast"),
                        default="rubert")
    parser.add_argument("--owner", default=OWNER)
    parser.add_argument("--dataset", help="Private Kaggle dataset in owner/slug form")
    arguments = parser.parse_args()
    build(arguments.destination, arguments.backbone, arguments.owner, arguments.dataset)
